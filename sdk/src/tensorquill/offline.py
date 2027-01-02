"""Explicit local inspection of TensorQuill reports. No reader here judges training.

The caller supplies original launch and training-history tokens alongside a sealed
report. A seal checks one snapshot's integrity, not its origin. Only a caller with
independent records can match it to a selection or establish that it is older.
The normalized JSON contains opaque references and decimal text for 64-bit fields.
Inputs and outputs are UTF-8 JSON, limited to 8 MiB, 16 nested containers,
10,000 members and elements, and 4096 bytes per decoded string. Refusals raise
ValueError with a category only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

from . import activation_compare as _activation
from . import evidence_all_ranks as _ev_all_ranks
from . import evidence_checks as _ev_checks
from . import evidence_guidance_common as _guide
from . import evidence_guidance_system as _guide_system
from . import evidence_kinds as _ev_kinds
from . import evidence_replica as _ev_replica
from . import evidence_report as _ev_report
from . import evidence_status as _ev_status
from . import evidence_system as _ev_system
from . import identity as _identity_fields
from . import invariants as _invariants
from . import manifest as _manifest


class RankWindow(NamedTuple):
    """One rank's inclusive training interval and exact ordered training-history identity."""

    rank: int
    launch: str
    attempt: int
    first_step: int
    last_step: int
    training_history: str


class Occurrence(NamedTuple):
    """Original run ID, report snapshot_sha256 and observed windows in rank order."""

    run_id: str
    revision: str
    ranks: tuple[RankWindow, ...]


class FileOrigin(NamedTuple):
    """Independent input records for one explicitly supplied external result.

    source is flight_recorder or traincheck. Supply its numeric format version
    as text and its own run and rank windows, bound to the report revision.
    observed_ns gives one Unix timestamp per rank in that order (the earliest
    observation for multiple files). latest_training_ns is the latest recorded
    training timestamp across that input's ranks on the same clock. Omit the
    origin when those facts are unavailable. Never infer it from file mtimes.
    """

    source: str
    version: str
    occurrence: Occurrence
    observed_ns: tuple[int, ...]
    latest_training_ns: int


_MAX_ENTRIES = 10_000
_MAX_LONG = _identity_fields.BOUNDS["step"][0]
_MAX_BYTES = 8 * 1024 * 1024


# Bound work before json.loads allocates a tree. A code unit can use six
# characters as a JSON escape. Whitespace inside a string is part of the token.
_TOKEN = re.compile(r'"(?:[^"\\]|\\.){0,24576}"|[\[\]{},:]|[ \t\r\n]+|[^\s"\[\]{},:]{1,128}')


def _budget(text, limit=_MAX_ENTRIES, depth=16):
    stack = []
    cursor = entries = tokens = 0
    while cursor < len(text):
        match = _TOKEN.match(text, cursor)
        _require(match)
        head = text[cursor]
        cursor = match.end()
        if head in " \t\r\n":
            continue
        tokens += 1
        if head == ":" or (stack and stack[-1] == "[" and head not in "],"):
            entries += 1
        _require(entries <= limit and tokens <= 5 * limit + 2)
        if head in "[{":
            stack.append(head)
            _require(len(stack) <= depth)
        elif head in "]}":
            _require(stack and stack.pop() == ({"}": "{", "]": "["}[head]))
        elif head == '"':
            decoded = json.loads(match.group())
            _require(len(decoded.encode("utf-8")) <= 4096)


def _number(token):
    value = float(token)
    _require(math.isfinite(value))
    return value


def _capture_budget(doc):
    """A second, fixed allowance only for validated per-call and per-slice arrays."""
    other = doc.copy()
    capture = []
    for section in ("learning_and_numerics", "checkpoints_and_evaluations"):
        if isinstance(doc.get(section), dict) and isinstance(doc[section].get("carried"), dict):
            fields = doc[section]["carried"].copy()
            for name in ("passes", "expert_parameters", "retention", "training_diagnostics", "integrity", "numerical_health"):
                for key in (name, name + "_by_rank"):
                    if key in fields:
                        capture.append(fields.pop(key))
            other[section] = {**doc[section], "carried": fields}

    def summary(value):
        if not isinstance(value, dict) or not isinstance(value.get("payload"), dict) or "capture" not in value["payload"]:
            return value
        value = {**value, "payload": value["payload"].copy()}
        capture.append(value["payload"].pop("capture"))
        return value

    other = summary(other)
    for key in ("summary", "basis"):
        if key in other:
            other[key] = summary(other[key])
    peers = False
    if isinstance(doc.get("payload"), list) and (doc.get("source_kind") == "research" or "source_version" in doc):
        other["payload"] = list(doc["payload"])
        for i, row in enumerate(doc["payload"]):
            if isinstance(row, dict) and row.get("family") == "comparison" and isinstance(row.get("data"), dict):
                data = row["data"]
                if "peer" in data:
                    peers = True
                    other["payload"][i] = {**row, "data": {**data, "peer": summary(data["peer"])}}
    # Only peer summaries add a seventeenth level. Recheck everything
    # outside those summaries at its ordinary nesting depth.
    ordinary = {**doc, "payload": other["payload"]} if peers else doc
    _budget(json.dumps(ordinary, separators=(",", ":")), _MAX_ENTRIES + 262144)
    _budget(json.dumps(other, separators=(",", ":")))
    _budget(json.dumps(capture, separators=(",", ":")), 262144)


def _load(data, *, watchdog=False, capture=False):
    _require(type(data) is bytes and len(data) <= _MAX_BYTES)
    try:
        text = data.decode("utf-8")
        _budget(text, _MAX_ENTRIES + 262144 if capture else _MAX_ENTRIES, 17 if capture else 16)
        doc = json.loads(text, object_pairs_hook=_ev_report._no_repeats, parse_float=_number,
                         parse_constant=_ev_report._no_constant)
        _require(type(doc) is dict and (watchdog or "scope" in doc))
        if capture:
            _capture_budget(doc)
        return doc
    except ValueError:
        raise ValueError("invalid_json") from None


def _int(value, limit=_MAX_ENTRIES):
    _require(type(value) is int and 0 <= value <= limit)
    return value


def _rank(number):
    return _int(number, _identity_fields.BOUNDS["rank"][0])


def _digest(value):
    _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))


def _reference(token):
    _require(type(token) is str and 0 < len(token) <= 4096 and token.strip())
    try:
        raw = token.encode("utf-8")
    except UnicodeError:
        raise ValueError("invalid_identity") from None
    _require(len(raw) <= 4096 and _manifest.sanitize_text(token) == token
             and token not in _manifest._REDACTIONS and token != "redacted")
    return hashlib.sha256(raw).hexdigest()


def _identity(occurrence):
    _require(type(occurrence) is Occurrence and type(occurrence.ranks) is tuple
             and 0 < len(occurrence.ranks) <= _MAX_ENTRIES)
    _require(type(occurrence.run_id) is str and len(occurrence.run_id) <= _manifest.RUN_ID_MAX_BYTES
             and _manifest.run_id_problem(occurrence.run_id) is None)
    _digest(occurrence.revision)
    previous = -1
    for row in occurrence.ranks:
        _require(type(row) is RankWindow and _rank(row.rank) > previous)
        previous = row.rank
        _int(row.attempt, _identity_fields.BOUNDS["attempt"][0])
        _int(row.first_step, _identity_fields.BOUNDS["step"][0])
        _require(_int(row.last_step, _identity_fields.BOUNDS["step"][0]) >= row.first_step)
    return {"run": _reference(occurrence.run_id), "revision": occurrence.revision,
            "ranks": [{"rank": row.rank, "launch": _reference(row.launch), "attempt": str(row.attempt),
                       "first_step": str(row.first_step), "last_step": str(row.last_step),
                       "training_history": _reference(row.training_history)} for row in occurrence.ranks]}


def _decimal(value):
    return str(_int(value, _MAX_LONG)) if value is not None else None


_EXTERNAL = ("traincheck", "flight_recorder")
_EXTERNAL_KINDS = {"traincheck_violation": "traincheck", "collective_hang": "flight_recorder",
                   "collective_desync": "flight_recorder"}
_OFFLINE = ("memory_imbalance", *_EXTERNAL_KINDS)
_SEQUENCE = "collective_seq_id"
_OPERATIONS = {"all_reduce", "all_gather", "_all_gather_base", "all_reduce_coalesced", "allreduce_coalesced",
               "all_to_all", "all_to_all_single", "reduce", "broadcast", "reduce_scatter", "_reduce_scatter_base",
               "scatter", "gather", "barrier", "send", "recv", "coalesced", "all_gather_into_tensor_coalesced",
               "reduce_scatter_tensor_coalesced"}
_CHECKS = {*_ev_kinds.INCIDENT_CLASSES, *_EXTERNAL, *_ev_report._MEMORY_REASONS, "incidents_not_read", "other"}
_RUN_ONLY = {*_ev_all_ranks._CROSS_RANK_NEEDS, *_ev_all_ranks._STATUS_INCIDENT_KINDS}
_RUN_KINDS = _RUN_ONLY | {"replica_drift", "loss_weighting_mismatch", "batch_plan_mismatch"}


def _origins(origins):
    _require(type(origins) is tuple and len(origins) <= len(_EXTERNAL))
    result = {}
    for item in origins:
        _require(type(item) is FileOrigin and type(item.source) is str and item.source in _EXTERNAL
                 and item.source not in result)
        identity = _identity(item.occurrence)
        _require(type(item.observed_ns) is tuple and len(item.observed_ns) == len(identity["ranks"]))
        result[item.source] = {"identity": identity, "version": item.version,
                               "observed_ns": [str(_int(t, _MAX_LONG)) for t in item.observed_ns],
                               "latest_training_ns": str(_int(item.latest_training_ns, _MAX_LONG))}
    _check_origins(result)
    return result


def _check_origins(origins):
    _require(type(origins) is dict and origins.keys() <= set(_EXTERNAL))
    for origin in origins.values():
        _keys(origin, "identity version observed_ns latest_training_ns")
        ranks = _windows(origin["identity"])
        version = origin["version"]
        _require(type(version) is str and re.fullmatch(r"[0-9]{1,5}(?:[.][0-9]{1,5}){0,2}", version))
        _require(ranks and type(origin["observed_ns"]) is list and len(origin["observed_ns"]) == len(ranks))
        for value in origin["observed_ns"]:
            _long(value)
        _long(origin["latest_training_ns"])


def _external(blocks, degraded, checks):
    failed = {*degraded, *(row["check"] for row in _objects(checks) if row["value"] == "unavailable")}
    failed.update(source for kind, source in _EXTERNAL_KINDS.items()
                  if kind in failed and blocks[source] != "carried")
    return {name: "read_error" if name in failed else
            "not_configured" if blocks[name] == "not_from_records" else blocks[name] for name in _EXTERNAL}


def _watch_rows(event):
    return [{"rank": row["rank"], "attempt": _decimal(row["attempt"]),
             "last_step": _decimal(row["last_step"]), "stopped": row["stopped"]}
            for row in event["ranks"]]


def _coverage(source, earlier):
    blocks = {}
    for section, names in _ev_report._CARRIED.items():
        group = source[section]
        _require(type(group["carried"]) is dict)
        for key in names:
            states = []
            if key in group["carried"] or key + "_by_rank" in group["carried"]:
                states.append("carried")
            for state in ("not_recorded", "not_in_judged_evidence", "not_from_records", "not_in_stored_reports"):
                items = group.get(state, [])
                _require(type(items) is list)
                if key in items:
                    states.append(state)
            blocks[key], = states
    coverage = source["coverage"]
    for bucket in ("degraded_required_checks", "optional_not_configured", "warming_up_or_pending"):
        _require(type(coverage[bucket]) is list)
    degraded = [entry["check"] if entry["check"] in _CHECKS else "other"
                for entry in coverage["degraded_required_checks"]]
    waiting = [row["check"] for row in _objects(coverage["warming_up_or_pending"]) if row["check"] in _OFFLINE]
    disabled = [row["check"] for row in _objects(coverage["optional_not_configured"]) if row["check"] in _OFFLINE]
    provenance = source["provenance"]
    progress, scope = source["progress"], source["scope"]
    observed = set(scope["ranks_covered"])
    states = [{"rank": row["rank"], "state": row["state"]} for row in scope.get("rank_states", [])]
    stored = source["snapshot"]["source_kind"].startswith("server_store_")
    recomputed = ([row["rank"] for row in progress["ranks"] if row["current"] is True]
                  if source["snapshot"]["source_kind"] == "server_store_recomputed" else [])
    unjudged = [row for row in states if row["rank"] not in observed]
    failed = {_rank(row["rank"]) for row in scope.get("rank_states", []) if row["state"] == "not_read"}
    unread = sorted(_ranks(provenance.get("records_unreadable", [])) | failed)
    lines = sum(_int(row.get("lines_left_out", 0), 2**53 - 1) for row in progress.get("ranks", [progress]))
    records = ("read_error" if unread else "not_checked" if "records_unreadable" in provenance else "read")
    unread_incidents = list(range(1, degraded.count("incidents_not_read") + 1))
    system = source["performance_and_system"]["carried"]
    recorder = system.get("flight_recorder")
    results = {}
    if recorder is not None:
        results["flight_recorder"] = {key: recorder[key] for key in (
            "problem_count", "collectives", "ignored_before_buffer_start")}
    if "traincheck" in system:
        summary = system["traincheck"]
        results["traincheck"] = {"distinct_invariants_violated": summary["distinct_invariants_violated"],
                                 "first_violation_step": _decimal(summary["first_violation_step"])}
    if recorder is not None:
        recorder = {key: recorder[key] for key in ("dumped_ranks", "incomplete_dumps")}
    claimed = scope["world_size_expected"]
    watcher = source["performance_and_system"]["carried"].get("watchdog") or {}
    watch = {}
    if watcher.get("available") is True and watcher.get("run_id") == scope["run_id"]:
        written = watcher.get("written_at_ms")
        event = watcher.get("observation")
        if event and type(written) is int and written >= 0 and event["written_at_ms"] == written:
            watch["watchdog_origin"] = {"written_at_ms": _decimal(written), "kind": event["kind"],
                                        "step": _decimal(event["step"]), "ranks": _watch_rows(event)}
    if "latest_training_ns" in coverage:
        watch["latest_training_ns"] = _decimal(coverage["latest_training_ns"])
    manifest = provenance["hardware"]["world_size"]
    _require((manifest["state"] == "observed") == ("value" in manifest))
    declarations = {_int(n, _identity_fields.MAX_EXPECTED_RANKS)
                    for n in (watcher.get("world_size"), manifest.get("value")) if n is not None}
    world = None
    if declarations:
        world, = declarations
        _require(type(claimed) is int and claimed == world)
    elif not scope["all_ranks"]:
        _require(claimed is None)
    elif claimed is not None:
        # A count can include peers outside a single-store selection. It cannot establish their identities.
        count = _int(claimed, _identity_fields.MAX_EXPECTED_RANKS)
        if scope["rank"] is None:
            counted = recomputed if source["snapshot"]["source_kind"] == "server_store_recomputed" else states
            _require(count == len(counted))
        else:
            _require(count >= len(states))
    inputs = []
    for row in _objects(coverage.get("memory_inputs", [])):
        inputs.append({"rank": row["rank"], "state": row["state"], "reason": row["reason"],
                       **{key: _decimal(row[key]) for key in ("attempt", "step", "peak_allocated")}})
    memory = {"memory_inputs": inputs} if "memory_inputs" in coverage else {}
    return {**watch, **memory, "blocks": blocks, "world_size": world, "offline_checks": coverage.get("offline_checks", []),
            "earlier_spans": list(earlier.values()), "recomputed": recomputed, "file_results": results,
            "offline_waiting": waiting, "offline_disabled": disabled,
            "stored_states": states if stored else [], "flight_recorder": recorder,
            "stale_or_unjudged_stored": scope.get("ranks_stale_or_unjudged", []),
            "unjudged": unjudged, "missing": scope.get("ranks_missing", []), "lines_left_out": lines or None,
            "stopped": [row["rank"] for row in progress["capture_stopped"]],
            "external": _external(blocks, degraded, coverage.get("offline_checks", [])), "degraded": degraded, "unread_incidents": unread_incidents,
            "records": records, "records_unreadable": unread,
            "pending": len(coverage["warming_up_or_pending"]),
            "optional": len(coverage["optional_not_configured"])}


_SOURCES = ("rank_file", "records_folder", "server_store_reports", "server_store_recomputed")


def _require(condition):
    if not condition:
        raise ValueError("invalid_summary")


def _verify_source(source, occurrence):
    snapshot, scope = source["snapshot"], source["scope"]
    kind, run = snapshot["source_kind"], occurrence.run_id
    _require(source["artifact_kind"] == _ev_report._KIND and _int(source["report_schema_version"]) == 1
             and kind in _SOURCES)
    _require(snapshot["concurrent_modification_detected"] is False and snapshot["changed_sources"] == []
             and snapshot["snapshot_sha256"] == occurrence.revision and not _ev_report._verify(source))
    provenance = source["provenance"]
    named = provenance["identity"]["run_id"]
    _require(_int(provenance["version"]) == 1 and scope["run_id"] == run
             and named["state"] in ("declared", "observed", "unavailable")
             and named.get("value", run) == run)
    _require(not scope.get("writers") and not scope.get("file_name_disagreements"))
    windows = {w.rank: w for w in occurrence.ranks}
    _require(_ranks(scope["ranks_covered"]) == windows.keys())
    rank = scope["rank"]
    _require(scope["all_ranks"] is (kind != "rank_file"))
    if rank is not None:
        _require(list(windows) == [_rank(rank)])
    inventory = set(windows)
    if kind == "rank_file":
        _require(not scope.get("rank_states") and rank is not None and _ranks(scope["ranks_in_source"]) == windows.keys())
    else:
        states = scope["rank_states"]
        stale = _ranks(scope.get("ranks_stale_or_unjudged", []))
        peers = _ranks(scope["ranks_missing"]) | stale
        inventory.update(peers)
        _require(_ranks([row["rank"] for row in states]) == inventory)
        if scope["ranks_in_source"] is not None:
            _require(_ranks(scope["ranks_in_source"]) <= inventory)
        for entry in states:
            _require(entry["state"] != "rank_collision")
            if kind == "server_store_recomputed" and entry["rank"] in stale:
                _require(entry["state"] in _STALE)
            elif entry["rank"] in windows:
                _require(entry["state"] in _CURRENT)
    progress = source["progress"]
    stopped = _ranks([row["rank"] for row in progress["capture_stopped"]])
    _require(stopped <= inventory)
    if kind == "rank_file":
        _require("ranks" not in progress)
        if "ranks_stopped" in scope:
            _require(stopped == _ranks(scope["ranks_stopped"]))
        if (progress["run_end"] or {}).get("state") == "capture_stopped":
            _require(rank in stopped)
        rows = [{"rank": rank, **progress}]
    else:
        _require(stopped == _ranks(scope["ranks_stopped"]))
        if kind == "records_folder":
            for state in states:
                if state["rank"] in windows:
                    _require((state["state"] == "capture_stopped") == (state["rank"] in stopped))
        rows = progress["ranks"]
    places = {_rank(row["rank"]): row for row in rows}
    _require(len(places) == len(rows) and places.keys() <= inventory)
    if kind.startswith("server_store_"):
        _require(places.keys() == inventory and "lines_left_out" not in progress)
        for state in scope["rank_states"]:
            _require(places[state["rank"]]["report_state"] == state["state"])
    spans = {(_rank(a.get("rank", rank)), _int(a["attempt"], _MAX_LONG)): a for a in source["attempts"]}
    _require(len(spans) == len(source["attempts"]))
    recomputed = inventory - set(scope["ranks_missing"]) if kind == "server_store_recomputed" else set()
    for n, row in places.items():
        _require(row.get("run_id", run) == run)
        if n not in windows or kind.startswith("server_store_"):
            _require("lines_left_out" not in row)
        if n not in windows:
            if kind == "records_folder" or n in scope["ranks_missing"]:
                for key in ("stored_place", "judged_place"):
                    _require(row[key] is None or row[key] == {"attempt": None, "step": None})
            _require(row["current"] is (n in recomputed))
            if n in recomputed:
                # A successful read need not contribute to the selected launch.
                judged, stored = row["judged_place"], row["stored_place"]
                attempt = _int(judged["attempt"], _MAX_LONG)
                step = _int(judged["step"], _MAX_LONG)
                _require(_int(stored["attempt"], _MAX_LONG) == attempt and _int(stored["step"], _MAX_LONG) == step
                         and _int(spans[n, attempt]["last_step"], _MAX_LONG) == step)
    earlier = {}
    reached = set()
    for (owner, attempt), span in spans.items():
        _require(owner in inventory and span.get("run_id", run) == run)
        if owner not in windows:
            _require(kind.startswith("server_store_") and owner not in scope["ranks_missing"])
            continue
        if span["first_step"] is None and span["last_step"] is None:
            continue
        _require(owner not in reached)
        if attempt == windows[owner].attempt:
            reached.add(owner)
        else:
            earlier[owner, attempt] = {"rank": owner, "attempt": str(attempt),
                                      "first_step": _decimal(span["first_step"]),
                                      "last_step": _decimal(span["last_step"]),
                                      "superseded_from_step": _decimal(span.get("superseded_from_step"))}
    for n, window in windows.items():
        row = places[n]
        _require(kind == "rank_file" or row["current"] is True)
        for key in ("judged_place", "stored_place"):
            place = row[key]
            _require(_int(place["attempt"], _MAX_LONG) == window.attempt
                     and _int(place["step"], _MAX_LONG) == window.last_step)
        span = spans[n, window.attempt]
        _require(_int(span["first_step"], _MAX_LONG) == window.first_step
                 and _int(span["last_step"], _MAX_LONG) == window.last_step)
    return earlier, inventory


def _keys(doc, fields):
    _require(type(doc) is dict and doc.keys() == set(fields.split()))


def _ranks(values):
    _require(type(values) is list)
    ranks = {_rank(n) for n in values}
    _require(values == sorted(ranks))
    return ranks


def _long(text):
    _require(type(text) is str and re.fullmatch("0|[1-9][0-9]{0,18}", text))
    return _int(int(text), _identity_fields.BOUNDS["step"][0])


def _windows(identity):
    _keys(identity, "run revision ranks")
    _digest(identity["run"])
    _digest(identity["revision"])
    _require(type(identity["ranks"]) is list)
    result = {}
    for row in identity["ranks"]:
        _keys(row, "rank launch attempt first_step last_step training_history")
        _digest(row["launch"])
        _digest(row["training_history"])
        _long(row["attempt"])
        _require(_long(row["first_step"]) <= _long(row["last_step"]))
        result[_rank(row["rank"])] = row
    _require(len(result) == len(identity["ranks"]) and list(result) == sorted(result))
    return result


_CURRENT = {"current", "capture_stopped"}
_STALE = {"missing", "nothing_stored", "behind", "unreadable", "earlier_attempt", "other_thresholds"}


def _states(rows, allowed):
    _require(type(rows) is list)
    for row in rows:
        _keys(row, "rank state")
        _require(row["state"] in allowed)
    _ranks([row["rank"] for row in rows])
    return {row["rank"]: row["state"] for row in rows}


def _check_coverage(coverage, windows, source):
    _keys(coverage, "blocks world_size missing stopped external degraded unread_incidents records earlier_spans "
          "records_unreadable pending optional lines_left_out unjudged stale_or_unjudged_stored stored_states "
          "flight_recorder recomputed" + (" offline_checks origins file_results offline_waiting offline_disabled"
                                           if "offline_checks" in coverage else "")
          + (" watchdog_origin" if "watchdog_origin" in coverage else "")
          + (" latest_training_ns" if "latest_training_ns" in coverage else "")
          + (" memory_inputs" if "memory_inputs" in coverage else ""))
    if "latest_training_ns" in coverage:
        _require(source == "rank_file")
        _long(coverage["latest_training_ns"])
    if "watchdog_origin" in coverage:
        watch = coverage["watchdog_origin"]
        _keys(watch, "written_at_ms" + (" kind step ranks" if "ranks" in watch else "")
              + (" latest_training_ns" if "latest_training_ns" in watch else ""))
        if "ranks" in watch:
            _require(watch["kind"] in _ev_checks.LIVENESS_KINDS)
            _long(watch["step"])
            size = _int(coverage["world_size"], _identity_fields.MAX_EXPECTED_RANKS)
            _require(len(_check_watch_rows(watch["ranks"], range(size))) == size)
        if "latest_training_ns" in watch:
            _require("latest_training_ns" not in coverage)
            _long(watch["latest_training_ns"])
        _long(watch["written_at_ms"])
        _require(source == "rank_file" and coverage["blocks"]["watchdog"] == "carried")
    for key, count in (("offline_waiting", "pending"), ("offline_disabled", "optional")):
        kinds = coverage.get(key, [])
        _require(type(kinds) is list and len(set(kinds)) == len(kinds) <= _int(coverage[count])
                 and set(kinds) <= set(_OFFLINE))
    _check_origins(coverage.get("origins", {}))
    seen = set()
    for check in _objects(coverage.get("offline_checks", [])):
        _keys(check, "check value enough_history")
        kind = check["check"]
        _require(kind in _OFFLINE and kind not in seen)
        seen.add(kind)
        _require(check["value"] in (*_ev_kinds.KIND_CHECK_VALUES, None))
        _require(check["enough_history"] is None or type(check["enough_history"]) is bool)
    if coverage["lines_left_out"] is not None:
        _int(coverage["lines_left_out"], 2**53 - 1)
    _int(coverage["pending"])
    _int(coverage["optional"])
    missing = _ranks(coverage["missing"])
    absent = _states(coverage["unjudged"], _STALE | {"not_read"})
    unjudged = set(absent)
    _require(missing <= unjudged and unjudged.isdisjoint(windows))
    stale = _ranks(coverage["stale_or_unjudged_stored"])
    stored_states = _states(coverage["stored_states"], _CURRENT | _STALE)
    stopped = _ranks(coverage["stopped"])
    failed = _ranks(coverage["records_unreadable"])
    recomputed = _ranks(coverage["recomputed"])
    inventory = windows.keys() | unjudged
    _require(stopped | failed <= inventory)
    world = coverage["world_size"]
    if world is not None:
        _require(_int(world, _identity_fields.MAX_EXPECTED_RANKS) > max(inventory))

    stored = source == "server_store_reports"
    if source.startswith("server_store_"):
        _require(coverage["lines_left_out"] is None and stored_states.keys() == inventory)
        _require(stale == {n for n, state in stored_states.items() if state in _STALE})
        _require(all(stored_states[n] == state for n, state in absent.items()))
        _require(missing == {n for n, state in stored_states.items() if state == "nothing_stored"})
        _require(failed.isdisjoint(missing | recomputed))
        for rank, state in stored_states.items():
            if state in _CURRENT:
                _require((state == "capture_stopped") == (rank in stopped))
        if stored:
            _require(stale == unjudged and not recomputed)
        else:
            _require(recomputed == inventory - missing)
    else:
        _require(not stale and not stored_states and not recomputed)
        if source == "records_folder":
            _require(world is None or len(inventory) == world)
            _require(missing == unjudged and set(absent.values()) <= {"not_read", "nothing_stored"})
            _require(failed == {n for n, state in absent.items() if state == "not_read"})
        else:
            _require(not unjudged and not failed)

    _require(coverage["records"] == ("read_error" if failed else "not_checked" if stored else "read"))
    blocks = coverage["blocks"]
    _require(type(blocks) is dict and blocks.keys() == {k for keys in _ev_report._CARRIED.values() for k in keys})
    for key, state in blocks.items():
        if state != "carried":
            if stored:
                _require(state == "not_in_stored_reports")
            elif key in _ev_report._FROM_ELSEWHERE:
                _require(state == "not_from_records")
            else:
                _require(state == "not_in_judged_evidence" or source == "rank_file" and state == "not_recorded")
    degraded = coverage["degraded"]
    _require(type(degraded) is list and all(item in _CHECKS for item in degraded))
    _require(coverage["external"] == _external(blocks, degraded, coverage.get("offline_checks", [])))
    _require(all(coverage["external"][name] == "carried" for name in coverage.get("origins", {})))
    recorder = coverage["flight_recorder"]
    _require((recorder is not None) == (coverage["external"]["flight_recorder"] == "carried"))
    if recorder is not None:
        _keys(recorder, "dumped_ranks incomplete_dumps")
        _require(_ranks(recorder["dumped_ranks"]) and type(recorder["incomplete_dumps"]) is bool)
    unread = coverage["unread_incidents"]
    _require(type(unread) is list and len(unread) == degraded.count("incidents_not_read")
             and all(_int(number) == i for i, number in enumerate(unread, 1)))


def _history(coverage, windows, source):
    spans = coverage["earlier_spans"]
    _require(type(spans) is list)
    older = {}
    cutoff = {n: int(row["first_step"]) for n, row in windows.items()}
    for span in reversed(spans):
        _keys(span, "rank attempt first_step last_step superseded_from_step")
        rank = _rank(span["rank"])
        _long(span["attempt"])
        key = (rank, span["attempt"])
        _require(rank in windows and span["attempt"] != windows[rank]["attempt"] and key not in older)
        _require(_long(span["first_step"]) <= _long(span["last_step"]))
        # A stored report read without opening parts has no rollback cutoffs.
        expected = None if source == "server_store_reports" else str(cutoff[rank])
        _require(span["superseded_from_step"] == expected)
        cutoff[rank] = min(cutoff[rank], int(span["first_step"]))
        older[key] = span
    return older


_ALL_ATTEMPTS = {"repeated_steps", "resume_lr_change", "resume_data_mismatch",
                 "resume_incomplete", "resume_config_mismatch"}


def _retained(span, step, kind):
    """The judge reads repeated writes and resume checks across every attempt."""
    cutoff = span.get("superseded_from_step")
    return kind in _ALL_ATTEMPTS or cutoff is None or step < int(cutoff)


def _check_violations(item):
    details = item["traincheck"]
    _keys(details, "distinct_invariants_violated multiple_files violations")
    distinct = _int(details["distinct_invariants_violated"], 2**53 - 1)
    listed = _objects(details["violations"])
    _require(type(details["multiple_files"]) is bool and 0 < distinct and 0 < len(listed) <= _invariants.SHOWN)
    _require(len(listed) >= min(distinct, _invariants.SHOWN))
    _require(details["multiple_files"] or len(listed) == min(distinct, _invariants.SHOWN))
    for row in listed:
        _keys(row, "first_step last_step occurrences")
        if row["occurrences"] is not None:
            _require(_int(row["occurrences"], 2**53 - 1) > 0)
        if row["first_step"] is not None:
            _require(_long(item["step"]) <= _long(row["first_step"]))
        if row["last_step"] is not None:
            end = _long(row["last_step"])
            _require(row["first_step"] is None or end >= _long(row["first_step"]))
    expected = listed[0]["occurrences"] if len(listed) == distinct == 1 else None
    _require(item["occurrences"] == expected)


def _check_collective(item, recorder):
    facts = item["collective"]
    _keys(facts, f"expected_ranks missing_ranks all_ranks_entered {_SEQUENCE} collective")
    _require(facts["collective"] is None or facts["collective"] in _OPERATIONS)
    if facts[_SEQUENCE] is not None:
        _long(facts[_SEQUENCE])
    expected = _ranks(facts["expected_ranks"])
    missing = _ranks(facts["missing_ranks"])
    dumped = set(recorder["dumped_ranks"])
    _require(missing <= expected & dumped)
    _require(expected <= dumped or recorder["incomplete_dumps"])
    entered = False if missing else None if not expected or expected - dumped else True
    _require(facts["all_ranks_entered"] is entered)


def _check_watchdog(watchdog, domain):
    _keys(watchdog, "assessment corroborated_by ranks missing_ranks missing_ranks_omitted"
          + (" written_at_ms" if "written_at_ms" in watchdog else ""))
    if watchdog.get("written_at_ms") is not None:
        _long(watchdog["written_at_ms"])
    _int(watchdog["missing_ranks_omitted"], _identity_fields.MAX_EXPECTED_RANKS)
    _require(watchdog["assessment"] in ("suspected_hang", "confirmed_hang", "lost_connection",
                                       "ranks_never_connected", None))
    _require(watchdog["corroborated_by"] in ("collective_hang", None))
    ranks = _check_watch_rows(watchdog["ranks"], domain)
    _require(ranks.isdisjoint(_targets(watchdog["missing_ranks"], domain)))


def _check_watch_rows(entries, domain):
    rows = _objects(entries)
    ranks = _targets([row["rank"] for row in rows], domain)
    for row in rows:
        _keys(row, "rank attempt last_step stopped")
        _require(type(row["stopped"]) is bool)
        for name in ("attempt", "last_step"):
            if row[name] is not None:
                _long(row[name])
    return ranks


def _check_memory_inputs(doc, spans, narrowed):
    coverage = doc["coverage"]
    if "memory_inputs" not in coverage:
        return
    rows = _objects(coverage["memory_inputs"])
    reported = next((row for row in coverage.get("offline_checks", []) if row["check"] == "memory_imbalance"), None)
    if not reported and not rows:
        return
    _require(_ranks([row["rank"] for row in rows]) == spans.keys() - set(coverage["stopped"]))
    readings = {}
    for row in rows:
        _keys(row, "rank state reason attempt step peak_allocated")
        state, rank = row["state"], row["rank"]
        if state != "checked":
            _require(state in ("unavailable", "not_configured"))
            _require(row["reason"] == state or state == "unavailable" and row["reason"] in _ev_report._MEMORY_REASONS)
            _require(row["peak_allocated"] is row["step"] is row["attempt"] is None)
            continue
        _require(row["reason"] is None)
        peak = _long(row["peak_allocated"])
        step, attempt = row["step"], row["attempt"]
        if step is None:
            _require(doc["source_kind"] == "server_store_reports" and attempt is None)
        else:
            step = _long(step)
            if attempt is not None:
                _long(attempt)
            elif doc["source_kind"] != "server_store_reports":
                # The records reader files legacy rows under zero. It cannot prove their attempt.
                attempt = "0"
            _require(any((attempt is None or span["attempt"] == attempt)
                         and int(span["first_step"]) <= step <= int(span["last_step"])
                         and _retained(span, step, "memory_imbalance") for span in spans[rank]))
        readings[rank] = {"step": step, "peak_allocated": peak}
    if narrowed:
        return
    # Check consistency with the producer. A disagreement can only refuse the input.
    expected = _ev_system.detect_memory_imbalance(readings)
    listed = [row for row in doc["payload"]["findings"] if row["kind"] == "memory_imbalance"]
    _require(bool(expected) == bool(listed))
    if expected:
        item, = listed
        facts = item["memory"]
        _require(item["step"] == _decimal(expected["step"]) and facts["ranks"] == expected["ranks"]
                 and facts["median_peak_allocated"] == expected["median_peak_allocated"]
                 and facts["peak_allocated"] == {key: str(value) for key, value in expected["peak_allocated"].items()})


def _check_results(coverage, findings, narrowed):
    # Each external reader emits at most one incident, even for many problems.
    results = coverage["file_results"]
    _require(type(results) is dict and results.keys() == {
        name for name in _EXTERNAL if coverage["external"][name] == "carried"})
    for name, details in results.items():
        matches = [item for item in findings if item["basis"] == name]
        if name == "flight_recorder":
            _keys(details, "problem_count collectives ignored_before_buffer_start")
            count = _int(details["problem_count"], 2**53 - 1)
            ignored = _int(details["ignored_before_buffer_start"], 2**53 - 1)
            total = _int(details["collectives"], 2**53 - 1)
            _require(total > 0 and count + ignored <= total)
        else:
            _keys(details, "distinct_invariants_violated first_violation_step")
            count = _int(details["distinct_invariants_violated"], 2**53 - 1)
            first = details["first_violation_step"]
            if first is not None:
                _require(count and _long(first) >= 0)
            for item in matches:
                _require(item["step"] == first and item["traincheck"]["distinct_invariants_violated"] == count)
        _require(len(matches) == int(bool(count) and not narrowed))
    _require(sum(item["kind"] == "memory_imbalance" for item in findings) <= 1)


def _check_details(item, coverage, domain, spans):
    if "offline_checks" not in coverage:
        return ""
    kind = item["kind"]
    if kind == "memory_imbalance":
        memory = item["memory"]
        _keys(memory, "ranks peak_allocated median_peak_allocated")
        peaks = memory["peak_allocated"]
        compared = _rank_keys(peaks)
        _require(len(compared) >= 2 and compared <= spans.keys() - set(coverage["stopped"]))
        _require(memory["ranks"] and _ranks(memory["ranks"]) <= compared)
        for value in peaks.values():
            _long(value)
        median = memory["median_peak_allocated"]
        _require(type(median) in (int, float) and 0 <= median <= 2**63)
        if item["step"] is not None:
            step = _long(item["step"])
            _require(any(int(row["first_step"]) <= step <= int(row["last_step"])
                         and _retained(row, step, item["kind"]) for n in compared for row in spans[n]))
        return " memory"
    if kind == "traincheck_violation":
        _check_violations(item)
        return " traincheck"
    if kind in _ev_checks.LIVENESS_KINDS:
        _check_watchdog(item["watchdog"], domain)
        return " watchdog"
    if _EXTERNAL_KINDS.get(kind) == "flight_recorder":
        _check_collective(item, coverage["flight_recorder"])
        return " collective"
    return ""


def _check_coordinates(item, spans):
    def check(attempt, *steps):
        for step in steps:
            if step is None:
                continue
            n = _long(step)
            _require(any((attempt is None or span["attempt"] == attempt)
                         and int(span["first_step"]) <= n <= int(span["last_step"])
                         and _retained(span, n, None) for span in spans))

    for family in ("passes", "expert_parameters", "integrity"):
        for row in item.get(family, {}).get("rows", []):
            check(row["attempt"], row["step"])
    if training := item.get("training_diagnostics"):
        if group := training["gradients"]:
            check(group["attempt"], group["step"])
        for segment in training["starvation"]["segments"]:
            check(segment["attempt"], segment["first"], segment["last"], segment["recovery"])
        if early := training["early"]:
            check(None, early["first"], early["last"])
            for trace in (early["loss"], early["gradient"]):
                for field in ("first", "peak", "latest", "nonfinite"):
                    if point := trace[field]:
                        check(point["attempt"], point["step"])
    if health := item.get("numerical_health"):
        for family in ("weights", "experts", "peaks"):
            for row in health[family]:
                check(row["attempt"], row["step"])
        for streak in health["streaks"]:
            check(streak["attempt"], streak["first"], streak["last"])
        if loss := health["loss"]:
            for window in (loss["reference"], loss["recent"]):
                check(loss["attempt"], window["first"], window["last"])


def _check_capture(items, scope, spans):
    from . import evidence_diagnostics as _ev_diagnostics

    _require(type(items) is list and 0 < len(items) <= len(scope))
    previous = -1
    for item in items:
        rank = _rank(item["rank"])
        _require(rank in scope and rank > previous and len(item) > 1)
        previous = rank
        for name in item.keys() - {"rank"}:
            _require(_ev_diagnostics.checked_block(name, item[name], rank))
        _check_coordinates(item, spans[rank])


def _capture(source):
    grouped = {}
    for name in ("passes", "expert_parameters", "retention", "training_diagnostics", "integrity", "numerical_health"):
        section = "checkpoints_and_evaluations" if name == "retention" else "learning_and_numerics"
        fields = source[section]["carried"]
        entries = fields.get(name + "_by_rank", [])
        if name in fields:
            _require(not entries)
            entries = [{"rank": source["scope"]["rank"], name: fields[name]}]
        for item in entries:
            rank = _rank(item["rank"])
            group = grouped.setdefault(rank, {"rank": rank})
            _require(name not in group)
            group[name] = item[name]
    return [grouped[n] for n in sorted(grouped)]


def _check_findings(doc, windows, scope):
    payload = doc["payload"]
    if "capture" in payload:
        _keys(payload, "findings total capture")
    else:
        _keys(payload, "findings total")
    _keys(doc["omissions"], "findings source_limitations not_read unsupported narrowed")
    earlier = _history(doc["coverage"], windows, doc["source_kind"])
    _require(_int(doc["omissions"]["not_read"]) <= _int(doc["omissions"]["source_limitations"]))
    spans = {n: [row] for n, row in windows.items()}
    for (n, _), span in earlier.items():
        spans[n].append(span)
    if "capture" in payload:
        _check_capture(payload["capture"], scope, spans)
    findings, total = doc["payload"]["findings"], _int(doc["payload"]["total"])
    omitted = _int(doc["omissions"]["findings"])
    _require(type(findings) is list and len(findings) + omitted == total)
    narrowed = _int(doc["omissions"]["narrowed"])
    _require(omitted == narrowed + _int(doc["omissions"]["unsupported"]))
    _require(not narrowed or scope != windows.keys())
    world = doc["coverage"]["world_size"]
    domain = (range(world) if world is not None else
              windows.keys() | {row["rank"] for row in doc["coverage"]["unjudged"]})
    previous = 0
    for item in findings:
        extra = _check_details(item, doc["coverage"], domain, spans)
        _keys(item, "index rank kind attempt step occurrences basis training_rows members in_scope" + extra)
        _require(previous < _int(item["index"]) <= total and item["kind"] in _ev_kinds.INCIDENT_CLASSES)
        previous = item["index"]
        rank, basis = item["rank"], item["basis"]
        members = _ranks(item["members"])
        affected = _ranks(item["in_scope"])
        _require(members <= windows.keys() and affected == members & scope)
        external = _EXTERNAL_KINDS.get(item["kind"])
        if item["occurrences"] is not None:
            _require(external == "traincheck" and _int(item["occurrences"], 2**53 - 1) > 0)
        if item["training_rows"] is not None:
            _require(doc["source_kind"] != "server_store_reports" and not external
                     and rank is not None and item["step"] is not None
                     and _int(item["training_rows"], 2**53 - 1) > 0)
        if external:
            _require(basis == external and doc["coverage"]["external"][basis] == "carried")
            if external == "flight_recorder":
                _require(item["step"] is None)
        if rank is None:
            _require(not members and scope == windows.keys() and item["attempt"] is None)
            _require(external or (basis == "run" and item["kind"] in _RUN_KINDS))
            if item["step"] is not None:
                _long(item["step"])
        else:
            _require(item["kind"] in _ev_kinds.SERVER_KINDS and affected and _rank(rank) in members)
            if basis == "earlier":
                span = earlier[rank, item["attempt"]]
                _require(_retained(span, _long(item["step"]), item["kind"]))
            else:
                _require(basis == "selected" and item["attempt"] == windows[rank]["attempt"])
                span = windows[rank]
            step = _long(item["step"])
            _require(int(span["first_step"]) <= step <= int(span["last_step"]))
            for peer in members - {rank}:
                _require(any(int(row["first_step"]) <= step <= int(row["last_step"])
                             and _retained(row, step, item["kind"])
                             for row in spans[peer]))

    if "offline_checks" in doc["coverage"]:
        _check_results(doc["coverage"], findings, scope != windows.keys())
    _check_memory_inputs(doc, spans, scope != windows.keys())


def _validate(doc):
    _keys(doc, "schema_version source_version source_kind generated_at_utc identity provenance "
          "scope omissions coverage payload")
    _require(_int(doc["schema_version"]) == _int(doc["source_version"]) == 1
             and doc["source_kind"] in _SOURCES and doc["provenance"] == "user_supplied")
    _require(_ev_report._UTC.fullmatch(doc["generated_at_utc"]))
    datetime.fromisoformat(doc["generated_at_utc"])
    windows = _windows(doc["identity"])
    scope = _ranks(doc["scope"])
    _require(scope and scope <= windows.keys() and (doc["source_kind"] != "rank_file" or len(windows) == 1))
    _check_coverage(doc["coverage"], windows, doc["source_kind"])
    _check_findings(doc, windows, scope)


def _read(data):
    doc = _load(data, capture=True)
    try:
        _validate(doc)
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid_summary") from None
    return doc


def _encode(doc):
    data = json.dumps(doc, separators=(",", ":")).encode()
    _read(data)
    return data


def _targets(numbers, domain=None):
    _require(type(numbers) is list)
    found = {_rank(number) for number in numbers}
    _require(len(found) == len(numbers) and (domain is None or all(n in domain for n in found)))
    return found


def _watchdog_targets(record, location, domain, event):
    """Validate references before asking the status reader whether it placed this event."""
    def entries(name):
        rows = record.get(name, [])
        _require(type(rows) is list)
        return _targets([row["rank"] for row in rows], domain)

    held = entries("ranks")
    others = entries("other_ranks")
    missing = _targets(record.get("missing_ranks", []), domain)
    listed = record.get("ranks", [])
    targets = {row["rank"] for row in event["ranks"] if row["stopped"]}
    stopped = [row for row in listed if row["rank"] in targets]
    lost = {row["rank"] for row in stopped if row.get("state") == "lost"}
    _require(location["scope"] == "run_liveness" and _targets(location["ranks"], domain) == targets)
    if "rank" in record:
        single = _targets([record["rank"]], domain)
        if "ranks" in record:
            _require(single <= targets)
        else:
            held = targets = lost = single
    _require(held.isdisjoint(others) and missing.isdisjoint(held | others))
    _require(entries("stuck_at") <= targets and _targets(record.get("lost_ranks", []), domain) <= lost)
    peers = [row for row in listed if row["rank"] not in targets] + record.get("other_ranks", [])
    look = _guide._Look(record, {}, _manifest.sanitize_text, rank=None, ranks=[], freshness="static_snapshot")
    _, unplaced = _guide_system._stall_step(look, stopped, peers)
    expected = look.step if unplaced is None else None
    _require(type(location["step"]) is type(expected) and location["step"] == expected)


def _rank_keys(rows):
    """Canonical rank keys in a JSON map of per-rank readings."""
    _require(type(rows) is dict)
    return {_rank(_long(key)) for key in rows}


class _Comparison(NamedTuple):
    """Display labels and participating ranks can differ. A missing comparison list stays unknown."""

    declared: set[int] | range
    eligible: set[int] | range
    compared: set[int] | None
    attributed: set[int]
    display: set[int]

    def check(self, location):
        _require(self.display == _targets(location["ranks"], self.declared))
        if self.compared is not None:
            _require(self.attributed <= self.compared)
        observed = self.attributed if self.compared is None else self.compared
        _require(all(n in self.declared and n in self.eligible for n in observed))


def _memory_group_state(states, eligible, compared):
    """Return the worst state after checking that all bounded prefixes are possible."""
    limit = _guide._LIST_LIMIT
    _require(type(states) is dict and len(states) > 1 and states.keys() <= set(_ev_kinds.KIND_CHECK_VALUES))
    _require(_ranks(states["checked"]) == set(sorted(compared)[:limit]))
    remaining = eligible - compared
    cutoffs = []
    for state in states.keys() - {"checked"}:
        shown = _ranks(states[state])
        _require(shown and len(shown) <= limit and shown <= remaining)
        remaining -= shown
        if len(shown) == limit:
            cutoffs.append(max(shown))
    # Every unlisted rank must fit after some full prefix. Which one is unknown.
    _require(not remaining or cutoffs and min(remaining) > min(cutoffs))
    return max(states, key=_ev_kinds.KIND_CHECK_VALUES.index)


def _memory_comparison(item, domain, eligible, coverage):
    record = item["record"]
    high = _targets(record["ranks"])
    peaks = record["peak_allocated"]
    compared = _rank_keys(peaks)
    _require(high and len(compared) >= 2 and all(_ev_system._count(peak) is not None for peak in peaks.values()))
    guidance = item["guidance"]
    for fact in _objects(guidance.get("observed", {}).get("facts", [])):
        field = fact["source_field"]
        if field == "ranks":
            _require(_ranks(fact["value"]) == set(sorted(high)[:_guide._LIST_LIMIT]))
        elif field.startswith("peak_allocated."):
            _require(_guide_system._rank_of(field.removeprefix("peak_allocated.")) in compared)
    possible = {"checked"} if compared == eligible else {"not_configured", "unavailable"}
    measurements = _objects(guidance.get("supporting_measurements", []))
    checks = [row for row in measurements if row["name"] == "kind_checks.memory_imbalance.ranks"]
    if checks:
        check, = checks
        if check["status"] == "missing":
            _require(check["value"] is None)
        else:
            _require(check["status"] == "present")
            possible &= {_memory_group_state(check["value"], eligible, compared)}
    declarations = []
    for bucket, state in (("optional_not_configured", "not_configured"),
                          ("degraded_required_checks", "unavailable"), ("warming_up_or_pending", "pending")):
        for row in _objects(coverage[bucket]):
            if row.get("check") != "memory_imbalance":
                continue
            if bucket == "degraded_required_checks" and row["source"] == "not_checked":
                continue
            _require(row["source"] == "kind_checks")
            declarations.append(state)
    if declarations:
        state, = declarations
        possible &= {state}
    _require(possible)
    return _Comparison(domain, eligible, compared, high, high)


def _objects(rows):
    _require(type(rows) is list and all(type(row) is dict for row in rows))
    return rows


def _agree(original, record, *fields):
    """JSON types matter, including booleans in lists of rank identifiers."""
    for key in fields:
        _require(json.dumps(original.get(key), sort_keys=True) == json.dumps(record.get(key), sort_keys=True))


def _outliers(result):
    if result["verdict"] == "attributed":
        found = _targets(result["outliers"])
        _require(found and "by_block" not in result)
        return found
    _require(result["verdict"] == "inconclusive" and "outliers" not in result)
    return set()


def _drift_comparison(record, domain, eligible, replica):
    original = _ev_replica._replica_incident(replica)
    _require(original is not None)
    _agree(original, record, "step", "launch", "group", "attribution", "also")
    group = _targets(record["group"], domain)
    _require(group)
    attributed = set()
    for row in _objects(record.get("attribution", [])):
        _require(_targets(row["group"]) == group)
        attributed.update(_outliers(row))
    for row in _objects(record.get("also", [])):
        if "group" in row:
            _targets(row["group"], domain)
    settings = record.get("numerical_settings", {})
    _require(_targets(settings.get("not_recorded", [])) <= group)
    _require(all(_rank_keys(rows) == group for rows in settings.get("differ", {}).values()))
    return _Comparison(group, eligible, group, attributed, group)


def _probe_readings(incident, blocks):
    if "numbers" not in incident:
        return None
    numbers = incident["numbers"]
    _require(type(numbers) is dict and numbers.keys() == blocks)
    observed = None
    for readings in numbers.values():
        ranks = _rank_keys(readings)
        _require(len(ranks) >= 2 and all(type(values) is dict and values for values in readings.values()))
        _require(observed is None or observed == ranks)
        observed = ranks
    return observed


def _probe_comparison(record, domain, eligible, across):
    _objects(across["incidents"])
    original = _activation.first_incident(across)
    _require(original is not None)
    _agree(original, record, "kind", "step", "source", "launch", "group", "blocks", "attribution")
    if "not_sent" in across:
        reason = across["not_sent"]
        _require(reason in _activation.NOT_SENT_WORDS and across == _activation.not_sent(across, reason))
        _require(record.keys() <= {"kind", "step", "class"})
        return _Comparison(domain, eligible, None, set(), set())

    group = _targets(record["group"], domain)
    blocks = record["blocks"]
    _require(len(group) >= 2 and type(blocks) is list and blocks and all(type(b) is str for b in blocks))
    names = set(blocks)
    _require(len(names) == len(blocks))
    attribution = record["attribution"]
    outliers = _outliers(attribution)
    if "by_block" in attribution:
        by_block = attribution["by_block"]
        _require(type(by_block) is dict and by_block.keys() == names)
        for result in by_block.values():
            _require("by_block" not in result)
            outliers.update(_outliers(result))

    # Only the record and the matching comparison entry supply ranks to guidance.
    shown = _probe_readings(record, names)
    original_ranks = _probe_readings(original, names)
    differ = across.get("differ", {})
    entries = _objects(differ.get("entries", []))
    match = None
    for row in entries:
        entry_group = _targets(row["group"], domain)
        _require(type(row["launch"]) is str and row["result"] == "differ")
        _int(row["step"], _MAX_LONG)
        observed = _targets(row["observed"], entry_group)
        _require(len(observed) >= 2 and observed == _targets(row["compared"]))
        missing = _targets(row.get("missing", []))
        _require(missing == entry_group - observed and _rank_keys(row.get("missing_why", {})) <= missing)
        if all(row[key] == record[key] for key in ("step", "launch", "group")):
            _require(match is None and row["can_raise"] is True and row["blocks_differ"] == blocks)
            _agree(record, row, "attribution")
            match = observed
    if entries and match is None:
        # The reader bounds the list of differing steps, but retains their total.
        _require(len(entries) < _int(differ["count"], _MAX_LONG))
    witnesses = [ranks for ranks in (match, shown, original_ranks) if ranks is not None]
    compared = next(iter(witnesses), None)
    _require(all(ranks == compared for ranks in witnesses))
    return _Comparison(group, eligible, compared, outliers, match or shown or group)


def _comparison(item, domain, source):
    record, scope = item["record"], source["scope"]
    kind = record["kind"]
    covered = set(scope["ranks_covered"])
    if kind == "memory_imbalance":
        return _memory_comparison(item, domain, covered - set(scope["ranks_stopped"]), source["coverage"])
    if kind in ("replica_drift", "replica_activation_mismatch"):
        eligible = domain if scope["rank"] is not None else covered
        _require("ranks" not in record)
        carried = source["learning_and_numerics"]["carried"]
        if kind == "replica_drift":
            return _drift_comparison(record, domain, eligible, carried["replica"])
        return _probe_comparison(record, domain, eligible, carried["activation_across_ranks"])
    members = _targets(record["ranks"])
    _require(members)
    if kind == "duplicate_batches":
        compared = _targets(record["ranks_compared"]) if "ranks_compared" in record else None
        return _Comparison(domain, domain, compared, members, members)
    if kind == "loss_weighting_mismatch":
        _require(record["rank_reduction"] in ("ddp_mean", "global"))
        size = _int(record["world_size"], _identity_fields.MAX_EXPECTED_RANKS)
        _require(2 <= size == len(members) and max(members) < size)
        _require(_rank_keys(record["attempts"]) == members and _rank_keys(record.get("step_skipped", {})) <= members)
        spans = {(a["rank"], a["attempt"]): a for a in source["attempts"]}
        for rank in members:
            attempt = _int(record["attempts"][str(rank)], _MAX_LONG)
            if rank in covered:
                span = spans[rank, attempt]
                _require(span["first_step"] <= record["step"] <= span["last_step"])
                _require(_retained(span, record["step"], kind))
    elif kind == "batch_plan_mismatch":
        if record["category"] == "units":
            _require(_rank_keys(record["by_rank"]) == members)
        else:
            _require(record["category"] == "plan_inconsistent")
            _require(_targets([n for plan in record["plans"] for n in plan["ranks"]]) == members)
    return _Comparison(domain, covered, members, members, members)


def _owner(item, source, domain, event):
    """Validate original identities before dropping any source-specific coordinates."""
    record, scope = item["record"], source["scope"]
    rank, kind = item["rank"], item["kind"]
    _require(record["kind"] == kind and record.get("run_id", scope["run_id"]) == scope["run_id"])
    _require(rank is None or _rank(rank) in scope["ranks_covered"])
    for key in ("step", "attempt"):
        value = record.get(key)
        _require(type(value) is type(item[key]) and value == item[key])
        if value is not None:
            _int(value, _MAX_LONG)
    location = item["guidance"]["location"]
    if event is None:
        _require(type(location["step"]) is type(item["step"]) and location["step"] == item["step"])
        if "rank" in record:
            _require(type(record["rank"]) is type(rank) and record["rank"] == rank)

    across = (kind in _RUN_ONLY or kind == "replica_drift" and record.get("source") == "replica"
              or kind in ("loss_weighting_mismatch", "batch_plan_mismatch") and "ranks" in record)
    if not across and kind not in _EXTERNAL_KINDS:
        _require("ranks" not in record and location["scope"] == "rank" and _rank(location["rank"]) == rank)
        _require(type(location["attempt"]) is type(item["attempt"]) and location["attempt"] == item["attempt"])
        _require(location["attempt_known"] is (item["attempt"] is not None))
        _require(rank in _ranks(location["ranks"]) <= set(scope["ranks_covered"]))
        return "selected"

    _require(location["rank"] is None and location["attempt"] is None and location["attempt_known"] is False)
    if kind in _EXTERNAL_KINDS:
        _require(location["scope"] == "external")
        members = _targets(location["ranks"])
        if kind == "traincheck_violation":
            _require(not members)
        elif "expected_ranks" in record:
            _require(members == _targets(record["expected_ranks"]))
        return _EXTERNAL_KINDS[kind]

    _require(rank == (None if scope["all_ranks"] else scope["rank"]))
    if event is not None:
        if record.get("world_size") is not None:
            size = _int(record["world_size"], _identity_fields.MAX_EXPECTED_RANKS)
            _require(size == len(domain) if isinstance(domain, range) else size > max(domain))
        _watchdog_targets(record, location, domain, event)
    else:
        _require(location["scope"] == "cross_rank")
        _comparison(item, domain, source).check(location)
    return "run"


def _finding(item, source, earlier, domain):
    kind, step = item["kind"], item["step"]
    event = None
    if kind in _ev_checks.LIVENESS_KINDS:
        event = _ev_report._watch_event(item["record"])
        _require(event is not None)
    basis = _owner(item, source, domain, event)
    rank = attempt = rows = occurrences = None
    members = []
    extra = {}
    if kind == "memory_imbalance":
        record = item["record"]
        unavailable = {str(row["rank"]) for row in source["coverage"].get("memory_inputs", [])
                       if row["state"] == "unavailable"}
        extra["memory"] = {"ranks": record["ranks"], "median_peak_allocated": record["median_peak_allocated"],
                           "peak_allocated": {n: _decimal(v) for n, v in record["peak_allocated"].items()
                                              if n not in unavailable}}
    elif basis == "traincheck":
        details = source["performance_and_system"]["carried"][basis]
        step = details["first_violation_step"]
        record = item["record"]
        _agree(details, record, "distinct_invariants_violated")
        violations = _objects(record["violations"])
        _require(type(record["source"]) is list and record["source"])
        extra["traincheck"] = {
            "distinct_invariants_violated": details["distinct_invariants_violated"],
            "multiple_files": len(record["source"]) > 1,
            "violations": [{"first_step": _decimal(v["first_step"]), "last_step": _decimal(v["last_step"]),
                            "occurrences": v["occurrences"]} for v in violations],
        }
        _require(step is None or step == item["step"])
        if len(violations) == 1 and _int(details["distinct_invariants_violated"], _MAX_LONG) == 1:
            occurrences = violations[0].get("occurrences")
    elif event is not None:
        record = item["record"]
        extra["watchdog"] = {
            "assessment": record.get("assessment"), "corroborated_by": record.get("corroborated_by"),
            "missing_ranks_omitted": record.get("missing_ranks_omitted", 0),
            "written_at_ms": _decimal(event["written_at_ms"]) if type(event["written_at_ms"]) is int else None,
            "ranks": _watch_rows(event), "missing_ranks": record.get("missing_ranks", []),
        }
    elif basis == "flight_recorder":
        step = None
        details = source["performance_and_system"]["carried"][basis]
        record = item["record"]
        _require(_ranks(record["dumped_ranks"]) == _ranks(details["dumped_ranks"])
                 and record["incomplete_dumps"] is details["incomplete_dumps"])
        fields = {"type", "problems", "expected_ranks", "missing_ranks", "all_ranks_entered",
                  "collective", _SEQUENCE}
        # Older reports can carry just the dumped ranks. Keep those references unplaced.
        seq = None
        if fields.intersection(record):
            _require(fields <= record.keys() and record["expected_ranks"])
            seq = record[_SEQUENCE]
            _require(type(record["collective"]) is str and type(seq) in (int, str))
            _require(record["type"] == ("hang" if kind == "collective_hang" else "desync"))
            _require(_int(record["problems"], _MAX_LONG) == details["problem_count"])
        operation = record.get("collective")
        extra["collective"] = {"expected_ranks": record.get("expected_ranks", []),
                               "missing_ranks": record.get("missing_ranks", []),
                               "all_ranks_entered": record.get("all_ranks_entered"),
                               _SEQUENCE: _decimal(seq) if not isinstance(seq, str) else None,
                               "collective": operation if operation in _OPERATIONS else None}
    elif basis == "selected":
        rank, attempt, rows = item["rank"], item["attempt"], item.get("occurrences")
        members = item["guidance"]["location"]["ranks"]
        if attempt is None or step is None:
            return None
        if (rank, attempt) in earlier:
            basis = "earlier"
            if not _retained(earlier[rank, attempt], step, kind):
                return None
    return {"index": item["index"], "kind": kind, "rank": rank, "basis": basis,
            "members": members, "in_scope": members,
            "attempt": _decimal(attempt), "step": _decimal(step),
            "training_rows": rows, "occurrences": occurrences, **extra}


def rank_report(records: Path, *, watchdog: bytes, flight_recorder: Path | None = None,
                traincheck: Path | None = None) -> bytes:
    """Read one rank's local records with an explicit watchdog JSON snapshot.

    Supply only trusted, stable inputs. PyTorch's Flight Recorder analyzer
    deserializes its dumps. The existing readers produce a sealed single-run
    report in memory. Use its snapshot_sha256 as the revision for export_summary.
    The report contains source details and must stay local.
    """
    from .sink import is_records_path

    try:
        document = _load(watchdog, watchdog=True)
        status = _ev_status.read_watchdog(document)
        _require(_int(document["schema_version"]) == 1 and status is not None)
    except (ValueError, TypeError, KeyError):
        raise ValueError("invalid_watchdog") from None
    try:
        _require(isinstance(records, Path) and is_records_path(records) and records.is_file())
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        report, changed = _ev_report._rank_file_report(records, generated_at_utc=now, watchdog=status,
                                                       flight_recorder=flight_recorder, traincheck=traincheck)
        _require(not changed)
        data = json.dumps(report, separators=(",", ":")).encode()
        _load(data)
        return data
    except (OSError, TypeError, KeyError, ValueError, _ev_report._Refused):
        raise ValueError("invalid_report") from None


def export_summary(report: bytes, *, occurrence: Occurrence, origins: tuple[FileOrigin, ...] = ()) -> bytes:
    """Project an explicitly selected sealed single-run report into local JSON.

    Supply one RankWindow per covered rank. Its launch and training_history
    must identify the original launch and exact training history independently
    of the report timestamp. A report without verifiable attempt windows or
    with conflicting ownership cannot be projected. Include FileOrigin
    records for the explicit inputs when independently known. Without this
    information file results remain separate observations.
    """
    identity = _identity(occurrence)
    source = _load(report, capture=True)
    try:
        earlier, inventory = _verify_source(source, occurrence)
        coverage = _coverage(source, earlier)
        coverage["origins"] = _origins(origins)
        world = coverage["world_size"]
        domain = inventory if world is None else range(_int(world, _identity_fields.MAX_EXPECTED_RANKS))
        snapshot = source["snapshot"]
        findings = []
        for index, item in enumerate(source["incidents"], 1):
            _require(_int(item["index"]) == index)
            if (entry := _finding(item, source, earlier, domain)) is not None:
                findings.append(entry)
        total = len(source["incidents"])
        unsupported = total - len(findings)
        limitations = source["source_limitations"]
        _require(type(limitations) is list)
        omissions = {"findings": unsupported, "unsupported": unsupported, "narrowed": 0,
                     "source_limitations": len(limitations),
                     "not_read": sum(item["reason"] == "not_read" for item in limitations)}
        doc = {"schema_version": 1, "source_version": source["report_schema_version"],
               "source_kind": snapshot["source_kind"], "generated_at_utc": snapshot["generated_at_utc"],
               "identity": identity, "provenance": "user_supplied",
               "scope": source["scope"]["ranks_covered"], "omissions": omissions,
               "coverage": coverage, "payload": {"findings": findings, "total": total}}
        if capture := _capture(source):
            doc["payload"]["capture"] = capture
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ValueError("invalid_report") from None
    return _encode(doc)


def _memory_state(doc, items, state, reason):
    coverage = doc["coverage"]
    if doc["source_kind"] == "rank_file":
        return "not_configured", "single_rank"
    windows = _windows(doc["identity"])
    if len({row["launch"] for row in windows.values()}) > 1:
        return "incompatible", "launch"
    if any(row["state"] == "other_thresholds" for row in coverage["unjudged"]):
        return "incompatible", "other_thresholds"
    if coverage["world_size"] is None:
        return "unknown", "world_size"
    if len(doc["scope"]) != coverage["world_size"] or coverage["stopped"]:
        return "partial", "ranks"
    if coverage["lines_left_out"] or coverage["records_unreadable"] or doc["omissions"]["not_read"]:
        return "partial", "not_read"
    inputs = coverage.get("memory_inputs", [])
    if 0 < sum(row["state"] == "checked" for row in inputs) < len(doc["scope"]):
        return "partial", "peak_allocated"
    if items and len(items[0]["memory"]["peak_allocated"]) < len(doc["scope"]):
        return "partial", "peak_allocated"
    if state == "checked":
        if len(inputs) < 2 or any(row["state"] != "checked" or row["attempt"] is None for row in inputs):
            return "unknown", "peak_position"
        if any(row["attempt"] != windows[row["rank"]]["attempt"] for row in inputs):
            return "historical", "earlier_peak"
    return state, reason


def _file_state(doc, source, observed, state, reason, training):
    coverage = doc["coverage"]
    status = coverage["external"][source]
    if status != "carried":
        return ("unavailable" if status == "read_error" else "not_configured"), status
    origin = coverage.get("origins", {}).get(source)
    if not origin or source not in observed:
        return "unknown", "origin"
    original = origin["identity"]
    selected = doc["identity"]
    windows = _windows(original)
    if (origin != observed[source] or original["run"] != selected["run"]
            or original["revision"] != selected["revision"]
            or any(windows.get(row["rank"]) != row for row in selected["ranks"])):
        return "incompatible", "origin"
    if len(doc["scope"]) != len(selected["ranks"]):
        return "partial", "ranks"
    if "latest_training_ns" not in coverage:
        return "unknown", "training_time"
    if int(origin["latest_training_ns"]) < int(coverage["latest_training_ns"]):
        return "incompatible", "training_time"
    if min(map(int, origin["observed_ns"])) < int(origin["latest_training_ns"]):
        return "historical", "older_input"
    if source == "flight_recorder":
        recorder = coverage["flight_recorder"]
        if recorder["incomplete_dumps"] or set(recorder["dumped_ranks"]) != windows.keys():
            return "partial", "dumped_ranks"
        if coverage["world_size"] is None:
            return "unknown", "world_size"
        if len(windows) != coverage["world_size"] or max(windows) >= coverage["world_size"]:
            return "partial", "ranks"
        if len(training["ranks"]) < len(windows):
            return "partial", "training"
        if training != original:
            return "incompatible", "training"
        if len({row["launch"] for row in windows.values()}) != 1:
            return "incompatible", "launch"
        if any(not row["collective"]["expected_ranks"] for row in doc["payload"]["findings"]
               if row["basis"] == source):
            return "unknown", "expected_ranks"
    if source == "traincheck" and len(windows) != len(doc["scope"]):
        return "incompatible", "ranks"
    return state, reason


def _offline_checks(doc, match, origins, training):
    coverage = doc["coverage"]
    checks = {row["check"]: row for row in coverage.get("offline_checks", [])}
    support = _windows(training)
    selected = doc["identity"]
    compatible = (training["run"] == selected["run"] and training["revision"] == selected["revision"]
                  and all(support.get(row["rank"]) == row for row in selected["ranks"]))
    result = {}
    for kind in _OFFLINE:
        check = checks.get(kind, {})
        state = check.get("value") or "unknown"
        reason = None
        if state == "checked" and check.get("enough_history") is not True:
            state = "insufficient" if check.get("enough_history") is False else "unknown"
            reason = "history"
        if kind in coverage["degraded"]:
            state, reason = "unavailable", "not_checked"
        elif kind in coverage.get("offline_disabled", []):
            state, reason = "not_configured", "not_configured"
        elif kind in coverage.get("offline_waiting", []) and state != "insufficient":
            state, reason = "pending", "pending"
        items = [row for row in doc["payload"]["findings"] if row["kind"] == kind]
        if match == "historical":
            state, reason = "historical", "earlier_report"
        elif kind == "memory_imbalance" and "offline_checks" in coverage:
            state, reason = _memory_state(doc, items, state, reason)
        elif kind in _EXTERNAL_KINDS:
            source = _EXTERNAL_KINDS[kind]
            state, reason = _file_state(doc, source, origins, state, reason, training)
            if state == "checked" and source == "flight_recorder":
                facts = coverage["file_results"][source]
                if facts["problem_count"] > 1 or facts["ignored_before_buffer_start"]:
                    state, reason = "partial", "unlisted_collectives"
        if state == "checked" and (not compatible or kind == "memory_imbalance" and training != selected):
            state, reason = "incompatible", "training"
        result[kind] = {"state": state, "reason": reason,
                        "current_findings": [row["index"] for row in items] if state == "checked" else []}
    return result


def _corroboration(doc, checks):
    active = checks["collective_hang"]["current_findings"]
    if not active:
        return []
    items = doc["payload"]["findings"]
    coverage = doc["coverage"]
    status = coverage.get("watchdog_origin")
    if not status or "ranks" not in status or status["kind"] in coverage["degraded"]:
        return []
    dumps = coverage["origins"]["flight_recorder"]
    written = int(status["written_at_ms"]) * 1_000_000
    if not int(dumps["latest_training_ns"]) <= written <= min(map(int, dumps["observed_ns"])):
        return []
    windows = _windows(dumps["identity"])
    hang, = (item for item in items if item["index"] in active)
    expected = set(hang["collective"]["expected_ranks"])
    ranks = {row["rank"]: row for row in status["ranks"]}
    stopped = {n for n, row in ranks.items() if row["stopped"]}
    if (not stopped or not stopped <= expected or ranks.keys() != windows.keys()
            or any(row["attempt"] != windows[n]["attempt"] or row["last_step"] != windows[n]["last_step"]
                   for n, row in ranks.items())):
        return []
    candidates = [item for item in items if "watchdog" in item]
    if len(candidates) != 1:
        return []
    item, = candidates
    watch = item["watchdog"]
    if (item["kind"] != status["kind"] or item["step"] != status["step"]
            or watch.get("written_at_ms") != status["written_at_ms"] or watch["ranks"] != status["ranks"]
            or watch["assessment"] != "confirmed_hang" or watch["corroborated_by"] != "collective_hang"
            or watch["missing_ranks"] or watch["missing_ranks_omitted"]):
        return []
    return [{"watchdog": item["index"], "collective_hang": hang["index"]}]


def read_summary(data: bytes, *, selected: Occurrence, earlier: tuple[Occurrence, ...] = (),
                 origins: tuple[FileOrigin, ...] = (), training: Occurrence | None = None) -> dict:
    """Read one local summary against an independent selection.

    The match is exact or historical. Supply only independently known earlier
    occurrences of the same run in earlier. Neither match verifies the claims
    in the payload. Source coverage applies to the complete report, even after
    narrowing findings to the ranks in scope. A grouped finding retains the
    representative rank's position. Its members list covers the original group
    and in_scope identifies the remaining affected peers. Basis, attempt and
    training_rows describe the representative only. Training row counts
    are distinct from external violation counts. Earlier spans refer only to
    this report's timeline and do not identify independent launch tokens.

    For each offline kind, current_findings lists indices into the original
    report eligible within the matched scope. All surviving source findings,
    including partial and historical observations, stay in payload.findings.
    Provide independent FileOrigin records for external results. When dumps
    include other ranks, training must give the full group's independently
    selected training windows at the selected report revision. A watchdog
    assessment belongs to the dated source. Only corroboration links a Python
    confirmation to a complete, matched group here. Neither is a live verdict.
    """
    doc = _read(data)
    current = _identity(selected)
    _require(type(earlier) is tuple and len(earlier) <= _MAX_ENTRIES)
    budget = _MAX_ENTRIES - len(selected.ranks)
    seen = {selected}
    match = "exact" if doc["identity"] == current else None
    for past in earlier:
        _require(type(past) is Occurrence and type(past.ranks) is tuple and len(past.ranks) <= budget)
        budget -= len(past.ranks)
        previous = _identity(past)
        if previous["run"] != current["run"] or past in seen:
            raise ValueError("invalid_history")
        seen.add(past)
        if doc["identity"] == previous:
            match = "historical"
    if match is None:
        raise ValueError("no_match")
    support = current if training is None else _identity(training)
    checks = _offline_checks(doc, match, _origins(origins), support)
    return {**doc, "match": match, "offline": checks, "corroboration": _corroboration(doc, checks)}


def scope_summary(data: bytes, *, ranks: tuple[int, ...]) -> bytes:
    """Keep groups intersecting the selected ranks, preserving original coverage.

    The narrowed count excludes findings already unsupported in the source.
    Run-wide and external references cannot be attributed to a smaller group.
    """
    doc = _read(data)
    if (type(ranks) is not tuple or not 0 < len(ranks) <= len(doc["scope"])
            or any(type(n) is not int for n in ranks) or not set(ranks) <= set(doc["scope"])
            or len(set(ranks)) != len(ranks)):
        raise ValueError("invalid_scope")
    keep = set(ranks)
    if len(keep) < len(doc["scope"]):
        doc["scope"] = sorted(keep)
        findings = doc["payload"]["findings"]
        kept = []
        for item in findings:
            item["in_scope"] = [n for n in item["members"] if n in keep]
            if item["in_scope"]:
                kept.append(item)
        doc["payload"]["findings"] = kept
        capture = [item for item in doc["payload"].pop("capture", []) if item["rank"] in keep]
        if capture:
            doc["payload"]["capture"] = capture
        doc["omissions"]["findings"] += len(findings) - len(kept)
        doc["omissions"]["narrowed"] += len(findings) - len(kept)
    return _encode(doc)
