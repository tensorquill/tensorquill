"""Explicit local observations from separate profiling sessions.

Only sanitized UTF-8 JSON summaries are accepted. The limits and identity
contract are those of tensorquill.offline. No hardware access or profiling
takes place. All refusals raise ValueError with a category only.

In source version 1, scope contains run_id, revision and the original ordered
RankWindow objects as dictionaries. coverage lists each rank with dcgm and ncu
states. An observed source supplied windows, whose individual readings can
still be unavailable. Otherwise use not_configured, missing, denied or read_error.

Each window identifies the observing rank, attempt, attachment step and a
half-open interval [start_ns, end_ns) on its own clock. Encode these four
64-bit coordinates as canonical unsigned decimal strings within signed int64.
Use the run-local 24-hex physical device alias, a shared flag, integer clock
and session identifiers, tool, version, permission (granted or denied) and
state (observed, paused, unreliable, conflict or read_error). Reuse a clock
ID only for comparable times. Distinct active tool sessions on the same card
require disjoint windows on a common clock. A rank never owns the traffic.
"""

from __future__ import annotations

import json
import re
from datetime import datetime

from . import evidence_report as _report
from . import offline as _offline

_FIELDS = {1002: "sm_active", 1004: "tensor_active", 1005: "dram_active",
           1009: "pcie_tx", 1010: "pcie_rx", 1011: "nvlink_tx", 1012: "nvlink_rx"}
_LINK_FIELDS = (1011, 1012)
_FIELD_GAPS = ("blank", "denied", "read_error", "unsupported", "missing", "unreliable", "paused", "conflict")


def _dcgm(data, link):
    _offline._keys(data, "supported accounting fields")
    _offline._require(data["accounting"] == "headers_and_payload")
    fields = _LINK_FIELDS if link is not None else _FIELDS
    supported = data["supported"]
    _offline._require(type(supported) is list and all(type(f) is int and f in fields for f in supported)
                      and len(set(supported)) == len(supported))
    _offline._require(type(data["fields"]) is list)
    samples = {}
    for sample in data["fields"]:
        _offline._keys(sample, "id unit state value")
        field = sample["id"]
        _offline._require(type(field) is int and field in fields and field not in samples)
        ratio = field in (1002, 1004, 1005)
        _offline._require(sample["unit"] == ("ratio" if ratio else "B/s"))
        value = sample["value"]
        if sample["state"] != "observed":
            _offline._require(sample["state"] in _FIELD_GAPS and value is None)
        elif ratio:
            _offline._require(type(value) in (int, float) and 0 <= value <= 1)
        else:
            _offline._int(value, 2**53 - 1)
        samples[field] = sample
    result = {}
    for field in fields:
        name = _FIELDS[field]
        sample = samples.get(field)
        state = sample["state"] if sample else "missing"
        if field not in data["supported"]:
            state = "unsupported"
        ratio = field in (1002, 1004, 1005)
        value = None
        if state == "observed":
            value = sample["value"] * 100 if ratio else sample["value"]
        result[name] = {"unit": "%" if ratio else "B/s", "value": value,
                        "reason": None if state == "observed" else state}
    return result


def _kernel(data, window_ns):
    _offline._keys(data, "supported dram_bytes duration_ns")
    _offline._require(type(data["supported"]) is bool)
    size = None if data["dram_bytes"] is None else _offline._long(data["dram_bytes"])
    duration = None if data["duration_ns"] is None else _offline._long(data["duration_ns"])
    reason = None
    value = None
    if not data["supported"]:
        reason = "unsupported"
    elif size is None:
        reason = "missing_bytes"
    elif duration is None:
        reason = "missing_duration"
    elif not 0 < duration <= window_ns:
        reason = "invalid_duration"
    else:
        value = size * 1_000_000_000 / duration
    return {"dram_bandwidth": {"unit": "B/s", "value": value, "reason": reason}}


_INTERRUPTIONS = ("paused", "conflict", "unreliable")


def _reasons(result):
    return {name: metric["reason"] for name, metric in result.items()}


def _support(row, direct, observations):
    if row["permission"] == "denied" or row["state"] != "observed":
        reason = "denied" if row["permission"] == "denied" else row["state"]
        return dict.fromkeys(direct, reason)
    conflicts = set()
    unknown = set()
    for peer, states in observations:
        if peer is row or peer["device"] != row["device"] or peer["permission"] == "denied":
            continue
        same_session = (peer["tool"], peer["session"]) == (row["tool"], row["session"])
        if not same_session and peer["state"] == "paused":
            continue
        affected = direct.keys()
        if same_session and peer["state"] not in _INTERRUPTIONS:
            if row["tool"] != "dcgm" or peer["state"] != "observed" or row["link"] != peer["link"]:
                continue
            affected = {key for key in direct if direct[key] is None and states[key] in _INTERRUPTIONS}
            if not affected:
                continue
        if peer["clock"] != row["clock"]:
            unknown.update(affected)
        elif int(peer["start_ns"]) < int(row["end_ns"]) and int(row["start_ns"]) < int(peer["end_ns"]):
            conflicts.update(affected)
    return {key: "conflict" if key in conflicts else "unknown_clock" if key in unknown else state
            for key, state in direct.items()}


def _result(row):
    if row["tool"] == "dcgm":
        return _dcgm(row["data"], row["link"])
    return _kernel(row["data"], int(row["end_ns"]) - int(row["start_ns"]))


_WINDOW = "rank attempt step device shared tool version session clock start_ns end_ns permission state "


def _check_windows(doc, *, exporting):
    _offline._require(_offline._int(doc["source_version"]) == 1 and _report._UTC.fullmatch(doc["generated_at_utc"]))
    datetime.fromisoformat(doc["generated_at_utc"])
    ranks = _offline._windows(doc["identity"])
    scope = _offline._ranks(doc["scope"])
    _offline._require(scope and scope <= ranks.keys())
    coverage = doc["coverage"]
    payload = doc["payload"]
    omissions = doc["omissions"]
    _offline._require(type(payload) is list and type(coverage) is list and type(omissions) is list)
    windows = payload + omissions
    devices = {}
    versions = {}
    events = set()
    supplied = set()
    for index, row in enumerate(windows):
        tool = row["tool"]
        _offline._require(tool in ("dcgm", "ncu"))
        rank = _offline._rank(row["rank"])
        _offline._require((rank in scope) == (index < len(payload)))
        keys = _WINDOW + ("link" if tool == "dcgm" else "action")
        if rank in scope:
            keys += " data" if exporting else " data result"
        else:
            keys += " reasons field_states" if tool == "dcgm" else " reasons"
        _offline._keys(row, keys)
        span = ranks[rank]
        _offline._require(row["attempt"] == span["attempt"]
                          and int(span["first_step"]) <= _offline._long(row["step"]) <= int(span["last_step"]))
        device = row["device"]
        _offline._require(re.fullmatch("[0-9a-f]{24}", device) and type(row["shared"]) is bool
                          and devices.setdefault(device, row["shared"]) is row["shared"])
        _offline._require(row["permission"] in ("granted", "denied")
                          and row["state"] in ("observed", "paused", "unreliable", "conflict", "read_error"))
        session = _offline._int(row["session"], 2**53 - 1)
        _offline._require(versions.setdefault((device, tool, session), row["version"]) == row["version"])
        clock = _offline._int(row["clock"], 2**53 - 1)
        start, end = _offline._long(row["start_ns"]), _offline._long(row["end_ns"])
        _offline._require(start < end)
        if tool == "dcgm":
            _offline._require(row["version"] == "4.8.0")
            if row["link"] is not None:
                _offline._int(row["link"], 35)
            identity = (device, tool, session, clock, start, end, row["link"])
        else:
            _offline._require(re.fullmatch(r"20[0-9]{2}(?:\.[0-9]{1,4}){2,3}", row["version"]))
            identity = (device, tool, session, _offline._int(row["action"], 2**53 - 1))
        _offline._require(identity not in events)
        events.add(identity)
        supplied.add((rank, tool))
    for entry in coverage:
        _offline._keys(entry, "rank dcgm ncu")
        for tool in ("dcgm", "ncu"):
            state = entry[tool]
            _offline._require(state in ("observed", "missing", "read_error", "denied", "not_configured")
                              and (state == "observed") == ((entry["rank"], tool) in supplied))
    _offline._require(_offline._ranks([entry["rank"] for entry in coverage]) == ranks.keys())

    results = [_result(row) for row in payload]
    observations = [(row, _reasons(result)) for row, result in zip(payload, results)]
    for row in omissions:
        if row["tool"] == "dcgm":
            fields = _LINK_FIELDS if row["link"] is not None else _FIELDS
            direct = row["field_states"]
            _offline._require(type(direct) is dict and direct.keys() == {_FIELDS[f] for f in fields}
                              and all(s in (None, *_FIELD_GAPS) for s in direct.values()))
        else:
            _offline._keys(row["reasons"], "dram_bandwidth")
            state = row["reasons"]["dram_bandwidth"]
            gaps = ("unsupported", "missing_bytes", "missing_duration", "invalid_duration")
            direct = {"dram_bandwidth": state if state in gaps else None}
        observations.append((row, direct))

    for index, (row, direct) in enumerate(observations):
        reasons = _support(row, direct, observations)
        if index >= len(payload):
            _offline._require(reasons == row["reasons"])
            continue
        result = results[index]
        for key, reason in reasons.items():
            if reason:
                result[key].update(value=None, reason=reason)
        if exporting:
            row["result"] = result
        else:
            _offline._require(row["result"] == result and
                              all(type(m["value"]) is not bool for m in row["result"].values()))


def _read(data):
    doc = _offline._load(data)
    try:
        _offline._keys(doc, "schema_version source_version source_kind generated_at_utc identity scope "
                       "provenance coverage omissions payload")
        _offline._require(_offline._int(doc["schema_version"]) == 1 and doc["source_kind"] == "devices"
                          and doc["provenance"] == "user_supplied")
        _check_windows(doc, exporting=False)
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid_summary") from None
    return doc


def export_devices(source: bytes, *, occurrence: _offline.Occurrence) -> bytes:
    """Normalize source_version, generated_at_utc, scope, coverage and windows.

    For dcgm 4.8.0 use link null for the whole GPU or an integer NVLink
    index from 0 to 35. In data, list supported field IDs for that device and entity,
    accounting "headers_and_payload", and fields with id, unit, state and
    value. Use ratio for 1002/1004/1005 and B/s for 1009–1012, with only
    1011/1012 on a single link. Byte rates must be exact JSON integers
    from 0 through 2**53 - 1. A failed field takes null and one of blank,
    denied, read_error, unsupported, missing, unreliable, paused or conflict.

    For ncu use a numeric tool version such as 2026.2.1.0 and a separate
    integer action ID per invocation within the session. Supply data with
    supported (bool), measured dram_bytes and duration_ns as decimal text
    or null. Bandwidth is the floating-point rate over that action alone.
    """
    original = _offline._load(source)
    identity = _offline._identity(occurrence)
    try:
        _offline._keys(original, "source_version generated_at_utc scope coverage windows")
        scope = original["scope"]
        _offline._keys(scope, "run_id revision ranks")
        _offline._require(type(scope["ranks"]) is list)
        ranks = tuple(_offline.RankWindow(**entry) for entry in scope["ranks"])
        declared = _offline.Occurrence(scope["run_id"], scope["revision"], ranks)
        _offline._require(_offline._identity(declared) == identity)
        doc = {"schema_version": 1, "source_version": original["source_version"], "source_kind": "devices",
               "generated_at_utc": original["generated_at_utc"], "identity": identity,
               "scope": [w.rank for w in occurrence.ranks], "provenance": "user_supplied",
               "coverage": original["coverage"], "omissions": [], "payload": original["windows"]}
        _check_windows(doc, exporting=True)
    except (TypeError, KeyError, ValueError):
        raise ValueError("invalid_summary") from None
    data = json.dumps(doc, separators=(",", ":")).encode()
    _offline._load(data)
    return data


def read_devices(data: bytes, *, selected: _offline.Occurrence, earlier: tuple[_offline.Occurrence, ...] = ()) -> dict:
    """Match exact or independently attested historical user-supplied observations.

    Use payload rows' result for values, units and unavailability reasons.
    The data block retains the source inputs for verification, including any
    observations withheld from the result. A match cannot authenticate them.
    """
    doc = _read(data)
    current = _offline._identity(selected)
    _offline._require(type(earlier) is tuple and len(earlier) <= _offline._MAX_ENTRIES)
    budget = _offline._MAX_ENTRIES - len(selected.ranks)
    seen = {selected}
    match = "exact" if doc["identity"] == current else None
    for past in earlier:
        _offline._require(type(past) is _offline.Occurrence and type(past.ranks) is tuple and len(past.ranks) <= budget)
        budget -= len(past.ranks)
        previous = _offline._identity(past)
        if previous["run"] != current["run"] or past in seen:
            raise ValueError("invalid_history")
        seen.add(past)
        if doc["identity"] == previous:
            match = "historical"
    if match is None:
        raise ValueError("no_match")
    return {**doc, "match": match}


def scope_devices(data: bytes, *, ranks: tuple[int, ...]) -> bytes:
    """Narrow to observing ranks while preserving original identity and coverage.

    Omissions keep window headers to detect conflicts. Their reasons retain
    missing support, with null indicating an omitted valid measurement.
    DCGM field_states preserve direct availability separately so a derived
    conflict cannot invalidate a neighboring window on a subsequent read.
    """
    doc = _read(data)
    if (type(ranks) is not tuple or not 0 < len(ranks) <= len(doc["scope"])
            or any(type(n) is not int for n in ranks) or not set(ranks) <= set(doc["scope"])
            or len(set(ranks)) != len(ranks)):
        raise ValueError("invalid_scope")
    keep = set(ranks)
    doc["scope"] = sorted(keep)
    retained = []
    for row in doc["payload"]:
        if row["rank"] in keep:
            retained.append(row)
        else:
            if row["tool"] == "dcgm":
                row["field_states"] = _reasons(_result(row))
            row["reasons"] = _reasons(row["result"])
            del row["data"], row["result"]
            doc["omissions"].append(row)
    doc["payload"] = retained
    return json.dumps(doc, separators=(",", ":")).encode()
