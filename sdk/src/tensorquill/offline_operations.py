"""Bounded, explicitly selected operations evidence. Nothing here executes a trigger."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from statistics import median
from typing import NamedTuple

from . import activation_compare as _activation
from . import evidence_common as _common
from . import evidence_kinds as _kinds
from . import offline as _offline
from .flight_proof import VERDICTS as _VERDICTS
from .offline import _int, _keys, _long, _require

_CLOCK_ERRORS = ("missing_step", "missing_clock", "invalid_clock", "clock_backwards")
_SAFE = 2**53 - 1
_FIELDS = {
    "trainer": {"training_step"},
    "capture": {"started_ms", "stopped_ms", "flushes", "queue_high_water", "queue_depth", "lost_observations"},
    "transport": {"lag_ms", "ledger", "refused_batches"},
    "watchdog": {"phase", "heartbeat_age_seconds", "contact"},
}


def _number(value):
    _require(type(value) in (float, int) and 0 <= value <= 2**53 - 1)
    return value


def _reason(text):
    if "before" in text:
        return "clock_backwards"
    if "no ts" in text:
        return "missing_clock"
    if "not a number" in text:
        return "invalid_clock"
    return "missing_step"


def _risk(source):
    risk = source["progress"]["compute_at_risk"]
    if risk["available"] is False:
        return {"state": "unavailable"}
    _require(risk["available"] is True)
    if "rank_hours" in risk:
        unavailable = {}
        for entry in risk.get("reason", "").split("; "):
            if entry:
                rank, reason = entry.split(": ", 1)
                unavailable[rank.removeprefix("rank ")] = _reason(reason)
        return {"state": "run", "since_rank": risk["since_rank"], "since_step": _offline._decimal(risk["since_step"]),
                "rank_hours": risk["rank_hours"], "ranks": risk["ranks"], "unavailable": unavailable,
                "ranks_unknown": sorted(_offline._ranks(risk.get("ranks_unknown", []))
                                        | set(source["scope"]["ranks_missing"])),
                "ranks_without_incident": risk["ranks_without_incident"]}
    if "incident" not in risk:
        _require(risk["hours"] is None)
        return {"state": "no_incident"}
    hours = risk["hours"]
    elapsed = None
    if hours is not None:
        _require(all(type(risk[key]) in (int, float) for key in ("since_ts", "until_ts")))
        elapsed = risk["until_ts"] - risk["since_ts"]
    return {"state": "rank", "incident": risk["incident"], "hours": hours, "elapsed_seconds": elapsed,
            "since_step": _offline._decimal(risk["since_step"]), "until_step": _offline._decimal(risk["until_step"]),
            "reason": None if hours is not None else _reason(risk["reason"])}


def _firsts(summary, omitted):
    """Validate the Python reader's first incident on the attachment timeline.

    The rank reader attaches undated external inputs to the last training
    step. The occurrence remains undated in the normalized findings.
    """
    single = summary["source_kind"] == "rank_file"
    scope = set(summary["scope"])
    known = {item["index"]: item for item in summary["payload"]["findings"]}
    _require(type(omitted) is list and len(omitted) == summary["omissions"]["unsupported"])
    for item in omitted:
        _keys(item, "index kind step members")
        index = _int(item["index"])
        _require(1 <= index <= summary["payload"]["total"] and index not in known)
        _require(item["kind"] in _kinds.SERVER_KINDS and set() < _offline._ranks(item["members"]) <= scope)
        if item["step"] is not None:
            _long(item["step"])
        known[index] = item
    candidates = {}
    for index in sorted(known):
        finding = known[index]
        kind, step = finding["kind"], finding["step"]
        if kind in _kinds.no_compute_at_risk_kinds():
            continue
        if single and step is None and finding.get("basis") in ("traincheck", "flight_recorder"):
            step = summary["identity"]["ranks"][0]["last_step"]
        for rank in summary["scope"] if single else finding["members"]:
            candidates.setdefault(rank, []).append({"kind": kind, "step": _long(step) if step is not None else None})
    return {rank: _common.first_of_incidents(items) for rank, items in candidates.items()}


def _supported_starts(summary, firsts, missing):
    spans = {w["rank"]: [w] for w in summary["identity"]["ranks"]}
    for earlier in summary["coverage"]["earlier_spans"]:
        spans[earlier["rank"]].append(earlier)
    for rank, first in firsts.items():
        if missing.get(str(rank)) == "missing_step":
            continue
        step = first["step"]
        _require(step is not None and any(
            _long(s["first_step"]) <= step <= _long(s["last_step"])
            and (s.get("superseded_from_step") is None or step < _long(s["superseded_from_step"]))
            for s in spans[rank]))


def _check_risk(risk, summary, omitted):
    scope = set(summary["scope"])
    if len(scope) < len(summary["identity"]["ranks"]):
        _require(risk == {"state": "narrowed"} and omitted == [])
        return
    if summary["source_kind"] == "server_store_reports":
        _require(risk == {"state": "unavailable"} and omitted == [])
        return
    firsts = _firsts(summary, omitted)
    if not firsts:
        _require(risk == {"state": "no_incident"})
        return
    if summary["source_kind"] != "rank_file":
        _keys(risk, "state since_rank since_step rank_hours ranks unavailable ranks_unknown ranks_without_incident")
        _require(risk["state"] == "run")
        empty = _offline._ranks(risk["ranks_without_incident"])
        _require(empty == scope - firsts.keys())
        unknown = _offline._ranks(risk["ranks_unknown"])
        coverage = summary["coverage"]
        _require(unknown == set(coverage["stopped"]) | {row["rank"] for row in coverage["unjudged"]})
        counted, unavailable = risk["ranks"], risk["unavailable"]
        _require(type(counted) is dict and type(unavailable) is dict and not counted.keys() & unavailable.keys())
        _require(counted.keys() | unavailable.keys() == {str(n) for n in firsts})
        _require(all(r in _CLOCK_ERRORS for r in unavailable.values()))
        _supported_starts(summary, firsts, unavailable)
        total = sum(_number(counted[str(n)]) for n in sorted(map(int, counted)))
        if unavailable:
            _require(risk["rank_hours"] is None)
        else:
            _require(counted and math.isclose(_number(risk["rank_hours"]), total, rel_tol=1e-12))
        first = min(((f["step"], n) for n, f in firsts.items() if f["step"] is not None), default=None)
        if first is not None:
            _require((_long(risk["since_step"]), _offline._rank(risk["since_rank"])) == first)
        else:
            _require(not counted and risk["since_rank"] is None and risk["since_step"] is None)
        return
    _keys(risk, "state incident hours elapsed_seconds since_step until_step reason")
    window, = summary["identity"]["ranks"]
    _supported_starts(summary, firsts, {str(window["rank"]): risk["reason"]})
    first = firsts[window["rank"]]
    since = risk["since_step"]
    _require(risk["state"] == "rank" and risk["incident"] == first["kind"]
             and since == _offline._decimal(first["step"]))
    if risk["until_step"] is not None:
        _require(risk["until_step"] == window["last_step"] and _long(since) <= _long(risk["until_step"]))
    if risk["hours"] is None:
        _require(risk["reason"] in _CLOCK_ERRORS and risk["elapsed_seconds"] is None)
        _require((risk["reason"] == "missing_step") == (risk["until_step"] is None))
    else:
        _require(_number(risk["hours"]) == _number(risk["elapsed_seconds"]) / 3600)
        _require(risk["reason"] is None and risk["until_step"] is not None)


def _input(data, summary):
    if data is None:
        return []
    source = _offline._load(data)
    _keys(source, "version scope rows")
    _offline._windows(source["scope"])
    _require(_int(source["version"]) == 1 and source["scope"] == summary["identity"])
    _require(type(source["rows"]) is list)
    return source["rows"]


def _observations(rows, summary):
    _require(type(rows) is list)
    by_rank = {n: [] for n in summary["scope"]}
    for row in rows:
        group = by_rank[_offline._rank(row["rank"])]
        _int(row["at_ms"], _SAFE)
        allowed = _FIELDS[row["source"]]
        fields = row.keys() - {"rank", "at_ms", "source"}
        if "read_error" in fields:
            _require(fields == {"read_error"} and row["read_error"] is True)
        else:
            _require(fields and fields <= allowed)
            for key in fields:
                value = row[key]
                if key == "ledger":
                    _require(type(value) is dict and value.keys() <= set(_VERDICTS))
                    for count in value.values():
                        _int(count, _SAFE)
                elif key == "training_step":
                    _long(value)
                elif key == "phase":
                    _require(value in ("train", "eval", "checkpoint", "other"))
                elif key == "contact":
                    _require(value in ("current", "stale", "unknown"))
                elif key in ("lag_ms", "heartbeat_age_seconds"):
                    _number(value)
                else:
                    _int(value, _SAFE)
        group.append(row)
    return by_rank


def _progress(doc):
    summary = doc["summary"]
    stopped = set(summary["coverage"]["stopped"])
    rows = _observations(doc["observations"], summary)
    stops = doc["stops"]
    _require(type(stops) is dict and stops.keys() == {str(n) for n in stopped & rows.keys()})
    for step in stops.values():
        if step is not None:
            _long(step)
    return [{"rank": n, "stored_step": w["last_step"], "judged_step": w["last_step"],
             "capture_stopped": n in stopped, "stopped_step": stops.get(str(n)), "observations": rows[n]}
            for w in summary["identity"]["ranks"] if (n := w["rank"]) in rows]


def _cost(rank, collector, trials):
    result = {"rank": rank, "collector": collector, "trials": trials, "control_ms": None, "ms_per_update": None,
              "spread_ms": None, "percent": None, "comparison": "unknown"}
    controls = trials[::2] if trials[0]["mode"] == "off" else trials[1::2]
    enabled = trials[1::2] if trials[0]["mode"] == "off" else trials[::2]
    if (len(controls) < 5 or len(controls) != len(enabled)
            or any(row["mode"] != "off" for row in controls) or any(row["mode"] != "on" for row in enabled)
            or any(not row["warmup"] for row in trials)
            or len({(row["revision"], row["setup"], row["warmup"]) for row in trials}) != 1):
        return result
    repeats = [Decimal(str(row["ms_per_update"])) for row in controls]
    baseline = median(repeats)
    elapsed = median(Decimal(str(row["ms_per_update"])) for row in enabled)
    spread = max(repeats) - min(repeats)
    delta = elapsed - baseline
    percent = float(100 * delta / baseline)
    _require(math.isfinite(percent))
    return {**result, "control_ms": float(baseline), "ms_per_update": float(elapsed), "spread_ms": float(spread),
            "percent": percent, "comparison": "level" if abs(delta) <= spread else "faster" if delta < 0 else "slower"}


def _benchmarks(rows, scope):
    _require(type(rows) is list)
    groups = {}
    for row in rows:
        _keys(row, "rank collector mode revision setup warmup ms_per_update p50_ms p95_ms peak_bytes "
                   "queue_high_water lost_observations")
        rank = _offline._rank(row["rank"])
        _require(rank in scope and row["mode"] in ("on", "off"))
        _require(row["collector"] in ("host", "device", "clipping", "default", "combined", "router", "probe",
                                      "writer", "phase", "transfer", "storage", "optimizer", "input"))
        _offline._digest(row["revision"])
        _offline._digest(row["setup"])
        _int(row["warmup"], _SAFE)
        _require(_number(row["ms_per_update"]) > 0)
        for field in ("peak_bytes", "queue_high_water", "lost_observations"):
            if row[field] is not None:
                _int(row[field], _SAFE)
        _require(_number(row["p50_ms"]) <= _number(row["p95_ms"]))
        groups.setdefault((rank, row["collector"]), []).append(row)
    return [_cost(rank, collector, group) for (rank, collector), group in groups.items()]


def _history_scope(scope):
    _keys(scope, "run launch attempt")
    _long(scope["attempt"])
    _offline._digest(scope["run"])
    _offline._digest(scope["launch"])


class _Participants(NamedTuple):
    """A firing's observed members, independent of the trigger's holdback key."""

    ranks: list[int]
    attempts_by_rank: dict[str, str]
    stopped_at: dict[str, str | None]
    sample_steps: dict[str, str] | None
    comparison: str | None

    def fields(self):
        return {key: value for key, value in self._asdict().items() if value is not None}

    @classmethod
    def checked(cls, kind, ranks, attempts, stopped, samples, comparison):
        members = _offline._ranks(ranks)
        _require(members and type(attempts) is dict and attempts.keys() == {str(n) for n in members})
        if kind in ("duplicate_batches", "replica_activation_mismatch"):
            _require(len(members) >= 2)
        _require(type(stopped) is dict and (stopped.keys() == attempts.keys()
                                            if kind in ("rank_silent", "job_stalled") else not stopped))
        for attempt in attempts.values():
            _long(attempt)
        for step in stopped.values():
            if step is not None:
                _long(step)
        if samples is not None:
            _require(kind == "memory_imbalance" and type(samples) is dict and samples.keys() == attempts.keys())
            for step in samples.values():
                _long(step)
        if comparison is not None:
            _require(kind in _SUPPORT and len(members) >= 2)
            _offline._digest(comparison)
        return cls(ranks, attempts, stopped, samples, comparison)

    def check_against(self, event, windows, earlier, findings):
        kind = event["kind"]
        for rank in self.ranks:
            span = windows[rank]
            step = (self.sample_steps or self.stopped_at).get(str(rank), event["step"])
            attempt = self.attempts_by_rank[str(rank)]
            if kind == "memory_imbalance" and self.sample_steps is None:
                _require(span["attempt"] == attempt or (rank, attempt) in earlier)
                continue
            if span["attempt"] != attempt:
                span = earlier[rank, attempt]
                position = event["step"] if self.sample_steps else step
                retained = _offline._retained(span, _long(step), kind)
                _require(any(
                    f["kind"] == kind and f["step"] == position
                    and (retained or (self.comparison is not None and f["basis"] == "run")) and (
                        (rank in f["members"] and (rank != f["rank"] or f["attempt"] == attempt))
                        or (kind in _offline._RUN_KINDS and f["basis"] == "run"))
                    for f in findings))
            if step is not None:
                _require(_long(span["first_step"]) <= _long(step) <= _long(span["last_step"]))


_ACTIVATION = _activation.KIND
_SUPPORT = {_ACTIVATION: "activation", "replica_drift": "fingerprint"}


def _launch_comparison(incident):
    return (incident.get("kind") == _ACTIVATION
            or incident.get("kind") == "replica_drift" and incident.get("source") == "replica")


class _Comparison(NamedTuple):
    step: str
    ranks: list[int]
    excluded: set[tuple[int, str]]
    origin: str | None
    conflicts: frozenset[int] = frozenset()
    cut: bool = False

    def admits(self, rank, declared, spans):
        if declared is None or self.cut:
            return False
        if spans is None:
            return rank not in self.conflicts
        possible = {a for a, first, last in spans if first <= int(self.step) <= last
                    and (rank, str(a)) not in self.excluded}
        return possible == {declared} and (rank not in self.conflicts or len({a for a, _, _ in spans}) > 1)

    def identity(self, attempts):
        from .trigger import _opaque

        return _opaque(json.dumps([self.origin, self.step, self.ranks, attempts], sort_keys=True))

    def agrees(self, match):
        return (match["step"] == self.step and match["ranks"] == self.ranks
                and match.get("comparison") == (self.identity(match["attempts_by_rank"]) if self.origin else None)
                and all(match["attempts_by_rank"][str(n)] != a for n, a in self.excluded))


def _compared(incident, carried, domain):
    """Use the source reader's actual comparison and any visible writer exclusions."""
    from .trigger import _opaque

    step = _offline._decimal(incident["step"])
    if incident["kind"] == "replica_drift":
        replica = carried["replica"]
        witness = _offline._drift_comparison(incident, domain, domain, replica)
    else:
        across = carried["activation_across_ranks"]
        witness = _offline._probe_comparison(incident, domain, domain, across)
    if witness.compared is None:
        return None
    _require(witness.attributed <= witness.compared <= witness.declared)
    origin = _opaque(json.dumps([incident["kind"], incident["launch"], sorted(witness.declared)]))
    if incident["kind"] == "replica_drift":
        conflicts = frozenset(n for row in _offline._objects(replica["steps"])
                              if row["launch"] == incident["launch"] and row.get("why") == "attempt"
                              for n in _offline._targets(row["ranks"], domain))
        return _Comparison(step, sorted(witness.compared), set(), origin, conflicts)
    rows = _offline._objects(across.get("set_aside", []))
    _require(len(rows) <= _activation.LISTED)
    excluded = {(_offline._rank(row["rank"]), str(_int(row["attempt"], _offline._MAX_LONG)))
                for row in rows if row["launch"] == incident["launch"] and row["rank"] in witness.compared}
    cut = "set_aside_total" in across or "set_aside" in across.get("cut", {}).get("lists", ())
    return _Comparison(step, sorted(witness.compared), excluded, origin, cut=cut)


def _comparison_finding(summary, history, kind):
    if history and any(e.get("kind") == kind and ("comparison" in e or kind == _ACTIVATION)
                       for e in history["events"]):
        return next((f for f in summary["payload"]["findings"]
                     if f["kind"] == kind and f["basis"] == "run"), None)


def _needs_comparison(match, summary):
    if "comparison" in match or match["kind"] == _ACTIVATION:
        return True
    if match["kind"] != "replica_drift":
        return False
    # A gathered spread is judged locally and may coexist with a launch comparison.
    return not any(f["kind"] == "replica_drift" and f["basis"] != "run" and f["step"] == match["step"]
                   and set(match["ranks"]) <= set(f["members"]) for f in summary["payload"]["findings"])


def _same_memory(match, summary):
    """A newer sample at the same rank can still be inside the original training range."""
    inputs = summary["coverage"].get("memory_inputs")
    if inputs is None or "sample_steps" not in match:
        return True
    finding = next((f for f in summary["payload"]["findings"] if f["kind"] == "memory_imbalance"), None)
    if finding is None or finding["step"] != match["step"] or finding["memory"]["ranks"] != match["ranks"]:
        return False
    dates = {str(row["rank"]): (row["attempt"], row["step"]) for row in inputs if row["state"] == "checked"}
    return all(dates.get(rank) == (attempt, match["sample_steps"][rank])
               for rank, attempt in match["attempts_by_rank"].items())


def _history(history, summary=None, comparisons=None):
    if history is None:
        return None
    _keys(history, "version scope overflow incomplete events cutoff_ms")
    _require(type(history["incomplete"]) is bool)
    _require(_int(history["version"]) == 1 and type(history["overflow"]) is bool)
    scope = history["scope"]
    _history_scope(scope)
    if summary is not None:
        identity = summary["identity"]
        _require(scope["run"] == identity["run"] and len(summary["scope"]) == len(identity["ranks"]))
        windows = {w["rank"]: w for w in identity["ranks"] if w["launch"] == scope["launch"]}
        _require(any(w["attempt"] == scope["attempt"] for w in windows.values()))
        earlier = {(w["rank"], w["attempt"]): w for w in summary["coverage"]["earlier_spans"]}
    cutoff = _int(history["cutoff_ms"], _SAFE)
    events = history["events"]
    _require(type(events) is list and len(events) <= 256)
    configured, deliveries, findings, retried = {}, {}, {}, {}
    for event in events:
        _int(event["at_ms"], cutoff)
        target = event["target"]
        _require(target in ("command", "webhook"))
        route = (target, _int(event["alias"]), _int(event["revision"]))
        stage = event["stage"]
        common = "target alias revision stage at_ms"
        if stage == "configured":
            _keys(event, common)
            _require(configured.setdefault(route, event) == event)
            continue
        _require(route in configured)
        _offline._digest(event["delivery"])
        key = (route, event["delivery"])
        if stage == "matched":
            samples = event.get("sample_steps")
            fields = common + " delivery finding kind step ranks attempts_by_rank stopped_at"
            if event.get("comparison") is not None:
                fields += " comparison"
            _keys(event, fields + (" sample_steps" if samples is not None else ""))
            if samples is not None:
                _require(all(_long(s) <= _long(event["step"]) for s in samples.values()))
            _offline._digest(event["finding"])
            participants = _Participants.checked(event["kind"], event["ranks"], event["attempts_by_rank"],
                                                 event["stopped_at"], samples, event.get("comparison"))
            witness = (event["finding"], event["kind"], event["step"], participants)
            _require(findings.setdefault(event["delivery"], witness) == witness)
            _require(event["kind"] in _kinds.INCIDENT_CLASSES or event["kind"] == "other")
            if event["step"] is not None:
                _long(event["step"])
            _require(deliveries.setdefault(key, (event, {}, participants))[0] == event)
            continue
        _keys(event, common + " delivery retry")
        attempts = deliveries[key][1]
        retry = _int(event["retry"])
        success = "acknowledged" if target == "webhook" else "completed"
        _require(retry > 0 and stage in ("reserved", "invoked", "failed", success, "confirmed"))
        owners = retried.setdefault((target, event["delivery"]), {})
        last = next(reversed(owners), 0)
        if retry not in owners:
            _require(stage == "reserved")
            _require(retry == last + 1 or (history["incomplete"] and retry > last))
            if last:
                previous = deliveries[owners[last], event["delivery"]][1][last]
                _require(success + "_ms" not in previous)
        _require(owners.setdefault(retry, route) == route)
        attempt = attempts.setdefault(retry, {"retry": retry})
        if stage == "invoked" and "invoked_ms" not in attempt:
            _require("failed_ms" not in attempt)
        if stage in ("confirmed", success):
            _require("invoked_ms" in attempt)
        if stage == success:
            _require("failed_ms" not in attempt and retry == next(reversed(owners)))
        if stage == "failed":
            _require(success + "_ms" not in attempt)
        _require(attempt.setdefault(stage + "_ms", event["at_ms"]) == event["at_ms"])
    results = []
    incomplete = history["incomplete"] or history["overflow"]
    for match, attempts, participants in deliveries.values():
        if match["kind"] == "memory_imbalance":
            incomplete |= "sample_steps" not in match
            if summary is not None:
                _require(_same_memory(match, summary))
        if summary is not None and _needs_comparison(match, summary):
            comparison = comparisons.get(match["kind"])
            if comparison is None:
                incomplete = True
                continue
            _require(comparison.agrees(match))
        if summary is not None:
            participants.check_against(match, windows, earlier, summary["payload"]["findings"])
        confirmed = any("confirmed_ms" in attempt for attempt in attempts.values())
        results.append({**match, "attempts": list(attempts.values()), "receipt": "confirmed" if confirmed else "unknown"})
    return {"scope": scope, "cutoff_ms": cutoff, "overflow": history["overflow"],
            "incomplete": incomplete,
            "configured": list(configured.values()), "deliveries": results}


def _check_journal(session):
    _keys(session, "version scope events overflow incomplete")
    _history({**session, "cutoff_ms": _SAFE})
    _require(sum(len(e.get("ranks", [])) for e in session["events"]) <= 2048)


def _project_history(data, source, summary):
    """Keep the owner's journal intact when a later report displaces a comparison."""
    if data is None:
        return None, {}
    journal = _offline._load(data)
    _history(journal)
    coverage = summary["coverage"]
    domain = (range(coverage["world_size"]) if coverage["world_size"] is not None else
              set(summary["scope"]) | {row["rank"] for row in coverage["unjudged"]})
    comparisons, support, displaced = {}, {}, set()
    spans = {(row["rank"], row["attempt"]): row
             for row in (*summary["identity"]["ranks"], *coverage["earlier_spans"])}
    for kind in _SUPPORT:
        finding = _comparison_finding(summary, journal, kind)
        if finding is not None:
            record = source["incidents"][finding["index"] - 1]["record"]
            compared = _compared(record, source["learning_and_numerics"]["carried"], domain)
            if compared is not None:
                comparisons[kind] = finding["index"], compared
    for match in journal["events"]:
        if match["stage"] != "matched":
            continue
        kind = match["kind"]
        if _needs_comparison(match, summary):
            if kind not in comparisons or not comparisons[kind][1].agrees(match) or not all(
                (span := spans.get((n, match["attempts_by_rank"][str(n)]))) is not None
                and _long(span["first_step"]) <= _long(match["step"]) <= _long(span["last_step"])
                for n in match["ranks"]
            ):
                displaced.add(match["delivery"])
                continue
            index, compared = comparisons[kind]
            entry = {"index": index, "ranks": compared.ranks, "origin": compared.origin}
            if compared.excluded:
                entry["excluded"] = [{"rank": n, "attempt": a} for n, a in sorted(compared.excluded)]
            support[_SUPPORT[kind]] = entry
        elif kind == "memory_imbalance" and not _same_memory(match, summary):
            displaced.add(match["delivery"])
    if displaced:
        journal["incomplete"] = True
        journal["events"] = [e for e in journal["events"] if e.get("delivery") not in displaced]
    return journal, support


def _read(data):
    doc = _offline._load(data, capture=True)
    try:
        summary = doc["summary"]
        _offline._validate(summary)
        fields = "schema_version scope summary risk omitted observations stops benchmarks history"
        _keys(doc, " ".join([fields, *(field for field in _SUPPORT.values() if field in doc)]))
        comparisons = {}
        for kind, field in _SUPPORT.items():
            if field not in doc:
                continue
            finding = _comparison_finding(summary, doc["history"], kind)
            _require(finding is not None)
            entry = doc[field]
            keys = "index ranks"
            if "origin" in entry:
                _offline._digest(entry["origin"])
                keys += " origin"
            else:
                _require(kind == _ACTIVATION)
            _keys(entry, keys + (" excluded" if "excluded" in entry else ""))
            _require(_int(entry["index"]) == finding["index"])
            ranks = entry["ranks"]
            excluded = set()
            if "excluded" in entry:
                rows = _offline._objects(entry["excluded"])
                _require(kind == _ACTIVATION and 0 < len(rows) <= _activation.LISTED)
                for row in rows:
                    _keys(row, "rank attempt")
                    _require(_offline._rank(row["rank"]) in ranks)
                    _long(row["attempt"])
                    excluded.add((row["rank"], row["attempt"]))
                _require(len(excluded) == len(rows))
            if ranks is not None:
                _require(2 <= len(ranks) <= 2048 and _offline._ranks(ranks) <= set(summary["scope"]))
                comparisons[kind] = _Comparison(finding["step"], ranks, excluded, entry.get("origin"))
        _require(_int(doc["schema_version"]) == 1 and _offline._ranks(doc["scope"]) == set(summary["scope"]))
        _check_risk(doc["risk"], summary, doc["omitted"])
        payload = {"risk": doc["risk"], "progress": _progress(doc),
                   "benchmarks": _benchmarks(doc["benchmarks"], doc["scope"]),
                   "history": _history(doc["history"], summary, comparisons)}
        return doc, payload
    except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError):
        raise ValueError("invalid_operations") from None


def _encode(doc):
    data = json.dumps(doc, separators=(",", ":")).encode()
    _read(data)
    return data


def export_operations(report: bytes, *, occurrence: _offline.Occurrence, observations: bytes | None = None,
                      benchmarks: bytes | None = None, history: bytes | None = None) -> bytes:
    """Export progress and Python compute at risk from the selected sealed report.

    Optional observation JSON gives version 1, scope (the summary identity)
    and rows by rank, source and observation time in milliseconds. Missing
    counters are unknown. Each ledger is an observed snapshot, never a delta.
    Benchmark rows use the same envelope. Supply post-warmup trials in order,
    with setup and revision digests, per-update timings and peak counters.
    A comparison needs at least five alternating off/on pairs. The difference
    of medians is level within the range of the control repeats. A combined
    trial measures elapsed time directly, including concurrent collectors.
    """
    summary = _offline._load(_offline.export_summary(report, occurrence=occurrence), capture=True)
    try:
        source = _offline._load(report, capture=True)
        known = {item["index"] for item in summary["payload"]["findings"]}
        omitted = [{"index": item["index"], "kind": item["kind"], "step": _offline._decimal(item["step"]),
                    "members": item["guidance"]["location"]["ranks"]}
                   for item in source["incidents"]
                   if item["index"] not in known and summary["source_kind"] != "server_store_reports"]
        if summary["source_kind"] == "rank_file":
            for finding in summary["payload"]["findings"]:
                if finding["step"] is None and finding["basis"] in ("traincheck", "flight_recorder"):
                    _require(source["incidents"][finding["index"] - 1]["step"] == occurrence.ranks[0].last_step)
        risk = _risk(source)
        stops = {str(row["rank"]): _offline._decimal(row["step"])
                 for row in source["progress"]["capture_stopped"] if row["rank"] in summary["scope"]}
        rows = _input(observations, summary)
        trials = _input(benchmarks, summary)
        journal, support = _project_history(history, source, summary)
    except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError):
        raise ValueError("invalid_operations") from None
    return _encode({"schema_version": 1, "scope": summary["scope"], "summary": summary, "risk": risk,
                    "observations": rows, "stops": stops, "benchmarks": trials, "omitted": omitted,
                    "history": journal, **support})


def read_operations(data: bytes, *, selected: _offline.Occurrence,
                    earlier: tuple[_offline.Occurrence, ...] = ()) -> dict:
    """Match the summary to an independent selection, retaining historical identity.

    A stopped rank can have covered hours and an unknown remainder. The
    reservation of a retry does not establish invocation. Only an explicit
    receipt gives a confirmation, including after interruption or rearming.
    """
    doc, payload = _read(data)
    summary = _offline.read_summary(_offline._encode(doc["summary"]), selected=selected, earlier=earlier)
    summary["payload"].update(payload)
    return summary


def scope_operations(data: bytes, *, ranks: tuple[int, ...]) -> bytes:
    """Narrow a local export without attributing run-wide measurements to fewer ranks."""
    doc, _ = _read(data)
    smaller = _offline.scope_summary(_offline._encode(doc["summary"]), ranks=ranks)
    if len(ranks) < len(doc["scope"]):
        doc["summary"] = _offline._load(smaller, capture=True)
        doc["scope"] = doc["summary"]["scope"]
        doc["risk"] = {"state": "narrowed"}
        doc["omitted"] = []
        doc["history"] = None
        for field in _SUPPORT.values():
            doc.pop(field, None)
        doc["observations"] = [r for r in doc["observations"] if r["rank"] in ranks]
        doc["benchmarks"] = [r for r in doc["benchmarks"] if r["rank"] in ranks]
        doc["stops"] = {k: v for k, v in doc["stops"].items() if int(k) in ranks}
    return _encode(doc)
