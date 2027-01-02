"""Bounded aggregate observations and comparisons for one training run."""

from __future__ import annotations

import hashlib
import json
import math
import re

from . import identity
from . import evidence_continuity as _ev_continuity
from .flight_rows import ColumnsNotRead
from .manifest import RUN_ID_MAX_BYTES, run_id_problem
from .measurements import _label, read_measurements

_REFERENCES = ("task", "dataset", "revision", "split", "population", "scorer", "filter", "key",
               "reduction", "evaluator", "settings")
_COUNTS = ("count", "planned", "completed", "reported", "unscored", "logged")
_ENUMS = {
    "source": ("plain", "lm_eval", "inspect_ai"),
    "source_status": (None, "success", "error", "cancelled", "started"),
    "unit": (None, "nats", "points", "fraction", "percent", "seconds", "count"),
    "direction": (None, "higher", "lower"),
    "status": ("complete", "partial", "failed", "unscored", "unknown"),
}
_HASHES = (*_REFERENCES, "observation", "configuration", "samples", "origin")
_FIELDS = {*_HASHES, *_COUNTS, *_ENUMS, "value", "domain"}


def _require(ok):
    if not ok:
        raise ValueError("invalid_evaluation")


def _hash(text):
    if text is None:
        return None
    _require(type(text) is str and 0 < len(text) <= 4096 and text.strip())
    try:
        return hashlib.sha256(text.encode()).hexdigest()
    except UnicodeError:
        raise ValueError("invalid_evaluation") from None


def _number(value):
    return (type(value) is int and abs(value) < 2**53) or (type(value) is float and math.isfinite(value))


def _canonical(value):
    """Give equal numbers one JSON spelling without rounding adjacent scores."""
    if type(value) is float and abs(value) < 2**53 and value.is_integer():
        return int(value)
    return value


def _checked(raw):
    _require(type(raw) is dict and raw.keys() == _FIELDS)
    item = raw.copy()
    for key in _HASHES:
        value = item[key]
        _require(value is None or type(value) is str and re.fullmatch("[a-f0-9]{64}", value))
    _require(item["observation"] and item["task"] and item["key"] and _label(item["domain"]))
    for key, allowed in _ENUMS.items():
        value = item[key]
        _require((value is None or type(value) is str) and value in allowed)
    for key in _COUNTS:
        n = item[key]
        _require(n is None or type(n) is int and 0 <= n < 2**53)
    n, total, value = item["count"], item["planned"], item["value"]
    if value is not None:
        _require(_number(value) and n != 0 and item["status"] != "unscored")
        item["value"] = _canonical(value)
    if item["reported"] is not None and n is not None:
        _require(n <= item["reported"])
    if item["status"] == "complete":
        _require(value is not None and n and n == total and item["source_status"] in (None, "success"))
        executions = total
        if item["source"] == "inspect_ai" and item["reported"] is not None:
            executions = item["reported"]
            _require(executions > total and executions % total == 0 and item["source_status"] == "success"
                     and item["reduction"] and item["configuration"])
        if item["source_status"] is not None:
            _require(item["completed"] == executions and item["unscored"] == 0)
        _require(item["unscored"] in (None, 0) and item["completed"] in (None, executions)
                 and item["logged"] in (None, executions))
    return item


def score(*, source: str, observation: str, domain: str, task: str, key: str, value: float | None,
          dataset=None, revision=None, split=None, population=None, scorer=None, filter=None,
          reduction=None, evaluator=None, settings=None, unit=None, direction=None, count=None,
          planned=None, status="unknown", source_status=None, completed=None, reported=None,
          unscored=None, logged=None, configuration=None, samples=None, origin=None) -> dict:
    """Declare one aggregate. Give each metric occurrence a distinct, stable observation ID.

    Use a public short domain token. All other identifiers are stored as digests.
    Use immutable revision, population and settings IDs, including prompt and
    decoding choices. Omit unknowns. A complete measurement needs a positive
    metric count equal to the declared population size. Supplied metadata
    and score values are assertions by the caller.
    """
    item = locals().copy()
    for field in _HASHES:
        item[field] = _hash(item[field])
    return _checked(item)


_POSITION = ("attempt", "rank", "event_id", "ordinal", "after_step")


def _position(raw, *, reading=False):
    if raw is None:
        return None
    _require(type(raw) is dict and raw.keys() == set(_POSITION))
    out = {}
    for name in _POSITION:
        value = raw[name]
        if reading and name != "rank":
            _require(type(value) is str and re.fullmatch(r"0|[1-9][0-9]{0,18}", value))
            value = int(value)
        _require(type(value) is int and 0 <= value < (2**31 if name == "rank" else 2**63))
        out[name] = value if name == "rank" else str(value)
    return out


def envelope(score, *, step, checkpoint=None, baseline=None):
    """Copy one aggregate and supplied rank-local save mappings for a scalar-only row."""
    _require(type(step) is int and 0 <= step < 2**63)
    checkpoint = _position(checkpoint)
    _require(checkpoint is None or checkpoint["after_step"] == str(step))
    return dict(version=1, score=_checked(score), checkpoint=checkpoint, baseline=_position(baseline))


def _checked_envelope(payload, step):
    _require(type(payload) is dict and payload.keys() == {"version", "score", "checkpoint", "baseline"})
    _require(type(payload["version"]) is int and payload["version"] == 1)
    checkpoint = _position(payload["checkpoint"], reading=True)
    baseline = _position(payload["baseline"], reading=True)
    _require(checkpoint is None or checkpoint["after_step"] == str(step))
    return dict(score=_checked(payload["score"]), step=str(step), checkpoint=checkpoint, baseline=baseline)


def _arrival(ts):
    _require(_number(ts) and ts >= 0)
    return float(ts) or 0.0


def _occurrence(row):
    identity.check(row)
    _require(identity.is_scalar_record(row))
    return dict(_checked_envelope(row["evaluation"], row["step"]), rank=row["rank"], arrived_at=_arrival(row["ts"]))


def _key(item):
    return json.dumps(item, sort_keys=True, separators=(",", ":"))


def _resolve(items):
    """A mapping adds evidence to identical unlinked deliveries, independent of order."""
    by_id = {}
    for item in items:
        copies = by_id.setdefault(item["score"]["observation"], [])
        copies.append(item)
    rows = []
    for copies in by_id.values():
        kept = []
        for item in copies:
            if item["checkpoint"] is None:
                mapped = [c for c in copies if c["checkpoint"] is not None and c["score"] == item["score"]
                          and c["step"] == item["step"] and c["rank"] == item["rank"]
                          and item["baseline"] in (None, c["baseline"])]
                if mapped:
                    for match in mapped:
                        match["arrived_at"] = min(match["arrived_at"], item["arrived_at"])
                    continue
            kept.append(item)
        for item in kept:
            item["conflict"] = len(kept) > 1
        rows.extend(kept)
    return rows


def _difference(current, earlier):
    for field in ("source", *_REFERENCES, "unit", "direction", "count", "samples", "configuration"):
        if field not in ("samples", "configuration") and None in (current[field], earlier[field]):
            return "unknown_" + field
        if current[field] != earlier[field]:
            return "changed_" + {"samples": "population", "configuration": "settings"}.get(field, field)
    return None


def _compare(row, rows, saves):
    if not row["linked"]:
        return row["reason"]
    baseline = row["baseline"]
    if baseline is None:
        return "missing_baseline"
    if baseline == row["checkpoint"]:
        return "selected_baseline"
    if baseline["rank"] != row["rank"] or saves.get(tuple(baseline[k] for k in _POSITION)) != "completed":
        return "unverified_baseline"
    score = row["score"]
    candidates = [r for r in rows if r["checkpoint"] == baseline and r["rank"] == row["rank"]
                  and r["score"]["domain"] == score["domain"]]
    if not candidates:
        return "missing_baseline_score"
    matches = [r for r in candidates if _difference(score, r["score"]) is None]
    if len(candidates) > 1 and len(matches) != 1:
        return "ambiguous_baseline"
    other = (matches or candidates)[0]
    if not other["linked"]:
        return "baseline_conflict"
    earlier = row["baseline_score"] = other["score"].copy()
    if score["status"] != "complete":
        return score["status"]
    if earlier["status"] != "complete":
        return "baseline_" + earlier["status"]
    reason = _difference(score, earlier)
    if reason:
        return reason
    delta = float(score["value"]) - float(earlier["value"])
    if not math.isfinite(delta):
        return "difference_out_of_range"
    row.update(delta=_canonical(delta), delta_unit="percentage_points" if score["unit"] == "percent" else score["unit"],
               favorable=delta > 0 if score["direction"] == "higher" else delta < 0)
    return None


class _Evaluations:
    """Accumulate a single run, including historical saves, on one reader thread.

    Keep up to 128 distinct deliveries and 2048 continuity events or receipts.
    If either limit is exceeded, withhold the projection instead of choosing
    a prefix that might hide a conflict. Repeated snapshots are independent.
    """

    def __init__(self):
        self._run = None
        self._events = {}
        self._items = {}
        self._missing = set()

    def feed(self, record):
        """Visit an original training or scalar record, without retaining the row."""
        if "limit" in self._missing:
            return
        try:
            unread = record.get("columns_not_read")
            if isinstance(unread, ColumnsNotRead) and "extra_json" in unread:
                self._missing.add("incomplete_history")
                return
            if "evaluation" not in record and ("measurements" not in record or identity.is_scalar_record(record)):
                return
            run = record["run_id"]
            _require(type(run) is str and len(run) <= RUN_ID_MAX_BYTES and run_id_problem(run) is None)
            if "evaluation" in record:
                item = _occurrence(record)
                ts = item.pop("arrived_at")
                key = _key(item)
                if key not in self._items and len(self._items) >= 128:
                    self._missing.add("limit")
                    return
                self._items[key] = min(self._items.get(key, ts), ts)
            else:
                block = read_measurements(record)
                if block.overflow or block.state == "unreadable" or any(
                        o.get("source", "continuity") == "continuity" for o in block.omissions):
                    self._missing.add("incomplete_history")
                events = [e for e in block.entries if e["source"] == "continuity"
                          and e["name"] in ("save", "load", "receipt")]
                if not events:
                    return
                for event in events:
                    _require(event["kind"] == "calls" and len(event["value"]) == 1
                             and _ev_continuity._valid(event["name"], event["value"][0]))
                    row = {name: record[name] for name in ("run_id", "rank", "attempt", "step")}
                    row["measurements"] = dict(version=1, entries=[event], overflow=0, omissions=[])
                    key = _key(row)
                    if key not in self._events and len(self._events) >= 2048:
                        self._missing.add("limit")
                        return
                    self._events[key] = row
            if self._run is None:
                self._run = run
            if run != self._run:
                self._missing.add("mixed_runs")
        except (TypeError, ValueError, KeyError, AttributeError):
            self._missing.add("unreadable")

    def result(self, *, baseline=None, incomplete=False):
        """Select an optional baseline for this read, overriding stored selections."""
        chosen = _position(baseline)
        missing = self._missing.copy()
        if incomplete:
            missing.add("incomplete_history")
        for refusal in ("limit", "mixed_runs"):
            if refusal in missing:
                return dict(observations=[], omissions=[refusal])
        rows = _resolve([dict(json.loads(key), arrived_at=ts) for key, ts in self._items.items()])
        history = _ev_continuity.read_continuity(self._events.values())
        if history.overflow or history.omissions:
            missing.add("incomplete_history")
        saves = {(str(s.attempt), s.rank, str(s.event_id), str(s.ordinal), str(s.after_step)): s.receipt
                 for s in history.events if s.kind == "save"}
        return _project(rows, saves, missing, chosen)


def _project(rows, saves, missing, chosen=None):
    for row in rows:
        point = row["checkpoint"]
        reason = None
        if row["conflict"]:
            reason = "conflict"
        elif missing:
            reason = "incomplete_history"
        elif point is None:
            reason = "unmatched_checkpoint"
        elif point["rank"] != row["rank"]:
            reason = "unverified_checkpoint"
        else:
            state = saves.get(tuple(point[k] for k in _POSITION))
            if state != "completed":
                reason = "unverified_checkpoint" if state is None else "checkpoint_" + state
        if chosen is not None and not row["conflict"]:
            row["baseline"] = chosen.copy()
        row.update(reason=reason, linked=reason is None, baseline_score=None,
                   delta=None, delta_unit=None, favorable=None)
    for row in rows:
        row["reason"] = _compare(row, rows, saves)
    rows.sort(key=lambda row: (row["arrived_at"], row["score"]["observation"], _key(row)))
    return dict(observations=rows, omissions=sorted(missing))


def read_evaluations(records, *, baseline=None):
    """Read one run's original rows, without deriving checkpoints from step numbers."""
    reader = _Evaluations()
    for row in records:
        reader.feed(row)
    return reader.result(baseline=baseline)


def _checked_evaluations(block):
    """Check bounded report data and reproduce its comparisons or return None.

    This verifies consistency against the report's own save claims. Only a
    fresh read of the original records can independently establish those claims.
    """
    try:
        _require(type(block) is dict and block.keys() == {"observations", "omissions"})
        rows, missing = block["observations"], block["omissions"]
        _require(type(rows) is list and len(rows) <= 128 and type(missing) is list and len(missing) <= 2)
        _require(all(type(k) is str and k in ("incomplete_history", "unreadable", "limit", "mixed_runs")
                     for k in missing) and missing == sorted(set(missing)))
        if "limit" in missing or "mixed_runs" in missing:
            _require(not rows and len(missing) == 1)
        items, saves = {}, {}
        fields = {"step", "rank", "arrived_at", "checkpoint", "baseline", "score", "baseline_score",
                  "delta", "delta_unit", "favorable", "linked", "conflict", "reason"}
        for row in rows:
            _require(type(row) is dict and row.keys() == fields)
            step, rank, ts = row["step"], row["rank"], row["arrived_at"]
            _require(type(step) is str and re.fullmatch(r"0|[1-9][0-9]{0,18}", step) and int(step) < 2**63)
            _require(type(rank) is int and 0 <= rank < 2**31)
            point = _position(row["checkpoint"], reading=True)
            baseline = _position(row["baseline"], reading=True)
            _require(point is None or point["after_step"] == step)
            if row["baseline_score"] is not None:
                _checked(row["baseline_score"])
            _require(type(row["linked"]) is bool and type(row["conflict"]) is bool)
            _require(row["favorable"] is None or type(row["favorable"]) is bool)
            _require(row["delta"] is None or type(row["delta"]) in (int, float))
            if point and point["rank"] == rank:
                state = {"checkpoint_pending": "pending", "checkpoint_failed": "failed",
                         "checkpoint_conflict": "conflict"}.get(row["reason"])
                if row["linked"] or state:
                    key = tuple(point.values())
                    status = state or "completed"
                    _require(saves.setdefault(key, status) == status)
            if baseline and row["reason"] in ("missing_baseline_score", "ambiguous_baseline", "baseline_conflict"):
                _require(saves.setdefault(tuple(baseline.values()), "completed") == "completed")
            item = dict(score=_checked(row["score"]), step=step, checkpoint=point, baseline=baseline, rank=rank)
            items[_key(item)] = dict(item, arrived_at=_arrival(ts))
        result = _project(_resolve(items.values()), saves, set(missing))
        _require(result == block)
        return result
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
        return None
