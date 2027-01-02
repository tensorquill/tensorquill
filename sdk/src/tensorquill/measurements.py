"""Typed, optional observations carried by one training or scalar record."""

from __future__ import annotations

import json
import math
import re
from typing import Any, NamedTuple

from .flight_rows import ColumnsNotRead
from .identity import BOUNDS, check, is_scalar_record
from .manifest import _secret_key, sanitize_text

_MISSING = {"pending", "disabled", "denied", "inapplicable", "unavailable", "unsupported", "stale"}
_REASONS = {"baseline", "reset", "replaced", "unavailable", "unsupported", "denied", "invalid", "late",
            "stalled", "limit"}
_CODES = {
    "phase": {"step", "pause", "wait", "forward", "backward", "optimizer", "evaluation", "save_submit", "save_complete"},
    "action": {"start", "ready", "consume", "discard"},
    "purpose": {"training", "evaluation", "warmup", "probe"},
    "origin": {"linux", "supplied"},
}
_BOUNDARY = r"(?:^|$|[_/-]|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]))"
_PRIVATE = re.compile(
    _BOUNDARY + r"(?i:sample[_-]?i[_-]?ds?|prompt|p[_-]?i[_-]?d|host[_-]?name|path|url|password|secret)" + _BOUNDARY
)
_LABELS = {"entity", "units", "population", "reduction", "cadence"}
_FIELDS = _LABELS | {"source", "version", "kind", "value", "dimensions", "metadata"}


class _Refusal(ValueError):
    """A controlled measurement omission, never the job's exception text."""


def _require(ok, reason="invalid"):
    if not ok:
        raise _Refusal(reason)


def _object(value, limit):
    _require(type(value) is dict and len(value) <= limit)
    copied = {}
    for key, item in value.items():
        _require(type(key) is str and len(key) <= 64 and len(copied) < limit)
        copied[key] = item
    return copied


def _private_name(name):
    return (_secret_key(name) or bool(_PRIVATE.search(name.replace(".", "_"))) or sanitize_text(name) != name)


def _label(text, *, key=False):
    return (type(text) is str and 0 < len(text) <= 64 and sanitize_text(text) == text
            and re.fullmatch(r"\w[\w-]*(?:/\w[\w-]*)*" if key else r"\w[\w-]*", text)
            and not _secret_key(text) and not _PRIVATE.search(text))


def _integer(value):
    return type(value) is int and -(1 << 63) <= value < (1 << 63)


def _numeric(value):
    return _integer(value) or (type(value) is float and math.isfinite(value))


def _facts(raw, rank, *, metadata=False):
    facts = _object(raw, 16 if metadata else 64)
    for key, value in facts.items():
        _require(_label(key) and key not in {"attempt", "attempt_id", "run_id", "step", "seq"})
        if key == "rank":
            _require(_integer(value) and type(rank) is int and value == rank)
        elif metadata:
            _require(_numeric(value))
        elif key in _CODES or key == "reason" or key.endswith("_reason"):
            _require(type(value) is str and len(value) <= 32 and value in _CODES.get(key, _REASONS))
        elif key.endswith("_ns") or key.endswith("_id"):
            _require(_integer(value) and value >= 0)
        else:
            _require(_numeric(value) or type(value) is bool)
    return facts


def _number(value, reading):
    if _numeric(value):
        return value
    if reading:
        _require(type(value) is str and value in ("nan", "inf", "-inf"))
        return value
    _require(type(value) is float)
    return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")


def _items(raw, limit, reason="invalid"):
    _require(type(raw) is list)
    values = raw[:limit + 1]
    _require(len(values) <= limit, reason)
    return values


def _array(entry, reading):
    n = 1 if entry["kind"] == "vector" else 2
    shape = _items(entry["shape"], n)
    axes = _items(entry["axes"], n)
    _require(len(shape) == len(axes) == n and all(_integer(i) and i > 0 for i in shape))
    _require(all(_label(a) for a in axes) and len(set(axes)) == n)
    _require(_label(entry["dtype"]) and "population" in entry)
    values = _items(entry["value"], 4096, "array_limit")
    mask = _items(entry["mask"], 4096, "array_limit")
    _require(len(values) == len(mask) == math.prod(shape))
    for i, keep in enumerate(mask):
        _require(type(keep) is bool and keep == (values[i] is not None))
        if keep:
            values[i] = _number(values[i], reading)
    entry.update(shape=shape, axes=axes, value=values, mask=mask)


def _distribution(raw):
    """Left-closed bins with the final upper edge included. Tails count only finite values."""
    data = _object(raw, 8)
    edges = data["edges"] = _items(data["edges"], 129, "bin_limit")
    counts = data["counts"] = _items(data["counts"], 128, "bin_limit")
    _require(counts and len(edges) == len(counts) + 1 and all(map(_numeric, edges)))
    _require(all(left < right for left, right in zip(edges, edges[1:])))
    totals = [data[k] for k in ("underflow", "overflow", "finite", "nan", "posinf", "neginf")]
    _require(all(_integer(x) and x >= 0 for x in counts + totals))
    _require(sum(counts) + data["underflow"] + data["overflow"] == data["finite"])
    return data


def _entry(name, data, rank, *, reading=False):
    entry = {"name": name, "source": "plain", "version": 1, **data}
    _require(_label(entry["source"]))
    version = entry["version"]
    _require(_integer(version) and version > 0)
    _require(version == 1, "unsupported_version")
    kind = entry.get("kind")
    _require(type(kind) is str and len(kind) <= 16 and kind in {
        "scalar", "event", "span", "sample", "calls", "vector", "matrix", "distribution"
    })
    value = entry["value"]
    for key in _LABELS.intersection(data):
        percent = key == "units" and type(entry[key]) is str and entry[key] == "%"
        _require(percent or _label(entry[key], key=key == "units"))
    for key in ("dimensions", "metadata"):
        if key in entry:
            entry[key] = _facts(entry[key], rank, metadata=True)
    if value is None:
        _require(data.keys() <= _FIELDS | {"reason"})
        reason = data.get("reason")
        _require(type(reason) is str and len(reason) <= 32 and reason in _MISSING)
        raise _Refusal(reason)
    if kind in ("vector", "matrix"):
        _require(data.keys() <= _FIELDS | {"axes", "shape", "mask", "dtype"})
        _array(entry, reading)
        return entry
    _require(data.keys() <= _FIELDS)
    if kind == "scalar":
        entry["value"] = _number(value, reading)
    elif kind == "distribution":
        entry["value"] = _distribution(value)
    elif kind == "calls":
        calls, size = [], 0
        for call in _items(value, 32, "call_limit"):
            facts = _facts(call, rank)
            size += len(_encode(facts))
            _require(size <= 65536, "byte_limit")
            calls.append(facts)
        entry["value"] = calls
    else:
        facts = _facts(value, rank)
        if kind == "span":
            _require(facts["start_ns"] <= facts["end_ns"])
        else:
            _require(bool(facts.keys() & {"start_ns", "end_ns", "at_ns", "observed_ns"}))
        entry["value"] = facts
    return entry


def _unchecked_source(data):
    """Recover provenance from malformed descriptors without hashing or comparing user keys."""
    if type(data) is not dict or len(data) > 16:
        return None
    default = "plain"
    for i, (key, value) in enumerate(data.items()):
        if i >= 16:
            return None
        if type(key) is not str:
            default = None
        elif key == "source":
            return value
    return default


def _prepare(name, data, rank, from_signal):
    if not _label(name, key=True):
        return {"reason": "unsafe_name"}
    checked = None
    try:
        checked = _object(data, 16)
        return _entry(name, checked, rank)
    except (KeyError, _Refusal) as error:
        if from_signal(error):
            raise
        reason = error.args[0] if type(error) is _Refusal else "invalid"
        refusal = {"name": name, "reason": reason}
        source = checked.get("source", "plain") if checked is not None else _unchecked_source(data)
        if _label(source):
            refusal["source"] = source
        return refusal


class Measurements(NamedTuple):
    """A row's ordered observations, individual refusals and excess refusal count."""

    state: str
    entries: tuple[dict[str, Any], ...] = ()
    omissions: tuple[dict[str, Any], ...] = ()
    overflow: int = 0


_REFUSALS = _MISSING | {"invalid", "array_limit", "bin_limit", "invalid_step", "unsupported_version",
                         "unsafe_name", "call_limit", "byte_limit", "buffer_limit"}


def _read_item(raw, record, omission):
    item = _object(raw, 16)
    if omission:
        reason = item["reason"]
        _require(type(reason) is str and len(reason) <= 32 and reason in _REFUSALS)
        if reason == "unsafe_name":
            _require(len(item) == 1)
        else:
            _require(item.keys() <= {"name", "source", "reason"} and _label(item["name"], key=True))
            _require("source" not in item or _label(item["source"]))
        return item
    name = item.pop("name")
    _require(_label(name, key=True) and "source" in item and "version" in item)
    entry = _entry(name, item, record.get("rank"), reading=True)
    if is_scalar_record(record):
        values = _object(record["scalars"], 1)
        _require(entry["kind"] == "scalar" and name in values)
        value = _number(values[name], reading=True)
        _require(value == entry["value"])
    return entry


def _read(record):
    data = _object(record["measurements"], 4)
    check(record)
    _require(is_scalar_record(record) == ("seq" in record))
    _require(type(data["version"]) is int and data["version"] == 1)
    overflow = data["overflow"]
    _require(_integer(overflow) and overflow >= 0)
    entries = _items(data["entries"], 512)
    omissions = _items(data["omissions"], 512 - len(entries))
    _require(entries or omissions or overflow)
    if is_scalar_record(record):
        _require(len(entries) + len(omissions) <= 1)
        if not entries:
            _require(not record.get("scalars"))
    kept, missing = [], []
    unreadable = False
    room = 65536 - _size(record, {"version": 1, "overflow": overflow, "entries": [], "omissions": []}, reading=True)
    for source, dest in ((entries, kept), (omissions, missing)):
        for raw in source:
            try:
                item = _read_item(raw, record, source is omissions)
                cost = len(_encode(item)) + bool(dest)
                _require(cost <= room)
                dest.append(item)
                room -= cost
            except (KeyError, ValueError, TypeError):
                missing.append({"reason": "unreadable"})
                unreadable = True
    if kept:
        state = "partial" if missing or overflow else "present"
    else:
        state = "unreadable" if unreadable else "omitted"
    return Measurements(state, tuple(kept), tuple(missing), overflow)


def read_measurements(record: dict[str, Any]) -> Measurements:
    """Read an optional measurements object on one training or scalar record.

    The row supplies run, rank, attempt, attachment step and scalar sequence. Preserve
    repeated observations in order. For a series also match source, name, entity,
    dimensions and the descriptors that give a value its meaning.

    States are absent (no extension), present, partial (some entries survived),
    omitted (only refusals) and unreadable. An unknown entry version leaves its
    siblings readable. Overflow counts additional refusals that could not be named.
    A numeric nan, inf or -inf is represented by that string, never by a missing value.
    """
    try:
        unread = record.get("columns_not_read")
        if isinstance(unread, ColumnsNotRead) and "extra_json" in unread:
            return Measurements("unreadable")
        if "measurements" not in record:
            return Measurements("absent")
        return _read(record)
    except (KeyError, ValueError, TypeError, AttributeError):
        return Measurements("unreadable")


def _encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


class _Batch:
    """A prefix of one publication list. Scalar-only handoffs retain all training entries."""

    def __init__(self, prefix, training, sent):
        self.generation = prefix[2]
        self.length = len(prefix)
        self.training = training
        self.counts = (prefix[0][0] if training else sent[0], prefix[1][0])
        self.missing = self.counts[0] - sent[0]
        self.overflow = self.counts[1] - sent[1]
        self.last = prefix[1][1] if self.overflow else None
        self.items = [p for p in prefix[3:] if type(p) is tuple and (training or p[1] is not None)]

    def add_scalars(self, records, start):
        before = len(records)
        for item, row, _ in self.items:
            if row is not None:
                row = row.copy()
                if "evaluation" in row:
                    row["evaluation"] = json.loads(item)
                else:
                    _attach(row, [item])
                records.append(row)
        if self.overflow:
            row = self.last.copy()
            _attach(row, [], self.overflow)
            records.append(row)
        if len(records) != before:
            records[start:] = sorted(records[start:], key=lambda record: record["seq"])

    def add_training(self, record):
        values = [item for item, row, _ in self.items if row is None]
        if values or self.missing:
            _attach(record, values, self.missing)


class _Ticket:
    """The writer owns the queued credit from handoff until consumption."""

    __slots__ = ("handed",)

    def __init__(self):
        self.handed = False


class _Buffer:
    """512 KiB shared by pending and queued encoded values, in KiB units.

    Each explicit scalar also reserves space for its separate record. A training
    block can retain at most two row budgets before the writer knows what fits.
    """

    def __init__(self):
        self.pending = [(0, None), (0, None), object()]
        self.sent = (0, 0)
        self.queued = {}
        self.training_bytes = {}
        self.last_seq = -1

    @property
    def scalars(self):
        return self.pending[1][0] != self.sent[1] or any(
            type(p) is dict or p[1] is not None for p in self.pending[3:]
        )

    def order(self, records, start):
        """A slower publisher can miss the block that took a later reservation.

        Finalize sequence numbers in writer order before the first sink write.
        Replays always use that line's identity.
        """
        for i in range(start, len(records)):
            seq = records[i]["seq"]
            if seq <= self.last_seq:
                seq = self.last_seq + 1
                records[i] = {**records[i], "seq": seq}
            if seq > BOUNDS["seq"][0]:
                raise OverflowError("scalar sequence exceeds Int64")
            self.last_seq = seq

    def _fits(self, scalar, credits=0, size=0):
        return (credits + sum(tuple(self.queued.values())) <= 512
                and (scalar or size + sum(tuple(self.training_bytes.values())) <= 131072))

    def _reserve(self, ticket, item, scalar):
        """Decline impossible claims up front, then check again for competing reservations."""
        credits = (len(item) + 1023) // 1024 + (3 if scalar else 0)
        if not self._fits(scalar, credits, len(item)):
            return False
        self.queued[ticket] = credits
        if not scalar:
            self.training_bytes[ticket] = len(item)
        if self._fits(scalar):
            return True
        self._refund(ticket)
        return False

    def _refund(self, ticket):
        self.queued.pop(ticket, None)
        self.training_bytes.pop(ticket, None)

    def add(self, name, measurement, step, session, from_signal):
        entry = _prepare(name, measurement, session.run.rank, from_signal)
        if step is not None:
            if not _integer(step) or step < 0:
                step = None
                if "reason" not in entry:
                    entry = _refusal(entry, "invalid_step")
            elif "reason" not in entry and entry["kind"] != "scalar":
                entry = _refusal(entry, "invalid_step")
        item = _encode(entry)
        if len(item) > 65536:
            entry = _refusal(entry, "byte_limit")
            item = _encode(entry)
        row = None if step is None else session._scalar_record(step, {})
        self._publish(item, row, entry, session)

    def add_evaluation(self, value, step, session):
        item = _encode(value)
        if len(item) > 65536:
            return "buffer_limit"
        row = session._scalar_record(step, {})
        row["evaluation"] = None
        return self._publish(item, row, None, session)

    def _publish(self, item, row, entry, session):
        ticket = _Ticket()
        try:
            reserved = self._reserve(ticket, item, row is not None)
            if entry is None and not reserved:
                return "buffer_limit"
            if not reserved and "reason" not in entry:
                entry = _refusal(entry, "buffer_limit")
                item = _encode(entry)
                reserved = self._reserve(ticket, item, row is not None)
            if session._closed or session._stopped:
                self._refund(ticket)
                return "closed" if session._closed else "capture_failed"
            if not reserved:
                slot = 0 if row is None else 1
                pending = self.pending
                marker = [0, row]
                # Only built-in integer and list operations between reading and replacing the marker.
                marker[0], pending[slot] = pending[slot][0] + 1, marker
                return
            if row is not None and entry is not None and "reason" not in entry:
                row["scalars"] = {entry["name"]: entry["value"]}
            self.pending.append((item, row, ticket))
            return "pending"
        except BaseException:
            # An interrupted append may already have published. Check the prefix first:
            # a handoff sets the permanent flag before removing any of its tickets.
            published = any(type(p) is tuple and p[2] is ticket for p in self.pending[3:])
            if not published and not ticket.handed:
                self._refund(ticket)
            raise

    def snapshot(self, training):
        """Cut the ordinary dicts, structured packets and refusal markers in a single copy."""
        prefix = self.pending.copy()
        ordinary = [row for row in prefix[3:] if type(row) is dict]
        batch = _Batch(prefix, training, self.sent)
        if ordinary or batch.items or batch.missing or batch.overflow:
            return ordinary, batch
        return ordinary, None

    def commit(self, batch):
        """Retire the offered prefix once, also when interrupted after the queue accepted it."""
        if not batch:
            return
        self.sent = (max(self.sent[0], batch.counts[0]), max(self.sent[1], batch.counts[1]))
        for _, _, ticket in batch.items:
            ticket.handed = True
        if self.pending[2] is batch.generation:
            keep = [] if batch.training else [
                p for p in self.pending[3:batch.length] if type(p) is tuple and p[1] is None
            ]
            self.pending[2:batch.length] = [object(), *keep]
        for _, _, ticket in batch.items:
            self.training_bytes.pop(ticket, None)

    def discard(self):
        del self.pending[3:]
        self.training_bytes.clear()
        self.queued.clear()

    def release(self, batch):
        for _, _, ticket in batch.items:
            self.queued.pop(ticket, None)


def _check_size(value, remaining=65536, depth=8):
    """Bound the companion fields before measuring a row from an external writer."""
    _require(remaining > 0 and depth > 0)
    if type(value) is dict or type(value) is list:
        _require(len(value) <= remaining)
        remaining -= 1
        for key in value:
            remaining = _check_size(key, remaining, depth - 1)
            if type(value) is dict:
                _require(type(key) is str)
                remaining = _check_size(value[key], remaining, depth - 1)
        return remaining
    if type(value) is str:
        _require(len(value) <= remaining)
        return remaining - max(len(value), 1)
    _require(value is None or type(value) is bool or type(value) is float
             or (type(value) is int and value.bit_length() <= 128))
    return remaining - 1


def _size(record, data, *, reading=False):
    """Charge the escaped JSON keys and enclosing objects of all added observations."""
    extra = {"measurements": data}
    if "clipping" in record:
        extra["clipping"] = record["clipping"]
    system = record.get("system")
    if type(system) is dict:
        added = {}
        if "activity_version" in system:
            added["activity_version"] = system["activity_version"]
        for component, keys in (("cuda", ("allocator_backend", "inactive_split_bytes")),
                                ("nvml", ("activity", "metric_unavailable"))):
            part = system.get(component)
            if type(part) is dict:
                fields = {key: part[key] for key in keys if key in part}
                if fields:
                    added[component] = fields
        if added:
            extra["system"] = added
    if reading:
        _check_size(extra)
    return len(_encode(extra))


def _refusal(entry, reason):
    return {"name": entry["name"], "source": entry["source"], "reason": reason}


def _attach(record, batch, overflow=0):
    data = {"version": 1, "entries": [], "omissions": [], "overflow": overflow}
    room = 65536 - _size(record, data)
    for i, item in enumerate(batch):
        value = json.loads(item)
        target = data["omissions" if "reason" in value else "entries"]
        cost = len(item) + bool(target)
        reserve = len(str(data["overflow"] + len(batch) - i - 1)) - len(str(overflow))
        if cost + reserve > room and "reason" not in value:
            value = _refusal(value, "byte_limit")
            target = data["omissions"]
            cost = len(_encode(value)) + bool(target)
        if cost + reserve <= room:
            target.append(value)
            room -= cost
        else:
            data["overflow"] += 1
    record["measurements"] = data
