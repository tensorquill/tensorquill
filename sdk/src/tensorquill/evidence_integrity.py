"""Descriptive checks of original training calls and applied optimizer steps."""

from __future__ import annotations

import math
import struct
from typing import Any

from . import capture_context as _context
from . import evidence_clipping as _ev_clipping
from . import identity


LIMIT = 32
LENGTHS = 4096
POSITIONS = 65536
UNITS = ("document", "packed_row", "prompt")
STAGES = ("before_truncation", "after_truncation", "model_input")
_CHECKS = ("sequence", "padding", "mode", "schedule", "adam")
_REASONS = ("missing", "incompatible", "unsupported", "capture_limit", "skipped", "unknown_outcome",
            "invalid", "conflict")


def count(value):
    return type(value) is int and 0 <= value < 2**53


def number(value):
    return count(value) or (type(value) is float and 0 <= value and math.isfinite(value))


def _coefficient(value, arithmetic):
    if arithmetic == "fp64":
        return value
    raw = struct.pack(">f", value)
    if arithmetic == "bf16":
        bits = int.from_bytes(raw, "big")
        raw = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).to_bytes(2, "big") + b"\0\0"
    return struct.unpack(">f", raw)[0]


def coefficients(group, configured, arithmetic, complement_from, source):
    """The multiply and add coefficients can round independently."""
    effective = _coefficient(configured, arithmetic)
    base = configured if complement_from == "configured" else effective
    return dict(group=group, configured=configured, arithmetic=arithmetic, effective=effective,
                complement=_coefficient(1 - base, arithmetic), complement_from=complement_from,
                rounded=effective == 1, source=source)


def _adam(item):
    if (item.keys() != {"group", "configured", "arithmetic", "effective", "complement",
                        "complement_from", "rounded", "source"}
            or not number(item["configured"]) or item["configured"] >= 1
            or not number(item["effective"]) or not number(item["complement"])
            or type(item["rounded"]) is not bool or item["arithmetic"] not in ("bf16", "fp32", "fp64")
            or item["complement_from"] not in ("configured", "effective")
            or item["source"] not in ("optimizer", "declared")):
        return False
    if item["source"] == "optimizer" and (item["arithmetic"] == "bf16" or item["complement_from"] != "configured"):
        return False
    return item == coefficients(item["group"], item["configured"], item["arithmetic"],
                                item["complement_from"], item["source"])


def _sequence(item):
    return (item.keys() == {"microbatch", "unit", "stage", "limit", "maximum", "over", "count"}
            and item["unit"] in UNITS and item["stage"] in STAGES
            and all(count(item[k]) for k in ("limit", "maximum", "over", "count"))
            and item["limit"] > 0 and 0 < item["count"] <= LENGTHS and item["over"] <= item["count"]
            and (item["over"] > 0) == (item["maximum"] > item["limit"]))


def _padding(item):
    return (item.keys() == {"microbatch", "convention", "padded", "visible"}
            and item["convention"] in ("binary", "additive")
            and count(item["visible"]) and count(item["padded"]) and item["visible"] <= item["padded"] <= POSITIONS)


def _schedule(item):
    return (item.keys() == {"group", "advances", "expected", "observed", "atol", "mismatch"}
            and count(item["advances"]) and all(number(item[k]) for k in ("expected", "observed", "atol"))
            and item["mismatch"] is (abs(item["observed"] - item["expected"]) > item["atol"]))


def _mode(mode):
    if type(mode) is not dict or mode.keys() != {"eligible", "unexpected", "first"}:
        return False
    n, bad, first = mode["eligible"], mode["unexpected"], mode["first"]
    return (count(n) and count(bad) and bad <= n and 0 < n <= LIMIT
            and (first is None if bad == 0 else count(first) and first <= n - bad))


def checked_integrity(value: Any) -> dict[str, Any] | None:
    """Validate projected summaries, including derived claims, before exposing stored evidence."""
    if type(value) is not dict or value.keys() != {*_CHECKS, "not_checked"}:
        return None
    gaps, mode = value["not_checked"], value["mode"]
    if (type(gaps) is not dict or not gaps.keys() <= set(_CHECKS) or any(v not in _REASONS for v in gaps.values())
            or (mode is None and "mode" not in gaps) or (mode is not None and not _mode(mode))):
        return None
    try:
        for key, validate in (("sequence", _sequence), ("padding", _padding), ("schedule", _schedule), ("adam", _adam)):
            items = value[key]
            if type(items) is not list or len(items) > LIMIT or (not items and key not in gaps):
                return None
            forward = key in ("sequence", "padding")
            maximum = mode["eligible"] if forward and mode else LIMIT
            if items and (gaps.get(key) in ("skipped", "unknown_outcome") or key == "schedule" and key in gaps):
                return None
            if forward and mode and key not in gaps and len(items) != maximum:
                return None
            previous = -1
            for item in items:
                if type(item) is not dict:
                    return None
                index = item.get("microbatch" if forward else "group")
                if not count(index) or not previous < index < maximum or not validate(item):
                    return None
                if not forward and key not in gaps and index != previous + 1:
                    return None
                if key == "schedule" and (item["advances"] != items[0]["advances"] or item["atol"] != items[0]["atol"]):
                    return None
                previous = index
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
    return value


def _unavailable(reason):
    return dict(sequence=[], padding=[], mode=None, schedule=[], adam=[], not_checked=dict.fromkeys(_CHECKS, reason))


def integrity(record: dict[str, Any]) -> dict[str, Any] | None:
    """Withhold optimizer claims without an applied step. Scalar and older rows carry no checks."""
    if not isinstance(record, dict) or "integrity" not in record or record.get("seq") is not None or identity.is_scalar_record(record):
        return None
    source = checked_integrity(record["integrity"])
    if source is None or not identity.plainly_valid(record):
        return _unavailable("invalid")
    context = _context.checked(record.get("diagnostic_context"))
    outcome = _ev_clipping.clipping_update(record).application
    reason = None
    if outcome == "skipped":
        reason = "skipped"
    elif outcome != "applied" or not context or context["outcome"] != "applied" or "capture_stopped" in record:
        reason = "unknown_outcome"
    gaps = source["not_checked"].copy()
    value = dict(source, not_checked=gaps)
    mode = source["mode"]
    if mode and "microbatches" in record:
        observed = mode["eligible"]
        stated = record["microbatches"]
        truncated = gaps.get("mode") == "capture_limit"
        if not count(stated) or stated < observed or (stated > observed and not truncated):
            value.update(mode=None, sequence=[], padding=[])
            gaps.update(dict.fromkeys(("mode", "sequence", "padding"), "conflict"))
    if reason:
        for key in ("schedule", "adam"):
            value[key], gaps[key] = [], reason
    elif source["schedule"]:
        rates = record.get("lr")
        if (type(rates) is not list or len(rates) != len(source["schedule"])
                or any(type(rate) not in (int, float) or rate != entry["observed"]
                       for rate, entry in zip(rates, source["schedule"], strict=True))):
            value["schedule"], gaps["schedule"] = [], "conflict"
    return value
