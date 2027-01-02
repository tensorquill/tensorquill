"""Training forward and repeated-block evidence. No training libraries are needed to read it."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping

from .capture_names import settled

MAX_BYTES = 256 * 1024
FORWARDS, TRIPS, TARGETS, EXPERTS = 64, 8, 32, 256


@dataclass(frozen=True)
class Passes:
    """Observe each call to a repeated block during one training forward.

    Select the block and its children to measure with layers= and routers=.
    expected declares how many times the block should run, not how often
    its conditional children execute. Set same_population only when the
    same examples and token positions reach each pass. A bypasses entry
    maps a target to a separate module known to execute its fused replacement.
    """

    block: str
    expected: int | None = None
    same_population: bool = False
    bypasses: Mapping[str, str] | None = None


def _drift(first, last, top_k):
    if first["point"] == "unknown" or first["point"] != last["point"] or first["form"] != last["form"]:
        return {"reason": "incompatible_routing"}
    if first["tokens"] is None or last["tokens"] is None:
        return {"reason": "population_unverified"}
    if first["tokens"] != last["tokens"]:
        return {"reason": "population_mismatch"}
    a, b = first["counts"], last["counts"]
    m, n = sum(a), sum(b)
    if not m or not n:
        return {"reason": "empty_population"}
    if m != first["tokens"] * top_k or n != last["tokens"] * top_k:
        return {"reason": "incomplete_population"}
    changes = [y - x for x, y in zip(a, b, strict=True)]
    return {"totals": [m, n], "changes": changes, "distance": sum(map(abs, changes)) / (2 * m)}


def _pair(first, last, target):
    for call in (first, last):
        if "reason" in call:
            return {"reason": call["reason"]}
    if target["kind"] == "routing":
        return _drift(first, last, target["top_k"])
    if first["elements"] != last["elements"]:
        return {"reason": "population_mismatch"}
    a, b = first["l2"], last["l2"]
    pair = {"earlier": a, "later": b, "change": b - a, "ratio": None}
    if a:
        pair["ratio"] = b / a
    else:
        pair["reason"] = "zero_baseline"
    return pair


def _project(source, target, reasons):
    expected = source["expected"]
    forwards = source["forwards"]
    indexed = {}
    for value in target["calls"]:
        indexed.setdefault((value["forward"], value["ordinal"]), []).append(value)
    calls, pairs = [], []
    by_pass = [{"pass": i + 1, "observed": 0, "readable": 0} for i in range(expected or 0)]
    readable = observed = missing = 0
    for f, count in enumerate(forwards, 1):
        known = count == expected
        if target["name"] == source["block"] and expected is not None:
            missing += max(0, expected - count)
        positions = []
        for p in range(1, count + 1):
            values = indexed.get((f, p), [{"forward": f, "ordinal": p, "reason": "unobserved"}])
            positions.append(values[0] if len(values) == 1 else {"reason": "multiple_calls"})
            if len(values) > 1:
                reasons.add("multiple_calls")
            for value in values:
                calls.append({**value, "pass": p if known else None})
                reason = value.get("reason")
                if reason:
                    reasons.add(reason)
                seen = reason not in ("bypassed", "unobserved")
                observed += seen
                missing += not seen
                readable += not reason
                if known:
                    summary = by_pass[p - 1]
                    summary["observed"] += seen
                    summary["readable"] += not reason
                    if "amax" in value and value["amax"] > summary.get("peak", -1):
                        summary.update(peak=value["amax"], peak_forward=f)
        if expected is None:
            pair = {"reason": "unknown_expectation"}
        elif not known:
            pair = {"reason": "unexpected_pass_count"}
        elif expected <= 1:
            continue
        elif not source["same_population"]:
            pair = {"reason": "population_unverified"}
        else:
            pair = _pair(positions[0], positions[-1], target)
        pairs.append({"forward": f, **pair})
        if "reason" in pair:
            reasons.add(pair["reason"])
    omitted = sum("reason" in pair for pair in pairs)
    result = {**target, "calls": calls, "expected_calls": (
        expected * len(forwards) if expected is not None and target["name"] == source["block"] else None
    ), "observed": observed, "readable": readable,
        "missing": missing, "by_pass": by_pass,
        "pairs": pairs, "paired": len(pairs) - omitted, "omitted": omitted}
    if target["kind"] == "activation":
        result["peak_ratio"] = max((p["ratio"] for p in pairs if "reason" not in p), default=None)
    return result


def pass_diagnostics(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read one training row, comparing first and final declared passes within each forward.

    Calls are numbered from one. An observed ordinal gets a pass number only
    where the repeated block ran the declared number of times. Aggregate-only
    rows have no pass attribution and return None.
    """
    if "passes" not in record:
        return None
    source = record["passes"]
    try:
        if source == {"not_checked": ["capture_limit"]}:
            return source
        if not _valid(source):
            return {"not_checked": ["invalid_passes"]}
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"not_checked": ["invalid_passes"]}
    reasons = set(source["not_checked"])
    if not source["forwards"]:
        reasons.add("no_forwards")
    targets = [_project(source, t, reasons) for t in source["targets"]]
    return {**source, "targets": targets, "not_checked": sorted(reasons)}


def _integer(value, low=0, high=2**63 - 1):
    return type(value) is int and low <= value <= high


def _name(value):
    return type(value) is str and value and len(value) <= 1024 and value.isprintable() and settled(value) == value


def _valid_call(call, target, source):
    position = {"forward", "ordinal"}
    if "invocation" in call:
        position.add("invocation")
    if "reason" in call:
        return set(call) == position | {"reason"} and (
            call["reason"] == "unreadable" or
            call["reason"] == "bypassed" and target["name"] in source["bypasses"]
        )
    if target["kind"] == "activation":
        metrics = {"mean", "std", "amax", "zero_fraction", "l2"}
        return (set(call) == position | metrics | {"elements"} and _integer(call["elements"], 1)
                and all(type(call[k]) in (int, float) and math.isfinite(call[k])
                        and abs(call[k]) <= 3.403e38 for k in metrics)
                and (call["l2"] == 0 or call["l2"] >= 1e-45)
                and min(call["std"], call["amax"], call["l2"]) >= 0 and 0 <= call["zero_fraction"] <= 1)
    return (set(call) == position | {"form", "point", "counts", "tokens"}
            and call["form"] in ("indices", "scores", "map", "counts")
            and call["point"] in ("requested", "dispatched", "unknown")
            and not (call["form"] == "scores" and call["point"] == "dispatched")
            and (call["tokens"] is None or _integer(call["tokens"]))
            and isinstance(call["counts"], list) and len(call["counts"]) == target["experts"]
            and all(_integer(i) for i in call["counts"]))


def _valid(source):
    if not isinstance(source, dict) or set(source) != {
        "block", "expected", "same_population", "bypasses", "forwards", "targets", "not_checked",
    }:
        return False
    forwards, targets = source["forwards"], source["targets"]
    if not (_name(source["block"]) and type(source["same_population"]) is bool
            and (source["expected"] is None or _integer(source["expected"], 0, TRIPS))
            and isinstance(forwards, list) and len(forwards) <= FORWARDS and all(_integer(n, 0, TRIPS) for n in forwards)
            and isinstance(targets, list) and 0 < len(targets) <= TARGETS
            and isinstance(source["bypasses"], dict) and len(source["bypasses"]) <= TARGETS
            and isinstance(source["not_checked"], list) and len(source["not_checked"]) <= 2
            and all(r in ("capture_limit", "ambiguous_boundary") for r in source["not_checked"])):
        return False
    names = set()
    for target in targets:
        kind, name = target["kind"], target["name"]
        keys = {"name", "kind", "calls"}
        if kind == "routing":
            keys.update(("experts", "top_k"))
            if not (_integer(target["experts"], 1, EXPERTS) and _integer(target["top_k"], 1, target["experts"])):
                return False
        elif kind != "activation":
            return False
        if (not _name(name) or (kind, name) in names or set(target) != keys
                or not isinstance(target["calls"], list) or len(target["calls"]) > sum(forwards) * TRIPS):
            return False
        names.add((kind, name))
        previous, invocation = (0, 0), None
        for call in target["calls"]:
            f, p = call["forward"], call["ordinal"]
            if not (_integer(f, 1, len(forwards)) and _integer(p, 1, forwards[f - 1])
                    and (f, p) >= previous and _valid_call(call, target, source)):
                return False
            if (f, p) == previous:
                if invocation is None or call.get("invocation") != invocation + 1:
                    return False
            elif invocation == 1 or call.get("invocation", 1) != 1:
                return False
            if "invocation" in call and (not _integer(call["invocation"], 1, TRIPS)
                                         or call.get("reason") == "bypassed" or name == source["block"]):
                return False
            previous, invocation = (f, p), call.get("invocation")
        if invocation == 1:
            return False
    return (all(name != source["block"] and name != proof and _name(proof)
                and any(n == name for _, n in names) for name, proof in source["bypasses"].items())
            and len(json.dumps(source)) <= MAX_BYTES)


def checked_passes(value: Any) -> dict[str, Any] | None:
    """Return the verified projection of one untrusted report section, or None."""
    if not isinstance(value, dict):
        return None
    if value in ({"not_checked": ["invalid_passes"]}, {"not_checked": ["capture_limit"]}):
        return value
    try:
        if (not isinstance(value["targets"], list) or len(value["targets"]) > TARGETS
                or not isinstance(value["not_checked"], list) or len(value["not_checked"]) > 24):
            return None
        source = {**value, "not_checked": [reason for reason in value["not_checked"]
                                           if reason in ("capture_limit", "ambiguous_boundary")], "targets": []}
        for target in value["targets"]:
            if not isinstance(target["calls"], list) or len(target["calls"]) > FORWARDS * TRIPS * TRIPS:
                return None
            raw = {k: target[k] for k in ("name", "kind", "experts", "top_k") if k in target}
            raw["calls"] = [{k: v for k, v in call.items() if k != "pass"}
                            for call in target["calls"] if call.get("reason") != "unobserved"]
            source["targets"].append(raw)
        expected = pass_diagnostics({"passes": source})
        if json.dumps(expected, sort_keys=True) == json.dumps(value, sort_keys=True, allow_nan=False):
            return expected
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return None
    return None
