"""Read bounded parameter observations independently of the row carrying them."""

from __future__ import annotations

import math
from typing import NamedTuple

from .identity import is_scalar_record
from .measurements import read_measurements

_EPSILON = {16: 2.**-10, 17: 2.**-7, 32: 2.**-23, 64: 2.**-52}
_QUANTUM = {16: 2.**-24, 17: 2.**-133, 32: 2.**-149, 64: 2.**-1074}
# Multiplying by 2**64 keeps even a single minimum double among 4096 positions normal.
_SHIFT = 64
_SCALED = {"scaled_pre_l2", "scaled_post_l2", "scaled_displacement_rms"}
_ID = {"observed_step", "group", "revision", "shard", "dtype", "count", "size", "trainable"}
_OWNER = {"optimizer", "group_id"}
_GRAD = {"grad_l2", "grad_unavailable", "pre_clip", "scale"}
_COMPARED = {"compared", "changed"}
_MOMENTS = {"first_rms", "second_rms", "bias1", "bias2", "state_step", "moment_dtype"}
_PARAMETER = _SCALED | _GRAD | _COMPARED | _MOMENTS | {
    "positions_id", "moment_supported", "replay", "pre_l2", "post_l2", "displacement_rms", "predicted_rms", "applied",
}
_BOUNDARY = _ID | _OWNER | {"mb", "pre_clip", "decomposed", "scale", "positions_id", "reduction_id"}
_INCREMENT = _BOUNDARY | {"increment_mean", "increment_rms"}
_FLAGS = {"grad_unavailable", "moment_supported", "replay", "applied", "trainable", "decomposed", "pre_clip"}
_REAL = _SCALED | {"first_rms", "second_rms", "bias1", "bias2", "grad_l2", "scale", "increment_rms",
         "pre_l2", "post_l2", "displacement_rms", "predicted_rms"}


def _require(valid):
    if not valid:
        raise ValueError


def _index(value):
    return type(value) is int and 0 <= value < 2**63


def _fields(facts, allowed):
    _require(type(facts) is dict and len(facts) <= len(allowed))
    checked = {}
    for key, value in facts.items():
        _require(type(key) is str and len(key) <= 32 and key in allowed)
        if key in _FLAGS:
            _require(type(value) is bool)
        elif key == "increment_mean":
            _require(type(value) in (int, float) and math.isfinite(value))
        elif key in _REAL:
            _require(_index(value) or type(value) is float and math.isfinite(value) and value >= 0)
        else:
            _require(_index(value))
        checked[key] = value
    return checked


def _aliases(values):
    _require(type(values) is list)
    ids = values[:32]
    _require(0 < len(ids) <= 31 and all(map(_index, ids)) and len(set(ids)) == len(ids))
    return tuple(sorted(ids))


def _support(data):
    _require(_ID <= data.keys() and data["dtype"] in _EPSILON)
    _require(0 < data["count"] <= min(data["size"], 4096))


def _increment(facts):
    data = _fields(facts, _INCREMENT)
    _support(data)
    _require(data.keys() == _INCREMENT and data["mb"] > 0)
    _require(data["pre_clip"] and data["decomposed"] and data["trainable"] and data["scale"] > 0)
    mean, rms = abs(data["increment_mean"]), data["increment_rms"]
    if data["count"] == 1 or mean > rms:
        _require(math.isclose(mean, rms, rel_tol=_EPSILON[data["dtype"]]))
    return data


def _check_displacement(data):
    _require(data.get("applied") and "pre_l2" in data)
    rms = data["displacement_rms"]
    if "changed" in data:
        _require(bool(data["changed"]) == bool(rms))
    if "post_l2" not in data:
        return
    before, after = data["pre_l2"], data["post_l2"]
    if not rms:
        _require(before == after)
        return
    _require(before or after)
    dtype = 64 if data.get("replay") else data["dtype"]
    epsilon = _EPSILON[dtype]
    if data["count"] == 1:
        # Negation and movement to or from zero are exact at every precision.
        if before == after or not (before and after):
            _require(rms == before + after)
        else:
            _require(math.isclose(rms, abs(before - after), rel_tol=epsilon)
                     or math.isclose(rms, before + after, rel_tol=epsilon))
        return
    root = math.sqrt(data["count"])
    if (not before or not after) and data.get("changed") == 1:
        # One nonzero coordinate: only the RMS can be rounded to a subnormal.
        value = before or after
        if not math.isclose(rms, value / root, rel_tol=2 * epsilon):
            quantum = _QUANTUM[dtype]
            _require(value / root < _minimum_normal(dtype) and rms == round((value / quantum) / root) * quantum)
        return
    # Compare triangle bounds in common units, allowing for rounded norms.
    unit = max(before, after, rms)
    low = abs(before - after) / unit
    high = before / unit + after / unit
    distance = rms / unit * root
    # Allow independent rounding of the summaries, never an absolute
    # subnormal error magnified by the population. Replay reduces in double.
    rounding = epsilon * (high + distance) + math.ulp(distance) + math.ulp(high)
    if not before or not after:
        gap = min(abs(distance - low), abs(distance - high))
    else:
        gap = max(low - distance, distance - high)
    if gap <= rounding:
        return

    # A rounded subnormal may explain the gap, but cannot prove a ratio.
    def spacing(value):
        quantum = _QUANTUM[dtype]
        if value and value % quantum == 0:
            return quantum / unit
        return math.ulp(value) / unit if value else 0.

    _require(gap <= rounding + (spacing(before) + spacing(after) + spacing(rms) * root) / 2)


def _minimum_normal(dtype):
    return _QUANTUM[dtype] / _EPSILON[dtype]


def _needs_scaled(data):
    """A rounded multi-position summary alone need not establish the ratio."""
    rms = data.get("displacement_rms")
    floor = _minimum_normal(data["dtype"])
    return data["count"] > 1 and rms != 0 and (0 < data["pre_l2"] < floor or rms is None or rms < floor)


def _square_units(norm, quantum, count=1):
    """Resolve squared storage units only when adjacent integers are distinguishable."""
    units = norm / quantum
    square = units * units * count
    uncertainty = 4 * math.ulp(square)
    if uncertainty >= 0.5:
        return None
    integer = round(square)
    _require(abs(integer - square) <= uncertainty)
    return integer


def _check_scaled_support(data, before, after, rms):
    quantum = math.ldexp(_QUANTUM[data["dtype"]], _SHIFT)
    changed = data["changed"]
    left = _square_units(before, quantum)
    right = _square_units(after, quantum)
    delta = _square_units(rms, quantum, data["count"])
    _require((not before or left != 0) and (not after or right != 0))
    if delta is not None:
        _require(delta >= changed)
        if changed == 1:
            _require(math.isqrt(delta) ** 2 == delta)
    if left is None or right is None:
        return
    _require(left + right >= changed)
    if delta is not None:
        # The inner product is integral. With one changed coordinate,
        # left - right - delta is twice its old or new value times the change.
        dot, remainder = divmod(left + right - delta, 2)
        _require(not remainder and dot * dot <= left * right)
        if changed == 1:
            _require((left - right - delta) % (2 * math.isqrt(delta)) == 0)


def _ratio_operands(data):
    before = data["pre_l2"]
    rms = data.get("displacement_rms")
    if not _SCALED.intersection(data):
        _check_displacement(data)
        return None if _needs_scaled(data) else (before, rms)

    _require(_needs_scaled(data) and data["replay"] and data["changed"] > 0)
    reference, post, delta = data["scaled_pre_l2"], data["scaled_post_l2"], data["scaled_displacement_rms"]
    _require(math.ldexp(reference, -_SHIFT) == before and math.ldexp(post, -_SHIFT) == data["post_l2"])
    _require((math.ldexp(delta, -_SHIFT) or None) == rms)
    _check_scaled_support(data, reference, post, delta)
    _check_displacement(dict(data, pre_l2=reference, post_l2=post, displacement_rms=delta))
    return reference, delta


def _relative(data, reference, displacement):
    if reference:
        delta, d = math.frexp(displacement)
        pre, p = math.frexp(reference)
        try:
            ratio = math.ldexp(delta * math.sqrt(data["count"]) / pre, d - p)
            if ratio or not delta:
                data["relative_displacement"] = ratio
        except OverflowError:
            pass


def _parameter(facts, *, reading=False):
    data = _fields(facts, _ID | _OWNER | _PARAMETER)
    _support(data)
    if data["count"] < data["size"]:
        _require("positions_id" in data)
    if data.keys() & (_OWNER | {"applied", "predicted_rms"}):
        _require(_OWNER <= data.keys())
    if data.keys() & _MOMENTS:
        _require(_MOMENTS | _OWNER <= data.keys() and data.get("moment_supported", True))
        _require(data["state_step"] > 0 and data["moment_dtype"] in _EPSILON)
        _require(0 < data["bias1"] <= 1 and 0 < data["bias2"] <= 1)
    if data.keys() & _GRAD:
        _require({"pre_clip", "scale"} <= data.keys() and data["scale"] > 0)
        _require(("grad_l2" in data) != data.get("grad_unavailable", False))
    if data.keys() & _COMPARED:
        _require(_COMPARED <= data.keys() and data["changed"] <= data["compared"] == data["count"])
        if not data["changed"] and "pre_l2" in data and "post_l2" in data:
            _require(data["pre_l2"] == data["post_l2"])
        if data["changed"]:
            _require(data.get("pre_l2") != 0 or data.get("post_l2") != 0)
    if "displacement_rms" in data or _SCALED.intersection(data):
        operands = _ratio_operands(data)
        if reading and operands is not None:
            _relative(data, *operands)
    return data


class OptimizerEvidence(NamedTuple):
    """Each observation describes local support. Empty collections contain no samples."""

    parameters: tuple[dict, ...]
    increments: tuple[dict, ...]
    omissions: tuple[str, ...]
    overflow: int


def _distinct(items, missing):
    owners, disputed = {}, set()
    for index, item in enumerate(items):
        key = item["observed_step"], item["group"], item["shard"], item.get("mb")
        for alias in (item["entity"], *item["aliases"]):
            previous = owners.setdefault((*key, alias), index)
            if previous != index:
                disputed.add(index)
                if items[previous] != item:
                    disputed.add(previous)
                    if "conflict" not in missing:
                        missing.append("conflict")
    return tuple(item for i, item in enumerate(items) if i not in disputed)


def read_optimizer_inputs(record: dict) -> OptimizerEvidence:
    """Use the run, rank and attempt of this row and the actual observed_step in each item."""
    if is_scalar_record(record):
        return OptimizerEvidence((), (), (), 0)
    block = read_measurements(record)
    missing = [o["reason"] for o in block.omissions if o.get("source", "optimizer") == "optimizer"]
    if block.state == "unreadable" and not missing:
        missing.append("unreadable")
    parameters, increments = [], []
    for entry in block.entries:
        if entry["source"] != "optimizer":
            continue
        try:
            _require(entry.keys() == {"name", "source", "entity", "kind", "version", "value"})
            _require(entry["kind"] == "calls" and entry["name"] in ("parameter", "increment"))
            head, *rows = entry["value"]
            aliases = _aliases([_fields(row, {"alias_id"})["alias_id"] for row in rows])
            item = _increment(head) if entry["name"] == "increment" else _parameter(head, reading=True)
            item.update(entity=entry["entity"], aliases=aliases, sampled=item["count"] < item["size"])
            if entry["name"] == "increment":
                increments.append(item)
                continue
            if "state_step" in item:
                item["moment_status"] = "observed"
            else:
                item["moment_status"] = "unsupported" if item.get("moment_supported") is False else "unavailable"
            parameters.append(item)
        except (KeyError, TypeError, ValueError):
            missing.append("unreadable")
    return OptimizerEvidence(_distinct(parameters, missing), _distinct(increments, missing),
                             tuple(missing), block.overflow)
