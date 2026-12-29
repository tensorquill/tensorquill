"""Read bounded probe summaries independently of their training-row attachment."""

from __future__ import annotations

import math
from bisect import bisect_right
from itertools import accumulate
from typing import NamedTuple

from .identity import is_scalar_record
from .measurements import _integer, _label, _numeric, _require, read_measurements

_PAIRED = {"residual", "normalization"}
_STAGES = _PAIRED | {"head", "attention", "activation", "gradient_before_clip", "gradient_after_clip",
                     "logits", "supervised_loss"}
_DTYPES = ("float16", "bfloat16", "float32", "float64")
_DEVICES = ("cpu", "cuda", "mps")
_MODES = ("eval", "train")
_OUTCOMES = ("refused", "skipped", "incompatible")
_REASONS = ("fused", "device", "not_called", "unsupported", "unavailable", "mask", "dtype", "limit", "invalid")


class ProbeObservation(NamedTuple):
    """The observed update and order, independent of attachment.

    Reader 0 is the CPU replay with fixed endpoint sampling. For a numeric
    histogram, intervals gives bucket bounds when exact percentiles are
    unavailable. The final bin includes its right endpoint. None marks
    an unbounded tail. Exponent buckets cannot identify signed quantiles.
    """

    run_id: str
    rank: int
    attempt: int
    step: int
    order: int
    stage: str
    layer: str
    settings: dict
    summary: dict

    def comparable(self, other: ProbeObservation) -> bool:
        """Compare ranks on one update or one rank over time within a resolved attempt."""
        if self.rank == other.rank:
            aligned = self.attempt == other.attempt
        else:
            aligned = self.step == other.step and "cohort" in self.settings
        a, b = self.summary, other.summary
        return (aligned and self.run_id == other.run_id and self.order == other.order
                and self.stage == other.stage and self.layer == other.layer and self.settings == other.settings
                and a.get("distribution", {}).get("edges") == b.get("distribution", {}).get("edges")
                and _support(a) == _support(b))


def _head_positions(item):
    return item["positions"] + item["overflow_positions"] + item["nonfinite_positions"]


def _support(item):
    if "positions" in item:
        return item["calls"], _head_positions(item)
    if "rows" in item:
        return item["rows"], item["masked_rows"], item["valid_rows"], item["rich_rows"]
    return item["sampled"], item["masked"]


class ProbeOmission(NamedTuple):
    """When available, identify the requested stage and the actual occurrence."""

    status: str
    reason: str
    stage: str | None = None
    layer: str | None = None
    step: int | None = None
    order: int | None = None


class ProbeEvidence(NamedTuple):
    """Requested observations and omissions. Overflow is shared by the entire row."""

    observations: tuple[ProbeObservation, ...]
    omissions: tuple[ProbeOmission, ...]
    overflow: int


def _count(x):
    return _integer(x) and x >= 0


_COUNTS = {"finite", "nan", "posinf", "neginf"}


_MOMENTS = {"mean", "std", "abs_max", "rms"}
_QUANTILES = {"p01", "p50", "p99"}
_STATS = _MOMENTS | _QUANTILES


def _bucket(edges, value):
    """Include two tail slots. Only the final ordinary bin owns its upper edge."""
    return len(edges) - 1 if value == edges[-1] else bisect_right(edges, value)


def _percentiles(n):
    for p in (1, 50, 99):
        yield f"p{p:02}", (p * n - 1) // 100


def _cells(stats, dtype, data, powers):
    """Each count can supply observations from its signed ranges. Zeros have a separate budget."""
    n, zeros = stats["finite"], stats["zeros"]
    bits, smallest = _PRECISION[dtype]
    largest = {"float16": 15, "bfloat16": 127, "float32": 127, "float64": 1023}[dtype]
    tiny, peak = 2.**smallest, math.ldexp(2 - 2.**-bits, largest)
    support = ((-peak, -tiny), (tiny, peak))
    if zeros:
        yield zeros, ((0, 0),)
    if data is None:
        if n > zeros:
            yield n - zeros, support
        return

    edges = data["edges"]
    mass = [data["underflow"], *data["counts"], data["overflow"]]
    if not powers:
        if "p01" not in stats:
            ends = list(accumulate(mass))
            bounds = [None, *edges, None]
            stats["intervals"] = {}
            for key, rank in _percentiles(n):
                i = bisect_right(ends, rank)
                stats["intervals"][key] = (bounds[i], bounds[i + 1])
        slot = _bucket(edges, 0)
        _require(mass[slot] >= zeros)
        mass[slot] -= zeros
    for i, count in enumerate(mass):
        if not count:
            continue
        lo = edges[i - 1] if i else -math.inf
        hi = edges[i] if i < len(edges) else math.inf
        if i == len(edges):
            # Conversion of a large integer can already land strictly inside the cell.
            lo = float(lo) if float(lo) > lo else math.nextafter(lo, math.inf)
        elif i < len(edges) - 1:
            hi = float(hi) if float(hi) < hi else math.nextafter(hi, -math.inf)
        if powers:
            lo, hi = max(lo, smallest), min(hi, largest)
            _require(lo <= hi and math.ceil(lo) <= math.floor(hi))
            lower = 2.**math.ceil(lo)
            upper = peak if hi == largest else math.nextafter(2.**(math.floor(hi) + 1), 0.)
            ranges = ((-upper, -lower), (lower, upper))
        else:
            ranges = tuple((max(lo, a), min(hi, b)) for a, b in support if lo <= b and hi >= a)
            _require(ranges)
        yield count, ranges


def _can_fill(balance):
    """Capacitated Hall condition on at most five gaps (32 subsets).

    Each cell credits its count to its set of possible gaps. Each gap
    debits its demand from its singleton set. Sum over subsets: no group
    of gaps may be forced to accept more points than it has slots.
    """
    bit = 1
    while bit < len(balance):
        for subset in range(len(balance)):
            if subset & bit:
                balance[subset] += balance[subset ^ bit]
        bit <<= 1
    return max(balance) <= 0


def _within_bounds(stats, groups, tolerance):
    peak = stats["abs_max"]
    low = high = low_sq = high_sq = 0.
    for count, ranges in groups:
        lower = min(a for a, _ in ranges) / peak
        upper = max(b for _, b in ranges) / peak
        minimum = min(max(a, -b, 0.) for a, b in ranges) / peak
        low += count * lower
        high += count * upper
        low_sq += count * minimum**2
        high_sq += count * max(abs(lower), abs(upper))**2
    n = stats["finite"]
    return (low / n - tolerance <= stats["mean"] / peak <= high / n + tolerance
            and math.sqrt(low_sq / n) - tolerance <= stats["rms"] / peak <= math.sqrt(high_sq / n) + tolerance)


def _fits(stats, points, cells, tolerance):
    """Reserve exact ordered observations once. Remaining positions are gaps between those observations."""
    peak = stats.get("abs_max", math.inf)
    remaining = [count for count, _ in cells]
    gaps, exact = [], []
    start, low = 0, -peak
    for rank, value in sorted(points.items()):
        if not low <= value <= peak:
            return False
        for i, (_, ranges) in enumerate(cells):
            if remaining[i] and any(a <= value <= b for a, b in ranges):
                remaining[i] -= 1
                exact.append((1, [(value, value)]))
                break
        else:
            return False
        if rank > start:
            gaps.append((rank - start, low, value))
        start, low = rank + 1, value
    if stats["finite"] > start:
        gaps.append((stats["finite"] - start, low, peak))

    balance = [0] * (1 << len(gaps))
    by_gap = [(count, []) for count, _, _ in gaps]
    for j, (count, _, _) in enumerate(gaps):
        balance[1 << j] -= count
    by_cell = []
    for count, (_, ranges) in zip(remaining, cells):
        if not count:
            continue
        choices, usable = 0, []
        for j, (_, lo, hi) in enumerate(gaps):
            for a, b in ranges:
                if a <= hi and b >= lo:
                    part = (max(a, lo), min(b, hi))
                    choices |= 1 << j
                    usable.append(part)
                    by_gap[j][1].append(part)
        balance[choices] += count
        by_cell.append((count, usable))
    if not _can_fill(balance):
        return False
    if not stats.get("abs_max"):
        return True
    return (_within_bounds(stats, exact + by_cell, tolerance)
            and _within_bounds(stats, exact + by_gap, tolerance))


def _check_support(stats, dtype, bins, settings):
    n = stats["finite"]
    cells = list(_cells(stats, dtype, bins, settings.get("exponent", False)))
    points = {}
    if "p01" in stats:
        for key, rank in _percentiles(n):
            _require(points.setdefault(rank, stats[key]) == stats[key])
    peak = stats.get("abs_max")
    if not peak:
        _require(_fits(stats, points, cells, 0.))
        return
    tolerance = _rounding(settings["reduction"], peak, n) / peak
    for rank, value in ((0, -peak), (n - 1, peak)):
        if points.get(rank, value) == value and _fits(stats, {**points, rank: value}, cells, tolerance):
            return
    _require(False)


_PRECISION = {"float16": (10, -24), "bfloat16": (7, -133), "float32": (23, -149), "float64": (52, -1074)}


def _rounding(dtype, scale, count):
    """Allow final rounding plus per-term accumulation in float32 or wider."""
    bits, smallest = _PRECISION[dtype]
    return scale * (4 * 2.**-bits + count * 2.**-max(bits, 23)) + 4 * 2.**smallest


def _check_moments(item, dtype):
    n, peak = item["finite"], item["abs_max"]
    _require(peak >= 0 and item["std"] >= 0 and item["rms"] >= 0)
    _require((peak == 0) == (item["zeros"] == n))
    _require(n > 1 or item["std"] == 0)
    largest = max(item["std"], item["rms"], abs(item["mean"]))
    if not peak:
        _require(largest == 0)
        return
    allowance = _rounding(dtype, peak, n)
    _require(largest - peak <= allowance)
    tolerance = allowance / peak
    if item["rms"] == 0:
        _require(peak / math.sqrt(n) <= 2.**(_PRECISION[dtype][1] - 1))
    mean, std, rms = (item[k] / peak for k in ("mean", "std", "rms"))
    share = (n - item["zeros"]) / n
    _require(abs(math.hypot(mean, std) - rms) <= tolerance)
    _require(1 / math.sqrt(n) - tolerance <= rms <= math.sqrt(share) + tolerance)
    _require(abs(mean) <= rms * math.sqrt(share) + tolerance)
    _require(1 <= abs(mean) + math.sqrt(n - 1) * std + tolerance)


def _moments(item, support, settings, bins=None, *, dtype=None):
    supplied = settings["reader"] > 0
    _require(all(_count(item[k]) for k in _COUNTS) and sum(item[k] for k in _COUNTS) == support)
    n = item["finite"]
    _require(_count(item["zeros"]) and item["zeros"] <= n)
    expected = _COUNTS | {"zeros"}
    if n:
        if not supplied or _MOMENTS.intersection(item):
            expected.update(_MOMENTS)
        if not supplied or _QUANTILES.intersection(item):
            expected.update(_QUANTILES)
    _require(item.keys() == expected and all(map(_numeric, item.values())))
    if "std" in item:
        _check_moments(item, settings["reduction"])
    if n:
        _check_support(item, dtype or settings["dtype"], bins, settings)
    return dict(item, zero_fraction=item["zeros"] / n if n else None)


def _attention(value, settings):
    item = dict(value)
    _require(item.keys() <= {"head", "rows", "query_len", "key_len", "valid_rows", "rich_rows", "invalid_rows",
                             "masked_rows", "entropy", "entropy_share", "max_logit", "q_stage", "k_stage",
                             "scale", "q_rms", "k_rms", "head_dim"})
    _require(all(map(_numeric, item.values())))
    for key in ("head", "rows", "query_len", "key_len", "valid_rows", "rich_rows", "masked_rows", "invalid_rows"):
        _require(_count(item[key]))
    shape = settings["shape"]
    _require(len(shape) >= 2 and shape[-2:] == (item["query_len"], item["key_len"]))
    valid, rich = item["valid_rows"], item["rich_rows"]
    _require(item["rows"] <= min(4096, math.prod(shape[:-1])))
    _require(valid + item["masked_rows"] + item["invalid_rows"] == item["rows"] and rich <= valid)
    _require(not valid or item["key_len"] > 0)
    _require(not rich or item["key_len"] > 1)
    _require(("entropy" in item) == bool(valid) and ("entropy_share" in item) == bool(rich))
    _require(item.get("entropy_share", 0) >= 0 and item.get("entropy", 0) >= 0)
    _require(rich or not item.get("entropy"))
    if rich:
        # Each rich row's entropy equals its share times log(visible keys).
        dtype = settings["reduction"]
        share, entropy = item["entropy_share"], item["entropy"]
        limit = math.log(item["key_len"]) * rich / valid
        _require(share <= 1 + _rounding(dtype, 1., rich))
        _require(entropy <= limit + _rounding(dtype, limit, valid))
        tolerance = _rounding(dtype, entropy, valid) + limit * _rounding(dtype, share, rich)
        _require(math.log(2) * rich / valid * share - tolerance <= entropy <= limit * share + tolerance)
    _require(valid or "max_logit" not in item)
    settings["head"] = item.pop("head")
    scale = {"q_stage", "k_stage", "scale", "head_dim"}
    if scale.intersection(item) or "q_rms" in item or "k_rms" in item:
        _require(_count(item["q_stage"]) and _count(item["k_stage"]) and _count(item["head_dim"]))
        _require(item["head_dim"] > 0)
        _require(("q_rms" in item) == ("k_rms" in item) and item.get("q_rms", 0) >= 0 and item.get("k_rms", 0) >= 0)
        for key in scale:
            settings[key] = item.pop(key)
    return item


def _ratio(numerator, denominator):
    if denominator:
        ratio = numerator / denominator
        if math.isfinite(ratio) and (ratio or not numerator):
            return ratio
    return None


def _residual_ratio(before, after, support, dtype):
    if not support or before["finite"] != support or after["finite"] != support or not before["rms"]:
        return None
    if after["zeros"] == support:
        return 0.
    # Different norms can round to the same subnormal number.
    bits, smallest = _PRECISION[dtype]
    if not after["rms"] or (support > 1 and min(after["rms"], before["rms"]) < 2.**(smallest + bits)):
        return None
    return _ratio(after["rms"], before["rms"])


def _head(value, settings):
    item = dict(value)
    fields = {"vocab", "positions", "overflow_positions", "nonfinite_positions", "calls"}
    _require(all(_count(item[k]) for k in fields))
    _require(_count(item["reference"]))
    ref = settings["reference"] = _DTYPES[item.pop("reference")]
    _require(ref == "float64" and settings["dtype"] != "float64" or
             ref == "float32" and settings["dtype"] in ("float16", "bfloat16"))
    shape = settings["shape"]
    _require(shape and item["vocab"] == shape[-1] > 0 and item["calls"] > 0)
    _require(_head_positions(item) <= min(4096, math.prod(shape[:-1])))
    if item["positions"]:
        fields.update(("norm", "mean", "log_z", "gap", "reference_rms"))
    _require(item.keys() == fields and all(map(_numeric, item.values())))
    if item["positions"]:
        _require(min(item["norm"], item["gap"], item["reference_rms"]) >= 0)
        item["gap_relative"] = _ratio(item["gap"], item["reference_rms"])
    return item


def _decode(entry, record):
    stage = entry["name"]
    _require(stage in _STAGES and _label(entry["entity"]))
    if "dimensions" not in entry:
        _require(entry.keys() == {"name", "version", "kind", "source", "entity", "metadata", "value"})
        _require(entry["kind"] == "calls" and entry["metadata"].keys() == {"observed_step", "order"})
        meta = entry["metadata"]
        outcome, = entry["value"]
        _require(outcome.keys() == {"outcome", "cause"} and all(map(_count, outcome.values())))
        _require(all(map(_count, meta.values())))
        return ProbeOmission(_OUTCOMES[outcome["outcome"]], _REASONS[outcome["cause"]], stage, entry["entity"],
                             meta["observed_step"], meta["order"])
    fields = {"name", "version", "kind", "source", "entity", "metadata", "value", "dimensions", "reduction"}
    if entry["kind"] == "distribution":
        fields.add("units")
    _require(entry.keys() == fields)
    d = dict(entry["dimensions"])
    shape = tuple(d.pop(f"d{i}") for i in range(6) if f"d{i}" in d)
    _require(all(f"d{i}" in entry["dimensions"] for i in range(len(shape))))
    _require(all(map(_count, shape)) and math.prod(shape) < 2**63)
    _require(all(_integer(v) for v in d.values()))
    _require(d.keys() == {"axis", "mode", "dtype", "device", "sampling", "reader", "reader_version", "mapping", "replay"})
    _require(all(v >= 0 for k, v in d.items() if k != "axis"))
    _require((0 <= d["axis"] < len(shape) if shape else d["axis"] == -1) and d["replay"] in (0, 1))
    _require(type(entry["reduction"]) is str and entry["reduction"] in _DTYPES)
    _require(d["reader_version"] > 0 and (d["reader"] > 0 or
             (d["device"] == d["sampling"] == 0 and d["reader_version"] == d["replay"] == 1
              and entry["reduction"] == "float64")))
    settings = dict(d, shape=shape, dtype=_DTYPES[d["dtype"]], device=_DEVICES[d["device"]],
                    mode=_MODES[d["mode"]], reduction=entry["reduction"])
    meta = dict(entry["metadata"])
    step, order = meta.pop("observed_step"), meta.pop("order")
    _require(_count(step) and _count(order))
    if "cohort" in meta:
        settings["cohort"] = meta.pop("cohort")
        _require(_count(settings["cohort"]))
    for key in ("fingerprint", "mask_id"):
        settings[key] = meta.pop(key)
        _require(_count(settings[key]))
    if stage in ("attention", "head"):
        _require(d["reader"] and not meta and entry["kind"] == "calls")
        value, = entry["value"]
        meta = (_attention if stage == "attention" else _head)(value, settings)
    else:
        meta = _numeric_summary(entry, meta, settings)
    return ProbeObservation(record.get("run_id"), record.get("rank"), record.get("attempt"), step, order,
                            stage, entry["entity"], settings, meta)


def _numeric_summary(entry, meta, settings):
    stage, shape = entry["name"], settings["shape"]
    supplied = settings["reader"] > 0
    if not supplied:
        settings["mask_digest"] = meta.pop("mask_digest")
        _require(_count(settings["mask_digest"]))
    sampled, masked = meta.pop("sampled"), meta.pop("masked")
    budget = min(4096, math.prod(shape))
    _require(_count(sampled) and sampled <= budget and _count(masked) and masked <= sampled)
    _require(supplied or sampled == budget)
    support = sampled - masked
    if stage in _PAIRED:
        _require(entry["kind"] == "calls")
        before, after = entry["value"]
        dtype = meta.pop("input_dtype")
        _require(_count(dtype))
        settings["input_dtype"] = _DTYPES[dtype]
        if stage == "normalization":
            epsilon = meta.pop("epsilon")
            _require(_numeric(epsilon) and epsilon >= 0)
            settings["epsilon"] = epsilon
        _require(not meta)
        meta = {"input": _moments(before, support, settings, dtype=settings["input_dtype"]),
                "output": _moments(after, support, settings)}
        _require(all(not item["finite"] or "rms" in item for item in (before, after)))
        if stage == "residual":
            meta["rms_ratio"] = _residual_ratio(before, after, support, settings["reduction"])
    else:
        _require(entry["kind"] == "distribution" and entry["units"] in ("value", "exponent"))
        data = entry["value"]
        settings["exponent"] = entry["units"] == "exponent"
        counts = {k: data[k] for k in _COUNTS}
        if settings["exponent"]:
            _require(_count(meta["zeros"]))
            counts["finite"] += meta["zeros"]
        _require(meta.keys() <= _STATS | {"zeros"})
        checked = _moments(dict(meta, **counts), support, settings, data)
        meta.update(distribution=data, zero_fraction=checked["zero_fraction"])
        if "intervals" in checked:
            meta["intervals"] = checked["intervals"]
    meta.update(sampled=sampled, masked=masked)
    return meta


def read_probe_inputs(record: dict, *, expected=()) -> ProbeEvidence:
    """Read one resolved training row. Scalar-only rows supply no probe evidence.

    Give (observed_step, order) pairs due on this handoff to distinguish a
    missing completion from an explicit omission. A missing entry is unknown,
    including when a callback was still outstanding at close. Identical retries
    in this row count once. Conflicting results withhold the whole occurrence.
    Resolve superseded attempts and duplicate observations across rows before
    comparing. Only a shared caller-confirmed cohort can align different ranks.
    """
    block = read_measurements(record)
    missing, found, seen = [], [], {}
    if not is_scalar_record(record):
        for omission in block.omissions:
            if omission.get("source", "probe") == "probe":
                name = omission.get("name")
                missing.append(ProbeOmission("unknown", omission["reason"], name if name in _STAGES else None))
        if block.state == "unreadable" and not missing:
            missing.append(ProbeOmission("unknown", "unreadable"))
        for entry in block.entries:
            if entry["source"] != "probe":
                continue
            try:
                _require(type(record.get("run_id")) is str and record["run_id"] and "rank" in record and "attempt" in record)
                item = _decode(entry, record)
            except (ValueError, KeyError, TypeError, IndexError):
                missing.append(ProbeOmission("unknown", "unreadable"))
                continue
            key = (item.step, item.order)
            if seen.setdefault(key, item) != item:
                seen[key] = ProbeOmission("incompatible", "conflict", step=item.step, order=item.order)
    for step, order in expected:
        seen.setdefault((step, order), ProbeOmission("unknown", "missing", step=step, order=order))
    for item in seen.values():
        (found if isinstance(item, ProbeObservation) else missing).append(item)
    return ProbeEvidence(tuple(found), tuple(missing), block.overflow)
