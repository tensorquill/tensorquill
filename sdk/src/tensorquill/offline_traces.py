"""Read explicitly supplied, sanitized trace summaries without starting a profiler or a replay.

Each source describes one complete selection, including the ranks without data.
Long counters and times in the normalized file are canonical unsigned decimal text.
As in tensorquill.offline, a match establishes identity, never authenticity.

One window covers one rank, attempt, step and cycle, one version and backend,
and one device. Times are decimal strings in s, ms, us or ns. Supply a joint
half-open interval on one clock, and assign equal clock IDs only to aligned
streams. Keep CPU spans, accelerator kernels, compiler diagnostics and logical
collective payloads in separate windows. Never substitute sampled activity for
traced kernels. Supply explicit null endpoints and unavailable channels.

Replay uses run-local numeric identifiers for the operands and fixed sample
positions. The modes ID covers every module's training flag. A cast supplies
grouped transitions to exponent or special-value categories. A rounding
summary carries aggregate counts and the minimum and maximum directional
spacing for direct nonzero updates. Comparison rows use supplied tolerances
except for exact integer buffers. The first differing block is identified by
layer, independently of the first different row's order. Operation order is
zero-based and finite input means all operands were observed and finite.
"""

from __future__ import annotations

import json
import math
import re
import struct
from bisect import bisect_right
from collections import Counter
from datetime import datetime
from fractions import Fraction

from . import evidence_report as _ev_report
from . import offline as _local
from .offline import _int, _keys, _long, _objects, _rank, _ranks, _require


def _union(intervals):
    total = right = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(right, start))
        right = max(right, end)
    return total


_TICKS_PER_SECOND = {"ns": 10**9, "us": 10**6, "ms": 1000, "s": 1}
_FIELDS = ("kind rank attempt step cycle backend version device device_index unit clock "
           "start end state omitted data")
_SAFE = 2**53 - 1


def _shape(shape):
    _require(type(shape) is list and len(shape) <= 16)
    return _int(math.prod(_int(n, _SAFE) for n in shape), _SAFE)


_DIAGNOSTICS = {
    "recompile": ("guard", "shape", "dtype", "mode", "other"),
    "graph_break": ("unsupported", "control_flow", "explicit", "other"),
    "fallback": ("backend_decision",),
}


def _compiler(window, lo, hi, gaps):
    data = window["data"]
    _keys(data, "spans recompile graph_break fallback")
    result = {}
    count = 0
    for diagnostic, reasons in _DIAGNOSTICS.items():
        rows = data[diagnostic]
        if rows is None:
            result[diagnostic] = None
            continue
        count += len(_objects(rows))
        result[diagnostic] = 0
        for row in rows:
            _keys(row, "at reason shape")
            _require(row["reason"] in reasons)
            if row["shape"] is not None:
                _shape(row["shape"])
            if lo <= _long(row["at"]) < hi:
                result[diagnostic] += 1
    if data["spans"] is None:
        result["compile_ms"] = result["compile_work_ms"] = None
    else:
        count += len(_objects(data["spans"]))
        times = _timings(window, data["spans"], lo, hi, gaps)
        result.update(compile_ms=times["elapsed_ms"], compile_work_ms=times["work_ms"])
    _require(count <= 256)
    return dict(result, gaps=sorted(gaps))


def _traffic(data, gaps):
    _keys(data, "input output")
    result = {}
    for direction, item in data.items():
        size = None
        if item is not None:
            _keys(item, "elements width")
            _require(_int(item["width"]) in (1, 2, 4, 8, 16))
            size = _local._decimal(_long(item["elements"]) * item["width"])
        result[f"logical_{direction}_bytes"] = size
    return dict(result, gaps=sorted(gaps))


_EXPONENTS = {"float16": (-24, -14, 15), "bfloat16": (-133, -126, 127),
              "float32": (-149, -126, 127), "float64": (-1074, -1022, 1023)}


def _context(ctx):
    _keys(ctx, "inputs rng weights mode modes version positions mask shape sampled dtype stage layer")
    for key in ("inputs", "rng", "weights", "modes", "positions", "mask", "layer"):
        _int(ctx[key], _SAFE)
    _require(ctx["mode"] in ("train", "eval") and ctx["dtype"] in _EXPONENTS)
    _require(ctx["stage"] in ("activation", "gradient_before_clip", "gradient_after_clip",
                              "logits", "supervised_loss", "parameter", "output", "update", "loss"))
    _require(_int(ctx["sampled"], 4096) <= _shape(ctx["shape"]))
    _tool_version(ctx["version"])


def _paired(data, gaps, *, cast=False):
    reference = data["reference"]
    if reference is None:
        gaps.add("unpaired")
        return False
    _context(reference)
    current = data["context"]
    if cast:
        reference = dict(reference, dtype=current["dtype"])
    _require(current == reference)
    return True


def _conversion(source, destination, before, after, clipped):
    """Check whether the source category can reach the target on a nearest-even cast.

    At the upper edge, only a finer source spacing can round up into the
    next bin or infinity. Finite clipping can lower the magnitude first.
    """
    if before not in ("normal", "subnormal"):
        _require(before in ("zero", "nan", "+inf", "-inf") and after == before and not clipped)
        return
    src_low, src_normal, src_high = _EXPONENTS[source]
    dst_low, dst_normal, dst_high = _EXPONENTS[destination]
    low, high = (src_low, src_normal - 1) if before == "subnormal" else (src_normal, src_high)
    src_spacing = max(src_low, high - (src_normal - src_low))
    dst_spacing = max(dst_low, high - (dst_normal - dst_low))
    ceiling = high + int(src_spacing < dst_spacing)
    if type(after) is int:
        _require(after <= ceiling and (clipped or low <= after))
    elif after == "zero":
        _require(not clipped and low < dst_low)
    else:
        _require(not clipped and after in ("+inf", "-inf") and ceiling > dst_high)


def _cast(data, gaps):
    """Count supplied conversion pairs by output category or floor(log2(abs(output)))."""
    _keys(data, "context reference edges counts")
    paired = _paired(data, gaps, cast=True)
    ctx = data["context"]
    low, normal, high = _EXPONENTS[ctx["dtype"]]
    edges = data["edges"]
    _require(type(edges) is list and 2 <= len(edges) <= 129)
    _require(all(type(e) is int and -1074 <= e <= 1024 for e in edges))
    _require(all(left < right for left, right in zip(edges, edges[1:])))
    bins = [0] * (len(edges) - 1)
    special = {"zero": 0, "nan": 0, "+inf": 0, "-inf": 0}
    total = under = over = subnormal = zeroed = overflow = clipped = 0
    for row in _objects(data["counts"]):
        _keys(row, "before after count clipped")
        before, after = row["before"], row["after"]
        count = _int(row["count"], 4096)
        _require(count and type(row["clipped"]) is bool)
        total += count
        if paired:
            _conversion(data["reference"]["dtype"], ctx["dtype"], before, after, row["clipped"])
        else:
            _require(before is None and not row["clipped"])
        if type(after) is int:
            _require(low <= after <= high)
            if after < normal:
                subnormal += count
            if after < edges[0]:
                under += count
            elif after > edges[-1]:
                over += count
            else:
                bins[min(bisect_right(edges, after) - 1, len(bins) - 1)] += count
        else:
            _require(after in special)
            special[after] += count
        if row["clipped"]:
            clipped += count
        if before in ("normal", "subnormal") and after == "zero":
            zeroed += count
        if before in ("normal", "subnormal") and after in ("+inf", "-inf"):
            overflow += count
    _require(total == ctx["sampled"])
    return dict(zero=special["zero"], nan=special["nan"], positive_inf=special["+inf"],
                negative_inf=special["-inf"], subnormal=subnormal, bins=bins, under=under, over=over,
                zeroed=zeroed if paired else None, overflow=overflow if paired else None,
                clipped=clipped if paired else None, paired=total if paired else None, gaps=sorted(gaps))


def _ordered(rows, omitted):
    _require(len(_objects(rows)) <= 256)
    previous = -1
    for row in sorted(rows, key=lambda item: _int(item["order"], _SAFE)):
        _require(previous < row["order"] < len(rows) + omitted)
        previous = row["order"]
        yield row


def _magnitude(value):
    _require(type(value) is float and math.isfinite(value) and value >= 0 or type(value) is int and 0 <= value <= _SAFE)
    return value


def _boundary(stop, before):
    """Find the first index outside a monotone prefix."""
    lo, hi = 0, stop
    while lo < hi:
        mid = (lo + hi) // 2
        if before(mid):
            lo = mid + 1
        else:
            hi = mid
    return lo


def _error_cell(error, units):
    """Integer differences that round to this positive FP64 error, in units per one."""
    value = Fraction(error)
    left = (value + Fraction(math.nextafter(error, 0.0))) * units / 2
    right = (value + Fraction(math.nextafter(error, math.inf))) * units / 2
    if int(error / math.ulp(error)) % 2:
        return math.floor(left) + 1, math.ceil(right) - 1
    return math.ceil(left), math.floor(right)


def _bands(lo, hi, precision):
    """Representable operand ranges of constant spacing, in integer units."""
    if lo < 0:
        for a, b, step in _bands(max(0, -hi), -lo, precision):
            yield -b, -a, step
        lo = 0
    while lo <= hi:
        step = 1 << max(0, lo.bit_length() - precision)
        end = min(hi, (step << precision) - 1)
        first, last = -(-lo // step) * step, end // step * step
        if first <= last:
            yield first, last, step
        lo = end + 1


def _difference(x, y, low, high):
    """Can x - y lie in [low, high]? The coarser grid is nested in the finer."""
    if x[2] < y[2]:
        return _difference(y, x, -high, -low)
    a, b, coarse = x
    u, v, fine = y
    left, right = -(-low // fine) * fine, high // fine * fine
    return left <= right and -(-max(a, u + left) // coarse) <= min(b, v + right) // coarse


def _operands(lower, upper, minimum, maximum, cell, precision):
    """Check both signs of a difference, bounding work by exponent ranges."""
    a, b = cell
    if a > b:
        return False
    for x in _bands(lower, upper, precision):
        for low, high in ((a, b), (-b, -a)):
            for y in _bands(max(minimum, x[0] - high), min(maximum, x[1] - low), precision):
                if _difference(x, y, low, high):
                    return True
    return False


def _float_errors(error, relative, outside, atol, rtol):
    """Check the producer's absolute and clamped relative peaks, computed in FP64."""
    floor = 1e-12
    maximum = float.fromhex("0x1.fffffep127")
    _require(error <= 2 * maximum and error / maximum <= relative <= error / floor)
    if not error:
        _require(not outside)
        return

    minimum = 2.0**-149
    _require(error >= minimum)

    def reference(bits):
        return struct.unpack(">f", bits.to_bytes(4, "big"))[0]

    def boundary(before):
        return _boundary(0x7f800000, lambda i: before(reference(i)))

    lo = boundary(lambda x: error / max(x, floor) > relative or (not outside and error > atol + rtol * x))
    hi = boundary(lambda x: error / max(x, floor) >= relative and (not outside or error > atol + rtol * x)) - 1
    _require(lo <= hi)
    units = 1 << 149
    bound = int(maximum * units)
    _require(_operands(int(reference(lo) * units), int(reference(hi) * units), -bound, bound,
                       _error_cell(error, units), 24))


def _integer_ranges(error, relative, outside):
    """Return the signed and unsigned 64-bit ranges supporting this pair."""
    limit = 1 << 64
    _require(error.is_integer() and error <= limit and bool(outside) == bool(error))
    if not outside:
        return {"signed", "unsigned"}

    def ratio(i):
        return error / max(float(i), 1e-12)

    lo = _boundary(limit, lambda i: ratio(i) > relative)
    hi = _boundary(limit, lambda i: ratio(i) >= relative) - 1
    _require(lo <= hi)
    cell = _error_cell(error, 1)
    ranges = set()
    if cell[0] <= max(hi, limit - 1 - lo):
        ranges.add("unsigned")
    bound = 1 << 63
    if lo <= bound:
        # Same-sign operands are subtracted as integers. Opposite signs
        # use FP64 operands, including signed endpoints rounded to 2**63.
        same = max(min(hi, bound - 1), bound - max(lo, 1))
        if cell[0] <= same or _operands(int(float(lo)), min(bound, int(float(hi))), -bound, 0, cell, 53):
            ranges.add("signed")
    return ranges


def _error_pair(absolute, relative, different):
    error, ratio = _magnitude(absolute), _magnitude(relative)
    _require((error == 0) == (ratio == 0) and (not different or error > 0))
    return error, ratio, different


def _error_peaks(row):
    """Validate class populations and joint extrema before interpreting their arithmetic."""
    n = _int(row["elements"], _SAFE)
    outside = _int(row["outside"], n)
    _require(n > 0 and ("peaks" in row) == (n > 1))
    if n == 1:
        return [_error_pair(row["max_abs"], row["max_rel"], bool(outside))]

    peaks = row["peaks"]
    _keys(peaks, "inside outside")
    result = []
    for name, count in (("inside", n - outside), ("outside", outside)):
        group = peaks[name]
        _keys(group, "count pairs")
        pairs = group["pairs"]
        _require(_int(group["count"], n) == count and type(pairs) is list)
        _require(bool(pairs) == bool(count) and len(pairs) <= min(count, 2))
        for pair in pairs:
            _require(type(pair) is list and len(pair) == 2)
            result.append(_error_pair(pair[0], pair[1], name == "outside"))
        if len(pairs) == 2:
            (a, b), (c, d) = pairs
            _require((a > c and b < d) or (a < c and b > d))
    _require(max(p[0] for p in result) == _magnitude(row["max_abs"])
             and max(p[1] for p in result) == _magnitude(row["max_rel"]))
    return result


def _comparison(data, gaps, omitted):
    _keys(data, "context reference atol rtol comparisons")
    _require(data["context"]["dtype"] == "float32")
    paired = _paired(data, gaps)
    atol = _magnitude(data["atol"])
    rtol = _magnitude(data["rtol"])
    first_block = first_row = None
    compared = 0
    for row in _ordered(data["comparisons"], omitted):
        _keys(row, "order kind layer shape elements max_abs max_rel outside reason"
              + (" peaks" if row["reason"] is None and row["elements"] != 1 else ""))
        _require(row["kind"] in ("block", "output", "loss", "gradient", "update", "buffer", "integer_buffer"))
        _int(row["layer"], _SAFE)
        if row["reason"] is not None:
            _require(row["reason"] in ("unavailable", "shape_mismatch", "nonfinite", "missing_block",
                                       "repeated_block", "block_order", "missing_output", "unsupported_output",
                                       "limit_exceeded", "missing_gradient", "unsupported_device",
                                       "unsupported_precision", "unsupported_model", "missing_reference"))
            gaps.add(row["reason"])
            if row["shape"] is not None:
                _shape(row["shape"])
            _require(all(row[k] is None for k in ("elements", "max_abs", "max_rel", "outside")))
            continue
        _require(paired and data["context"]["sampled"] and 0 < _int(row["elements"], _SAFE) == _shape(row["shape"]))
        ranges = {"signed", "unsigned"}
        for error, relative, different in _error_peaks(row):
            if row["kind"] == "integer_buffer":
                ranges &= _integer_ranges(float(error), float(relative), different)
                _require(ranges)
            else:
                _float_errors(float(error), float(relative), different, float(atol), float(rtol))
        outside = row["outside"]
        if outside and first_row is None:
            first_row = row["order"]
        if outside and row["kind"] == "block" and first_block is None:
            first_block = row["layer"]
        compared += 1
    return dict(first_difference=first_block, first_different_row=first_row, compared=compared, gaps=sorted(gaps))


def _application(data, measured):
    """One update has one application state, arithmetic mode and rate."""
    counts = data["counts"]
    applied, zero, mode = data["applied"], data["zero_lr"], data["rounding"]
    _require(type(zero) is bool and (applied is None or type(applied) is bool))
    _require(mode in (None, "unsupported", "nearest_even"))
    _require(counts["skipped"] == (measured if applied is False else 0))
    if zero:
        _require(counts["zero_lr"] + counts["untouched"] + counts["skipped"] == measured)
    else:
        _require(not counts["zero_lr"])

    allowed = {"nonfinite"}
    if data["master_policy"] == "fp32_master":
        allowed.add("master_mismatch")
    if applied is None:
        _require(not measured)
        allowed = {"unknown_application"}
    elif not applied:
        allowed.add("inconsistent_application")
    elif mode != "nearest_even":
        _require(not measured)
        allowed.add("unknown_rounding" if mode is None else "unsupported_arithmetic")
    else:
        allowed.update(("no_finite_spacing", "inconsistent_intent", "cast_mismatch"))
        if not zero:
            allowed.add("fp32_absorbed")
        if not measured:
            allowed.update(("invalid_mask", "missing_delta", "invalid_delta"))
    _require(data["reason"] in allowed if counts["unavailable"] else data["reason"] is None)


def _previous(data, measured, unchanged, denominator):
    """Allocate measured positions first, then the first unavailable position only."""
    same = unchanged - (measured - data["counts"]["changed"])
    different = denominator - unchanged - data["counts"]["changed"]
    _require(same >= 0 and different >= 0)
    direct = data["master_policy"] == "direct"
    if direct and data["applied"] is False:
        # Every finite unchanged direct skip would already have been measured.
        _require(not same)

    reason = data["reason"]
    if reason is None or reason == "unknown_application":
        return
    if reason == "nonfinite":
        if direct and (not data["applied"] or data["rounding"] != "nearest_even"):
            _require(denominator < data["context"]["sampled"])
    elif reason == "fp32_absorbed":
        _require(same)
    elif ((reason == "inconsistent_application" and direct)
          or (reason == "cast_mismatch" and data["zero_lr"])):
        _require(different)
    else:
        _require(same or different)


def _rounding(data, gaps):
    """Summarize fixed-position update aggregates without exporting sampled weights."""
    _keys(data, "context reference counts master_policy rounding applied zero_lr reason direct_nonzero spacing previous start")
    ctx = data["context"]
    _require(_paired(data, gaps) and ctx["dtype"] in ("bfloat16", "float16")
             and ctx["stage"] == "parameter")
    n = _int(ctx["sampled"], 1024)
    _require(n)
    counts = data["counts"]
    _keys(counts, "skipped untouched zero_lr zero_intent rounded_away changed master_only unavailable")
    _require(sum(_int(v, n) for v in counts.values()) == n)
    measured = n - counts["unavailable"]
    _application(data, measured)
    if measured < n:
        gaps.add(data["reason"])
    direct = data["direct_nonzero"]
    _keys(direct, "denominator below_spacing below_half ties rounded_away")
    master = data["master_policy"]
    _require(master in ("direct", "fp32_master"))
    _require(counts["master_only" if master == "direct" else "rounded_away"] == 0)
    support = _int(direct["denominator"], n)
    lost = _int(direct["rounded_away"], support)
    _require(lost == counts["rounded_away"])
    _require(support == (lost + counts["changed"] if master == "direct" else 0))
    half = _int(direct["below_half"], support)
    ties = _int(direct["ties"], support)
    _require(half <= lost <= half + ties <= _int(direct["below_spacing"], support))
    spacing = data["spacing"]
    if support:
        _require(type(spacing) is list and len(spacing) == 2)
        low, normal, high = _EXPONENTS[ctx["dtype"]]
        for width in spacing:
            _require(2.0**low <= _magnitude(width) <= 2.0**(high - (normal - low))
                     and math.frexp(width)[0] == 0.5)
        _require(spacing[0] <= spacing[1] and (support > 1 or spacing[0] == spacing[1]))
    else:
        _require(spacing is None)
    result = dict(rounded_away_percent=100 * lost / support if support else None, gaps=sorted(gaps))
    for name in ("start", "previous"):
        history = data[name]
        _keys(history, "unchanged denominator")
        denominator = _int(history["denominator"], n)
        unchanged = _int(history["unchanged"], denominator)
        if name == "previous":
            _previous(data, measured, unchanged, denominator)
        result[name + "_changed"] = denominator - unchanged if denominator else None
    return result


def _operations(data, lo, hi, gaps, omitted):
    _keys(data, "context operations")
    first = transition = None
    time = lo
    states = ("finite", "nonfinite", "unknown")
    for row in _ordered(data["operations"], omitted):
        _keys(row, "order operation at input output fused shape dtype")
        _require(time <= _long(row["at"]) < hi)
        time = int(row["at"])
        _int(row["operation"], _SAFE)
        _require(_shape(row["shape"]) or row["output"] != "nonfinite")
        _require(row["dtype"] in _EXPONENTS and type(row["fused"]) is bool)
        _require(row["input"] in states and row["output"] in states)
        if row["fused"]:
            gaps.add("fused")
        if "unknown" in (row["input"], row["output"]):
            gaps.add("unknown_operand")
        if first is None and row["output"] == "nonfinite":
            first = {key: row[key] for key in ("operation", "order", "at")}
            if row["input"] == "finite":
                transition = first
    return dict(first_nonfinite=first, transition=None if gaps else transition, gaps=sorted(gaps))


def _tool_version(value):
    _require(re.fullmatch(r"[0-9]{1,5}(?:\.[0-9]{1,5}){1,3}"
                          r"(?:\+(?:cpu|cu[0-9]{2,3}|rocm[0-9]{1,2}(?:\.[0-9]{1,2}){1,2}|xpu))?", value))


def _result(window):
    kind = window["kind"]
    _require(kind in ("host", "device", "compiler", "collective", "operations", "cast", "comparison", "rounding"))
    _int(window["cycle"], _SAFE)
    _int(window["clock"], _SAFE)
    _int(window["device_index"], _SAFE)
    _int(window["omitted"], _SAFE)
    backend = window["backend"]
    if kind == "comparison":
        _require(backend in ("aot_eager", "inductor") and window["device"] in ("cpu", "cuda"))
    elif kind in ("host", "device", "collective"):
        _require(backend in ("native", "eager", "aot_eager", "inductor", "nccl", "gloo"))
    else:
        _require(backend in ("native", "eager", "aot_eager", "inductor"))
    _tool_version(window["version"])
    if kind == "comparison" and window["version"].endswith(("+cpu", "+xpu")):
        _require(window["device"] == "cpu")
    _require(window["device"] in ("cpu", "cuda", "mps", "xpu", "rocm"))
    if kind in ("host", "device"):
        _require((kind == "host") == (window["device"] == "cpu"))
    _require(window["state"] in ("observed", "unavailable"))
    lo, hi = _long(window["start"]), _long(window["end"])
    _require(lo < hi)
    _require(window["unit"] in _TICKS_PER_SECOND)
    if window["state"] == "unavailable":
        _require(window["data"] == [])
        return {"gaps": ["unavailable"]}
    gaps = {"omitted"} if window["omitted"] else set()
    if kind == "collective":
        return _traffic(window["data"], gaps)
    if kind == "compiler":
        return _compiler(window, lo, hi, gaps)
    if kind in ("host", "device"):
        return _timings(window, window["data"], lo, hi, gaps)
    data = window["data"]
    _context(data["context"])
    _require(data["context"]["version"] == window["version"])
    if kind == "rounding":
        return _rounding(data, gaps)
    if kind == "comparison":
        return _comparison(data, gaps, window["omitted"])
    if kind == "cast":
        return _cast(data, gaps)
    return _operations(data, lo, hi, gaps, window["omitted"])


def _timings(window, events, lo, hi, gaps):
    def ms(ticks):
        return 1000 * ticks / _TICKS_PER_SECOND[window["unit"]]

    kind = window["kind"]
    intervals = []
    allowed = {"host": ("host", "wait"), "device": ("communication", "compute", "unknown"),
               "compiler": ("compile",)}[kind]
    classes = {activity: [] for activity in allowed}
    _require(len(_objects(events)) <= 256)
    for event in events:
        _keys(event, "stream clock activity start end shape")
        _int(event["stream"], _SAFE)
        _int(event["clock"], _SAFE)
        _require(event["activity"] in allowed)
        if event["shape"] is not None:
            _shape(event["shape"])
        a, b = (None if event[key] is None else _long(event[key]) for key in ("start", "end"))
        _require(a is None or b is None or a <= b)
        if event["clock"] != window["clock"]:
            gaps.add("clock_mismatch")
        if a is None or b is None:
            gaps.add("missing_endpoint")
        if a is None or b is None or event["clock"] != window["clock"]:
            continue
        start, end = max(lo, a), min(hi, b)
        if start < end:
            intervals.append((start, end))
            classes[event["activity"]].append((start, end))
    if classes.get("unknown"):
        gaps.add("unclassified")
    elapsed = _union(intervals)

    def observed(value):
        return value if value or not gaps else None

    result = dict(events=observed(len(intervals)), work_ms=observed(ms(sum(b - a for a, b in intervals))),
                  elapsed_ms=observed(ms(elapsed)), gaps=sorted(gaps))
    if kind == "compiler":
        return result
    if kind == "host":
        return dict(result, wait_ms=observed(ms(_union(classes["wait"]))))
    communication = _union(classes["communication"])
    compute = _union(classes["compute"])
    overlap = communication + compute - elapsed
    return dict(result, communication_work_ms=observed(ms(sum(b - a for a, b in classes["communication"]))),
                communication_ms=observed(ms(communication)), compute_ms=observed(ms(compute)),
                overlap_ms=None if gaps else ms(overlap),
                overlap_percent=100 * overlap / communication if communication and not gaps else None)


def _read(data):
    doc = _local._load(data)
    try:
        _keys(doc, "schema_version source_version source_kind generated_at_utc identity provenance "
              "scope coverage omissions payload")
        _require(_int(doc["schema_version"]) == _int(doc["source_version"]) == 1
                 and doc["source_kind"] == "traces" and doc["provenance"] == "user_supplied")
        _require(_ev_report._UTC.fullmatch(doc["generated_at_utc"]))
        datetime.fromisoformat(doc["generated_at_utc"])
        owners = _local._windows(doc["identity"])
        ranks = _ranks(doc["scope"])
        _require(ranks and ranks <= owners.keys())
        coverage = _objects(doc["coverage"])
        _require(_ranks([row["rank"] for row in coverage]) == owners.keys())
        counts = Counter()
        seen = set()
        for window in _objects(doc["payload"]):
            _keys(window, _FIELDS + " result")
            rank = _rank(window["rank"])
            _require(rank in ranks)
            owner = owners[rank]
            _require(window["attempt"] == owner["attempt"]
                     and int(owner["first_step"]) <= _long(window["step"]) <= int(owner["last_step"]))
            _local._agree(window, {"result": _result(window)}, "result")
            key = (rank, window["kind"], window["step"], window["cycle"], window["backend"],
                   window["version"], window["device"], window["device_index"])
            if type(window["data"]) is dict and "context" in window["data"]:
                ctx = window["data"]["context"]
                key += (ctx["layer"], ctx["stage"])
            _require(key not in seen)
            seen.add(key)
            counts[rank] += 1
        omitted = 0
        for row in coverage:
            _keys(row, "rank state windows")
            _require(row["state"] in ("observed", "missing", "not_configured", "read_error"))
            size = _int(row["windows"])
            _require(row["state"] == "observed" or size == 0)
            if row["rank"] in ranks:
                _require(size == counts[row["rank"]])
            else:
                omitted += size
        _keys(doc["omissions"], "windows")
        _require(_int(doc["omissions"]["windows"]) == omitted)
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid_summary") from None
    return doc


def _encode(doc):
    data = json.dumps(doc, separators=(",", ":")).encode()
    _read(data)
    return data


def export_traces(source: bytes, *, occurrence: _local.Occurrence) -> bytes:
    """Normalize one explicit version 1 trace document for local inspection.

    scope holds the original Occurrence with its ranks as RankWindow objects in
    rank order. Supply one coverage state per rank, including failed reads.
    Each windows entry has the coordinates above, observed or unavailable
    state, omitted count and data. Limit traces to 256 events per window.
    Use at most 4096 samples for a distribution and 1024 for rounding.
    Oversize, malformed or inconsistent input raises ValueError.
    """
    identity = _local._identity(occurrence)
    doc = _local._load(source)
    try:
        _keys(doc, "source_version generated_at_utc scope coverage windows")
        scope = doc["scope"]
        _keys(scope, "run_id revision ranks")
        source_ranks = tuple(_local.RankWindow(**row) for row in _objects(scope["ranks"]))
        origin = _local.Occurrence(scope["run_id"], scope["revision"], source_ranks)
        _require(_local._identity(origin) == identity)
        counts = Counter()
        for window in _objects(doc["windows"]):
            _keys(window, _FIELDS)
            window["result"] = _result(window)
            counts[_rank(window["rank"])] += 1
        coverage = _objects(doc["coverage"])
        for row in coverage:
            _keys(row, "rank state")
            row["windows"] = counts[_rank(row["rank"])]
        summary = dict(schema_version=1, source_kind="traces", source_version=doc["source_version"],
                       generated_at_utc=doc["generated_at_utc"], provenance="user_supplied",
                       identity=identity, scope=[w.rank for w in occurrence.ranks],
                       coverage=coverage, omissions={"windows": 0}, payload=doc["windows"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid_trace") from None
    return _encode(summary)


def read_traces(data: bytes, *, selected: _local.Occurrence, earlier: tuple[_local.Occurrence, ...] = ()) -> dict:
    """Inspect one summary against an independent selection and known prior occurrences.

    Only supplied same-run history can establish a historical match. Each
    result describes the retained, aligned evidence. Multi-element comparisons
    require both tolerance classes with counts and up to two pairs of actual
    absolute and relative errors at the class extrema. Durations in a window
    with gaps are observed subtotals. Overlap requires complete, classified
    device support, and a percentage also requires communication time.
    """
    doc = _read(data)
    current = _local._identity(selected)
    _require(type(earlier) is tuple and len(earlier) <= _local._MAX_ENTRIES)
    budget = _local._MAX_ENTRIES - len(selected.ranks)
    seen = {selected}
    match = "exact" if current == doc["identity"] else None
    for past in earlier:
        _require(type(past) is _local.Occurrence and type(past.ranks) is tuple and len(past.ranks) <= budget)
        budget -= len(past.ranks)
        previous = _local._identity(past)
        if previous["run"] != current["run"] or past in seen:
            raise ValueError("invalid_history")
        seen.add(past)
        if doc["identity"] == previous:
            match = "historical"
    if match is None:
        raise ValueError("no_match")
    return {**doc, "match": match}


def scope_traces(data: bytes, *, ranks: tuple[int, ...]) -> bytes:
    """Retain a subset of ranks, preserving the original coverage and window counts."""
    doc = _read(data)
    if (type(ranks) is not tuple or not 0 < len(ranks) <= len(doc["scope"])
            or any(type(rank) is not int for rank in ranks) or len(set(ranks)) != len(ranks)
            or not set(ranks) <= set(doc["scope"])):
        raise ValueError("invalid_scope")
    keep = set(ranks)
    retained = [w for w in doc["payload"] if w["rank"] in keep]
    doc["omissions"]["windows"] += len(doc["payload"]) - len(retained)
    doc.update(scope=sorted(keep), payload=retained)
    return _encode(doc)
