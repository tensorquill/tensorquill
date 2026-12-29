"""Read bounded router observations without pooling across calls or attempts."""

from __future__ import annotations

import math
from typing import NamedTuple

from .identity import is_scalar_record
from .measurements import _numeric, read_measurements

_CONFIG = {"router_id", "config_id", "expert_set", "mask_id", "experts", "top_k", "stage", "scoring"}
_FIELDS = _CONFIG | {"shard_id", "replica_id", "score_bits"}
_REQUIRED = {"observed_step", "call", "eligible"}
_COUNTERS = ("excluded", "dropped", "unassigned", "unrouted")
_META = _REQUIRED | set(_COUNTERS) | {"invalid_counters", "score_bits"}
_LOGITS = {"masked_logits", "entropy_sum", "entropy_support", "max_abs_logit", "z_loss_sum"}
_SCOPE = ("router_id", "observed_step", "call")
_MATRIX = dict(source="routing", version=1, kind="matrix", dtype="number",
               axes=["expert", "field"], population="assignments")


def _require(ok):
    if not ok:
        raise ValueError


def _count(value):
    return type(value) is int and 0 <= value < (1 << 63)


def _score_tolerance(bits):
    _require(type(bits) is int and bits in (8, 11, 24, 53))
    return {8: 2**-7, 11: 2**-10, 24: 1e-6, 53: 1e-12}[bits]


def _mass_units(mass, bits):
    """Range of whole normalized rows represented by the rounded score total."""
    tolerance = _score_tolerance(bits)
    return math.ceil(mass / (1 + tolerance)), math.floor(mass / (1 - tolerance))


def _loss(total, support, reduction):
    _require(_numeric(total) and _numeric(support) and support >= 0)
    _require(reduction == 2 or _count(support))
    _require(support or total == 0)


def _owner(dims, kind):
    number = dims.pop(f"{kind}_id")
    reduction = dims.pop(f"{kind}_reduction")
    _require(_count(number) and type(reduction) is int and reduction in (0, 1, 2))
    return dict(router_id=dims["router_id"], loss_id=number, reduction=reduction)


def _scope(entry):
    """Check the observation identity independently of its measured values."""
    dims, meta = entry["dimensions"], entry["metadata"]
    _require(entry["kind"] == "matrix" and not ({"observed_step", "call"} & dims.keys()))
    _require("router_id" not in meta)
    scope = (dims["router_id"], meta["observed_step"], meta["call"])
    _require(all(map(_count, scope)))
    _require(entry["name"] in ("assignments", f"assignments/{scope[0]}"))
    return scope


def _decode(entry):
    _require(entry.keys() == _MATRIX.keys() | {"name", "dimensions", "metadata", "shape", "mask", "value"})
    _require(all(entry[key] == value for key, value in _MATRIX.items()))
    dims, meta = entry["dimensions"].copy(), entry["metadata"].copy()
    losses = _owner(dims, "loss") if "loss_id" in dims else None
    auxiliary = _owner(dims, "auxiliary") if "auxiliary_id" in dims else None
    if auxiliary:
        total, support = meta.pop("auxiliary_sum"), meta.pop("auxiliary_support")
        _loss(total, support, auxiliary["reduction"])
        auxiliary.update(sum=total, support=support)
    logits = {key: meta.pop(key) for key in sorted(_LOGITS) if key in meta}
    scored = dims.pop("has_scores", 0)
    _require(type(scored) is int and scored in (0, 1))
    marked = dims.pop("has_exclusions", 0)
    _require(type(marked) is int and marked in (0, 1))
    _require(_CONFIG <= dims.keys() <= _CONFIG | {"shard_id", "replica_id"})
    _require(_REQUIRED <= meta.keys() <= _META and all(map(_count, meta.values())))
    _require(all(map(_count, dims.values())))
    n, k, eligible = dims["experts"], dims["top_k"], meta["eligible"]
    _require(1 <= k <= n <= 4096 and dims["scoring"] in (0, 1) and dims["stage"] in (0, 1))
    width = 1 + marked + scored + 2 * bool(losses)
    _require(entry["shape"] == [n, width])
    counts = entry["value"][::width]
    excluded = entry["value"][1::width] if marked else [0] * n
    _require(all(type(x) is int and x in (0, 1) for x in excluded))
    segment = dict(dims, **meta, counts=counts, excluded_experts=list(map(bool, excluded)))
    if logits:
        support = logits["entropy_support"]
        _require(_count(support) and support <= eligible)
        _require(all(_numeric(x) and x >= 0 for x in logits.values()))
        population = n - sum(excluded)
        visible = support * population
        if "masked_logits" in logits:
            masked = logits["masked_logits"]
            _require(_count(masked))
            visible = eligible * population - masked
            _require(support <= visible <= support * population)
        if support:
            visible_per_row, extra = divmod(visible, support)
            _require(visible_per_row >= 1)
            bound = (support - extra) * math.log(visible_per_row) + extra * math.log(visible_per_row + 1)
            _require(logits["entropy_sum"] <= bound * (1 + 1e-6))
            _require("max_abs_logit" in logits)
            _require(not dims["scoring"] or "z_loss_sum" not in logits)
        else:
            _require(logits.keys() == {"entropy_support", "masked_logits"})
        segment.update(logits)
    _require(scored or "score_bits" not in meta)
    if scored:
        segment.setdefault("score_bits", 24)
        scores = entry["value"][1 + marked::width]
        for count, score in zip(counts, scores):
            if score is not None:
                _require(_count(count) and _numeric(score) and 0 <= score <= count)
        segment["scores"] = scores
    if auxiliary:
        segment["auxiliary"] = auxiliary
    if losses:
        sums, supports = entry["value"][width - 2::width], entry["value"][width - 1::width]
        for count, omit, total, support in zip(counts, excluded, sums, supports):
            if total is None and support is None:
                continue
            _require(not omit and count is not None)
            _loss(total, support, losses["reduction"])
            _require(_count(count) and (count or not support))
        segment["losses"] = dict(losses, sums=sums, support=supports)
    invalid = segment.pop("invalid_counters", 0)
    _require(0 <= invalid < 1 << len(_COUNTERS))
    if invalid:
        bad = tuple(key for i, key in enumerate(_COUNTERS) if invalid & (1 << i))
        _require(not set(bad) & meta.keys())
        segment["invalid"] = bad

    segment["assignments"] = _assignments(segment)
    return segment


def _score_support(measured, active, bits):
    """Bound required positive rows and whole units the measured mass can cover.

    A row of mass at most U holds at most b weights above t = U / (b+1).
    To supply w in c slots an expert needs at least (w-ct)/(1-t)
    such weights. Round up separately for each expert. At w <= 1
    this is just one crossing, the first b where w > ct.
    """
    # All binary64 weights at or above 1/4096 fit exactly on this grid.
    # Widen for the final rounding of each row and repeated expert sum.
    scale = 1 << 64
    tolerance = _score_tolerance(bits)
    unit = int((1 + tolerance) * scale) + int(math.ulp(1 + tolerance) * scale / 2)
    least = int((1 - tolerance) * scale) - int(math.ulp(1 - tolerance) * scale / 2)
    lower = upper = 0
    starts = [0] * active
    repeated = []
    for count, score in measured:
        if not score:
            continue
        margin = math.ceil(math.ulp(score) * scale / 2) if type(score) is float and count > 1 else 0
        mass = max(0, int(score * scale) - margin)
        lower += mass
        upper += math.ceil(score * scale) + margin
        if not mass:
            continue
        if mass > scale:
            repeated.append((count, mass))
        else:
            first = count * unit // mass
            if first < active:
                starts[first] += 1
    rows = (lower + unit - 1) // unit
    singles = 0
    for b in range(1, active):
        # Each expert needs at most ceil(w). Stop once even that fits.
        # Only experts above unit mass recur, keeping total work linear.
        if b * rows >= lower // scale + len(measured):
            break
        singles += starts[b]
        forced = singles
        room = (b + 1) * scale - unit
        for count, mass in repeated:
            excess = (b + 1) * mass - count * unit
            if excess > 0:
                forced += (excess + room - 1) // room
        rows = max(rows, (forced + b - 1) // b)
    return max(rows, int(upper > 0)), upper // least


def _pair_rows(groups, bits):
    """Fewest rows for determined weights when at most two choices can share one.

    Pair the lightest and heaviest remaining groups when they fit. If
    too light or too heavy, the corresponding extreme has no partner.
    Keep repeated zero and unit weights compressed regardless of traffic.
    """
    rows = sum(count for _, count in groups)
    i, j = 0, len(groups) - 1
    while i < j:
        left, a = groups[i]
        right, b = groups[j]
        minimum, maximum = _mass_units(left + right, bits)
        if maximum < 1:
            i += 1
        elif minimum > 1:
            j -= 1
        else:
            paired = min(a, b)
            rows -= paired
            groups[i] = (left, a - paired)
            groups[j] = (right, b - paired)
            i += a == paired
            j -= b == paired
    return rows


def _assignments(segment):
    """Check the possible number of tokens with at least one retained slot.

    A token can contribute at most once per expert, at most k times overall.
    Missing counts can cover at most that many tokens per missing expert.
    """
    k, eligible = segment["top_k"], segment["eligible"]
    counts, excluded = segment["counts"], segment["excluded_experts"]
    dropped = segment.get("dropped")
    if segment["stage"] == 0:
        _require(not dropped)
        dropped = 0
    active = min(k, len(counts) - sum(excluded))
    unused = (k - active) * eligible
    unassigned = segment.get("unassigned", unused)
    _require(unassigned >= unused)
    available = k * eligible - (dropped or 0) - unassigned
    low, high = 0, eligible
    if "unrouted" in segment:
        low = high = eligible - segment["unrouted"]
    total = missing = 0
    for count, omit in zip(counts, excluded):
        if omit:
            _require(count is None)
        elif count is None:
            missing += 1
        else:
            _require(_count(count))
            total += count
            low = max(low, count)
    _require(total <= available)
    fixed = dropped is not None and "unassigned" in segment
    required = available if fixed else total
    if active:
        low = max(low, (required + active - 1) // active)
    if missing:
        low = max(low, (required - total + missing - 1) // missing)
    else:
        _require(total == required)
        high = min(high, total)
    high = min(high, available)

    if "scores" in segment:
        measured = [(count, score) for count, score in zip(counts, segment["scores"]) if score is not None]
        if active <= 1:
            _require(all(count == score for count, score in measured))
        bits = segment["score_bits"]
        minimum, maximum = _score_support(measured, active, bits)
        whole = sum(math.floor(score) for _, score in measured)
        slots = sum(count for count, _ in measured)
        known = []
        if active == 2:
            known = sorted((score / count, count) for count, score in measured
                           if count and (count == 1 or score == 0 or score == count))
            low = max(low, _pair_rows(known.copy(), bits))

        # A dropped choice can carry weight. An unassigned slot cannot.
        retained = available if missing else total
        capacity = available if dropped is None else retained + dropped
        selected = capacity if "unassigned" in segment else total + (dropped or 0)
        selected_rows = (selected + active - 1) // active if active else 0
        low = max(low, minimum)
        pools = [(capacity, slots, [pair for pair in known if pair[0] < 1])]
        if "masked_logits" in segment:
            visible = eligible * (len(counts) - sum(excluded)) - segment["masked_logits"]
            positive = sum(math.ceil(score) for _, score in measured)
            pools.append((visible, positive, [pair for pair in known if 0 < pair[0] < 1]))
            _require(selected_rows <= segment["entropy_support"])
            high = min(high, segment["entropy_support"])
            if active == 2:
                # Every appearance of an expert occupies a distinct token.
                # A fractional partner requires another visible position,
                # including an unmeasured partner needed to complete a unit.
                hidden = int(minimum > maximum)
                fractions = positive - whole + hidden
                for count, score in zip(counts, segment["scores"]):
                    if count:
                        own = hidden if score is None else score != math.floor(score)
                        _require(count + fractions - own <= visible)
        # Each row lacking a whole unit needs a second slot. One extra
        # choice can explain at most two non-unit weights. Only retained
        # slots outside that split can cover a routed row by themselves.
        for room, observed, fractional in pools:
            split = observed - whole
            extra = max(observed - maximum, minimum - whole, (split + 1) // 2, _pair_rows(fractional, bits))
            _require(selected_rows <= room - extra)
            if active > 1:
                low = max(low, (extra + active - 2) // (active - 1))
            high = min(high, room - extra, (room + retained - split) // 2)
    _require(0 <= low <= high)
    return None if missing else total


class RouterEvidence(NamedTuple):
    segments: tuple[dict, ...]
    omissions: tuple[str, ...]
    overflow: int
    refusals: tuple[dict, ...] = ()


def _gap(reason, router_id=None, observed_step=None, call=None):
    return dict(reason=reason, router_id=router_id, observed_step=observed_step, call=call)


def _refusal(item):
    name = item.get("name", "assignments")
    if name == "assignments":
        return _gap(item["reason"])
    family, *scope = name.split("/")
    if len(scope) != {"r": 3, "assignments": 1}.get(family):
        return _gap("unreadable")
    values = []
    for part in scope:
        if part == "x" and family == "r":
            values.append(None)
            continue
        if not part.isascii() or not part.isdecimal():
            return _gap("unreadable")
        value = int(part)
        if str(value) != part or not _count(value):
            return _gap("unreadable")
        values.append(value)
    return _gap(item["reason"], *values)


def read_router_inputs(record: dict) -> RouterEvidence:
    """Read one training row. Keep its run, attempt and rank with each segment.

    The observed step and call belong to the original update, independently of
    the attachment step. Each call stands alone. Exact repeats within a
    row count once. Conflicting claims for the same occurrence withhold it.
    Resolve superseded attempts and repeated occurrences across rows before
    pooling. Equal counts alone cannot establish replica or step identity.
    Score checks bound the support that the aggregate could represent.
    Passing these bounds cannot establish individual token assignments
    or a unique distribution of unreported weights.

    Empty segments mean no observation. Missing expert counts withhold
    total assignments. An absent optional counter was unrecorded unless
    listed in invalid. The refusals tuple gives each omission's known
    coordinates. A shared size or queue limit can preserve the router but
    lose the original step and call. None means unknown. Overflow counts
    unnamed omissions on the whole row.
    """
    if is_scalar_record(record):
        return RouterEvidence((), (), 0)
    block = read_measurements(record)
    gaps = [_refusal(o) for o in block.omissions if o.get("source", "routing") == "routing"]
    if block.state == "unreadable" and not gaps:
        gaps.append(_gap("unreadable"))
    segments = {}
    for entry in block.entries:
        if entry["source"] != "routing":
            continue
        scope = ()
        try:
            scope = _scope(entry)
            segment = _decode(entry)
        except (KeyError, ValueError, TypeError):
            gaps.append(_gap("unreadable", *scope))
            continue
        key = (*scope, segment["stage"], segment.get("shard_id"), segment.get("replica_id"))
        if key not in segments:
            segments[key] = segment
        elif segments[key] is not None and segments[key] != segment:
            segments[key] = None
            gaps.append(_gap("conflict", *scope))
    kept = tuple(s for s in segments.values() if s is not None)
    return RouterEvidence(kept, tuple(g["reason"] for g in gaps), block.overflow, tuple(gaps))
