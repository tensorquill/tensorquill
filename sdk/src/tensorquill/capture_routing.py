"""Explicit host observations for routing and supplied losses."""

from __future__ import annotations

import math
from typing import Callable

from . import evidence_routing as _ev_routing
from .capture_phases import _compiling, _from_signal_handler
from .measurements import _numeric


class _Unsupported(ValueError):
    """A device, layout, gate or size outside the host observation contract."""


def _fields(facts):
    if type(facts) is not dict or len(facts) > 32:
        raise ValueError
    copied = {}
    for key, value in facts.items():
        if type(key) is not str or len(key) > 32 or len(copied) >= 32:
            raise ValueError
        copied[key] = value
    return copied


def _column(values, size):
    if type(values) is not list:
        raise ValueError
    result = values[:size + 1]
    if len(result) != size:
        raise ValueError
    return result


def _flags(values, size):
    flags = _column(values, size)
    if not all(type(x) is bool for x in flags):
        raise ValueError
    return flags


def _measurement(facts, counts, excluded, scores, losses, auxiliary):
    dims = facts.copy()
    n = dims["experts"]
    if not _ev_routing._count(n) or not n:
        raise ValueError
    width = 1 + (excluded is not None) + (scores is not None) + 2 * (losses is not None)
    if n * width > 4096:
        raise _Unsupported
    if dims.keys() - (_ev_routing._FIELDS | _ev_routing._REQUIRED |
                      set(_ev_routing._COUNTERS) | _ev_routing._LOGITS):
        raise ValueError
    meta = {key: dims.pop(key) for key in sorted(dims) if key in _ev_routing._META or key in _ev_routing._LOGITS}
    if not all(map(_ev_routing._count, dims.values())):
        raise ValueError
    for i, key in enumerate(_ev_routing._COUNTERS):
        if key in meta and not _ev_routing._count(meta[key]):
            meta.pop(key)
            meta["invalid_counters"] = meta.get("invalid_counters", 0) | (1 << i)
    columns = [_column(counts, n)]
    if excluded is not None:
        flags = _flags(excluded, n)
        dims["has_exclusions"] = 1
        columns.append(list(map(int, flags)))
    if scores is not None:
        meta.setdefault("score_bits", 24)
        dims["has_scores"] = 1
        columns.append(_column(scores, n))
    for kind, loss, key in (("loss", losses, "sums"), ("auxiliary", auxiliary, "sum")):
        if loss is None:
            continue
        data = _fields(loss)
        if (data.keys() != {"router_id", "loss_id", "reduction", key, "support"}
                or not _ev_routing._count(data["router_id"]) or data["router_id"] != dims["router_id"]):
            raise ValueError
        dims[f"{kind}_id"] = data["loss_id"]
        dims[f"{kind}_reduction"] = data["reduction"]
        if kind == "loss":
            columns.extend([_column(data[key], n), _column(data["support"], n)])
        else:
            meta.update(auxiliary_sum=data[key], auxiliary_support=data["support"])
    values = [x for row in zip(*columns) for x in row]
    entry = dict(_ev_routing._MATRIX, name=f"assignments/{dims['router_id']}", axes=["expert", "field"],
                 dimensions=dims, metadata=meta, shape=[n, width],
                 mask=[x is not None for x in values], value=values)
    _ev_routing._decode(entry)
    return entry


def _rows(values, width, length=None):
    if type(values) is not list:
        import torch

        if type(values) is not torch.Tensor:
            raise ValueError
        if (values.device.type != "cpu" or values.layout != torch.strided or values.is_nested
                or values.is_quantized or values.numel() > 4096):
            raise _Unsupported
        if values.ndim != 2 or values.shape[1] != width:
            raise ValueError
        values = values.detach().tolist()
    rows = values[:4096 // width + 1]
    if len(rows) * width > 4096:
        raise _Unsupported
    if length is not None and len(rows) != length:
        raise ValueError
    return [_column(row, width) for row in rows]


def _entropy(row, sigmoid):
    if not all(map(_numeric, row)):
        raise ValueError
    maximum = max(map(abs, row))
    if sigmoid:
        row = [min(x, 0) - math.log1p(math.exp(-abs(x))) for x in row]
    peak = max(row)
    weights = [math.exp(x - peak) for x in row]
    norm = math.fsum(weights)
    entropy = -math.fsum((w / norm) * math.log(w / norm) for w in weights if w / norm)
    return entropy, maximum, 0. if sigmoid else (peak + math.log(norm)) ** 2


def _choices(facts, indices, eligible, applied, excluded, scores, logits, losses, auxiliary):
    if indices is None:
        raise _Unsupported
    n, k = facts["experts"], facts["top_k"]
    if (not all(map(_ev_routing._count, facts.values())) or not 1 <= k <= n
            or facts.keys() - (_ev_routing._FIELDS | {"call", "observed_step"})
            or facts["stage"] != int(applied is not None)):
        raise ValueError
    if n > 4096:
        raise _Unsupported
    rows = _rows(indices, k)
    size = len(rows)
    keep = [True] * size if eligible is None else _flags(eligible, size)
    omit = [False] * n if excluded is None else _flags(excluded, n)
    if applied is not None:
        applied = _rows(applied, k, size)
    if scores is not None:
        original = scores
        scores = _rows(scores, k, size)
        if type(original) is not list:
            import torch

            bits = {torch.bfloat16: 8, torch.float16: 11, torch.float32: 24, torch.float64: 53}[original.dtype]
            if facts.setdefault("score_bits", bits) != bits:
                raise ValueError
    if logits is not None:
        logits = _rows(logits, n, size)
    counts = [0] * n
    weights = [[] for _ in range(n)] if scores is not None else None
    dropped = unassigned = unrouted = masked = defined = 0
    entropy = maximum = z = 0.
    for i, row in enumerate(rows):
        if not keep[i]:
            continue
        if scores is not None and not all(_numeric(s) and 0 <= s <= 1 for s in scores[i]):
            raise ValueError
        if logits is not None:
            row_logits = [v for v, skip in zip(logits[i], omit) if not skip]
            active = [v for v in row_logits if not (type(v) is float and v == -math.inf)]
            masked += len(row_logits) - len(active)
            if active:
                h, peak, squared = _entropy(active, facts["scoring"])
                entropy += h
                maximum = max(maximum, peak)
                z += squared
                defined += 1
        seen = set()
        routed = False
        for j, index in enumerate(row):
            used = applied[i][j] if applied is not None else True
            if type(used) is not bool or type(index) is not int or not -1 <= index < n:
                raise ValueError
            if index == -1:
                if scores is not None and scores[i][j] != 0:
                    raise ValueError
                unassigned += 1
                continue
            if index in seen or omit[index]:
                raise ValueError
            if scores is not None and scores[i][j] and logits is not None and logits[i][index] == -math.inf:
                raise ValueError
            seen.add(index)
            if not used:
                dropped += 1
                continue
            counts[index] += 1
            routed = True
            if scores is not None:
                weights[index].append(scores[i][j])
        if scores is not None:
            mass = math.fsum(scores[i])
            low, high = _ev_routing._mass_units(mass, facts.get("score_bits", 24))
            if not low <= int(bool(seen)) <= high or (len(seen) == 1 and mass != 1):
                raise ValueError
        unrouted += int(not routed)
    support = sum(keep)
    facts.update(eligible=support, excluded=size - support, dropped=dropped, unassigned=unassigned, unrouted=unrouted)
    if logits is not None and support:
        facts.update(entropy_support=defined, masked_logits=masked)
        if defined:
            facts.update(entropy_sum=entropy, max_abs_logit=maximum)
            if not facts["scoring"]:
                facts["z_loss_sum"] = z
    sums = [math.fsum(group) for group in weights] if weights is not None else None
    for index, skip in enumerate(omit):
        if skip:
            counts[index] = None
            if sums is not None:
                sums[index] = None
    return _measurement(facts, counts, omit if excluded is not None else None, sums, losses, auxiliary)


class RouterInputs:
    """Submit one completed router call outside compiled code.

    Pass session.record_measurement or None to disable. Use a fresh instance
    per session. All IDs are opaque, nonnegative integers. Supply observed_step,
    call (ordinal for this router in that update), router_id, config_id,
    expert_set (ordered expert namespace), experts (width), top_k, mask_id,
    scoring (0 softmax, 1 normalized sigmoid) and stage (0 selected, 1 applied).
    Use a new call ordinal even when settings change during accumulation.
    Change config_id or mask_id when routing or eligibility rules change.
    Supply shard_id only for proven disjoint input partitions and replica_id
    for copies of the same input shard. Omit unknown ownership.

    Returns invalid, unsupported or capture_failed on local refusal or failure.
    None does not confirm delivery. Inspect the recording for shared limits.
    """

    def __init__(self, record_measurement: Callable[[str, dict], None] | None):
        self._record = record_measurement

    def record(self, facts: dict, counts: list, *, excluded: list | None = None, scores: list | None = None,
               losses: dict | None = None, auxiliary: dict | None = None) -> str | None:
        """Supply host counts by expert. Use None for missing and excluded cells.

        Give eligible input tokens once each. Optional facts are excluded
        input tokens, dropped assignments, unassigned slots, unrouted eligible
        tokens, entropy_sum (nats) with entropy_support and max_abs_logit,
        and softmax z_loss_sum on that same support. Excluded experts take
        True in the excluded list. Scores are sums of selected normalized
        weights on counted slots, with the counts as support. Give score_bits
        for the precision of the selected weights (8 bfloat16, 11 float16,
        24 float32 by default for lists, 53 float64). Keep the rounded sums.

        Each supplied loss needs matching router_id, loss_id, reduction
        (0 sum, 1 count mean, 2 weighted mean), and a support count or
        weight. For auxiliary supply sum. For losses give sums and support
        as lists by expert. Leave both cells None for an unobserved loss.
        Zero support gives no mean. Never apportion a global loss.

        The matrix uses one count column, one each for supplied exclusions
        and scores and two for supplied expert losses. At most 4096 cells.
        """
        return self._send(_measurement, facts, counts, excluded, scores, losses, auxiliary)

    def choices(self, facts, indices, *, eligible=None, applied=None, excluded=None, scores=None, logits=None,
                losses=None, auxiliary=None) -> str | None:
        """Summarize actual top-k choices from lists or plain strided CPU tensors.

        Use two-dimensional input by token and selected slot, at most 4096
        elements per array. Use -1 for an unassigned slot. Scores, if given,
        are the selected weights normalized before drops. An unassigned
        slot has zero weight. Tensor scores determine their own score_bits.
        Supply a flat eligible list of booleans to exclude padding. Only the
        applied stage requires an applied mask of retained slots.

        Pass original logits by token and expert. The excluded boolean list
        masks whole experts, even without logits. Negative infinity masks
        one logit. masked_logits counts those masks on eligible rows after
        expert exclusion. A row with no distribution adds no entropy or
        z-loss support. Give losses as in record.
        """
        return self._send(_choices, facts, indices, eligible, applied, excluded, scores, logits, losses, auxiliary)

    def _send(self, prepare, raw, *args):
        if self._record is None:
            return None
        try:
            if _compiling():
                return None
            facts = {}
            try:
                facts = _fields(raw)
                entry = prepare(facts, *args)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                if _from_signal_handler(error):
                    raise
                scope = [str(facts[key]) if _ev_routing._count(facts.get(key)) else "x"
                         for key in _ev_routing._SCOPE]
                entry = dict(name="r/" + "/".join(scope), source="routing", kind="matrix", value=None)
                if type(error) is _Unsupported:
                    entry["reason"] = "unsupported"
            result = entry.get("reason", "invalid") if entry["value"] is None else None
            self._record(entry.pop("name"), entry)
            return result
        except Exception as error:
            if _from_signal_handler(error):
                raise
            return "capture_failed"
