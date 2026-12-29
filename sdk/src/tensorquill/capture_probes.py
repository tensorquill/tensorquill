"""Explicit, fixed-position CPU replays and bounded host probe summaries."""

from __future__ import annotations

import hashlib
import math
import statistics
from typing import Callable

from . import evidence_probes as _ev_probes
from .capture_phases import _compiling, _from_signal_handler
from .measurements import _Refusal, _distribution, _numeric, _object, _require


def _code(options, value):
    _require(type(value) is str and len(value) <= 16)
    return options.index(value)


def _descriptor(facts, tensor=None):
    facts = _object(facts, 20)
    if tensor is not None:
        shape = tuple(tensor.shape)
        dtype = str(tensor.dtype).removeprefix("torch.")
        device, reduction = "cpu", "float64"
        sampling, reader, reader_version, replay = 0, 0, 1, True
    else:
        shape, dtype = facts.pop("shape"), facts.pop("dtype")
        device, reduction = facts.pop("device"), facts.pop("reduction")
        sampling = facts.pop("sampling")
        reader, reader_version, replay = facts.pop("reader"), facts.pop("reader_version"), facts.pop("replay")
        _require(_ev_probes._count(reader) and reader > 0 and type(replay) is bool)
    _require(type(shape) in (tuple, list) and len(shape) <= 6)
    dimensions = {f"d{i}": n for i, n in enumerate(shape)}
    dimensions.update(axis=facts.pop("axis", len(shape) - 1), mode=_code(_ev_probes._MODES, facts.pop("mode")),
                      mapping=facts.pop("mapping", 0), dtype=_code(_ev_probes._DTYPES, dtype),
                      device=_code(_ev_probes._DEVICES, device), sampling=sampling, reader=reader,
                      reader_version=reader_version, replay=int(replay))
    layer = facts.pop("layer")
    _require(facts.keys() - {"cohort"} == {"fingerprint", "mask_id", "observed_step", "order"})
    return dict(source="probe", version=1, entity=layer, dimensions=dimensions, metadata=facts, reduction=reduction)


def _omit(facts, status, reason):
    fields = _object(facts, 3)
    _require(fields.keys() == {"observed_step", "order", "layer"})
    return dict(source="probe", version=1, kind="calls", entity=fields.pop("layer"),
                metadata=fields, value=[dict(outcome=_code(_ev_probes._OUTCOMES, status),
                                           cause=_code(_ev_probes._REASONS, reason))])


def _supplied(facts, summary):
    item = _descriptor(facts)
    data = _object(summary, 32)
    if "distribution" in data:
        exponent = data.pop("exponent", False)
        _require(type(exponent) is bool)
        item.update(kind="distribution", units="exponent" if exponent else "value",
                    value=_distribution(data.pop("distribution")))
        _require(data.keys() <= _ev_probes._STATS | {"zeros", "sampled", "masked"})
        item["metadata"].update(data)
        return item
    if "input" in data:
        item.update(kind="calls", value=[_object(data.pop(key), 16) for key in ("input", "output")])
        _require(data.keys() <= {"sampled", "masked", "input_dtype", "epsilon"})
        data["input_dtype"] = _code(_ev_probes._DTYPES, data["input_dtype"])
        item["metadata"].update(data)
        return item
    if "reference" in data:
        data["reference"] = _code(_ev_probes._DTYPES, data["reference"])
    item.update(kind="calls", value=[data])
    return item


def _moments(finite):
    n = len(finite)
    stats = {"zeros": finite.count(0)}
    if n:
        scale = max(abs(finite[0]), abs(finite[-1]))
        squares = math.fsum((x / scale)**2 for x in finite) if scale else 0.
        stats.update(mean=statistics.mean(finite), abs_max=scale, std=statistics.pstdev(finite),
                     rms=scale * math.sqrt(squares / n))
        for p in (1, 50, 99):
            stats[f"p{p:02}"] = finite[(p * n - 1) // 100]
    return stats


def _picked(tensor, index, keep):
    values = [x for x, include in zip(tensor.detach().take(index).tolist(), keep) if include]
    finite = sorted(x for x in values if math.isfinite(x))
    return finite, dict(finite=len(finite), nan=sum(map(math.isnan, values)),
                        posinf=values.count(math.inf), neginf=values.count(-math.inf))


def _sample(facts, tensor, edges, exponent, mask, before, epsilon):
    import torch

    for value in (tensor,) if before is None else (tensor, before):
        _require(type(value) is torch.Tensor and value.device.type == "cpu", "device")
        _require(value.layout == torch.strided and str(value.dtype).removeprefix("torch.") in _ev_probes._DTYPES,
                 "dtype")
    if before is not None:
        _require(before.shape == tensor.shape and edges is None and exponent is False)
    if mask is not None:
        _require(type(mask) is torch.Tensor and mask.dtype == torch.bool and mask.device.type == "cpu"
                 and mask.layout == torch.strided and mask.shape == tensor.shape, "mask")
    for value in (tensor, before, mask):
        if value is not None:
            _require(not value.is_neg() and not value.is_conj(), "unsupported")
    item = _descriptor(facts, tensor)
    size = tensor.numel()
    n = min(size, 4096)
    positions = [i * (size - 1) // max(n - 1, 1) for i in range(n)]
    index = torch.tensor(positions, dtype=torch.long, device="cpu")
    keep = [True] * n if mask is None else mask.take(index).tolist()
    digest = hashlib.blake2b(bytes(keep), digest_size=8).digest()
    item["metadata"].update(sampled=n, masked=n - sum(keep), mask_digest=int.from_bytes(digest) >> 1)
    finite, counts_out = _picked(tensor, index, keep)
    if before is not None:
        input_dtype = _ev_probes._DTYPES.index(str(before.dtype).removeprefix("torch."))
        inputs, counts_in = _picked(before, index, keep)
        item["metadata"]["input_dtype"] = input_dtype
        if epsilon is not None:
            item["metadata"]["epsilon"] = epsilon
        item.update(kind="calls", value=[dict(counts_in, **_moments(inputs)), dict(counts_out, **_moments(finite))])
        return item

    _require(epsilon is None and type(edges) is list and len(edges) >= 2)
    _require(len(edges) <= 129, "limit")
    edges = edges.copy()
    _require(all(map(_numeric, edges)) and all(a < b for a, b in zip(edges, edges[1:])))
    mass = [0] * (len(edges) + 1)
    _require(type(exponent) is bool)
    item["units"] = "exponent" if exponent else "value"
    for x in finite:
        if exponent:
            if x == 0:
                continue
            x = math.frexp(x)[1] - 1
        mass[_ev_probes._bucket(edges, x)] += 1
    item["metadata"].update(_moments(finite))
    if exponent:
        counts_out["finite"] -= item["metadata"]["zeros"]
    item.update(kind="distribution", value=dict(counts_out, edges=edges, counts=mass[1:-1],
                                                 underflow=mass[0], overflow=mass[-1]))
    return item


def _refused(stage, facts, error):
    reason = error.args[0] if type(error) is _Refusal else "invalid"
    try:
        data = _object(facts, 20)
        fields = {k: data[k] for k in ("observed_step", "order", "layer")}
        item = _omit(fields, "refused", reason if reason in _ev_probes._REASONS else "invalid")
        _ev_probes._decode(dict(item, name=stage), {})
        return item
    except (ValueError, KeyError) as exc:
        if _from_signal_handler(exc):
            raise
        return dict(source="probe", kind="calls", value=None, reason="unavailable")


class ProbeInputs:
    """Pass session.record_measurement or None. Use one recorder per session.

    For sample and summary give facts as a plain dict. Supply observed_step
    and a unique order within that update, a public layer alias (up to 64
    letters, digits, underscores or hyphens), mode ("train" or "eval"),
    fingerprint of the fixed input and mask_id for the complete mask. Use
    stable, opaque nonnegative integers below 2**63 for all coordinates.
    Reserve a mask_id for unmasked inputs. Never send example IDs or text.

    The feature axis defaults to the last dimension. Give axis to override
    it and mapping to identify the head layout (0 for the default layout).
    Give cohort only for a known launch and comparison group across ranks.
    Change the fingerprint or cohort when input or comparison settings change.

    Call outside compiled code. A malformed submission returns "invalid".
    Callback errors return "capture_failed". None does not promise delivery.
    Inspect read_probe_inputs from tensorquill.evidence_probes for results.
    """

    def __init__(self, record_measurement: Callable[[str, dict], None] | None):
        self._record = record_measurement

    def sample(self, stage: str, facts: dict, tensor, *, edges: list | None = None,
               exponent: bool = False, mask=None, before=None, epsilon: float | None = None) -> str | None:
        """Summarize a floating CPU tensor during explicit replay.

        For activation, gradient_before_clip, gradient_after_clip, logits and
        supervised_loss supply a list of 2–129 increasing finite edges. The
        last bin includes its upper edge. With exponent=True bin the floor
        of log2 of nonzero magnitudes and count zeros separately. Moments
        and nearest-rank quantiles always use the original finite values.

        For residual or normalization give the matching input as before
        instead of edges. Supply the actual epsilon for normalization.
        Use at most six dimensions. Sample up to 4096 row-major positions,
        flooring evenly spaced indices from first to last. A same-shape CPU
        bool mask keeps True positions without resampling. No raw position
        list or tensor is sent.
        """
        return self._send(stage, _sample, facts, tensor, edges, exponent, mask, before, epsilon)

    def summary(self, stage: str, facts: dict, summary: dict) -> str | None:
        """Supply existing host summaries, including observations from fused paths.

        Add shape (up to six sizes), dtype, device (cpu, cuda or mps),
        reduction dtype, positive reader and reader_version, sampling
        number and boolean replay to facts. Change sampling when the rule
        or selected positions change. Dtypes are float16, bfloat16,
        float32 or float64. Use plain dicts and at most 4096 sampled positions.

        For sample's distribution stages give sampled, masked, zeros and
        distribution (edges, counts, underflow, overflow, finite, nan, posinf,
        neginf). With exponent=True, finite excludes zeros. Optional groups
        are mean, std (population), rms, abs_max and p01, p50, p99. For
        residual or normalization give sampled, masked, input_dtype and
        input and output dicts with the four finite/nonfinite counts, zeros
        and moments. Give epsilon for normalization.

        For attention give head, rows, query_len, key_len, valid_rows,
        masked_rows, invalid_rows and rich_rows (at least two visible keys).
        Shape ends in query and key lengths. Give mean entropy in nats over
        valid rows and mean entropy_share over rich rows when defined. Omit
        an unavailable max_logit. Supply q_stage and k_stage numbers with
        scale and head_dim when known, optionally with q_rms and k_rms.

        For head give vocab (last dimension), calls, positions (valid),
        overflow_positions, nonfinite_positions and the wider reference
        dtype. For valid positions include norm, signed mean, log_z, absolute
        gap and the matching reference_rms for the relative gap.
        """
        return self._send(stage, _supplied, facts, summary)

    def omit(self, stage: str, facts: dict, *, status: str, reason: str) -> str | None:
        """Report a refused, skipped or incompatible request.

        Give only layer, observed_step and order in facts. Reasons are fused,
        device, not_called, unsupported, unavailable, mask, dtype, limit or invalid.
        """
        return self._send(stage, _omit, facts, status, reason)

    def _send(self, stage, make, *args):
        if self._record is None:
            return None
        try:
            if _compiling():
                return None
            try:
                if type(stage) is not str or len(stage) > 32 or stage not in _ev_probes._STAGES:
                    stage = "probe"
                    raise ValueError
                entry = make(*args)
                _ev_probes._decode(dict(entry, name=stage), {})
            except Exception as error:  # noqa: BLE001
                if _from_signal_handler(error):
                    raise
                entry = _refused(stage, args[0], error)
                result = "invalid"
            else:
                result = None
            self._record(stage, entry)
            return result
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            return "capture_failed"
