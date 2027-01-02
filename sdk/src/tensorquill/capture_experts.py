"""Opt-in statistics for identified expert slices at the lead optimizer step."""

import math
import threading
import weakref
from collections.abc import Mapping

import torch

from . import evidence_experts as _ev_experts
from .evidence_experts import ExpertParameter
from .capture_phases import _from_signal_handler
from .capture_stats import _scaled_l2


def _producer(device):
    if device.type == "cuda":
        return torch.cuda.current_stream(device)
    if device.type == "mps" and hasattr(torch.mps, "current_stream"):
        return torch.mps.current_stream()
    return None


def _rows(tensor, count, layout):
    if layout == "lora_b":
        return tensor.reshape(tensor.shape[0], -1, count).movedim(2, 0)
    if layout == "lora_b_grouped":
        return tensor.reshape(tensor.shape[0], count, -1).movedim(1, 0)
    return tensor.reshape(count, -1)


def _l2(values):
    rows = values.reshape(values.shape[0], -1)
    scale = rows.abs().amax(dim=1)
    _, norm = _scaled_l2(rows, scale.unsqueeze(1), dim=1)
    return torch.stack((scale, norm), dim=1), _producer(rows.device)


def _host(vector):
    values, stream = vector
    if stream is None:
        return values.tolist()
    with torch.get_device_module(values.device).stream(stream):
        return values.tolist()


def _promote(value):
    detached = value.detach()
    return detached if detached.dtype == torch.float64 else detached.float()


class _Snapshot:
    """Independent small device tensors. Only the writer reads their values."""

    def __init__(self, parameter, metadata, before):
        self.meta = metadata
        self.values = {}
        self.missing = {}
        count = len(metadata["expert_ids"])
        layout = metadata["layout"]
        weight = _promote(parameter)
        self.values["weight_l2"] = _l2(_rows(weight, count, layout))
        if not parameter.requires_grad:
            self.missing.update(grad_l2="frozen", update_rms="frozen")
        elif before is None:
            self.missing.update(grad_l2="optimizer_not_observed", update_rms="optimizer_not_observed")
        else:
            gradient, change = before
            if isinstance(gradient, str):
                self.missing["grad_l2"] = gradient
            else:
                self.values["grad_l2"] = gradient
            self.values["update_rms"] = change

    def read(self, skip):
        missing = dict(self.missing)
        out = dict(self.meta, missing=missing)
        for metric in ("grad_l2", "weight_l2", "update_rms"):
            if skip and metric == "update_rms":
                missing[metric] = skip
            if metric in missing:
                out[metric] = [None] * len(self.meta["expert_ids"])
            else:
                divisor = math.sqrt(self.meta["elements"]) if metric == "update_rms" else 1.
                vector = [scale * (norm / divisor) for scale, norm in _host(self.values[metric])]
                if not all(map(math.isfinite, vector)):
                    missing[metric] = "nonfinite"
                    vector = [v if math.isfinite(v) else None for v in vector]
                out[metric] = vector
        return out


def settle(batch, record):
    rows, omitted = batch
    skip = _ev_experts.update_gap(record)
    parameters = {}
    for name, snapshot in rows.items():
        try:
            parameters[name] = snapshot.read(skip) if snapshot else {"reason": "unsupported"}
        except Exception:  # noqa: BLE001
            parameters[name] = {"reason": "unreadable"}
    result = dict(v=1, scope="rank", parameters=parameters, omitted=omitted)
    if not parameters and not omitted:
        result["reason"] = "unsupported"
    return result


def _supported(value):
    return (type(value) in (torch.nn.Parameter, torch.Tensor)
            and value.device.type in ("cpu", "cuda", "mps") and value.layout == torch.strided
            and not value.is_nested and value.dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16)
            and value.numel() > 0)


def _layout(parameter, spec, count):
    if not _supported(parameter) or type(spec.layout) is not str:
        return False
    if spec.layout == "stacked":
        return parameter.ndim == 3 and parameter.shape[0] == count
    if spec.layout in ("lora_a", "lora_b", "lora_b_grouped"):
        return parameter.ndim == 2 and parameter.shape[int(spec.layout != "lora_a")] % count == 0
    return False


class ExpertCapture:
    def __init__(self, model, options, every):
        self.model = weakref.ref(model)
        self.selected = {}
        self.refused = {}
        self.omitted = 0
        self.clear()
        params = dict(model.named_parameters())
        automatic = type(options) is str and options == "auto"
        if automatic:
            from .readers import inkling

            discovered = inkling._parameters(model)
            choices = {name: discovered[id(p)] for name, p in params.items() if id(p) in discovered}
        elif isinstance(options, Mapping):
            choices = {name: ("explicit", spec) for name, spec in options.items()}
        else:
            raise ValueError("expert_parameters must be 'auto' or a parameter mapping")
        # Three pairs (scale, norm) per slice, at most eight bytes per number.
        limit = min(_ev_experts.MAX_SLICES, (64 << 20) // (int(every) * 6 * 8))
        slices, elements, size = 0, 0, 0
        for name, (source, spec) in choices.items():
            if type(name) is not str or source == "explicit" and type(spec) is not ExpertParameter or name not in params:
                raise ValueError("expert_parameters needs distinct parameter names mapped to ExpertParameter")
        for name in sorted(choices, key=lambda name: not params[name].requires_grad):
            source, spec = choices[name]
            p = params[name]
            if (len(self.selected) + len(self.refused) >= _ev_experts.MAX_PARAMETERS
                    or len(name.encode("utf-8", "surrogatepass")) > _ev_experts.MAX_NAME_BYTES):
                self.omitted += 1
                continue
            if spec is None:
                self.refused[name] = None
                continue
            ids = spec.expert_ids
            if ids is None and type(spec.n_experts) is int and 0 < spec.n_experts <= 2**31 - 1:
                ids = range(spec.n_experts)
            if not isinstance(ids, (range, tuple)):
                self.refused[name] = None
                continue
            if slices + len(ids) > limit:
                self.omitted += 1
                continue
            if not _ev_experts.valid_ids(spec.n_experts, ids) or not _layout(p, spec, len(ids)):
                self.refused[name] = None
                continue
            if (elements + p.numel() > _ev_experts.MAX_ELEMENTS
                    or size + p.numel() * p.element_size() > 64 << 20):
                self.omitted += 1
                continue
            slices += len(ids)
            elements += p.numel()
            size += p.numel() * p.element_size()
            meta = dict(source=source, layout=spec.layout, n_experts=spec.n_experts,
                        expert_ids=list(ids), elements=p.numel() // len(ids))
            self.selected[name] = weakref.ref(p), p.shape, p.device, p.dtype, meta

        self.manifest = dict(mode="auto" if automatic else "explicit", eligible=len(choices),
                             selected=len(self.selected), omitted=self.omitted, refused=len(self.refused))

    def _current(self):
        for name, (reference, shape, device, dtype, meta) in self.selected.items():
            p = reference()
            try:
                if (p is not None and self.model().get_parameter(name) is p and _supported(p)
                        and p.shape == shape and p.device == device and p.dtype == dtype):
                    yield name, p, meta
            except Exception as error:  # noqa: BLE001
                if _from_signal_handler(error):
                    raise
                continue

    def clear(self):
        self.start = {}
        self.finished = {}
        self.owner = None

    def before(self, optimizer, reliable, uses_scaler):
        self.clear()
        if not reliable:
            return
        self.owner = id(optimizer), threading.get_ident()
        try:
            owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
            scaled = uses_scaler or getattr(optimizer, "grad_scale", None) is not None
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            return
        for name, p, meta in self._current():
            if p.requires_grad and id(p) in owned:
                try:
                    if p.grad is None:
                        gradient = "missing_gradient"
                    elif scaled or not _supported(p.grad):
                        gradient = "unsupported"
                    else:
                        gradient = _l2(_rows(_promote(p.grad), len(meta["expert_ids"]), meta["layout"]))
                    self.start[name] = gradient, p.detach().clone(), _producer(p.device)
                except Exception as error:  # noqa: BLE001
                    if _from_signal_handler(error):
                        raise
                    continue

    def after(self, optimizer):
        if self.owner != (id(optimizer), threading.get_ident()):
            self.clear()
            return
        for name, p, meta in self._current():
            if name not in self.start:
                continue
            gradient, prior, stream = self.start[name]
            try:
                if stream != _producer(p.device):
                    continue
                delta = _promote(p) - _promote(prior)
                change = _l2(_rows(delta, len(meta["expert_ids"]), meta["layout"]))
                self.finished[name] = gradient, change
            except Exception as error:  # noqa: BLE001
                if _from_signal_handler(error):
                    raise
                continue
        self.start.clear()

    def take(self):
        rows = {**self.refused, **dict.fromkeys(self.selected)}
        for name, p, meta in self._current():
            try:
                rows[name] = _Snapshot(p, meta, self.finished.get(name))
            except Exception as error:  # noqa: BLE001
                if _from_signal_handler(error):
                    raise
                rows[name] = None
        self.clear()
        return rows, self.omitted
