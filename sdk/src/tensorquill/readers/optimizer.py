"""Explicit, bounded CPU replay for a selected local PyTorch parameter."""

from __future__ import annotations

import hashlib
import inspect
import math
import sys
import threading
import weakref
from collections import deque
from itertools import chain

import torch

from .. import evidence_optimizer as _ev_optimizer
from ..capture_frozen import sample_positions
from ..capture_optimizer import OptimizerInputs, _change, _job_exception, _rms
from ..capture_phases import _compiling

_DTYPES = {torch.float16: 16, torch.bfloat16: 17, torch.float32: 32, torch.float64: 64}


def _check(tensor):
    if (type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.device.type != "cpu"
            or tensor.is_nested or tensor.layout != torch.strided or tensor.dtype not in _DTYPES
            or not tensor.numel()):
        raise ValueError


def _sample(tensor, shape, positions):
    _check(tensor)
    if tensor.shape != shape:
        raise ValueError
    tensor = tensor.detach()
    result = []
    for pos in positions:
        indices = []
        for size in reversed(shape):
            pos, offset = divmod(pos, size)
            indices.append(offset)
        value = tensor[tuple(reversed(indices))].item()
        if not math.isfinite(value):
            raise ValueError
        result.append(value)
    return result


def _check_module(node):
    module = torch.nn.Module
    if not issubclass(type(node), module):
        raise ValueError
    for method in ("__getattribute__", "__hash__", "named_modules", "_named_members"):
        if inspect.getattr_static(node, method) is not inspect.getattr_static(module, method):
            raise ValueError


def _registrations(roots):
    module = torch.nn.Module
    visits, slots = len(roots), 0
    for root in roots:
        _check_module(root)
        for prefix, node in module.named_modules(root, remove_duplicate=False):
            # PyTorch visits even None entries and hashes parameters before
            # yielding. Check safety and work bounds before resuming either walk.
            children = inspect.getattr_static(node, "_modules")
            parameters = inspect.getattr_static(node, "_parameters")
            if type(children) is not dict or type(parameters) is not dict:
                raise ValueError
            visits += len(children)
            slots += len(parameters)
            if visits > 4096 or slots > 65536:
                raise ValueError
            for key in chain(children, parameters):
                if type(key) is not str or len(prefix) + bool(prefix) + len(key) > 4096:
                    raise ValueError
            for child in children.values():
                if child is not None:
                    _check_module(child)
            for p in parameters.values():
                if p is not None and type(p) not in (torch.nn.Parameter, torch.nn.parameter.UninitializedParameter):
                    raise ValueError
            for path, p in module.named_parameters(node, prefix=prefix, recurse=False, remove_duplicate=False):
                yield root, path, p


def _span(tensor):
    if type(tensor) is torch.nn.parameter.UninitializedParameter:
        return None
    if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
        raise ValueError
    if tensor.device.type != "cpu" or not tensor.numel():
        return None
    if tensor.layout != torch.strided or tensor.is_nested:
        raise ValueError
    storage = tensor.untyped_storage()
    width = tensor.element_size()
    start = storage.data_ptr() + width * tensor.storage_offset()
    extent = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return start, start + width * extent, tensor.shape, tensor.stride(), tensor.dtype, tensor.is_neg()


class _Unmaterialized(ValueError):
    """A lazy registration with no storage on which an update could act."""


def _selection(model, name, optimizers, roots):
    if (type(roots) is not tuple or not 1 <= len(roots) <= 4096
            or len({id(root) for root in roots}) != len(roots)
            or not any(root is model for root in roots)
            or type(name) is not str or type(optimizers) is not dict):
        raise ValueError
    selected = next(p for root, path, p in _registrations(roots) if root is model and path == name)
    if type(selected) is torch.nn.parameter.UninitializedParameter:
        raise _Unmaterialized
    _check(selected)
    key = _span(selected)
    names, registered = [], set()
    for i, (root, path, p) in enumerate(_registrations(roots)):
        registered.add(id(p))
        other = _span(p)
        if other is None or other[0] >= key[1] or key[0] >= other[1]:
            continue
        if other != key or p.requires_grad != selected.requires_grad or len(names) >= 31:
            raise ValueError
        names.append((i, id(root), path, id(p)))

    tied = {entry[-1] for entry in names}
    owner, member, signature = {}, selected, ()
    budget = 65536
    for number, optimizer in optimizers.items():
        budget -= 1
        if budget < 0 or not _ev_optimizer._index(number) or type(optimizer.param_groups) is not list:
            raise ValueError
        for i, group in enumerate(optimizer.param_groups):
            if type(group) is not dict or type(group["params"]) is not list:
                raise ValueError
            budget -= 1 + len(group["params"])
            if budget < 0:
                raise ValueError
            for parameter in group["params"]:
                if id(parameter) not in registered:
                    raise ValueError
                if id(parameter) in tied:
                    if owner:
                        raise ValueError
                    owner = dict(optimizer=number, group_id=i)
                    member = parameter
                    # Keep the group alive so replacing it twice cannot recycle its address.
                    signature = id(optimizer), id(group), group, tuple(map(id, group["params"]))
    identity = key, names, selected.requires_grad, owner, signature
    return member, [entry[0] for entry in names], owner, identity


def _moments(optimizer, group_id, parameter, positions):
    if type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW):
        return {"moment_supported": False}
    try:
        state = optimizer.state.get(parameter)
        if not state:
            return {"moment_supported": True}
        step = _sample(state["step"], (), [0])[0]
        if not step.is_integer() or not 0 < step < 2**63:
            raise ValueError
        b1, b2 = optimizer.param_groups[group_id]["betas"]
        if not all(type(b) in (float, int) and 0 <= b < 1 for b in (b1, b2)):
            raise ValueError
        average, squares = state["exp_avg"], state["exp_avg_sq"]
        first = _sample(average, parameter.shape, positions)
        second = _sample(squares, parameter.shape, positions)
        if average.dtype != squares.dtype or min(second) < 0:
            raise ValueError
        return dict(state_step=int(step), moment_dtype=_DTYPES[average.dtype],
                    first_rms=_rms(first), second_rms=_rms(second),
                    bias1=1 - b1**step, bias2=1 - b2**step)
    except Exception as error:
        if _job_exception(error):
            raise
        return {"moment_supported": True}


def _displacement(before, after, facts):
    _, significand, exponent = _change(before, after)
    try:
        rms = math.ldexp(significand, exponent)
    except OverflowError:
        return
    if rms or not significand:
        facts["displacement_rms"] = rms
    if not _ev_optimizer._needs_scaled(facts):
        return
    shift = _ev_optimizer._SHIFT
    if max(facts["pre_l2"], facts["post_l2"], rms) > math.ldexp(sys.float_info.max, -shift):
        return
    facts.update(
        scaled_pre_l2=math.hypot(*(math.ldexp(x, shift) for x in before)),
        scaled_post_l2=math.hypot(*(math.ldexp(x, shift) for x in after)),
        scaled_displacement_rms=math.ldexp(significand, exponent + shift),
    )


class OptimizerReplay:
    """Bracket a selected update outside compiled training, in one CPU replay.

    Give the complete optimizer map by stable integer ID and a safe entity
    label for the selected name. Share one ordered roots tuple across
    observers, default (model,). Every optimizer parameter must be registered
    there. Alias IDs are registration ordinals including repeated paths.
    Use one observer per storage per session. Limit replay to 4096 module
    visits, 4096 characters per path, 65536 parameter registrations, 65536
    optimizer/group/member entries in total and 31 aliases. Unsupported
    classes and ambiguous byte ranges are unavailable.

    End each started update on the same thread, including a contested
    or unavailable measurement. Only an unmaterialized weight or an
    interrupted start with no return can retry without an end.
    After overlap, resume sampling when all starts have matching ends.
    More than 64 open intervals or 64 outstanding boundary calls require
    a new observer after the outstanding work has finished.
    """

    def __init__(self, record_measurement, model, name, optimizers, *, entity, samples=4096, roots=None):
        self._inputs = OptimizerInputs(record_measurement)
        self._model = model
        self._roots = (model,) if roots is None else roots
        self._name = name
        self._optimizers = optimizers
        self._entity = entity
        self._samples = samples
        self._owner = {}
        cursor = object()
        self._events = deque([cursor], maxlen=65)
        self._state = cursor, (), None
        self._identity = None
        self._references = ()
        self._revision = 0

    def before(self, *, observed_step, group, shard, pre_clip=None, scale=None):
        """Save a fresh baseline. Supply pre_clip and scale together to sample the current gradient."""
        return self._observe(observed_step, (group, shard, pre_clip, scale), None, None)

    def after(self, *, observed_step, applied, predicted_rms=None):
        """Compare once at the matching boundary. Use applied=None when unknown."""
        return self._observe(observed_step, None, applied, predicted_rms)

    def _admit(self, event):
        """Only an isolated interval can own a sample. Include busy calls in arrival order."""
        last, previous, pending = self._state
        history = tuple(self._events)
        cursor = next(i for i, item in enumerate(history) if item is last)
        active = [entry for entry in previous if entry[0] is not None]
        eligible = False
        for item in history[cursor + 1:]:
            starts, thread, step = item
            if item is not event:
                pending = None
            if starts is None:
                continue
            key = [True, thread, step]
            if starts:
                if len(active) == 64:
                    raise ValueError
                eligible = not active
                active.append(item)
            elif key in active:
                active.remove(key)
                eligible = not active and pending is not None
            else:
                eligible = False
        # Interruption before publication leaves the entire batch to replay.
        self._state = history[-1], tuple(active), None
        if not eligible or history[-1] is not event:
            raise ValueError
        return pending

    def _observe(self, step, start, applied, predicted):
        event = None
        try:
            if self._inputs._record is None or _compiling():
                return None
            event = [start is not None, threading.current_thread(), step if _ev_optimizer._index(step) else None]
            self._events.append(event)
            # Reserve in one operation. The event identifies the owner even if
            # the job interrupts immediately after acquisition or during release.
            if self._owner.setdefault(None, event) is event:
                status = self._process(event, step, start, applied, predicted)
                self._owner.clear()
            else:
                status = "busy"
            return status
        except BaseException as error:
            if event is not None and self._owner.get(None) is event:
                self._owner.clear()
            if isinstance(error, Exception) and not _job_exception(error):
                return "capture_failed"
            if event is not None and start is not None:
                event[0] = None
            raise

    def _process(self, event, step, start, applied, predicted):
        try:
            pending = self._admit(event)
            result = self._read(step, start, applied, predicted, pending)
            if self._events[-1] is not event:
                raise ValueError
            if start is not None:
                self._state = event, self._state[1], result
                return None
            facts, aliases = result
            return self._inputs.parameter(self._entity, facts, aliases=aliases)
        except Exception as error:
            self._identity = None
            if _job_exception(error):
                raise
            if start is not None and type(error) is _Unmaterialized:
                event[0] = None
            self._inputs._record("parameter", dict(source="optimizer", version=1, kind="calls",
                                                   value=None, reason="unavailable"))
            return "unavailable"

    def _read(self, step, start, applied, predicted, pending):
        if not _ev_optimizer._index(step) or not _ev_optimizer._index(self._samples) or not 1 <= self._samples <= 4096:
            raise ValueError
        parameter, aliases, owner, identity = _selection(self._model, self._name, self._optimizers, self._roots)
        if any(ref() is None for ref in self._references):
            self._identity = None
        if start is not None:
            if identity != self._identity:
                self._revision += 1
                self._identity = identity
                self._references = weakref.ref(parameter), weakref.ref(parameter.untyped_storage())
            group, shard, pre_clip, scale = start
            positions = sample_positions(self._name, parameter.numel(), self._samples)
            values = _sample(parameter, parameter.shape, positions)
            facts = dict(owner, observed_step=step, group=group, shard=shard, revision=self._revision,
                         trainable=parameter.requires_grad, dtype=_DTYPES[parameter.dtype],
                         size=parameter.numel(), count=len(values), pre_l2=math.hypot(*values), replay=True)
            if len(values) < parameter.numel():
                support = str((tuple(parameter.shape), positions)).encode("ascii")
                facts["positions_id"] = int.from_bytes(hashlib.sha256(support).digest()[:8], "big") >> 1
            if (pre_clip is None) != (scale is None):
                raise ValueError
            if pre_clip is not None:
                facts.update(pre_clip=pre_clip, scale=scale)
                try:
                    grad = _sample(parameter.grad, parameter.shape, positions)
                    facts["grad_l2"] = math.hypot(*grad)
                except Exception as error:
                    if _job_exception(error):
                        raise
                    facts["grad_unavailable"] = True
            return positions, values, facts
        positions, before, facts = pending
        if identity != self._identity:
            raise ValueError
        after = _sample(parameter, parameter.shape, positions)
        facts.update(post_l2=math.hypot(*after), compared=len(before),
                     changed=sum(a != b for a, b in zip(before, after)))
        if applied is not None:
            facts["applied"] = applied
            if applied is True:
                _displacement(before, after, facts)
        if owner:
            optimizer = self._optimizers[owner["optimizer"]]
            facts.update(_moments(optimizer, owner["group_id"], parameter, positions))
        if predicted is not None:
            facts["predicted_rms"] = predicted
        return facts, aliases
