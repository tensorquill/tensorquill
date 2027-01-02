"""Collect a bounded sequence of module events on the model device."""

from __future__ import annotations

import json
import math
import weakref

import torch

from . import capture_phases
from .capture_routers import _count_width, _index_range_problem, _router_source, _tokens
from .capture_stats import _evaluating, _NotRecomputed, _real, _restore_versions, _scaled_l2
from .evidence_passes import MAX_BYTES, EXPERTS, FORWARDS, TARGETS, TRIPS, Passes


_BEGIN, _END, _ENTER, _EXIT = range(1, 5)
_SEEN, _READ, _BYPASS = range(3)
_BASE = 5
# Overflow writes land beyond the readable prefix, also for a full router row.
_RESERVE = 2 * EXPERTS + 11


def _targets(passes, selected, routers):
    def inside(name):
        return name == passes.block or name.startswith(passes.block + ".")

    return [(name, None) for name, _ in selected if inside(name)] + [
        (name, spec) for name, spec in routers.items() if inside(name)
    ]


def plan_passes(passes, modules, selected, routers):
    if passes is None:
        return None
    if (not isinstance(passes, Passes) or type(passes.block) is not str
            or not passes.block or passes.block not in modules):
        raise ValueError("passes needs a Passes declaration naming a repeated submodule")
    if passes.expected is not None and (type(passes.expected) is not int or not 0 <= passes.expected <= TRIPS):
        raise ValueError("passes.expected must be None or an integer from 0 through 8")
    if type(passes.same_population) is not bool:
        raise ValueError("passes.same_population must be True or False")
    targets = _targets(passes, selected, routers)
    if not targets:
        raise ValueError("select the repeated block or one of its children in layers= or routers=")
    if len(targets) > TARGETS or any(spec and spec.n_experts > EXPERTS for _, spec in targets):
        raise ValueError(f"pass detail supports up to {TARGETS} targets and {EXPERTS} experts per router")
    bypasses = {} if passes.bypasses is None else dict(passes.bypasses)
    for name, proof in bypasses.items():
        if (type(name) is not str or type(proof) is not str or proof not in modules or proof == name
                or not proof.startswith(passes.block + ".") or name == passes.block
                or name not in {target for target, _ in targets}):
            raise ValueError("passes.bypasses needs a selected child and a distinct fused module in the block")
    return Passes(passes.block, passes.expected, passes.same_population, bypasses)


def declaration(passes, shown):
    return {"block": shown(passes.block), "expected": passes.expected, "same_population": passes.same_population,
            "bypasses": {shown(name): shown(marker) for name, marker in passes.bypasses.items()}}


def _append(buffer, values):
    if torch._C._current_graph_task_id() != -1:
        return
    offset = buffer[:1]
    try:
        index = torch.arange(1, values.numel() + 1, device=buffer.device)
        buffer.scatter_(0, index + offset.clamp(0, buffer.numel() - _RESERVE - 1), values)
        offset.add_(values.numel())
    except Exception as error:  # noqa: BLE001
        if capture_phases._from_signal_handler(error):
            raise
        offset.fill_(buffer.numel())


@torch.library.custom_op("tensorquill::pass_append", mutates_args={"buffer"})
def _pass_append(buffer: torch.Tensor, values: torch.Tensor) -> None:
    _append(buffer, values)


@_pass_append.register_fake
def _pass_append_fake(buffer, values):
    pass


@torch.compiler.allow_in_graph
def _write(buffer: torch.Tensor, values: torch.Tensor) -> None:
    if not _real(buffer):
        with _NotRecomputed():
            _pass_append(buffer, values)
    else:
        version = buffer._version
        _append(buffer, values)
        _restore_versions((buffer,), (version,))


class _Target:
    def __init__(self, buffer, index):
        self.buffer = buffer
        self.seen = torch.full((1,), _BASE + 3 * index + _SEEN, device=buffer.device, dtype=torch.int64)
        self.read = self.seen + 1

    def observe(self):
        _write(self.buffer, self.seen)

    def activation(self, xf, mean, std, peak, zfrac):
        if xf.device != self.buffer.device:
            return
        scaled, norm = _scaled_l2(xf, peak)
        if xf.device.type != "cpu" and xf.numel() > 1:
            # Accelerator variance can overflow even when the final standard deviation fits.
            scaled_std, scaled_mean = torch.std_mean(scaled)
            std, mean = peak * scaled_std, peak * scaled_mean
        values = torch.stack((mean, std, peak, zfrac, peak * norm))
        _write(self.buffer, torch.cat((self.read, torch.full_like(self.read, xf.numel()),
                                       values.view(torch.int32).long())))

    def routing(self, args, hits):
        tokens = _tokens(args)
        _write(self.buffer, torch.cat((self.read, torch.full_like(self.read, -1 if tokens is None else tokens), hits)))


def _marker(buffer, phase, code):
    event = torch.full((1,), code, dtype=torch.int64, device=buffer.device)

    def mark(module, args, output=None):
        if torch.compiler.is_compiling():
            if not _evaluating(module, phase):
                _write(buffer, event)
            return
        try:
            if phase.live and not _evaluating(module, phase):
                _write(buffer, event)
        except Exception as error:  # noqa: BLE001
            if capture_phases._from_signal_handler(error):
                raise

    return mark


class PassCapture:
    """Recording only. All event interpretation runs on the writer from the existing transfer."""

    def __init__(self, plan, modules, device, every):
        self.options = plan.passes
        self.modules = {name: weakref.ref(modules[name]) for name in
                        (self.options.block, *self.options.bypasses.values())}
        self.targets = _targets(self.options, plan.selected, plan.routers)
        width = 2 + sum(8 if spec is None else _count_width(spec) + 3 for _, spec in self.targets)
        width += len(self.options.bypasses)
        words = min(65536, (64 << 20) // (8 * (every + 1)),
                    1 + _RESERVE + FORWARDS * (2 + width * (self.options.expected or TRIPS)))
        if words <= _RESERVE + 1:
            raise ValueError("reduce every= to fit pass detail within the 64 MiB device budget")
        self.buffer = torch.zeros(words, device=device, dtype=torch.int64)
        self.outputs = {(name, spec is not None): _Target(self.buffer, i)
                        for i, (name, spec) in enumerate(self.targets)}

    def matches(self, plan, modules, every):
        current = _targets(plan.passes, plan.selected, plan.routers)
        return (self.options == plan.passes and self.buffer.numel() * 8 * (every + 1) <= (64 << 20)
                and [(name, spec is not None) for name, spec in current] == list(self.outputs)
                and all(ref() is modules.get(name) for name, ref in self.modules.items()))

    def install(self, model, handles, phase):
        block = self.modules[self.options.block]()
        for module, begin, end in ((model, _BEGIN, _END), (block, _ENTER, _EXIT)):
            handles.append(module.register_forward_pre_hook(_marker(self.buffer, phase, begin)))
            handles.append(module.register_forward_hook(_marker(self.buffer, phase, end)))
        for i, (name, _) in enumerate(self.targets):
            if name in self.options.bypasses:
                proof = self.modules[self.options.bypasses[name]]()
                handles.append(proof.register_forward_hook(_marker(self.buffer, phase, _BASE + 3 * i + _BYPASS)))

    def record(self, buffer, shown):
        result = declaration(self.options, shown)
        targets = []
        for name, spec in self.targets:
            target = {"name": shown(name), "kind": "activation" if spec is None else "routing", "calls": []}
            if spec is not None:
                target.update(experts=spec.n_experts, top_k=spec.top_k)
            targets.append(target)
        forwards = []
        reasons = set()
        result.update(targets=targets, forwards=forwards)
        limit = buffer.numel() - _RESERVE - 1
        total = int(buffer[0])
        if total > limit:
            reasons.add("capture_limit")
        pos, size = 1, min(limit, total)
        depth = trips = 0
        active = invalid = False
        pending = {}
        while pos <= size:
            code = int(buffer[pos])
            pos += 1
            if code == _BEGIN:
                depth += 1
                if depth == 1:
                    trips, active, invalid = 0, False, False
                    pending = {}
                else:
                    invalid = True
            elif code == _END:
                if depth == 0:
                    reasons.add("ambiguous_boundary")
                    continue
                depth -= 1
                if depth:
                    continue
                if len(forwards) >= FORWARDS:
                    reasons.add("capture_limit")
                    break
                if active or invalid:
                    reasons.add("ambiguous_boundary")
                    forwards.append(0)
                    continue
                if trips > TRIPS:
                    reasons.add("capture_limit")
                    break
                forwards.append(trips)
                for (idx, ordinal), values in pending.items():
                    for invocation, value in enumerate(values, 1):
                        call = {"forward": len(forwards), "ordinal": ordinal, **value}
                        if len(values) > 1:
                            call["invocation"] = invocation
                        targets[idx]["calls"].append(call)
            elif code == _ENTER:
                if not depth:
                    reasons.add("ambiguous_boundary")
                invalid |= active
                active = True
                trips += 1
            elif code == _EXIT:
                invalid |= not active
                active = False
            elif _BASE <= code < _BASE + 3 * len(targets):
                idx, kind = divmod(code - _BASE, 3)
                key = idx, trips
                if kind == _READ:
                    spec = self.targets[idx][1]
                    end = pos + 1 + (5 if spec is None else _count_width(spec))
                    if end > size + 1:
                        break
                    payload, pos = buffer[pos:end], end
                if not depth or not active:
                    reasons.add("ambiguous_boundary")
                    continue
                values = pending.setdefault(key, [])
                if kind == _READ:
                    if values and values[-1] == {"reason": "unreadable"}:
                        values[-1] = _measurement(spec, payload)
                    else:
                        invalid = True
                elif kind == _BYPASS:
                    if values:
                        reasons.add("ambiguous_boundary")
                    else:
                        values.append({"reason": "bypassed"})
                else:
                    if values and values[0].get("reason") == "bypassed":
                        values.clear()
                        reasons.add("ambiguous_boundary")
                    if len(values) >= TRIPS:
                        reasons.add("capture_limit")
                        break
                    values.append({"reason": "unreadable"})
            else:
                invalid = True
                break
        if (depth and total <= limit) or invalid:
            reasons.add("ambiguous_boundary")
        result["not_checked"] = sorted(reasons)
        while len(json.dumps(result)) > MAX_BYTES:
            if not forwards:
                return {"not_checked": ["capture_limit"]}
            reasons.add("capture_limit")
            result["not_checked"] = sorted(reasons)
            del forwards[len(forwards) // 2:]
            for target in targets:
                target["calls"] = [v for v in target["calls"] if v["forward"] <= len(forwards)]
        return result


def _measurement(spec, payload):
    count = int(payload[0])
    if spec is None:
        values = payload[1:].int().view(torch.float32).tolist()
        if all(math.isfinite(x) for x in values):
            return dict(elements=count, mean=values[0], std=values[1], amax=values[2],
                        zero_fraction=values[3], l2=values[4])
    else:
        hits = payload[1:]
        if not _index_range_problem(spec, hits, 1, [0]):
            return dict(tokens=None if count < 0 else count, counts=hits[:spec.n_experts].tolist(),
                        **_router_source(spec, hits, 1))
    return {"reason": "unreadable"}
