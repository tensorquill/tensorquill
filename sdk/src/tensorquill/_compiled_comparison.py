"""Experimental eager and compiled comparisons on a private reconstruction of a model."""
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import torch
from torch import nn


_TORCH_VERSION = torch.__version__


def _unavailable(reason, **settings):
    return dict(experimental=True, status="unavailable", reason=reason, cases=[], backend_callable=None,
                graphs=None, compiled_entries=None, torch_version=_TORCH_VERSION, device=None, dtype=None,
                matmul_precision=None, autocast=None, training=None, seed=None,
                backend=settings.get("backend"), atol=settings.get("atol"), rtol=settings.get("rtol"),
                lr=settings.get("lr"))


def compare_compiled(factory, *, blocks, backend, atol=1e-7, rtol=1e-5, lr=None) -> dict:
    """Experimentally compare a reconstructed FP32 model before training in a fresh interpreter.

    A trusted 'module:function' returns an uncompiled model and up to eight (input, target)
    pairs on one CPU or CUDA device. Give the names of blocks in completion order. Each must
    run once and return a single tensor. Use aot_eager or inductor. A target requests MSE.
    A positive lr requests gradients and plain SGD updates and repeats all cases from the
    first eager update. Only the instrumented forward is passed to torch.compile.
    For multi-element comparisons, peaks records support inside and outside
    tolerance, with one or two [absolute, relative] error pairs per populated
    class. These pairs retain both extrema, including their companion errors.
    """
    request: dict = {}
    try:
        if type(backend) is not str or backend not in ("aot_eager", "inductor"):
            return _unavailable("unsupported_backend")
        if (type(factory) is not str or factory.count(":") != 1
                or not all(part.isidentifier() for part in factory.split(":")[0].split("."))
                or not factory.split(":")[1].isidentifier()
                or type(blocks) not in (list, tuple) or not blocks
                or any(type(n) not in (float, int) or not math.isfinite(n) or n < 0
                       for n in (atol, rtol, 1 if lr is None else lr)) or lr == 0):
            return _unavailable("invalid_options")
        if len(blocks) > 16 or len(factory.encode()) > 256:
            return _unavailable("limit_exceeded")
        if any(type(b) is not str or not b for b in blocks) or len(set(blocks)) != len(blocks):
            return _unavailable("invalid_options")
        if any(len(b.encode()) > 256 for b in blocks):
            return _unavailable("limit_exceeded")
        request = dict(factory=factory, blocks=blocks, backend=backend, atol=atol, rtol=rtol, lr=lr)
        with tempfile.TemporaryDirectory() as folder:
            result = Path(folder) / "result.json"
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path),
                       TORCHINDUCTOR_CACHE_DIR=str(Path(folder) / "inductor"),
                       TRITON_CACHE_DIR=str(Path(folder) / "triton"))
            subprocess.run([sys.executable, "-c", "from tensorquill._compiled_comparison import _worker; _worker()",
                            str(result)], input=json.dumps(request), text=True, env=env, timeout=300, check=True)
            report = json.loads(result.read_text())
            if _valid_result(report, request):
                return report
    except subprocess.TimeoutExpired:
        return _unavailable("timeout", **request)
    except Exception:
        return _unavailable("worker_failed", **request)
    return _unavailable("worker_failed", **request)


def _valid_result(report, request):
    from .offline_traces import _error_peaks

    if report.keys() != _unavailable(None).keys() or report["experimental"] is not True:
        return False
    cases = report["cases"]
    for case in cases:
        for row in case["comparisons"]:
            if row["status"] == "unavailable":
                if (report["status"] != "unavailable" or not row["reason"] or "peaks" in row
                        or any(row[k] is not None for k in ("outside", "elements", "max_abs", "max_rel"))):
                    return False
            else:
                _error_peaks(row)
                if (row["reason"] is not None or row["elements"] != math.prod(row["shape"])
                        or row["status"] != ("different" if row["outside"] else "agree")):
                    return False
    if report["status"] == "unavailable":
        return bool(report["reason"])
    states = 2 if request["lr"] is not None else 1
    width, remainder = divmod(len(cases), states)
    if (remainder or not 1 <= width <= 8 or report["compiled_entries"] != 3 * len(cases)
            or report["graphs"] <= 0 or report["graphs"] != sum(c["graphs"] for c in cases)
            or report["backend"] != request["backend"] or not report["backend_callable"]):
        return False
    different = False
    for i, case in enumerate(cases):
        if (case["state"], case["case"], case["warmup_entries"], case["compiled_entries"]) != (
                i // width, i % width, 1, 2):
            return False
        rows = case["comparisons"]
        if [r["name"] for r in rows if r["kind"] == "block"] != list(request["blocks"]):
            return False
        kinds = [r["kind"] for r in rows]
        if kinds.count("output") != 1 or kinds.count("loss") != int(case["target_shape"] is not None):
            return False
        if states == 2:
            grads = [r["name"] for r in rows if r["kind"] == "gradient"]
            if "loss" not in kinds or not grads or grads != [r["name"] for r in rows if r["kind"] == "update"]:
                return False
        differs = any(r["outside"] for r in rows)
        if case["status"] != ("different" if differs else "agree"):
            return False
        different |= differs
    return report["status"] == ("different" if different else "agree")


def _worker():
    request = json.load(sys.stdin)
    module, name = request.pop("factory").split(":")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    random.seed(0)
    if sys.modules.get("numpy") is not None:
        sys.modules["numpy"].random.seed(0)
    try:
        model, cases = getattr(importlib.import_module(module), name)()
    except Exception:
        result = _unavailable("factory_failed", **request)
    else:
        try:
            result = _compare(model, cases, **request)
        except _Refusal as error:
            result = _unavailable(str(error), **request)
        except Exception:
            result = _unavailable("execution_failed", **request)
    Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False))


class _Refusal(Exception):
    pass


_MAX_ELEMENTS = 262144
_HOOKS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


def _tensor(t, device):
    if type(t) not in (torch.Tensor, nn.Parameter) or t.layout != torch.strided or t.is_nested:
        raise _Refusal("unsupported_model")
    if t.device.type not in ("cpu", "cuda") or t.device != device:
        raise _Refusal("unsupported_device")
    if t.dtype != torch.float32:
        raise _Refusal("unsupported_precision")
    if t.ndim > 8 or t.numel() > _MAX_ELEMENTS:
        raise _Refusal("limit_exceeded")
    if not t.numel():
        raise _Refusal("unsupported_output")


def _configuration(model):
    base = vars(nn.Module())
    signature: list[tuple] = []
    for name, module in model.named_modules():
        options = {k: v for k, v in vars(module).items() if k not in base}
        if not all(_immutable(v) for v in options.values()):
            raise _Refusal("unsupported_model")
        hooks = tuple(tuple(getattr(module, key).items()) for key in _HOOKS)
        signature.append((name, id(module), module.training, options, hooks))
    for name, p in (*model.named_parameters(), *model.named_buffers()):
        signature.append((name, id(p), p.data_ptr(), p.shape, p.stride(), p.dtype, p.device, p.requires_grad))
    return signature


def _immutable(value):
    if isinstance(value, tuple):
        return all(_immutable(part) for part in value)
    return type(value) in (type(None), bool, int, float, str, torch.dtype, torch.device)


def _validate(model, cases, blocks, lr):
    if not isinstance(model, nn.Module):
        raise _Refusal("unsupported_model")
    if not isinstance(cases, (list, tuple)) or not cases:
        raise _Refusal("invalid_options")
    if len(cases) > 8:
        raise _Refusal("limit_exceeded")
    device = None
    inputs = set()
    for pair in cases:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not isinstance(pair[0], torch.Tensor):
            raise _Refusal("invalid_options")
        x, target = pair
        device = device or x.device
        _tensor(x, device)
        storage = x.untyped_storage().data_ptr()
        inputs.add(storage)
        if target is not None:
            _tensor(target, device)
            target_storage = target.untyped_storage().data_ptr()
            if storage == target_storage:
                raise _Refusal("unsupported_model")
            inputs.add(target_storage)
        elif lr is not None:
            raise _Refusal("invalid_options")
    modules = dict(model.named_modules(remove_duplicate=False))
    if len(modules) > 256 or any(len(n.encode()) > 256 for n in modules):
        raise _Refusal("limit_exceeded")
    if any(name not in modules for name in blocks):
        raise _Refusal("missing_block")
    if len(set(map(id, modules.values()))) != len(modules):
        raise _Refusal("unsupported_model")
    if any(getattr(nn.modules.module, "_global" + key, None) for key in _HOOKS):
        raise _Refusal("unsupported_model")
    for module in modules.values():
        if (module._compiled_call_impl is not None or hasattr(module, "_orig_mod")
                or any(getattr(module, key) for key in _HOOKS)):
            raise _Refusal("unsupported_model")
        if isinstance(module, nn.modules.dropout._DropoutNd) and module.training and module.p:
            raise _Refusal("stochastic")

    params = list(model.named_parameters(remove_duplicate=False))
    buffers = list(model.named_buffers(remove_duplicate=False))
    if max(len(params), len(buffers)) > 64:
        raise _Refusal("limit_exceeded")
    seen = inputs
    total = 0
    for name, t in params + buffers:
        if (type(t) not in (torch.Tensor, nn.Parameter) or t.layout != torch.strided or t.is_nested
                or t.is_inference() or t.is_quantized or not t.numel()):
            raise _Refusal("unsupported_model")
        storage = t.untyped_storage().data_ptr()
        if storage in seen:
            raise _Refusal("unsupported_model")
        if t._backward_hooks or getattr(t, "_post_accumulate_grad_hooks", None):
            raise _Refusal("unsupported_model")
        if t.device != device:
            raise _Refusal("unsupported_device")
        if t.dtype != torch.float32 and (isinstance(t, nn.Parameter) or t.is_floating_point() or t.is_complex()):
            raise _Refusal("unsupported_precision")
        total += t.numel()
        if len(name.encode()) > 256 or total > 16777216:
            raise _Refusal("limit_exceeded")
        seen.add(storage)
    return device


class _Block:
    def __init__(self, module, device, cursor, position):
        self.values = torch.empty(_MAX_ELEMENTS, dtype=torch.float32, device=device)
        self.meta = torch.zeros(12, dtype=torch.long, device=device)
        self.cursor, self.position = cursor, position
        module.register_forward_hook(self.observe)

    def observe(self, module, args, output):
        self.meta[0].add_(1)
        self.meta[1].copy_(self.cursor)
        self.cursor.add_(1)
        if output is None:
            self.meta[2] = 1
        elif (type(output) is not torch.Tensor or output.layout != torch.strided or output.is_nested
              or output.dtype != torch.float32 or output.device != self.values.device or not output.numel()):
            self.meta[2] = 2
        elif output.ndim > 8 or output.numel() > _MAX_ELEMENTS:
            self.meta[2] = 3
        else:
            self.meta[3] = output.ndim
            for i, size in enumerate(output.shape):
                self.meta[i + 4] = size
            self.values[:output.numel()].copy_(output.detach().reshape(-1))

    def read(self):
        visits, order, error, rank, *dims = self.meta.tolist()
        if visits != 1:
            return "missing_block" if not visits else "repeated_block"
        if order != self.position:
            return "block_order"
        if error:
            return ("missing_output", "unsupported_output", "limit_exceeded")[error - 1]
        shape = dims[:rank]
        return self.values[:math.prod(shape)].view(shape).clone()


def _snapshot(model):
    return {name: p.detach().clone() for name, p in (*model.named_parameters(), *model.named_buffers())}


class _RandomState:
    def __init__(self, device):
        self.device = device
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        self.python = random.getstate()
        self.numpy = sys.modules.get("numpy")
        if self.numpy is not None:
            self.array = self.numpy.random.get_state()

    def restore(self):
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda, self.device)
        random.setstate(self.python)
        if self.numpy is not None:
            self.numpy.random.set_state(self.array)

    def check(self):
        if (not torch.equal(self.cpu, torch.get_rng_state()) or self.python != random.getstate()
                or self.cuda is not None and not torch.equal(self.cuda, torch.cuda.get_rng_state(self.device))):
            raise _Refusal("rng_changed")
        if self.numpy is not None:
            now = self.numpy.random.get_state()
            if now[2:] != self.array[2:] or not self.numpy.array_equal(now[1], self.array[1]):
                raise _Refusal("rng_changed")


def _check_settings(model, config, device):
    if (_configuration(model) != config or not torch.are_deterministic_algorithms_enabled()
            or torch.get_float32_matmul_precision() != "highest" or torch.is_autocast_enabled(device.type)):
        raise _Refusal("state_changed")


def _run(model, runner, slots, state, pair, lr, rng, config):
    source, target = pair
    x = source.detach().clone().requires_grad_(source.requires_grad)
    with torch.no_grad():
        for name, p in (*model.named_parameters(), *model.named_buffers()):
            p.copy_(state[name])
            if not torch.equal(p, state[name]):
                raise _Refusal("nonfinite" if not torch.isfinite(state[name]).all() else "state_changed")
    for p in model.parameters():
        p.grad = None
    for slot in slots.values():
        slot.meta.zero_()
        slot.cursor.zero_()
    _check_settings(model, config, x.device)
    rng.restore()
    try:
        output = runner(x)
    except Exception as error:
        raise _Refusal("execution_failed" if runner is model else "compile_failed") from error
    rng.check()
    _check_settings(model, config, x.device)
    if not torch.isfinite(source).all():
        raise _Refusal("nonfinite")
    if not torch.equal(x, source) or any(not torch.equal(p, state[n]) for n, p in model.named_parameters()):
        raise _Refusal("state_changed")
    values = {("block", name): slot.read() for name, slot in slots.items()}
    try:
        if output is None:
            raise _Refusal("missing_output")
        if type(output) is not torch.Tensor:
            raise _Refusal("unsupported_output")
        _tensor(output, source.device)
        values["output", "output"] = output.detach().clone()
    except _Refusal as error:
        values["output", "output"] = str(error)
    for name, b in model.named_buffers():
        values["buffer", name] = b.detach().clone()
    if target is not None:
        if isinstance(values["output", "output"], str):
            values["loss", "mse"] = values["output", "output"]
        elif output.shape != target.shape:
            values["loss", "mse"] = "shape_mismatch"
        else:
            loss = nn.functional.mse_loss(output, target.detach().clone())
            values["loss", "mse"] = loss.detach()
            if lr is not None:
                trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
                if loss.requires_grad:
                    loss.backward()
                if not trainable:
                    values["gradient", None] = "missing_gradient"
                else:
                    torch.optim.SGD(model.parameters(), lr=lr, foreach=False, fused=False).step()
                    for name, p in trainable:
                        if p.grad is None:
                            values["gradient", name] = values["update", name] = "missing_gradient"
                        else:
                            values["gradient", name] = p.grad.detach().clone()
                            values["update", name] = p.detach() - state[name]
    rng.check()
    _check_settings(model, config, x.device)
    for key, value in values.items():
        if not isinstance(value, str) and not torch.isfinite(value).all():
            values[key] = "nonfinite"
    return values


def _peaks(error, relative, mask, count):
    """Keep the largest companion error at each maximum, independent of row order."""
    if not count:
        return dict(count=0, pairs=[])
    absolute = torch.where(mask, error, -1.).max()
    ratio = torch.where(mask, relative, -1.).max()
    at_absolute = torch.where(mask & (error == absolute), relative, -1.).max()
    at_ratio = torch.where(mask & (relative == ratio), error, -1.).max()
    first, second = torch.stack((absolute, at_absolute, at_ratio, ratio)).view(2, 2).tolist()
    return dict(count=count, pairs=[first] if first == second else [first, second])


def _summary(key, eager, actual, atol, rtol):
    reason = None
    if isinstance(eager, str) or isinstance(actual, str):
        reason = eager if isinstance(eager, str) else actual
    elif eager.shape != actual.shape or eager.dtype != actual.dtype:
        reason = "shape_mismatch"
    if reason:
        return dict(kind=key[0], name=key[1], status="unavailable", reason=reason, shape=None, elements=None,
                    max_abs=None, max_rel=None, outside=None)
    reference = eager.double()
    error = (actual.double() - reference).abs()
    if eager.is_floating_point():
        different = error > atol + rtol * reference.abs()
    else:
        different = actual != eager
        if eager.dtype == torch.uint64:
            # Each word difference is exact. Only the final sum can round.
            left, right = eager.view(torch.int64), actual.view(torch.int64)
            mask = 2**32 - 1
            high = ((left >> 32) & mask) - ((right >> 32) & mask)
            low = (left & mask) - (right & mask)
            error = (high.double() * 2**32 + low.double()).abs()
        else:
            # Opposite signs can overflow a signed difference.
            left, right = eager.long(), actual.long()
            error = torch.where((left < 0) == (right < 0), (left - right).double().abs(), error)
    outside = int(different.sum())
    relative = error / reference.abs().clamp_min(1e-12)
    row = dict(kind=key[0], name=key[1], shape=list(eager.shape), elements=eager.numel(),
               max_abs=float(error.max()), max_rel=float(relative.max()),
               outside=outside, status="different" if outside else "agree", reason=None)
    if eager.numel() > 1:
        row["peaks"] = dict(inside=_peaks(error, relative, ~different, eager.numel() - outside),
                            outside=_peaks(error, relative, different, outside))
    return row


def _repeat(first, second):
    if first.keys() != second.keys():
        raise _Refusal("unstable_repeat")
    for key, value in first.items():
        repeated = second[key]
        if isinstance(value, str) or isinstance(repeated, str):
            if type(value) is not type(repeated) or value != repeated:
                raise _Refusal("unstable_repeat")
            continue
        if value.dtype != repeated.dtype or not torch.equal(value, repeated):
            raise _Refusal("unstable_repeat")


class _Backend:
    def __init__(self, backend):
        from torch._dynamo.backends.registry import lookup_backend

        self.compiler = lookup_backend(backend)
        self.graphs = self.entries = 0

    def __call__(self, graph, inputs):
        self.graphs += 1
        execute = self.compiler(graph, inputs)

        def counted(*args):
            result = execute(*args)
            self.entries += 1
            return result

        return counted


def _compare(model, cases, blocks, backend, atol, rtol, lr):
    device = _validate(model, cases, blocks, lr)
    cursor = torch.zeros((), device=device, dtype=torch.long)
    slots = {name: _Block(model.get_submodule(name), device, cursor, index) for index, name in enumerate(blocks)}
    rng = _RandomState(device)
    try:
        counter = _Backend(backend)
    except Exception as error:
        raise _Refusal("unsupported_backend") from error
    try:
        compiled = torch.compile(model, backend=counter, fullgraph=True, dynamic=False)
    except Exception as error:
        raise _Refusal("compile_failed") from error
    config = _configuration(model)
    results: list[dict] = []
    report = dict(experimental=True, torch_version=_TORCH_VERSION, backend=backend, cases=results,
                  backend_callable=counter.compiler.__module__ + "." + counter.compiler.__qualname__,
                  device=str(device), dtype="float32", atol=atol, rtol=rtol, lr=lr, status="agree", reason=None)
    report.update(training={name: m.training for name, m in model.named_modules()},
                  seed=0, matmul_precision=torch.get_float32_matmul_precision(),
                  autocast=torch.is_autocast_enabled(device.type))
    state = _snapshot(model)
    following = None
    for s in range(1 if lr is None else 2):
        for i, pair in enumerate(cases):
            x, target = pair
            start = counter.graphs
            case: dict = dict(state=s, case=i, input_shape=list(x.shape), warmup_entries=0, compiled_entries=0,
                        target_shape=None if target is None else list(target.shape), first_difference=None,
                        comparisons=[], status="agree", reason=None)
            results.append(case)
            try:
                if state is None:
                    raise _Refusal("missing_reference")
                def run(runner):
                    return _run(model, runner, slots, state, pair, lr, rng, config)

                eager = run(model)
                _repeat(eager, run(model))
                if s == 0 and following is None and not any(isinstance(v, str) for v in eager.values()):
                    following = _snapshot(model)
                for phase in ("warmup_entries", "compiled_entries", "compiled_entries"):
                    before = counter.entries
                    try:
                        actual = run(compiled)
                    finally:
                        count = counter.entries - before
                        case[phase] += count
                    if count != 1:
                        raise _Refusal("no_compiled_entry" if not count else "unexpected_entries")
                    if phase == "warmup_entries":
                        warmup = actual
                    else:
                        _repeat(warmup, actual)
                for key, value in eager.items():
                    row = _summary(key, value, actual.get(key, "missing_output"), atol, rtol)
                    case["comparisons"].append(row)
                    if row["reason"] and not case["reason"]:
                        case.update(status="unavailable", reason=row["reason"])
                    if row["outside"]:
                        if case["status"] != "unavailable":
                            case["status"] = "different"
                        if key[0] == "block" and case["first_difference"] is None:
                            case["first_difference"] = key[1]
            except _Refusal as error:
                case.update(status="unavailable", reason=str(error))
            case["graphs"] = counter.graphs - start
            if report["status"] == "agree" or (report["status"] == "different" and case["status"] == "unavailable"):
                report.update(status=case["status"], reason=case["reason"])
        state = following
    return dict(report, graphs=counter.graphs, compiled_entries=counter.entries)
