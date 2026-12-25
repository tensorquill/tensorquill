"""A model prepared for quantization-aware training, trained with fake quantization active, with TensorQuill's capture
off and on: the model, the proof that each completed update went through the fake quantizers, the prepared state
saved once and loaded by every process, the state compared between matched processes, the verdict on one run, and
the owner's hand-run check on a GPU.

Not collected by pytest (the leading underscore). `tests/test_qat_prepared.py` runs every part of it on the CPU with a
stand-in for TorchAO's `FakeQuantizedLinear` (`run_mode` included, in fresh processes), and with TorchAO's own
preparation where TorchAO can be imported. Run as a program it is the owner's hardware check, which has not been run:
one fresh process per mode, on one CUDA device.

    export CUBLAS_WORKSPACE_CONFIG=:4096:8   # cuBLAS refuses deterministic algorithms without it
    python -B tests/_qat_run.py --mode prepare --out <new folder>
    python -B tests/_qat_run.py --mode off --out <new folder>/off
    python -B tests/_qat_run.py --mode repeat-off --out <new folder>/repeat-off
    python -B tests/_qat_run.py --mode on --out <new folder>/on
    python -B tests/_qat_run.py --mode break --out <new folder>/break
    python -B tests/_qat_run.py --compare <new folder>/off <new folder>/on

`prepare` writes `prepared.pt` once: for each row, the prepared model's state dict, each fake quantizer's switch,
scale, zero point and initialization flag, and their digest. Every other mode loads `prepared.pt` from the folder
that holds its own `--out` folder, checks the digest, and trains each row twice from it: eagerly, with the proof, and
compiled (inductor on the GPU), without it, since hooks of the harness would be traced into the graph; a compiled
pass is measured by its graph breaks by reason, the graphs compiled from the model's frames and from capture's own
(`Graphs`), its records, and the hooks of the model before its first compiled call and after.
`break` trains each row eagerly only.
Each mode writes `result.json` and `state.pt` into its new folder (`on` and `break` also the records), prints what is
wrong, and exits 0 when it shows what it must (`verdict`), 1 otherwise, 2 when it cannot run (no CUDA device, TorchAO
or NumPy cannot be imported, no prepared state, a folder that already exists, a wrong command line).

The rows (each one a separate claim):

- `dynamic`: int8 activations per token, asymmetric, and int4 weights per group of 32, symmetric, their scales
  computed at every forward; capture's default selection.
- `range`: the same, with the weights' scales learned (range learning), first set by `initialize_fake_quantizers` on
  a seeded batch (the calibration, saved in `prepared.pt`). Capture is given `layers=["fc1", "fc2"]`: with its default,
  it would watch the weight quantizers, which hold the learned scales and output the quantized weights.

The proof is read without changing what training computes. A forward hook on each fake quantizer (a submodule a
prepared layer holds as `weight_fake_quantizer` or `activation_fake_quantizer`, the names TorchAO's
`FakeQuantizedLinear` gives them), registered once before training and never removed, returns nothing and reads
the quantizer's output while the step's graph is alive:

- "rounded": the graph from the quantizer's output reaches its input, and every path of it passes through a node of
  the rounding autograd function (TorchAO's `_Round`, matched by identity with the class the caller passes, never
  by a name), so the gradient that reaches the input went through the straight-through rounding;
- "changed": the input requires no gradient, so autograd records no node, and the output differs from the input;
- "passed through": the output equals the input (a quantizer disabled after preparation returns its input);
- "changed without rounding": the input requires a gradient and the output differs from it, but a path from the
  output reaches the input without the rounding, or none reaches it.

A step's proof is kept only once its update has completed. A walk from the loss alone would not do: with the first
layer's weight quantizer disabled, every path from the loss to that weight still passes through the next layer's
rounding of its input.

What each mode must show (nothing below has been measured on a GPU):

- `off`, `repeat-off`, `on`: for each row and each of the 6 updates, every quantizer "rounded" ("changed" for the
  first layer's input, which requires no gradient), each weight a finite nonzero gradient, a finite loss; the loaded
  state's digest equal to the saved one; deterministic algorithms on; the compiled pass's 6 finite losses, no hook
  added or removed after its first compiled call, and no frame of capture's compiled twice; for `on`, 6 records per
  row, each with both layers' statistics, in the eager pass and in the compiled one.
- `break`: fake quantization disabled after the prepared state is loaded (TorchAO's `disable_linear_fake_quant`):
  every quantizer "passed through" on every update, while the losses stay finite and every parameter still moves
  but the learned scales, which a disabled quantizer does not use and which keep their calibrated values.
- `--compare A B`: for each row and each compared thing (the start digest, losses, proofs, every update's gradients,
  the final parameters, buffers, optimizer state and quantizer state, the compiled pass's losses, graph breaks by
  reason and the graphs compiled from the model's frames, the synchronizations seen on the training thread), "equal",
  or the largest difference and where it is; and, where the model compiles whole (no break, one graph), no graph of
  capture's own in either run. Where the model breaks by itself, capture's forward hook is compiled as a frame of its
  own, with no break added: that is allowed, each frame once. It exits 0 only when everything is equal and both runs
  show what they must.

Numbers: `STEPS` 6, `LR` 1e-2, AdamW, batch 8, widths 64 and 8, seeds 0 (weights), 1 (data) and 7 (calibration):
chosen for the test, not measured. `PINS`: the versions the owner's run must install; TorchAO 0.18.0 is the version
whose QAT modules and test were read at tag v0.18.0 of the TorchAO repository on Dec 25, 2026 (`FakeQuantizedLinear`
in `qat/linear.py`, `IntxFakeQuantizer` in `qat/fake_quantizer.py`, `_Round` in `quant_primitives.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Callable, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

PINS = {"torch": "2.15.0", "torchao": "0.18.0"}
STEPS = 6
LR = 1e-2
RUN_ID = "qat"
ROWS = ("dynamic", "range")
MODES = ("prepare", "off", "repeat-off", "on", "break")
QUANTIZERS = (("weight_fake_quantizer", "weight"), ("activation_fake_quantizer", "input"))
PREPARED = "prepared.pt"


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class Qat(NamedTuple):
    """One implementation of the preparation: `prepare(model, row)`, `calibrate(model, batch)` for the range row, the
    rounding autograd function, and `disable(model)`."""

    prepare: Callable[[nn.Module, str], nn.Module]
    calibrate: Callable[[nn.Module, torch.Tensor], None]
    rounding: type
    disable: Callable[[nn.Module], None]


def torchao_qat() -> Qat:
    """TorchAO's preparation; raises ImportError when TorchAO, or the NumPy its `QATConfig` imports, is missing."""
    from torchao.prototype import qat as _prototype  # noqa: F401 QATConfig imports it, and it needs NumPy
    from torchao.quantization import quant_primitives, quantize_
    from torchao.quantization import qat as api
    from torchao.quantization.qat.linear import disable_linear_fake_quant

    def prepare(model: nn.Module, row: str) -> nn.Module:
        weight = (api.IntxFakeQuantizeConfig(torch.int4, group_size=32) if row == "dynamic" else
                  api.IntxFakeQuantizeConfig(torch.int4, group_size=32, is_dynamic=False, range_learning=True,
                                             scale_precision=torch.float32, zero_point_precision=torch.float32))
        quantize_(model, api.QATConfig(
            activation_config=api.IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False),
            weight_config=weight, step="prepare"))
        return model

    return Qat(prepare, lambda model, batch: api.initialize_fake_quantizers(model, (batch,)), quant_primitives._Round,
               lambda model: model.apply(disable_linear_fake_quant))


class _RoundStraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


class StandInFakeQuantizer(nn.Module):
    """Symmetric fake quantization per group, rounding with a straight-through function; with `learned`, its scale is
    a parameter set once by `calibrate`."""

    def __init__(self, bits: int, group: int, learned: bool = False) -> None:
        super().__init__()
        self.enabled, self.bits, self.group, self.learned = True, bits, group, learned
        self.scale: torch.Tensor | None = None
        self.zero_point: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        qmax = 2 ** (self.bits - 1) - 1
        grouped = x.reshape(-1, self.group)
        if not self.learned:
            with torch.no_grad():
                self.scale = (grouped.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-9)
                self.zero_point = torch.zeros_like(self.scale)
        elif not isinstance(self.scale, nn.Parameter):
            raise ValueError("calibrate the learned scale first")
        q = _RoundStraightThrough.apply(grouped / self.scale).clamp(-qmax - 1, qmax)
        return (q * self.scale).reshape(x.shape)


class StandInQuantizedLinear(nn.Linear):
    """Stands in for TorchAO's `FakeQuantizedLinear`: the input per row at 8 bits, the weight per group of 32 at 4."""

    def __init__(self, linear: nn.Linear, learned: bool) -> None:
        super().__init__(linear.in_features, linear.out_features)
        with torch.no_grad():
            self.weight.copy_(linear.weight)
            self.bias.copy_(linear.bias)
        self.activation_fake_quantizer = StandInFakeQuantizer(8, linear.in_features)
        self.weight_fake_quantizer = StandInFakeQuantizer(4, 32, learned)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.activation_fake_quantizer(x), self.weight_fake_quantizer(self.weight), self.bias)


def _stand_in_prepare(model: nn.Module, row: str) -> nn.Module:
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            setattr(model, name, StandInQuantizedLinear(child, learned=row == "range"))
    return model


def _stand_in_calibrate(model: nn.Module, batch: torch.Tensor) -> None:
    for module in model.modules():
        if isinstance(module, StandInQuantizedLinear) and module.weight_fake_quantizer.learned:
            quantizer, qmax = module.weight_fake_quantizer, 2 ** (module.weight_fake_quantizer.bits - 1) - 1
            with torch.no_grad():
                scale = (module.weight.reshape(-1, quantizer.group).abs().amax(dim=1, keepdim=True) / qmax)
            quantizer.scale = nn.Parameter(scale.clamp(min=1e-9))


def _stand_in_disable(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, StandInFakeQuantizer):
            module.enabled = False


STAND_IN = Qat(_stand_in_prepare, _stand_in_calibrate, _RoundStraightThrough, _stand_in_disable)


def _reaches(output: torch.Tensor, origin: torch.Tensor, cut: type | None) -> bool:
    """Whether the graph from `output` reaches `origin` (its node, or its accumulator for a leaf), not passing
    through a node of the autograd function `cut`."""
    seen, stack = set(), [output.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        if node is origin.grad_fn or getattr(node, "variable", None) is origin:
            return True
        seen.add(node)
        if cut is not None and getattr(node, "_forward_cls", None) is cut:
            continue
        stack.extend(n for n, _ in node.next_functions)
    return False


def observe(output: torch.Tensor, origin: torch.Tensor, rounding: type) -> str:
    """"rounded" when every path of the graph from the quantizer's output to its input passes through `rounding`."""
    if output is origin or torch.equal(output, origin):
        return "passed through"
    if not origin.requires_grad:
        return "changed"
    if _reaches(output, origin, None) and not _reaches(output, origin, rounding):
        return "rounded"
    return "changed without rounding"


class Quantizers:
    """The fake quantizers of `model`'s prepared layers, each observed by a forward hook registered here, once."""

    def __init__(self, model: nn.Module, rounding: type) -> None:
        self.rounding, self.seen = rounding, None
        self.names = []
        for layer, module in model.named_modules():
            for attribute, role in QUANTIZERS:
                quantizer = getattr(module, attribute, None)
                if isinstance(quantizer, nn.Module):
                    name = f"{layer}.{role}"
                    self.names.append(name)
                    quantizer.register_forward_hook(self._hook(name))

    def _hook(self, name: str) -> Callable:
        def hook(module, args, output):
            if self.seen is not None:
                self.seen.setdefault(name, []).append(observe(output, args[0], self.rounding))
        return hook

    def begin(self) -> None:
        self.seen = {}

    def end(self) -> dict[str, Any]:
        seen, self.seen = self.seen, None
        return {name: (values[0] if len(values) == 1 else values) for name, values in seen.items()}


def make_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)


def batches(steps: int, device: str | torch.device = "cpu") -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The seeded batches every process trains on, drawn on the host and moved to `device`."""
    g = torch.Generator().manual_seed(1)
    return [(torch.randn(8, 64, generator=g).to(device), torch.randint(0, 8, (8,), generator=g).to(device))
            for _ in range(steps)]


def train(model: nn.Module, quantizers: Quantizers | None, *, steps: int, session: Any = None,
          optimizer: torch.optim.Optimizer | None = None, device: str | torch.device = "cpu",
          before: Callable[[int, nn.Module], None] | None = None) -> dict[str, Any]:
    """`steps` updates on the seeded batches; `before(step, model)` runs before each forward. Returns the losses, each
    update's gradients, each completed update's proof and the optimizer. `quantizers` is None for a compiled model,
    whose hooks would be traced into the graph: such a run gives no proof."""
    optimizer = make_optimizer(model) if optimizer is None else optimizer
    losses, grads, proofs = [], [], []
    for step, (x, y) in enumerate(batches(steps, device)):
        if before is not None:
            before(step, model)
        optimizer.zero_grad()
        if quantizers is not None:
            quantizers.begin()
        loss = F.cross_entropy(model(x), y)
        proof = quantizers.end() if quantizers is not None else None
        loss.backward()
        if session is not None:
            session.record_training_loss(loss)
        grads.append({n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None})
        optimizer.step()
        losses.append(float(loss.detach()))
        proofs.append(proof)
    return {"losses": losses, "grads": grads, "proofs": proofs,
            "names": None if quantizers is None else list(quantizers.names), "optimizer": optimizer}


def verdict(run: dict[str, Any]) -> list[str]:
    """What is wrong with one run: each update must have a finite loss, every quantizer observed once and rounded
    (or changed, for an input that requires no gradient), and a finite nonzero gradient on every quantized weight."""
    problems = []
    for step, (loss, proof, grads) in enumerate(zip(run["losses"], run["proofs"], run["grads"])):
        if not math.isfinite(loss):
            problems.append(f"update {step}: the loss is not finite")
        for name in sorted(run["names"]):
            seen = proof.get(name)
            if seen is None:
                problems.append(f"update {step}: {name} was not quantized")
            elif seen == "passed through":
                problems.append(f"update {step}: {name} passed through its quantizer unchanged")
            elif seen not in ("rounded", "changed"):
                problems.append(f"update {step}: {name} was {seen}")
            if name.endswith(".weight"):
                grad = grads.get(name)
                if grad is None or not bool(torch.isfinite(grad).all()) or not bool(grad.abs().sum() > 0):
                    problems.append(f"update {step}: {name} has no finite nonzero gradient")
    return problems


def quantizer_state(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Each fake quantizer's switch, scale, zero point and initialization flag, copied to the host."""
    out = {}
    for name, module in model.named_modules():
        if hasattr(module, "enabled") and hasattr(module, "scale"):
            out[name] = {k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
                         for k, v in (("enabled", module.enabled), ("scale", module.scale),
                                      ("zero_point", getattr(module, "zero_point", None)),
                                      ("initialized", getattr(module, "_initialized", None)))}
    return out


def state(model: nn.Module, optimizer: torch.optim.Optimizer | None, run: dict[str, Any] | None = None) -> dict:
    """Everything compared between matched runs, copied to the host: parameters, buffers, each fake quantizer's
    state, the optimizer's state and, given a run, its losses, gradients and proofs."""
    out = {"parameters": {n: p.detach().cpu().clone() for n, p in model.named_parameters()},
           "buffers": {n: b.detach().cpu().clone() for n, b in model.named_buffers()},
           "quantizers": quantizer_state(model),
           "optimizer": None if optimizer is None else _host(optimizer.state_dict())}
    if run is not None:
        out.update(losses=run["losses"], grads=[_host(g) for g in run["grads"]], proofs=run["proofs"])
    return out


def _host(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _host(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_host(v) for v in value)
    return value


def _index(flat: int, shape: tuple[int, ...]) -> list[int]:
    out = []
    for size in reversed(shape):
        flat, rest = divmod(flat, size)
        out.append(rest)
    return out[::-1]


def differences(a: Any, b: Any, path: str = "") -> list[str]:
    """Each place where `a` and `b` differ, by its path; for tensors of one dtype and shape, the largest difference
    and its index. NaN beside NaN, or an infinity beside the same infinity, at one place is equal; an integer
    difference too small for a double is still named, with the difference 0.0."""
    where = path or "the state"
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return [f"{where} differs: {type(a).__name__} against {type(b).__name__}"]
        if a.dtype != b.dtype or a.shape != b.shape:
            return [f"{where} differs: {a.dtype} {tuple(a.shape)} against {b.dtype} {tuple(b.shape)}"]
        same = (a == b).reshape(-1)
        if a.is_floating_point():
            same |= (torch.isnan(a) & torch.isnan(b)).reshape(-1)
        if bool(same.all()):
            return []
        gap = (a.double() - b.double()).abs().reshape(-1)
        gap[same] = 0.0
        gap[torch.isnan(gap)] = math.inf
        flat = int(torch.argmax(gap))
        return [f"{where} differs: largest difference {float(gap[flat])!r} at {_index(flat, tuple(a.shape))}"]
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [f"{where} has other keys"]
        return [d for k in a for d in differences(a[k], b[k], f"{path}.{k}" if path else str(k))]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b):
            return [f"{where} differs: {type(a).__name__} against {type(b).__name__}"]
        if len(a) != len(b):
            return [f"{where} has another length"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{where}[{i}]")]
    return [] if a == b and type(a) is type(b) else [f"{where} differs: {a!r} against {b!r}"]


def digest(model: nn.Module) -> str:
    """sha256 over the state dict and the quantizer state, by name, dtype, shape and bytes, read on the host."""
    h = hashlib.sha256()
    items = sorted(model.state_dict().items()) + sorted(
        (f"{name}:{k}", v) for name, q in quantizer_state(model).items() for k, v in q.items())
    for name, value in items:
        h.update(name.encode())
        if isinstance(value, torch.Tensor):
            t = value.detach().cpu().contiguous().reshape(-1)
            h.update(f"{t.dtype}{tuple(value.shape)}".encode())
            h.update(bytes(t.view(torch.uint8).tolist()) if t.numel() else b"")
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


def calibration_batch(device: str | torch.device = "cpu") -> torch.Tensor:
    return torch.randn(4, 64, generator=torch.Generator().manual_seed(7)).to(device)


def prepare_state(path: Path, qat: Qat, device: str | torch.device) -> dict[str, str]:
    """Prepares each row once, calibrates the range row, and saves what every process loads; returns the digests."""
    saved = {}
    for row in ROWS:
        torch.manual_seed(0)
        model = qat.prepare(Net().to(device), row)
        if row == "range":
            qat.calibrate(model, calibration_batch(device))
        saved[row] = {"state_dict": _host(model.state_dict()), "quantizers": quantizer_state(model),
                      "digest": digest(model)}
    torch.save(saved, path)
    return {row: saved[row]["digest"] for row in ROWS}


def load_row(saved: dict[str, Any], row: str, qat: Qat, device: str | torch.device) -> nn.Module:
    """The row's model as saved: prepared, calibrated to create the learned scales, then given the saved values."""
    model = qat.prepare(Net().to(device), row)
    if row == "range":
        qat.calibrate(model, calibration_batch(device))
    model.load_state_dict(saved[row]["state_dict"])
    modules = dict(model.named_modules())
    for name, values in saved[row]["quantizers"].items():
        quantizer = modules[name]
        quantizer.enabled = values["enabled"]
        for key in ("scale", "zero_point"):
            value, current = values[key], getattr(quantizer, key, None)
            if isinstance(current, nn.Parameter):
                continue
            setattr(quantizer, key, None if value is None else value.to(device))
        if values["initialized"] is not None:
            quantizer._initialized = values["initialized"]
    return model


class Graphs:
    """A compiler backend that hands each graph to the registered backend `name` and notes the frame it was traced
    from: the outermost frame of the stack its first traced node records (`node.meta["stack_trace"]`, which PyTorch
    2.6.0 and 2.15.0 both give, read on Dec 25, 2026). A frame is capture's own when its file, resolved, is inside the
    imported tensorquill package's folder, and the model's otherwise."""

    def __init__(self, name: str) -> None:
        import tensorquill
        from torch._dynamo.backends.registry import lookup_backend

        self.inner, self.frames = lookup_backend(name), []
        self.package = os.path.join(os.path.realpath(os.path.dirname(tensorquill.__file__)), "")

    def __call__(self, gm: Any, example_inputs: Any) -> Any:
        for node in gm.graph.nodes:
            found = re.search(r'File "([^"]+)", line \d+, in (\S+)', node.meta.get("stack_trace") or "")
            if found:
                own = os.path.realpath(found.group(1)).startswith(self.package)
                self.frames.append((own, f"{os.path.basename(found.group(1))}:{found.group(2)}"))
                break
        else:
            self.frames.append((False, "<no traced node>"))
        return self.inner(gm, example_inputs)

    def facts(self, counters: Any) -> dict[str, Any]:
        """The graph breaks by reason, and the graphs compiled from the model's frames and from capture's own."""
        return {"graph_breaks": {str(k): v for k, v in counters["graph_break"].items()},
                "model_graphs": sorted(name for own, name in self.frames if not own),
                "capture_graphs": sorted(name for own, name in self.frames if own)}


def compiled_again(compiled: dict[str, Any]) -> list[str]:
    """Capture's frames compiled more than once in one compiled pass (a recompile): empty when each was compiled once."""
    names = compiled.get("capture_graphs") or []
    again = sorted({name for name in names if names.count(name) > 1})
    return [f"capture's code was compiled more than once: {', '.join(again)}"] if again else []


def graph_problems(cx: dict[str, Any], cy: dict[str, Any]) -> list[str]:
    """Where the model compiles whole in `cx` (no break, one graph from its frames), capture's code is compiled inside
    it and never apart, in either pass. Where the model breaks by itself, what is compiled beyond it is capture's own
    hook code (`capture_graphs`), each frame once (`compiled_again`, in `mode_verdict`); the breaks by reason and the
    model's graphs are compared in `compare`."""
    whole = not cx.get("graph_breaks") and len(cx.get("model_graphs") or []) == 1
    return [f"capture's code was compiled apart from a model that compiles whole: {', '.join(c['capture_graphs'])}"
            for c in (cx, cy) if whole and c.get("capture_graphs")]


def compiled_pass(model: nn.Module, session: Any, *, backend: str, device: str | torch.device) -> dict[str, Any]:
    """Trains `model` compiled with `backend` from a fresh compiler state (no proof: the harness's hooks would be
    traced), then closes `session`: the losses, the graph facts (`Graphs.facts`), and the hooks added or removed after
    the model was compiled and before its first call."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    graphs = Graphs(backend)
    compiled = torch.compile(model, backend=graphs)
    first = hooks(model)
    losses = train(compiled, None, steps=STEPS, session=session, device=device)["losses"]
    trained = hooks(model)
    if session is not None:
        session.close()
    return {"losses": losses, **graphs.facts(counters), "hooks_changed": hooks_changed(first, trained, hooks(model))}


def layer_records(path: Path, layers: set[str]) -> dict[str, Any]:
    """How many step records `path` holds, and the steps whose records lack the statistics of any of `layers`."""
    import tensorquill

    records = tensorquill.load_records(path)
    return {"records": len(records),
            "records_without_layers": [r["step"] for r in records if set(r.get("layers") or ()) != layers]}


def hooks(model: nn.Module) -> list[tuple[str, str, int]]:
    """Every hook registered on `model`'s modules, by module name, kind and handle id."""
    kinds = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    return sorted((name, kind, key) for name, module in model.named_modules() for kind in kinds
                  for key in getattr(module, kind, {}))


def hooks_changed(first: list, *later: list) -> list:
    """The hooks added or removed between the snapshot `first` and any of the `later` ones."""
    return sorted(set().union(*(set(first) ^ set(snapshot) for snapshot in later)))


def _run_row(mode: str, row: str, saved: dict[str, Any], out: Path, *, qat: Qat, device: str | torch.device,
             compile_backend: str, syncs: Callable | None) -> tuple[dict[str, Any], dict[str, Any]]:
    import tensorquill

    capture = mode in ("on", "break")
    layers = ["fc1", "fc2"] if row == "range" else None
    result: dict[str, Any] = {}
    model = load_row(saved, row, qat, device)
    result["start"] = digest(model)
    if mode == "break":
        qat.disable(model)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    session = (tensorquill.init(model, run_id=RUN_ID, capture="full", every=1, weights=1, layers=layers,
                                sink=tensorquill.JsonlSink(out / f"{row}.jsonl")) if capture else None)
    counted = syncs() if syncs is not None else None
    if counted is not None:
        counted.__enter__()
    try:
        run = train(model, Quantizers(model, qat.rounding), steps=STEPS, session=session, device=device)
    finally:
        if counted is not None:
            counted.__exit__(None, None, None)
    if session is not None:
        session.close()
        result.update(layer_records(out / f"{row}.jsonl", {"fc1", "fc2"}))
    held = {f"{name}.{p}" for name, module in model.named_modules() if name in quantizer_state(model)
            for p, _ in module.named_parameters()} if mode == "break" else set()
    result.update(losses=run["losses"], proofs=run["proofs"], problems=verdict(run),
                  not_moved=[n for n, p in model.named_parameters() if torch.equal(p.detach(), start[n])
                             and n not in held],
                  training_thread_syncs=None if counted is None else counted.count)
    kept = state(model, run["optimizer"], run)
    if mode == "break":
        return result, kept

    compiled_model = load_row(saved, row, qat, device)
    session = (tensorquill.init(compiled_model, run_id=RUN_ID, capture="full", every=1, weights=1, layers=layers,
                                sink=tensorquill.JsonlSink(out / f"{row}-compiled.jsonl")) if capture else None)
    result["compiled"] = compiled_pass(compiled_model, session, backend=compile_backend, device=device)
    if capture:
        result["compiled"].update(layer_records(out / f"{row}-compiled.jsonl", {"fc1", "fc2"}))
    return result, kept


def run_mode(mode: str, out: Path, *, qat: Qat, device: str | torch.device, compile_backend: str,
             syncs: Callable | None) -> dict[str, Any]:
    """One mode in this process. `prepare` writes `out/prepared.pt`; every other mode reads the one in `out`'s
    parent. Writes `out/result.json` (and `out/state.pt`) and returns the result."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if mode != "prepare" and not (out.parent / PREPARED).is_file():
        raise FileNotFoundError(f"no prepared state at {out.parent / PREPARED}: run --mode prepare --out {out.parent}")
    out.mkdir(parents=True)
    if mode == "prepare":
        result = {"mode": mode, "digests": prepare_state(out / PREPARED, qat, device)}
        (out / "result.json").write_text(json.dumps(result))
        return result
    saved = torch.load(out.parent / PREPARED, weights_only=True)
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        result = {"mode": mode, "deterministic": torch.are_deterministic_algorithms_enabled(), "rows": {}}
        kept = {}
        for row in ROWS:
            result["rows"][row], kept[row] = _run_row(mode, row, saved, out, qat=qat, device=device,
                                                      compile_backend=compile_backend, syncs=syncs)
            result["rows"][row]["saved"] = saved[row]["digest"]
    finally:
        torch.use_deterministic_algorithms(deterministic)
    torch.save(kept, out / "state.pt")
    (out / "result.json").write_text(json.dumps(result))
    return result


def _finite(losses: Any) -> bool:
    return isinstance(losses, list) and len(losses) == STEPS and all(math.isfinite(v) for v in losses)


def mode_verdict(result: dict[str, Any]) -> list[str]:
    """What is wrong with one mode's result: empty when it shows what the mode must."""
    mode = result.get("mode")
    if mode == "prepare":
        digests = result.get("digests") or {}
        return [] if sorted(digests) == sorted(ROWS) else [f"prepare: digests for {sorted(digests)}, not {list(ROWS)}"]
    out = [] if result.get("deterministic") is True else [f"{mode}: deterministic algorithms were off"]
    rows = result.get("rows") or {}
    if sorted(rows) != sorted(ROWS):
        return out + [f"{mode}: rows {sorted(rows)}, not {list(ROWS)}"]
    for row in ROWS:
        r, at = rows[row], f"{mode} {row}"
        if r.get("start") != r.get("saved"):
            out.append(f"{at}: the loaded state is not the saved one")
        if not _finite(r.get("losses")):
            out.append(f"{at}: not {STEPS} finite losses")
        if mode != "break":
            compiled = r.get("compiled") or {}
            if not _finite(compiled.get("losses")):
                out.append(f"{at}: the compiled pass has not {STEPS} finite losses")
            if compiled.get("hooks_changed") != []:
                out.append(f"{at}: hooks changed after the first compiled call: {compiled.get('hooks_changed')}")
            out += [f"{at}: the compiled pass: {p}" for p in compiled_again(compiled)]
            if mode == "on" and (compiled.get("records") != STEPS or compiled.get("records_without_layers")):
                out.append(f"{at}: the compiled pass: {compiled.get('records')} records, without both layers at "
                           f"{compiled.get('records_without_layers')}")
        if mode == "break":
            passed = [p for p in r.get("problems") or () if p.endswith("passed through its quantizer unchanged")]
            if len(passed) != STEPS * 4 or len(passed) != len(r.get("problems") or ()):
                out.append(f"{at}: the proof did not refuse every quantizer on every update")
            if r.get("not_moved"):
                out.append(f"{at}: did not move: {', '.join(r['not_moved'])}")
            continue
        out += [f"{at}: {p}" for p in r.get("problems") or ()]
        if r.get("not_moved"):
            out.append(f"{at}: did not move: {', '.join(r['not_moved'])}")
        if mode == "on" and (r.get("records") != STEPS or r.get("records_without_layers")):
            out.append(f"{at}: {r.get('records')} records, without both layers at {r.get('records_without_layers')}")
    return out


COMPARED = ("parameters", "buffers", "optimizer", "quantizers", "losses", "grads", "proofs")


def compare(x: dict[str, Any], y: dict[str, Any], xs: dict[str, Any], ys: dict[str, Any]) -> list[str]:
    """Each compared thing of two runs' results (`x`, `y`) and kept states (`xs`, `ys`), per row: "equal", or what
    differs (the largest difference and where); then what is wrong with either run."""
    lines = []
    for row in ROWS:
        rx, ry = (x.get("rows") or {}).get(row, {}), (y.get("rows") or {}).get(row, {})
        things = [("start", rx.get("start"), ry.get("start"))]
        things += [(k, (xs.get(row) or {}).get(k), (ys.get(row) or {}).get(k)) for k in COMPARED]
        cx, cy = rx.get("compiled") or {}, ry.get("compiled") or {}
        things += [(f"compiled.{k}", cx.get(k), cy.get(k)) for k in ("losses", "graph_breaks", "model_graphs")]
        things.append(("training_thread_syncs", rx.get("training_thread_syncs"), ry.get("training_thread_syncs")))
        for name, a, b in things:
            found = differences(a, b, f"{row}.{name}")
            lines += found if found else [f"{row}.{name}: equal"]
        lines += [f"{row}.compiled: {p}" for p in graph_problems(cx, cy)]
    return lines + mode_verdict(x) + mode_verdict(y)


def agree(lines: list[str]) -> bool:
    return all(line.endswith(": equal") for line in lines)


class Syncs:
    """Counts the warnings `torch.cuda.set_sync_debug_mode("warn")` gives on the thread that entered it."""

    def __init__(self) -> None:
        self.count, self.thread = 0, threading.get_ident()

    def __enter__(self) -> "Syncs":
        self._show = warnings.showwarning
        self._filters = warnings.catch_warnings()
        self._filters.__enter__()
        warnings.simplefilter("always")

        def show(message, category, *a, **k):
            if threading.get_ident() == self.thread and "synchroniz" in str(message):
                self.count += 1
            return self._show(message, category, *a, **k)

        warnings.showwarning = show
        torch.cuda.set_sync_debug_mode("warn")
        return self

    def __exit__(self, *exc: Any) -> None:
        torch.cuda.set_sync_debug_mode("default")
        warnings.showwarning = self._show
        self._filters.__exit__(*exc)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="The owner's hardware check of training with fake quantization.")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", nargs=2, type=Path)
    a = parser.parse_args(argv)
    if a.compare:
        if a.mode is not None or a.out is not None:
            parser.error("--compare takes two run folders and nothing else")
        results = [json.loads((p / "result.json").read_text()) for p in a.compare]
        kept = [torch.load(p / "state.pt", weights_only=True) for p in a.compare]
        lines = compare(results[0], results[1], kept[0], kept[1])
        print("\n".join(lines))
        return 0 if agree(lines) else 1
    if a.mode is None or a.out is None:
        parser.error("--mode and --out are required for a run")
    if not torch.cuda.is_available():
        print("needs a CUDA device: this is the owner's hardware check")
        return 2
    try:
        import torchao

        qat = torchao_qat()
    except ImportError as error:
        print(f"needs torchao {PINS['torchao']} and NumPy: {error}")
        return 2
    try:
        result = run_mode(a.mode, a.out, qat=qat, device="cuda", compile_backend="inductor",
                          syncs=None if a.mode == "prepare" else Syncs)
    except (FileNotFoundError, FileExistsError) as error:
        print(f"cannot run: {error}")
        return 2
    result.update(pins=PINS, device=torch.cuda.get_device_name(), optimizer="torch.optim.AdamW",
                  versions={"python": sys.version.split()[0], "torch": torch.__version__,
                            "torchao": torchao.__version__, "cuda": torch.version.cuda})
    (a.out / "result.json").write_text(json.dumps(result))
    problems = mode_verdict(result)
    print("\n".join(problems) or f"{a.mode}: shows what it must")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
