"""A frozen NF4 base under a trainable LoRA adapter, with TensorQuill's capture off and on: the model, the
representation check, the count of what capture does to the base, the verdict on one run and the comparisons of
matched runs, and the owner's hand-run check on a GPU.

Not collected by pytest (the leading underscore). `tests/test_nf4_lora.py` runs every part of it on the CPU with a
stand-in for TorchAO's `NF4Tensor` (`run_mode` included), and with the real class where it can be imported. Run as a
program it is the owner's hardware check, which has not been run: one fresh process per mode, on one CUDA device.

    python -B tests/_nf4_lora_run.py --mode off --out <new folder>
    python -B tests/_nf4_lora_run.py --mode repeat-off --out <new folder>
    python -B tests/_nf4_lora_run.py --mode on --out <new folder>
    python -B tests/_nf4_lora_run.py --mode break --out <new folder>
    python -B tests/_nf4_lora_run.py --compare <off folder> <on folder>
    python -B tests/_nf4_lora_run.py --compare-break <on folder> <break folder>

`--compile` compiles the model (inductor) in that mode. A compiled run has no operation counter: the counter's Python
wrappers would sit in the traced code and change what is measured, so the count of capture's operations on the base
comes from the eager runs and a compiled run measures the model alone (`capture_touches` is null). A compiled run
notes each graph by the frame it was traced from (`Graphs`). Each mode writes
`result.json` into its new folder (and `on` writes the records beside it), and exits 0 when it shows what it must
(`verdict`), 1 otherwise, 2 without a CUDA device or without torchao.

What each mode must show (nothing below has been measured on a GPU):

- `off`, `repeat-off`, `on`: each base weight is an `NF4Tensor`, frozen, with packed uint8 storage of half its
  element count, before training and after every update; its packed bytes are unchanged; every adapter tensor
  differs from its starting value; six finite losses; deterministic algorithms on; in an eager run, no operation on the
  base and no dequantization made from a frame of the imported tensorquill package, from `init` to `close`; for `on`,
  six records.
- `--compare off on` (and `off repeat-off`): losses, every update's adapter gradients, the final adapters and the
  synchronizations seen on the training thread are equal; the peak allocated memory of the two differs by less than
  one dequantized base weight. That peak covers building the model and the training: `main` resets it before the
  model is built, and `run_mode` reads it after the last step, before `close()`. The peak shows a copy only while
  it is live at the peak: a copy made and freed while training's own dequantized weight is not live leaves the peak
  as it was, so such a copy is seen by the operation counter of the eager runs, not by the peak. Compiled
  (`graph_problems`): capture adds no graph break (the breaks, counted by reason, are equal) and the graphs
  compiled from the model's own frames are equal. Where the model compiles whole without capture, it compiles whole
  with it; where it breaks by itself, the graphs compiled beyond it are capture's own hook code, each frame once,
  and `capture_graphs` in `on`'s result names them, so their number shows.
- `break`: an ordinary frozen BF16 weight with the same values in place of each NF4 weight. The representation check
  must refuse it; `--compare-break on break` requires six finite losses of each, each of the break's within
  `BREAK_RTOL_BF16` of `on`'s.

Numbers and where they come from:

- `PINS`: the versions the owner's run must install. TorchAO 0.18.0 is the version whose `nf4_tensor.py` and its test
  were read at tag v0.18.0 of the TorchAO repository on Dec 25, 2026 (`NF4Tensor` 590, its dispatch 942-968, `to_nf4`
  1087, `linear_nf4` 1077, the test's `LoRALinear` 615-644); it is not installed where this file was written.
- `WIDTH` 4096 on the GPU: one dequantized BF16 base weight is 4096 x 4096 x 2 bytes = 32 MiB (arithmetic). The CPU
  tests use 128.
- A width must be a multiple of 128: `to_nf4`'s defaults are blocks of 64 and scaler blocks of 256 (`nf4_tensor.py`
  1087), and `from_tensor` asserts that a weight's element count over 64 is divisible by 256 (read; a width of 64 was
  refused on the CPU on Dec 25, 2026).
- `BREAK_RTOL` 1e-5 on the CPU in float32: the break's losses were within it on an Apple silicon CPU, PyTorch 2.15.0,
  on Dec 25, 2026 (measured). `BREAK_RTOL_BF16` 1.6e-2 on the GPU: twice BF16's machine epsilon, 2**-7 = 0.0078125
  (`torch.finfo(torch.bfloat16).eps`, read with PyTorch 2.15.0 on Dec 25, 2026), chosen before the run, not measured.
- `RANK` 4, `ALPHA` 8, `STEPS` 6, `LR` 1e-2, seeds 0 and 1, batch 8: chosen for the test, not measured.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn

PINS = {"python": "3.12", "torch": "2.15.0", "torchao": "0.18.0"}
RANK, ALPHA, STEPS, LR = 4, 8.0, 6, 1e-2
WIDTH = 4096
BREAK_RTOL, BREAK_RTOL_BF16 = 1e-5, 1.6e-2
BASE = ("blocks.0.weight", "blocks.1.weight")


class LoRALinear(nn.Module):
    """TorchAO's QLoRA layer as its NF4 test builds it (`LoRALinear`): the base weight packed by `pack`, frozen, and
    run through `linear`, beside a LoRA pair that trains; `lora_b` starts at zero, so the first update moves the
    output."""

    def __init__(self, weight: torch.Tensor, pack: Callable, linear: Callable, base_grad: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(pack(weight), requires_grad=base_grad)
        self.linear = linear
        self.lora_a = nn.Linear(weight.shape[1], RANK, bias=False, device=weight.device, dtype=weight.dtype)
        self.lora_b = nn.Linear(RANK, weight.shape[0], bias=False, device=weight.device, dtype=weight.dtype)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x, self.weight) + (ALPHA / RANK) * self.lora_b(self.lora_a(x))


class Net(nn.Module):
    """A frozen plain-float input and head around two LoRA layers whose base is packed."""

    def __init__(self, pack: Callable, linear: Callable, width: int = 128, device: str = "cpu",
                 dtype: torch.dtype = torch.float32, base_grad: bool = False) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.inp = nn.Linear(16, width, device=device, dtype=dtype)
        self.blocks = nn.ModuleList(
            LoRALinear(torch.randn(width, width, device=device, dtype=dtype) * 0.1, pack, linear, base_grad)
            for _ in range(2))
        self.out = nn.Linear(width, 8, device=device, dtype=dtype)
        for p in (*self.inp.parameters(), *self.out.parameters()):
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for block in self.blocks:
            h = torch.relu(block(h))
        return self.out(h)


def assert_nf4_base(model: nn.Module, nf4_type: type) -> None:
    """The representation check: each base weight in `BASE` is an instance of exactly `nf4_type`, frozen, and holds
    packed 4-bit storage (one uint8 for two elements). Only type and storage metadata are read, never a value, so it
    makes no copy and no device sync. A dtype, a label, a configuration or an optimizer is never read."""
    for name in BASE:
        p = model.get_parameter(name)
        if type(p) is not nf4_type:
            raise AssertionError(f"{name} is a {type(p).__name__}, not {nf4_type.__name__}")
        if p.requires_grad:
            raise AssertionError(f"{name} requires a gradient")
        data = getattr(p, "quantized_data", None)
        if not isinstance(data, torch.Tensor) or data.dtype != torch.uint8 or 2 * data.numel() != p.numel():
            raise AssertionError(f"{name} holds no packed 4-bit storage")


def base_bytes(model: nn.Module) -> dict[str, bytes]:
    """The packed storage of each base weight, read on the host through torch alone (no NumPy), before and after
    training, never during it."""
    return {name: bytes(model.get_parameter(name).quantized_data.cpu().flatten().tolist()) for name in BASE}


class BaseTouches:
    """Counts the operations on an instance of `cls` made while a frame of the imported tensorquill package is on the
    stack: its dispatch and its method `dequantize`, which makes a full-precision copy. A frame belongs to the package
    when its file is inside the package's own folder, resolved; the name of a folder decides nothing. Training's own
    operations are not counted."""

    def __init__(self, cls: type, dequantize: str) -> None:
        import tensorquill

        self.cls, self.name, self.seen = cls, dequantize, []
        self.package = os.path.join(os.path.realpath(os.path.dirname(tensorquill.__file__)), "")

    def _from_capture(self, what: str) -> None:
        if any(os.path.realpath(f.filename).startswith(self.package) for f in traceback.extract_stack()[:-2]):
            self.seen.append(what)

    def __enter__(self) -> "BaseTouches":
        self._dispatch = self.cls.__dict__["__torch_dispatch__"]
        self._dequantize = self.cls.__dict__[self.name]
        dispatch, dequantize, outer = self._dispatch.__func__, self._dequantize, self

        def counted_dispatch(cls, func, types, args=(), kwargs=None):
            outer._from_capture(str(func))
            return dispatch(cls, func, types, args, kwargs)

        def counted_dequantize(t, *a, **k):
            outer._from_capture(outer.name)
            return dequantize(t, *a, **k)

        self.cls.__torch_dispatch__ = classmethod(counted_dispatch)
        setattr(self.cls, self.name, counted_dequantize)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.cls.__torch_dispatch__ = self._dispatch
        setattr(self.cls, self.name, self._dequantize)


def train(model: nn.Module, session: Any = None, steps: int = STEPS, device: str = "cpu",
          check: Callable[[nn.Module], None] | None = None,
          before: Callable[[int, nn.Module], None] | None = None, lr: float = LR) -> dict[str, Any]:
    """`steps` AdamW updates of the adapters alone, on the same seeded batches in every process. `before(step,
    model)` runs before each forward; `check(model)` after each update. Returns the losses, each update's adapter
    gradients and the final adapters, read on the host after the last update."""
    adapters = [(n, p) for n, p in model.named_parameters() if "lora_" in n]
    optimizer = torch.optim.AdamW([p for _, p in adapters], lr=lr)
    g = torch.Generator().manual_seed(1)
    dtype = model.inp.weight.dtype
    losses, grads = [], []
    for step in range(steps):
        x = torch.randn(8, 16, generator=g).to(device, dtype)
        y = torch.randint(0, 8, (8,), generator=g).to(device)
        if before is not None:
            before(step, model)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x).float(), y)
        loss.backward()
        if session is not None:
            session.record_training_loss(loss)
        grads.append({n: p.grad.detach().clone() for n, p in adapters})
        optimizer.step()
        losses.append(loss.detach())
        if check is not None:
            check(model)
    return {"losses": [float(v) for v in torch.stack(losses).cpu()],
            "grads": [{n: t.cpu() for n, t in update.items()} for update in grads],
            "adapters": {n: p.detach().cpu() for n, p in adapters}}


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


class _Compiled(nn.Module):
    def __init__(self, model: nn.Module, backend: Callable) -> None:
        super().__init__()
        self.inp, self.compiled = model.inp, torch.compile(model, backend=backend)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.compiled(x)


def run_mode(mode: str, out: Path, *, nf4: tuple, width: int = WIDTH, device: str = "cuda",
             dtype: torch.dtype = torch.bfloat16, compile_backend: str | None = None, syncs: Callable | None = None,
             memory: Callable[[], int] | None = None, before: Callable[[int, nn.Module], None] | None = None,
             lr: float = LR) -> dict[str, Any]:
    """One mode in this process, with `nf4` = (type, pack, linear, the name of its dequantizing method, a plain copy
    of a packed weight); `syncs` makes the counter of synchronizations, `memory()` reads, after the last step, the
    peak allocated memory since it was last reset (`main` resets it before calling this, which builds the model).
    Writes `out/result.json` (and, for `on`, `out/records.jsonl`) and returns the result. A failed representation
    check after an update raises AssertionError naming the weight."""
    import tensorquill
    from torch._dynamo.utils import counters

    cls, pack, linear, dequantize, plain = nf4
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        model = Net(pack, linear, width, device, dtype)
        if mode == "break":
            for block in model.blocks:
                block.weight, block.linear = nn.Parameter(plain(block.weight), requires_grad=False), F.linear
        out.mkdir(parents=True)
        result: dict[str, Any] = {"mode": mode, "compile": compile_backend,
                                  "deterministic": torch.are_deterministic_algorithms_enabled()}
        try:
            assert_nf4_base(model, cls)
            result["representation"] = "nf4"
        except AssertionError as error:
            result["representation"] = f"refused: {error}"
        packed = result["representation"] == "nf4"
        before_bytes = base_bytes(model) if packed else None
        initial = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}
        if compile_backend is not None:
            torch._dynamo.reset()
        counters.clear()
        touches = BaseTouches(cls, dequantize) if compile_backend is None else None
        graphs = Graphs(compile_backend) if compile_backend is not None else None
        if touches is not None:
            touches.__enter__()
        try:
            session = None
            if mode == "on":
                session = tensorquill.init(model, run_id="nf4-lora", capture="full", every=1, weights=1,
                                           frozen_check=True, sink=tensorquill.JsonlSink(out / "records.jsonl"))
            runner = _Compiled(model, graphs) if graphs is not None else model
            counted = syncs() if syncs is not None else None
            if counted is not None:
                counted.__enter__()
            try:
                run = train(runner, session, device=device, before=before, lr=lr,
                            check=(lambda _: assert_nf4_base(model, cls)) if packed else None)
            finally:
                if counted is not None:
                    counted.__exit__(None, None, None)
            peak = memory() if memory is not None else None
            if session is not None:
                session.close()
        finally:
            if touches is not None:
                touches.__exit__(None, None, None)
        final = {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}
        name = (lambda n: n.removeprefix("compiled._orig_mod."))
        result.update(
            capture_touches=touches.seen if touches is not None else None,
            training_thread_syncs=counted.count if counted is not None else None,
            **(graphs.facts(counters) if graphs is not None else
               {"graph_breaks": {}, "model_graphs": [], "capture_graphs": []}),
            peak_allocated=peak, losses=run["losses"],
            grads=[{name(n): t.float().flatten().tolist() for n, t in g.items()} for g in run["grads"]],
            adapters={n: t.float().flatten().tolist() for n, t in final.items()},
            adapters_not_moved=sorted(n for n in initial if torch.equal(final[n], initial[n].cpu())),
            base_unchanged=packed and base_bytes(model) == before_bytes,
            records=len(tensorquill.load_records(out / "records.jsonl")) if mode == "on" else None)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    (out / "result.json").write_text(json.dumps(result))
    return result


def _losses(r: dict[str, Any]) -> list[str]:
    losses = r.get("losses") or []
    if len(losses) != STEPS:
        return [f"{r.get('mode')}: {len(losses)} losses, not {STEPS}"]
    return [] if all(math.isfinite(v) for v in losses) else [f"{r.get('mode')}: a loss is not finite"]


def verdict(r: dict[str, Any]) -> list[str]:
    """What is wrong with one run: empty when it shows what its mode must."""
    mode = r.get("mode")
    if mode == "break":
        out = [] if str(r.get("representation")).startswith("refused: ") else [
            "break: the representation check passed the break"]
        return out + _losses(r)
    out = [] if r.get("representation") == "nf4" else [f"{mode}: representation {r.get('representation')}"]
    if not r.get("base_unchanged"):
        out.append(f"{mode}: the packed base changed")
    if r.get("capture_touches"):
        out.append(f"{mode}: capture operated on the base: {r['capture_touches']}")
    if r.get("adapters_not_moved"):
        out.append(f"{mode}: adapters did not move: {', '.join(r['adapters_not_moved'])}")
    out += compiled_again(r) + _losses(r)
    if r.get("deterministic") is not True:
        out.append(f"{mode}: deterministic algorithms were off")
    if mode == "on" and r.get("records") != STEPS:
        out.append(f"{mode}: {r.get('records')} records, not {STEPS}")
    return out


def compiled_again(r: dict[str, Any]) -> list[str]:
    """Capture's frames compiled more than once in one run (a recompile): empty when each was compiled once."""
    names = r.get("capture_graphs") or []
    again = sorted({name for name in names if names.count(name) > 1})
    return [f"{r.get('mode')}: capture's code was compiled more than once: {', '.join(again)}"] if again else []


def graph_problems(x: dict[str, Any], y: dict[str, Any]) -> list[str]:
    """The compiler's part of `compare`. Capture adds no graph break: the breaks, counted by reason, are equal. The
    graphs compiled from the model's own frames are equal. Where the model compiles whole (no break, one graph),
    capture's code is compiled inside it and never apart; where the model breaks by itself, what is compiled beyond it
    is capture's own hook code (`capture_graphs`), each frame once (`compiled_again`, in `verdict`)."""
    out = [f"{k} differs" for k in ("graph_breaks", "model_graphs") if x.get(k) != y.get(k)]
    whole = not x.get("graph_breaks") and len(x.get("model_graphs") or []) == 1
    for r in (x, y):
        if whole and r.get("capture_graphs"):
            out.append(f"{r.get('mode')}: capture's code was compiled apart from a model that compiles whole: "
                       f"{', '.join(r['capture_graphs'])}")
    return out


def compare(x: dict[str, Any], y: dict[str, Any]) -> list[str]:
    """What differs between two results of matched processes, and what is wrong with either: empty when they agree."""
    out = [f"{k} differs" for k in ("losses", "grads", "adapters", "training_thread_syncs") if x.get(k) != y.get(k)]
    out += graph_problems(x, y) + verdict(x) + verdict(y)
    dequantized = WIDTH * WIDTH * 2
    if None not in (x.get("peak_allocated"), y.get("peak_allocated")) and abs(
            y["peak_allocated"] - x["peak_allocated"]) >= dequantized:
        out.append(f"peak allocated differs by one dequantized base weight ({dequantized} bytes) or more")
    return out


def compare_break(on: dict[str, Any], brk: dict[str, Any], rtol: float = BREAK_RTOL_BF16) -> list[str]:
    """What is wrong with the break against `on`: its representation must be refused, and its six finite losses each
    within `rtol` of `on`'s."""
    out = verdict(brk)
    if out or _losses(on):
        return out + _losses(on)
    return [f"break: loss {i + 1} is {b}, not within {rtol} of {a}" for i, (a, b) in
            enumerate(zip(on["losses"], brk["losses"])) if abs(a - b) > rtol * abs(a)]


class _Syncs:
    """Counts the warnings `torch.cuda.set_sync_debug_mode("warn")` gives on the thread that entered it."""

    def __init__(self) -> None:
        self.count, self.thread = 0, threading.get_ident()

    def __enter__(self) -> "_Syncs":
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


def finish(result: dict[str, Any], out: Path) -> int:
    """Writes `out/result.json`, prints the verdict and returns the exit code: 0 when it is empty, 1 otherwise."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result))
    problems = verdict(result)
    print("\n".join(problems) or f"{result.get('mode')}: shows what it must")
    return 1 if problems else 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("off", "repeat-off", "on", "break"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--compare-break", nargs=2, type=Path)
    a = parser.parse_args(argv)
    if a.compare or a.compare_break:
        x, y = (json.loads((p / "result.json").read_text()) for p in (a.compare or a.compare_break))
        problems = compare(x, y) if a.compare else compare_break(x, y)
        print("\n".join(problems) or "agree")
        return 1 if problems else 0
    if a.mode is None or a.out is None:
        parser.error("--mode and --out are required for a run")
    if not torch.cuda.is_available():
        print("needs a CUDA device: this is the owner's hardware check")
        return 2
    try:
        import torchao
        from torchao.quantization.quantize_.workflows.nf4.nf4_tensor import NF4Tensor, linear_nf4, to_nf4
    except ImportError as error:
        print(f"needs torchao {PINS['torchao']}: {error}")
        return 2
    torch.cuda.reset_peak_memory_stats()
    result = run_mode(a.mode, a.out, nf4=(NF4Tensor, to_nf4, linear_nf4, "get_original_weight",
                                          NF4Tensor.get_original_weight),
                      compile_backend="inductor" if a.compile else None, syncs=_Syncs,
                      memory=torch.cuda.max_memory_allocated)
    result.update(pins=PINS, device=torch.cuda.get_device_name(), optimizer="torch.optim.AdamW",
                  versions={"python": sys.version.split()[0], "torch": torch.__version__,
                            "torchao": torchao.__version__, "cuda": torch.version.cuda})
    return finish(result, a.out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
