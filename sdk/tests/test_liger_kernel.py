"""What the Liger-Kernel verification driver (`_liger_run.py`) must accept and refuse, on the CPU and without Liger,
Transformers, TRL or Triton. Only the driver, run by hand, meets the real packages, and kernels run only on a GPU, so
nothing here says that one ran: the dispatch evidence and the trace below are made up, to hold the driver's checks. The
capture, the training loop, the observers and the bindings run for real, on a plain module laid out as Hugging Face's
Llama."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import warnings
from contextlib import contextmanager, nullcontext, redirect_stdout
from importlib.metadata import PackageNotFoundError
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest import mock

import pytest
import torch
import torch._dynamo  # imported here, so that it never meets the stand-in for Triton below
import torch.nn.functional as F
from torch import fx, nn

import tensorquill as tq

TESTS = Path(__file__).resolve().parent
PACKAGES = ("liger_kernel", "transformers", "trl", "triton")
BLOCKS = ["model.layers.0", "model.layers.1"]
LAYERS = {"rope": 2, "rms_norm": 5, "swiglu": 2}  # applications in one forward of two blocks
FUSED = "fused_linear_cross_entropy"
PATHS = (*LAYERS, FUSED)
PHASES = ("forward", "backward", "optimizer")
VOCAB, WIDTH = 32, 16
PROBE = torch.arange(16).reshape(2, 8)
MODES = pytest.mark.parametrize("mode", ["eager", "inductor"])


class Output(NamedTuple):
    loss: torch.Tensor | None
    logits: torch.Tensor | None


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = (nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(3))

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm, self.mlp = Norm(), Norm(), Mlp()
        self.self_attn = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, WIDTH)
        self.layers = nn.ModuleList(Block() for _ in range(2))
        self.norm = Norm()

    def forward(self, ids):
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


def _loss(logits, labels):
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())


class Plain(nn.Module):
    """The ordinary path: the head is called and its logits are returned."""

    def __init__(self):
        super().__init__()
        self.model = Base()
        self.lm_head = nn.Linear(WIDTH, VOCAB, bias=False)

    def forward(self, input_ids, labels=None, use_cache=None, skip_logits=None):
        logits = self.lm_head(self.model(input_ids))
        return Output(None if labels is None else _loss(logits, labels), logits)


class Bypassed(Plain):
    """Reads the head's weight, and never calls the head on a labelled training forward or with `skip_logits=True`."""

    def forward(self, input_ids, labels=None, use_cache=None, skip_logits=None):
        if skip_logits is None:
            skip_logits = self.training and labels is not None
        if not skip_logits:
            return Plain.forward(self, input_ids, labels)
        return Output(_loss(F.linear(self.model(input_ids), self.lm_head.weight), labels), None)


def _batches():
    generator = torch.Generator().manual_seed(42)
    return [torch.randint(0, VOCAB, (2, 8), generator=generator) for _ in range(6)]


def _refuses(check, match, *args):
    with pytest.raises(AssertionError, match=match):
        check(*args)


def _update(case, mode):
    """One training update as the driver must report it, for the 2 x 128 tokens, width 256 and 4096 classes of its
    model. A launch is (phase, path, origin): "generated" when code Inductor made launched the kernel, "library" when
    Liger's own Python did. The timeline holds what the device ran inside the same update, and `in_graphs` how many
    forward kernels of each path the compiler tells of in the graphs that ran there. Liger's dispatcher disables the
    compiler around RoPE, which runs outside compiled code. The fused loss reads a value on the host, where Dynamo ends
    a graph: Python still calls its autograd function, so its node is there, and the rest of its forward is compiled,
    with all 16 chunks. Each of the two has its reason. The fused loss makes its gradients in those chunks, so its
    backward launches nothing. The inputs are shapes that were read: of what Liger's own Python was given; of the first
    tensor that the node of the compiled fused loss saved, which Liger makes like the input; and else, inside compiled
    code, of the kernel's tensor in the graph that ran, where Liger has already made one row of each token."""
    compiled, counts = mode == "inductor", LAYERS if case == "layers" else {FUSED: 1}
    reasons = {"rope": "torch.compiler.disable", FUSED: "Tensor.item"}
    shapes = {"rope": (2, 4, 128, 64), "rms_norm": (2, 128, 256), "swiglu": (2, 128, 512), FUSED: (256, 256)}
    if compiled:
        shapes.update(rms_norm=(256, 256), swiglu=(256, 512))
    inside = [path for path in counts if compiled and path not in reasons]
    launches = []
    for path, n in counts.items():
        origin = "generated" if compiled and path != "rope" else "library"
        launches += [("forward", path, origin)] * (16 if path == FUSED else n)
        launches += [("backward", path, origin)] * (0 if path == FUSED else n)
    names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"] + [
        f"model.layers.{i}.{name}.weight" for i in range(2)
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
                     "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm")]
    return {
        "case": case, "mode": mode, "flags": {path: path in counts for path in (*PATHS, "cross_entropy")},
        "bindings": {path: int(path in counts) if path in reasons else counts.get(path, 0) for path in PATHS},
        "nodes": {path: 0 if path in inside else counts.get(path, 0) for path in PATHS},
        "inputs": {path: [shapes[path]] * n for path, n in counts.items()},
        "launches": launches, "timeline": [launch[:2] for launch in launches],
        "in_graphs": {path: launches.count(("forward", path, "generated")) for path in counts},
        "compiled_calls": 4 if compiled else 0,
        "outside": {path: reasons[path] for path in counts if path in reasons} if compiled else {},
        "head_calls": int(case == "layers"), "logits": (2, 128, 4096) if case == "layers" else None,
        "parameters": names, "gradients": dict.fromkeys(names, 0.5), "moved": list(names),
    }


def _training_faults(good):
    """A head with no gradient, a zero or a non-finite one, or one the update left where it was."""
    head = "lm_head.weight"
    rest = {name: value for name, value in good["gradients"].items() if name != head}
    return [(head, {"gradients": rest}), (head, {"gradients": {**rest, head: 0.0}}),
            (head, {"gradients": {**rest, head: float("nan")}}), (head, {"moved": list(rest)})]


@MODES
def test_liger_layers_dispatch(mode):
    from _liger_run import check_dispatch

    good = _update("layers", mode)
    check_dispatch(good)
    for match, change in [
        ("flags", {"flags": {**good["flags"], "cross_entropy": True}}),
        ("flags", {"flags": {**good["flags"], FUSED: True}}),
        ("head", {"head_calls": 0}), ("head", {"head_calls": 2}),
        ("logits", {"logits": None}), ("logits", {"logits": (2, 128, 256)}),
        (FUSED, {"launches": [*good["launches"], ("forward", FUSED, "library")],
                 "timeline": [*good["timeline"], ("forward", FUSED)]}),
        ("inputs", {"inputs": {**good["inputs"], "rope": good["inputs"]["rope"][:1]}}),
        ("inputs", {"inputs": {**good["inputs"], "rope": [(2, 4, 128, 32)] * 2}}),
        # A launch from compiled code does not say what the kernel was given: in both modes only shapes do.
        *(("inputs", {"inputs": {**good["inputs"], path: wrong}}) for path, n in LAYERS.items()
          for wrong in ("inside compiled code", None, [], good["inputs"][path][1:], [(256, 128)] * n)),
        *((key, {key: None}) for key in ("bindings", "nodes", "launches", "timeline", "inputs", "in_graphs")),
        *_training_faults(good),
    ]:
        _refuses(check_dispatch, match, {**good, **change})
    check_dispatch(good)


@MODES
def test_liger_fused_ce_dispatch(mode):
    from _liger_run import check_dispatch

    good = _update("fused", mode)
    check_dispatch(good)
    for match, change in [
        ("flags", {"flags": {**good["flags"], "cross_entropy": True}}),
        ("head", {"head_calls": 1}), ("head", {"head_calls": None}),
        ("logits", {"logits": (2, 128, 4096)}),
        ("inputs", {"inputs": {FUSED: []}}), ("inputs", {"inputs": {FUSED: [(256, 128)]}}),
        (FUSED, {"nodes": {**good["nodes"], FUSED: 0}}),
        (FUSED, {"launches": [*good["launches"], ("backward", FUSED, "library")],
                 "timeline": [*good["timeline"], ("backward", FUSED)]}),
        *((path, {"bindings": {**good["bindings"], path: 1}}) for path in LAYERS),
        *_training_faults(good),
    ]:
        _refuses(check_dispatch, match, {**good, **change})
    check_dispatch(good)


def _patched(case):
    """The stand-in patched as Liger patches a model it is given: RoPE on the modeling module, `forward` on each
    instance, whose class stays. With the functions put in and the RoPE function taken out."""
    def original(q, k, cos, sin):
        return q, k

    library = {path: (lambda *args, **kwargs: None) for path in PATHS}
    model, modeling = Plain(), SimpleNamespace(apply_rotary_pos_emb=original)
    parts = [(model, FUSED)]
    if case == "layers":
        modeling.apply_rotary_pos_emb = library["rope"]
        parts = [(model.model.norm, "rms_norm")]
        for layer in model.model.layers:
            parts += [(layer.input_layernorm, "rms_norm"), (layer.post_attention_layernorm, "rms_norm"),
                      (layer.mlp, "swiglu")]
    for module, path in parts:
        module.__dict__["forward"] = library[path].__get__(module, type(module))
    return model, modeling, library, original


@MODES
@pytest.mark.parametrize("path", PATHS)
def test_liger_flag_without_dispatch_fails(path, mode):
    from _liger_run import bindings, check_dispatch, restore

    case = "fused" if path == FUSED else "layers"
    good = _update(case, mode)
    check_dispatch(good)
    model, modeling, library, original = _patched(case)
    assert bindings(model, modeling, library) == good["bindings"]
    restore(model, modeling, library, path, original)
    found = bindings(model, modeling, library)
    assert found == {**good["bindings"], path: 0}

    others = [launch for launch in good["launches"] if launch[1] != path]
    mine = [launch for launch in good["launches"] if launch[1] == path]

    def ran(launches):
        return {"launches": others + launches, "timeline": [launch[:2] for launch in others + launches]}

    bad = [
        {"bindings": found, "nodes": {**good["nodes"], path: 0}, **ran([])},  # the flag alone
        {"bindings": found},
        ran([]),  # bound and never launched
        {"timeline": ran([])["timeline"]},  # launched, with nothing on the device
        {"launches": others},  # on the device, with no launch of this path
        ran(mine[1:]),  # one short
        {"in_graphs": {**good["in_graphs"], path: good["in_graphs"][path] + 1}},  # one that no generated code launched
    ]
    if good["in_graphs"][path]:  # launched by generated code, and the compiler tells of no such kernel
        bad.append({"in_graphs": {**good["in_graphs"], path: 0}})
    if path != FUSED:
        bad.append(ran([launch for launch in mine if launch[0] == "forward"]))
    if good["nodes"][path]:
        bad.append({"nodes": {**good["nodes"], path: 0}})
    if mode == "inductor" and path in ("rms_norm", "swiglu"):  # an eager fallback, even with a reason
        bad += [{"launches": others + [(phase, path, "library") for phase, _, _ in mine]},
                {"outside": {**good["outside"], path: "graph break"}},
                {"nodes": {**good["nodes"], path: LAYERS[path]}}]
    elif mode == "inductor":  # outside compiled code for no stated reason
        bad.append({"outside": {}})
    for change in bad:
        _refuses(check_dispatch, path, {**good, **change})
    check_dispatch(good)


@pytest.mark.parametrize("case", ["layers", "fused"])
def test_liger_eager_evidence_does_not_pass_the_compiled_case(case):
    from _liger_run import check_dispatch

    eager, compiled = _update(case, "eager"), _update(case, "inductor")
    for bad in ({**eager, "mode": "inductor"}, {**compiled, "compiled_calls": 0}, {**eager, "compiled_calls": 1}):
        _refuses(check_dispatch, "compiled", bad)


def test_liger_compiled_fused_origin_is_told_by_the_compiler():
    """Which code launches the 16 kernels of the compiled fused loss is not assumed: generated code, only where the
    graphs that ran hold all 16, or Liger's own Python, only where they hold none. Nothing else depends on it. Dynamo
    still stopped in the loss, for the same reason, and the binding, the node, the phase, the device, the input and the
    gradients are wanted either way."""
    from _liger_run import check_dispatch

    good, library = _update("fused", "inductor"), [("forward", FUSED, "library")] * 16
    generated = good["launches"]
    assert generated == [("forward", FUSED, "generated")] * 16 and good["in_graphs"] == {FUSED: 16}
    for told in (good, {**good, "launches": library, "in_graphs": {FUSED: 0}}):
        check_dispatch(told)
        for match, change in [
            ("in_graphs", {"in_graphs": None}), (f"{FUSED}|in_graphs", {"in_graphs": {}}),  # not known: that is no zero
            (FUSED, {"bindings": {**good["bindings"], FUSED: 0}}), (FUSED, {"nodes": {**good["nodes"], FUSED: 0}}),
            (FUSED, {"launches": []}), (FUSED, {"launches": told["launches"][1:]}),
            (FUSED, {"launches": [("backward", *launch[1:]) for launch in told["launches"]]}),
            (FUSED, {"timeline": []}), (FUSED, {"timeline": [("backward", FUSED)] * 16}),
            ("outside", {"outside": {}}), ("outside", {"outside": {FUSED: "unexplained"}}),
            ("inputs", {"inputs": {FUSED: []}}), ("inputs", {"inputs": {FUSED: [(16, 4096)]}}),  # a chunk's logits
            *_training_faults(good),
        ]:
            _refuses(check_dispatch, match, {**told, **change})
    mixed, unknown = [*library[1:], generated[0]], [("forward", FUSED, "unknown")] * 16
    for launches, held in [(generated, 0), (generated, 1), (generated, 15), (generated, 17), (library, 1),
                           (library, 16), (mixed, 0), (mixed, 16), (unknown, 0), (unknown, 16)]:
        _refuses(check_dispatch, FUSED, {**good, "launches": launches, "in_graphs": {FUSED: held}})
    check_dispatch(good)


def _without(update, path):
    """The update as the driver reports it with the original of one path back: its flag is still on, and nothing of
    Liger's is bound, given, launched or run for it. Without the fused loss the model calls its head for logits."""
    def rest(entries):
        return [entry for entry in entries if entry[1] != path]

    ordinary = {"head_calls": 1, "logits": (2, 128, 4096)} if path == FUSED else {}
    return {**update, "bindings": {**update["bindings"], path: 0}, "nodes": {**update["nodes"], path: 0},
            "inputs": {**update["inputs"], path: []}, "launches": rest(update["launches"]),
            "timeline": rest(update["timeline"]), "in_graphs": {**update["in_graphs"], path: 0},
            "outside": {name: why for name, why in update["outside"].items() if name != path}, **ordinary}


@MODES
@pytest.mark.parametrize("case", ["layers", "fused"])
def test_liger_dispatch_step_refuses_each_break_and_checks_the_patch_again(case, mode, tmp_path, monkeypatch):
    """The driver's step puts the original of one path back at a time, wants that refused by the path's name, and looks
    at a patched model again at the end. The check is the driver's own; only what each look finds is made up."""
    import _liger_run

    good, paths, real = _update(case, mode), list(LAYERS) if case == "layers" else [FUSED], _liger_run.check_dispatch

    def step(at=None, update=None, check=real):
        """What the step reports, and the break it asked for in each look. Look number `at` finds `update`."""
        found, broke = {}, []

        def dispatch(case, mode, trace, broken=None):
            broke.append(broken)
            if len(broke) - 1 == at:
                return update
            return _without(good, broken) if broken else good

        with monkeypatch.context() as patch:
            patch.setattr(_liger_run, "_dispatch", dispatch)
            patch.setattr(_liger_run, "check_dispatch", check)
            _liger_run._dispatched(found, case, mode, tmp_path)
        return found, broke

    found, broke = step()
    assert broke == [None, *paths, None]
    assert list(found) == ["patched", *(f"without-{path}" for path in paths), "restored"]
    for at, path in enumerate(paths, 1):
        assert found[f"without-{path}"]["refusal"].startswith(f"{path}:")
        gone = _without(good, path)
        for update in (good, {**gone, "flags": {**good["flags"], path: False}}):  # still Liger's, or not asked for
            _refuses(step, f"^{path}: the break did not take", at, update)
        other = {**gone, "flags": {**good["flags"], "cross_entropy": True}}
        _refuses(step, f"^{path}: .* for something else: flags", at, other)
        # The driver's check with a hole for this break alone: that it says nothing is no refusal.
        _refuses(step, f"^{path}: accepted", None, None,
                 lambda update, path=path: update["bindings"][path] and real(update))
        for patched in (0, len(paths) + 1):  # the original is there in the first look, or still there in the last
            _refuses(step, f"^{path}: bound 0 times", patched, gone)
    step()


def _graph(name, argument, shape, times=1):
    """A graph as Inductor gets it, where the kernel of this name is given a tensor of this shape, so many times. The
    kernel is made up and never runs; the nodes and the table that holds the kernel are PyTorch's own."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table, triton_kernel_wrapper_functional

    graph, kernel = fx.Graph(), type(name, (), {"fn": SimpleNamespace(__name__=name)})  # the table hashes its kernels
    tensor = graph.placeholder("tensor")
    tensor.meta["val"] = torch.empty(shape, device="meta")
    for _ in range(times):
        graph.call_function(triton_kernel_wrapper_functional, (), {
            "kernel_idx": kernel_side_table.add_kernel(kernel),
            "constant_args_idx": kernel_side_table.add_constant_args({}), "grid": [(shape[0],)],
            "tma_descriptor_metadata": {}, "kwargs": {argument: tensor}, "tensors_to_clone": [argument]})
    graph.output(tensor)
    return fx.GraphModule(nn.Module(), graph)


TABLE = ("id_to_kernel", "kernel_to_id", "constant_args")  # the parts of PyTorch's table of kernels


@contextmanager
def _kernel_table():
    """PyTorch has one table of kernels for the whole process. In here its parts are copies, with the entries of others
    in them; at the end the parts that were there are back, untouched, also after a failure."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table as table

    with mock.patch.multiple(table, **{part: dict(getattr(table, part)) for part in TABLE}):
        yield table


@pytest.fixture
def _own_kernels():
    """The kernels that a test makes up with `_graph` are gone when it ends."""
    with _kernel_table() as table:
        yield table


@pytest.mark.usefixtures("_own_kernels")
@pytest.mark.parametrize("path, argument, width", [("rms_norm", "X_ptr", 256), ("swiglu", "a_ptr", 512)])
def test_liger_compiled_inputs_come_from_the_graph_that_ran(path, argument, width, monkeypatch):
    """The driver's backend gives, in `given`, the path and the shape of each of Liger's forward kernels, each time a
    graph that holds it runs. Only the lowering to code is left out here."""
    from _liger_run import Inductor, check_dispatch

    def lower(graph, inputs, inner_compile):  # hands on a forward and a backward graph, as `compile_fx` does
        inner_compile(graph, inputs)
        inner_compile(_graph(f"_{path}_backward_kernel", argument, (256, 8)), inputs, is_backward=True)
        return lambda *args: args

    inductor = importlib.import_module("torch._inductor.compile_fx")
    monkeypatch.setattr(inductor, "compile_fx", lower)
    monkeypatch.setattr(inductor, "compile_fx_inner", lambda graph, inputs, **kwargs: None)
    good = _update("layers", "inductor")

    def looked(name, width):
        backend = Inductor()
        run = backend(_graph(name, argument, (256, width)), [])
        assert backend.given == []  # compiled, and not run
        for _ in range(LAYERS[path]):  # layers that are alike share one compiled graph
            run()
        assert {found for found, _ in backend.given} <= {path}
        return {**good, "inputs": {**good["inputs"], path: [shape for _, shape in backend.given]}}

    assert looked(f"_{path}_forward_kernel", width) == good
    check_dispatch(looked(f"_{path}_forward_kernel", width))
    _refuses(check_dispatch, "inputs", looked(f"_{path}_forward_kernel", width // 2))
    _refuses(check_dispatch, "inputs", looked("mul2_kernel", width))  # not Liger's: nothing is known of Liger's


@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
def test_liger_made_up_kernels_leave_the_table_as_it_was(fails, _own_kernels):
    """Also when the test that made them up fails. The entry of someone else stays, under its own number."""
    def entries():
        return [dict(getattr(_own_kernels, part)) for part in TABLE]

    _graph("earlier_kernel", "X_ptr", (256, 8))
    before = entries()
    with pytest.raises(RuntimeError, match="planted") if fails else nullcontext(), _kernel_table():
        assert entries() == before
        _graph("_rms_norm_forward_kernel", "X_ptr", (256, 256))
        assert [len(part) for part in entries()] == [len(part) + 1 for part in before]
        if fails:
            raise RuntimeError("planted")
    assert entries() == before


STOPS = {  # where Liger stops Dynamo, and words for it that PyTorch 2.6 and 2.15 share
    "rope": ("transformers/rope.py", "disable", "import torch\n\n\n@torch.compiler.disable\ndef dispatch(x):\n"
             "    return x + 1\n\n\ndef stops(x):\n    return dispatch(x * 2)\n"),
    FUSED: ("ops/fused_linear_cross_entropy.py", "Tensor.item", "def stops(x):\n    return x * x.sum().item()\n"),
}


@pytest.mark.parametrize("path", STOPS)
def test_liger_fallback_is_explained_only_by_a_break_in_its_own_source(path, tmp_path, monkeypatch):
    """Dynamo really stops here, at the same code in a file laid out as Liger's and in one that is not. The driver's
    backend keeps in `breaks` what Dynamo tells of each, and `explained` finds the reason of a path among them."""
    import _liger_run

    name, words, source = STOPS[path]
    monkeypatch.setitem(_liger_run.REASONS, path, words)
    inductor = importlib.import_module("torch._inductor.compile_fx")
    monkeypatch.setattr(inductor, "compile_fx", lambda graph, inputs, inner_compile: graph)

    def breaks(file):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(source)
        spec = importlib.util.spec_from_file_location("planted", file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch._dynamo.reset()
        backend = _liger_run.Inductor()
        torch.compile(module.stops, backend=backend)(torch.ones(2))
        assert backend.calls and backend.breaks
        return backend.breaks

    own, unrelated = breaks(tmp_path / "liger_kernel" / name), breaks(tmp_path / "metrics.py")
    assert _liger_run.explained([path], own) == {path: words}
    assert _liger_run.explained([path], [*unrelated, *own]) == {path: words}
    for given in (unrelated, []):  # the same words from somewhere else, and none
        assert _liger_run.explained([path], given) == {path: "unexplained"}
    [other] = set(STOPS) - {path}
    assert _liger_run.explained([other], own) == {other: "unexplained"}


# Laid out as the fused loss of Liger 0.8.5: a count is read on the host before the chunks, and the gradient for the
# input, which is made like it, is the first tensor saved. PyTorch's own operations do the work of the kernel.
FUSED_SOURCE = """import torch


def chunks(_input, weight, target):
    grad_input, grad_weight, loss = torch.zeros_like(_input), torch.zeros_like(weight), torch.zeros(len(_input))
    count = (target != -100).sum().item()
    for at in range(0, len(_input), 16):
        logits = _input[at:at + 16] @ weight.t()
        loss[at:at + 16] = torch.logsumexp(logits, -1) / count
        grad_input[at:at + 16] = torch.softmax(logits, -1) @ weight / count
    return loss.sum(), grad_input, grad_weight


class LigerFusedLinearCrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, _input, weight, target):
        loss, grad_input, grad_weight = chunks(_input, weight, target)
        ctx.save_for_backward({saved})
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        return None, None, None


def loss(hidden, weight, target):
    return LigerFusedLinearCrossEntropyFunction.apply(hidden * 1, weight, target)
"""


@pytest.mark.usefixtures("_own_kernels")
@MODES
def test_liger_fused_input_is_read_from_the_tensor_its_node_saved(mode, tmp_path, monkeypatch):
    """Dynamo runs code of its own in place of the compiled loss's, so Python tells the driver of no start there, and of
    no input. The node of Liger's function has its shape, in the first tensor it saved, until the backward frees that.
    The break, the graph with the 16 chunks and the node are PyTorch's own here. Made up are the kernels, one for each
    chunk in a graph, and the code that launches them. Another shape, none, and the node of a function that only has the
    same name are refused. In the eager run Python tells of the input, which is one input and not two."""
    import _liger_run

    good, runtime = _update("fused", mode), SimpleNamespace(launch_enter_hook=Chain())
    started = [(update, FUSED, (256, 256)) for update in range(2)] if mode == "eager" else []
    tensors = (torch.rand(256, 256, requires_grad=True), torch.rand(4096, 256, requires_grad=True),
               torch.zeros(256, dtype=torch.int64))

    def load(saved="grad_input.detach(), grad_weight.detach()"):
        file = Path(tempfile.mkdtemp(dir=tmp_path), *_liger_run.SOURCES[FUSED])
        file.parent.mkdir(parents=True)
        file.write_text(FUSED_SOURCE.format(saved=saved))
        spec = importlib.util.spec_from_file_location("planted", file)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "planted", module)
        spec.loader.exec_module(module)
        return module

    def launch(code, times):
        for _ in range(times):
            exec(code, {"hook": runtime.launch_enter_hook, "name": "liger_cross_entropy_kernel"})

    def lower(graph, inputs, inner_compile):
        chunks = sum(node.target is torch.logsumexp for node in graph.graph.nodes)
        inner_compile(_graph("liger_cross_entropy_kernel", "X_ptr", (16, 4096), chunks), inputs)
        code = compile("hook(name)", os.path.join(os.environ["TORCHINDUCTOR_CACHE_DIR"], "generated.py"), "exec")

        def run(*args):
            launch(code, chunks)
            return graph(*args)

        return run

    def looked(module, function=None):
        """The update as the driver reports it, with what it does not look at here taken from the good one."""
        def functions():
            sys.modules.pop("triton")  # `_dispatch` has it by now, and PyTorch's compiler must not meet it
            return {FUSED: function or module.LigerFusedLinearCrossEntropyFunction}

        def train(model, batches, sink, backend, trace, *, watch, **_):
            run = torch.compile(module.loss, backend=backend) if backend else module.loss
            for update in range(2):
                watch(update, "forward", None)
                launch(LAUNCH, 0 if backend else 16)
                output = Output(run(*tensors), None)
                watch(update, "backward", output)
                output.loss.backward()  # frees what the node saved
            return {"ran": None, "logits": [None] * 2, "weights": [{}] * 2, "gradients": [{}] * 2}

        stand_ins = {"train": train, "_functions": functions, "_library": dict, "bindings": lambda *_: {},
                     "_batches": lambda *_: [], "_patched": lambda *_: nullcontext((Plain(), None, {})),
                     "_entered": lambda *_: nullcontext(started)}
        inductor = importlib.import_module("torch._inductor.compile_fx")
        with monkeypatch.context() as patch:
            for name, stand_in in stand_ins.items():
                patch.setattr(_liger_run, name, stand_in)
            patch.setattr(inductor, "compile_fx", lower)
            patch.setattr(inductor, "compile_fx_inner", lambda *_, **__: None)
            patch.setitem(sys.modules, "triton", SimpleNamespace(knobs=SimpleNamespace(runtime=runtime)))
            found = _liger_run._dispatch("fused", mode, None)
        seen = ("nodes", "inputs", "launches", "in_graphs", "outside", "compiled_calls")
        return {**good, **{key: found.get(key) for key in seen}}

    own = load()
    whole = looked(own)
    assert whole == {**good, "compiled_calls": whole["compiled_calls"]}
    _liger_run.check_dispatch(whole)
    if mode == "inductor":
        for saved in ("grad_weight.detach(), grad_input.detach()", "grad_input[:128].detach(), grad_weight.detach()",
                      "None, grad_weight.detach()", ""):
            _refuses(_liger_run.check_dispatch, "^inputs:", looked(load(saved)))
    _refuses(_liger_run.check_dispatch, f"^{FUSED}:", looked(own, load().LigerFusedLinearCrossEntropyFunction))
    _liger_run.check_dispatch(looked(own))


class Altered(Bypassed):
    """Its output goes through `change`, which may warn or raise."""

    def __init__(self, change):
        super().__init__()
        self.change = change

    def forward(self, *args, **kwargs):
        return self.change(super().forward(*args, **kwargs))


class ReadsHead(Bypassed):
    def forward(self, input_ids, **kwargs):
        return Output(None, F.linear(self.model(input_ids), self.lm_head.weight))


def _warns(text):
    def change(output):
        warnings.warn(text, FutureWarning, stacklevel=2)
        return output
    return change


def _logs(text):
    def change(output):
        logging.getLogger("transformers.configuration_utils").warning(text)
        return output
    return change


def _hooks(model):
    return ([(name, list(m._forward_pre_hooks), list(m._forward_hooks), list(m._backward_hooks))
             for name, m in model.named_modules()],
            [(name, list(p._backward_hooks or ())) for name, p in model.named_parameters()])


def test_liger_fused_forward_api_preflight():
    from _liger_run import check_unlabelled_eval

    model = Bypassed()
    before = _hooks(model)
    assert check_unlabelled_eval(model, PROBE) == {"logits": (2, 8, VOCAB), "head_calls": 1, "warnings": []}
    assert model.training and _hooks(model) == before
    for says in (_warns, _logs):  # Transformers deprecates a name through either
        [said] = check_unlabelled_eval(Altered(says("`use_return_dict` is deprecated")), PROBE)["warnings"]
        assert "use_return_dict" in said
        _refuses(check_unlabelled_eval, "warning", Altered(says("weights were newly initialized")), PROBE)
    _refuses(check_unlabelled_eval, "logits", Altered(lambda output: output._replace(logits=None)), PROBE)
    _refuses(check_unlabelled_eval, "loss", Altered(lambda output: output._replace(loss=torch.zeros(()))), PROBE)
    _refuses(check_unlabelled_eval, "head", ReadsHead(), PROBE)

    def conflict(output):
        raise TypeError("unexpected keyword argument 'past_key_values'")

    model = Altered(conflict)
    with pytest.raises(TypeError, match="past_key_values"):
        check_unlabelled_eval(model, PROBE)
    assert model.training and _hooks(model) == before


def test_liger_preflight_names_each_missing_or_other_version():
    from _liger_run import PINS, preflight

    assert PINS == {"torch": "2.15.0+cu130", "liger-kernel": "0.8.5", "transformers": "5.27.0", "triton": "3.9.0",
                    "trl": "1.19.0"}

    def problems(broken=None, **changed):
        installed = {**PINS, **changed}

        def version(name):
            if installed[name] is None:
                raise PackageNotFoundError(name)
            return installed[name]

        def load(name):
            if name == broken:
                raise ImportError("planted")

        return preflight(version=version, load=load)

    host = problems()  # what this machine lacks besides the packages, such as a GPU
    for name in PINS:
        for value in (None, "0.0.1"):
            [problem] = [p for p in problems(**{name: value}) if p not in host]
            assert name in problem
    for name in PACKAGES:
        [problem] = [p for p in problems(broken=name) if p not in host]
        assert name in problem and "planted" in problem


def _child(folder, source, *args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(TESTS.parent / "src"), str(TESTS)]), CUDA_VISIBLE_DEVICES="")
    return subprocess.run([sys.executable, "-B", "-c", source, *args], cwd=folder, env=env, capture_output=True,
                          text=True, timeout=120)


def test_liger_driver_imports_nothing_optional_and_stops_without_its_packages(tmp_path):
    lazy = ("import sys, torch, tensorquill\nbefore = set(sys.modules)\nimport _liger_run\n"
            "print(sorted({name.split('.')[0] for name in set(sys.modules) - before} & set(sys.argv[1:])))")
    done = _child(tmp_path, lazy, *PACKAGES)
    assert done.returncode == 0 and done.stdout.strip() == "[]", done.stdout + done.stderr
    out = tmp_path / "out"
    blocked = (f"import sys\nfor name in {PACKAGES!r}:\n    sys.modules[name] = None\nimport _liger_run\n"
               "raise SystemExit(_liger_run.main(['--out', sys.argv[1]]))")
    done = _child(tmp_path, blocked, str(out))
    assert done.returncode == 2, done.stdout + done.stderr
    assert all(name in done.stdout for name in ("liger-kernel", "transformers", "trl", "triton")), done.stdout
    assert "passed" not in done.stdout.lower() and not out.exists()


def test_trl_refuses_liger_fused_and_forces_it_off():
    from _liger_run import check_trl

    def refuse():
        raise ValueError('`liger_kernel_config={"fused_linear_cross_entropy": True}` is not supported')

    def trainer(config):  # the two branches of TRL 1.19.0's SFTTrainer; returns the configuration it ends with
        return refuse() if (config or {}).get(FUSED) else {**(config or {}), FUSED: False}

    check_trl(trainer)
    _refuses(check_trl, "explicit", lambda config: {**(config or {}), FUSED: bool((config or {}).get(FUSED))})
    _refuses(check_trl, "explicit", lambda config: {**(config or {}), FUSED: False})
    # Liger's own default is on, so a configuration without the key is not off.
    _refuses(check_trl, "off", lambda config: refuse() if (config or {}).get(FUSED) else dict(config or {}))
    _refuses(check_trl, "kept", lambda config: refuse() if (config or {}).get(FUSED) else {FUSED: False})

    def other(config):
        raise ValueError("no dataset")

    def missing(config):
        raise ImportError("No module named 'trl'")

    _refuses(check_trl, "explicit", other)
    with pytest.raises(ImportError):
        check_trl(missing)


def _run(kind, probe):
    """Six captured updates, with how often the head was called in training and, without gradients, in the probe."""
    torch.manual_seed(42)
    model, sink, calls = kind(), tq.MemorySink(), []
    session = tq.init(model, sink=sink, every=1, layers=[*BLOCKS, "lm_head"], grads=True, probe=probe, probe_every=1,
                      probe_head="lm_head", heartbeat_seconds=None, stack_seconds=None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    model.lm_head.register_forward_hook(lambda *_: calls.append(torch.is_grad_enabled()))
    with session:
        for ids in _batches():
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            session.record_training_loss(loss)
            optimizer.step()
            optimizer.zero_grad()
    return sink.records, calls.count(True), calls.count(False)


def test_liger_head_bypass_reports_reason():
    ordinary, *calls = _run(Plain, lambda model: model(input_ids=PROBE))
    assert calls == [6, 6]
    bypassed, *calls = _run(Bypassed, lambda model: model(input_ids=PROBE))
    assert calls == [0, 6]
    diagnostic, *calls = _run(Bypassed, lambda model: model(input_ids=PROBE, labels=PROBE, skip_logits=True))
    assert calls == [0, 0]

    not_called = "the head was not called in the probe's forward"
    assert len(ordinary) == 6
    for whole, part, other in zip(ordinary, bypassed, diagnostic, strict=True):
        assert set(whole["layers"]) == {*BLOCKS, "lm_head"}
        assert part["layers"] == other["layers"] == {name: whole["layers"][name] for name in BLOCKS}
        assert part["grad_norms"] == other["grad_norms"] == whole["grad_norms"]
        assert whole["grad_norms"]["lm_head.weight"] > 0
        assert tq.training_loss(part) == tq.training_loss(other) == tq.training_loss(whole)
        assert tq.training_loss(whole)["contributions"] == 1
        head = whole["probe"]["head"]
        assert (head["module"], head["calls"], head["positions"]) == ("lm_head", 1, PROBE.numel())
        assert part["probe"]["head"] == head
        assert other["probe"]["head"] == {"module": "lm_head", "found_by": "probe_head", "not_read": not_called}
        histograms = whole["probe"]["histograms"]
        assert set(histograms) == set(BLOCKS)
        assert part["probe"]["histograms"] == other["probe"]["histograms"] == histograms

    for records, unread, probed in ((ordinary, None, 6), (bypassed, ["lm_head"], 6), (diagnostic, ["lm_head"], 0)):
        evidence = tq.build_evidence(records)
        entry = next((n for n in evidence.get("not_checked", []) if n.get("check") == "layers"), None)
        assert (entry and entry["modules"]) == unread
        assert entry is None or (entry["coverage"] == "partial" and "not called on any step" in entry["reason"])
        trends = evidence["head_trends"]
        assert (trends["probes"], trends["read"]) == (6, probed)
        assert trends.get("not_read", {}).get("reason") == (None if probed else not_called)

    from _liger_run import check_head

    check_head(ordinary, 6, 6)
    check_head(bypassed, 0, 6)
    check_head(diagnostic, 0, 0)
    unnamed = [{key: value for key, value in record.items() if key != "layers_named"} for record in bypassed]
    for match, records, training, probed in [
        ("layers", ordinary, 0, 6),  # statistics of a head no training forward called
        ("layers", bypassed, 6, 6),  # it was called, and no record holds it
        ("probe", bypassed, 0, 0),  # numbers of a head no probe called
        ("probe", diagnostic, 0, 6),  # it was called, and the probe says it was not
        ("reason", unnamed, 0, 6),
        ("^(layers|probe)", [*ordinary, {**bypassed[-1], "probe": {}}], 6, 6),  # six of seven records hold it
    ]:
        _refuses(check_head, match, records, training, probed)
    for at in range(6):  # a head that was called has numbers in each record: an entry without them is no evidence
        for match, field, name, said in (("^(layers|lm_head):", "layers", "lm_head", {}),
                                         ("^probe:", "probe", "head", {"module": "lm_head", "calls": 1})):
            for numbers in ({}, dict.fromkeys(ordinary[at][field][name])):  # none at all, and none that is known
                bad = copy.deepcopy(ordinary)
                bad[at][field][name] = {**numbers, **said}
                _refuses(check_head, match, bad, 6, 6)
    check_head(ordinary, 6, 6)


@pytest.mark.parametrize("probed, planted", [
    pytest.param(0, {5: {"not_read": "no head"}}, id="another reason"),
    pytest.param(0, {5: {"norm": 0.0}}, id="a number"),
    pytest.param(0, {5: {"calls": 0}}, id="a count"),
    pytest.param(6, {0: {"calls": 2}, 5: {"calls": 0}}, id="twice and never"),
    pytest.param(6, {0: {"calls": 2}, 5: None}, id="twice and missing"),
])
def test_liger_head_is_checked_in_each_record(probed, planted):
    """A head that no probe called has the probe's own reason and nothing else, and one that each probe called has one
    call in each record. The totals of all six records are right in every fault planted here."""
    from _liger_run import check_head

    asked = {} if probed else {"labels": PROBE, "skip_logits": True}
    records, *calls = _run(Bypassed, lambda model: model(input_ids=PROBE, **asked))
    assert calls == [0, probed]
    check_head(records, 0, probed)
    bad = copy.deepcopy(records)
    for at, change in planted.items():
        bad[at]["probe"]["head"] = {} if change is None else {**bad[at]["probe"]["head"], **change}
    assert sum(record["probe"]["head"].get("calls", 0) for record in bad) == probed
    _refuses(check_head, "probe", bad, 0, probed)
    check_head(records, 0, probed)


@pytest.mark.parametrize("kind, training", [(Plain, 6), (Bypassed, 0)], ids=["called", "bypassed"])
@pytest.mark.parametrize("field, name, value", [
    pytest.param("layers", BLOCKS[0], None, id="no first block"),
    pytest.param("layers", BLOCKS[1], None, id="no second block"),
    pytest.param("grad_norms", "lm_head.weight", None, id="no gradient"),
    pytest.param("grad_norms", "lm_head.weight", 0.0, id="a zero gradient"),
    pytest.param("grad_norms", "lm_head.weight", float("nan"), id="a gradient that is not finite"),
])
def test_liger_head_check_wants_blocks_and_gradient_in_each_record(field, name, value, kind, training):
    """Each update calls both blocks and gives the head's weight a gradient, also where the loss bypasses the head,
    which is no fault. The capture leaves out of a record what it did not read in that update."""
    from _liger_run import check_head

    records, *calls = _run(kind, lambda model: model(input_ids=PROBE))
    assert calls == [training, 6]
    check_head(records, *calls)
    for at in range(len(records)):
        bad = copy.deepcopy(records)
        del bad[at][field][name]
        if value is not None:
            bad[at][field][name] = value
        _refuses(check_head, name, bad, *calls)
    check_head(records, *calls)


def test_liger_head_check_names_a_block_that_one_update_did_not_call():
    """The capture itself leaves the block out of that record. As the others hold it, the evidence says nothing of it,
    so the check has to look at each record."""
    from _liger_run import check_head, train

    model, sink = Plain(), tq.MemorySink()
    blocks = model.model.layers

    def watch(update, phase, output):  # one training forward without the second block, as layer dropout has
        model.model.layers = blocks[:1] if (update, phase) == (3, "forward") else blocks

    train(model, _batches(), sink, probe=lambda model: model(input_ids=PROBE), watch=watch)
    assert [BLOCKS[1] in record["layers"] for record in sink.records] == [at != 3 for at in range(6)]
    not_checked = tq.build_evidence(sink.records).get("not_checked", [])
    assert not [entry for entry in not_checked if entry.get("check") == "layers"]
    _refuses(check_head, BLOCKS[1], sink.records, 6, 6)


@pytest.mark.parametrize("field, name, key", [
    *(("layers", name, "abs_max") for name in (*BLOCKS, "lm_head")),
    ("grad_norms", "lm_head.weight", None),
    *(("probe", "head", key) for key in ("calls", "positions", "norm", "mean", "log_z", "gap")),
])
def test_liger_head_check_takes_no_bool_for_a_number(field, name, key):
    """Python counts `True` as 1: as one call, and as a finite number above zero. It is no measurement, and the SDK's
    evidence does not read it as one. The same number, in the type that the capture gives, is accepted."""
    from _liger_run import check_head

    records, *calls = _run(Plain, lambda model: model(input_ids=PROBE))
    assert calls == [6, 6]
    said = "probe" if field == "probe" else name
    for at in range(len(records)):
        bad = copy.deepcopy(records)
        held, last = (bad[at][field], name) if key is None else (bad[at][field][name], key)
        assert type(held[last]) in (int, float)
        held[last] = type(held[last])(1)
        check_head(bad, *calls)
        for flag in (True, False):
            held[last] = flag
            _refuses(check_head, f"^{said}: record {at} ", bad, *calls)
    check_head(records, *calls)


class Chain(list):
    """What Triton's `knobs.runtime.launch_enter_hook` offers: `add`, `remove`, and a call for each launch."""

    add = list.append

    def __call__(self, name):
        for hook in self:
            hook(SimpleNamespace(get=lambda: {"name": name}))


def test_liger_patch_does_not_cross_processes():
    from _liger_run import check_isolation, launches, observe

    model, runtime = Plain(), SimpleNamespace(launch_enter_hook=Chain())
    before = _hooks(model)
    with observe(model) as seen, launches(runtime) as launched:
        assert launched == []  # a registered hook is no launch
        model(input_ids=PROBE, labels=PROBE).loss.backward()
        runtime.launch_enter_hook("_triton_rope")
    assert seen["head_calls"] == 1 and launched == ["_triton_rope"]
    assert _hooks(model) == before and not runtime.launch_enter_hook
    with pytest.raises(RuntimeError, match="planted"), observe(model), launches(runtime):
        raise RuntimeError("planted")
    assert _hooks(model) == before and not runtime.launch_enter_hook

    clean = dict.fromkeys(PATHS, 0)
    parent = {"pid": 10, "bindings": {"rope": 1, "rms_norm": 5, "swiglu": 2, FUSED: 1}, "hooks": []}
    child = {"pid": 11, "bindings": clean, "hooks": []}
    check_isolation(parent, child)
    _refuses(check_isolation, "process", parent, {**child, "pid": 10})
    _refuses(check_isolation, "parent", {**parent, "bindings": clean}, child)  # nothing that could have crossed
    _refuses(check_isolation, "parent", {**parent, "bindings": {}}, child)  # nobody looked, which is no patch
    for path in PATHS:
        rest = {name: bound for name, bound in parent["bindings"].items() if name != path}
        _refuses(check_isolation, "parent", {**parent, "bindings": rest}, child)  # nothing is known of this path
        _refuses(check_isolation, path, parent, {**child, "bindings": {**clean, path: 1}})
    _refuses(check_isolation, "hooks", parent, {**child, "hooks": ["lm_head"]})
    _refuses(check_isolation, "hooks", {**parent, "hooks": ["launch"]}, child)


@pytest.mark.parametrize("kind", [Plain, Bypassed])
@pytest.mark.parametrize("backend", [None, "aot_eager"])
def test_liger_capture_parity(kind, backend):
    """`train` gives, for each update, the loss, the logits, every gradient after the backward, every weight after the
    optimizer, how many graphs were compiled and what each phase compiled, broke and waited for; and the records of a
    captured run. The capture may add nothing to any of it, in the first update as in the others."""
    from _liger_run import check_parity, train

    runs = []
    for sink in (None, None, tq.MemorySink()):
        torch.manual_seed(42)
        torch._dynamo.reset()
        runs.append(train(kind(), _batches(), sink=sink, backend=backend))
    off, again, on = runs
    check_parity(off, again, on)
    assert all(len(on[key]) == 6 for key in ("losses", "logits", "gradients", "weights", "records", "phases"))
    assert on["compiles"] == off["compiles"] == [int(backend is not None), 0, 0, 0, 0, 0]
    assert all((logits is None) == (kind is Bypassed) for logits in on["logits"])
    assert [tq.training_loss(r)["value"] for r in on["records"]] == [loss.item() for loss in off["losses"]]

    for key in ("losses", "gradients", "weights", *(["logits"] if kind is Plain else [])):
        bad = copy.deepcopy(on)
        held, at = (bad[key][-1], "lm_head.weight") if isinstance(bad[key][-1], dict) else (bad[key], -1)
        held[at] = torch.nextafter(held[at], held[at] + 1)  # the next number up, in the last update alone
        _refuses(check_parity, key, off, again, bad)
        _refuses(check_parity, key, off, {**bad, "records": None}, on)
        _refuses(check_parity, key, off, again, {**on, key: on[key][:-1]})
    for records in (None, on["records"][:-1]):
        _refuses(check_parity, "records", off, again, {**on, "records": records})
    _refuses(check_parity, "records", {**off, "records": on["records"]}, again, on)
    _refuses(check_parity, "weights", *({**run, "weights": [run["weights"][0]] * 6} for run in runs))

    def compiles(run, *counts):
        return {**run, "compiles": [*counts, *[0] * (6 - len(counts))]}

    # The same number in every update, the first one too, also for a model that its own graph breaks split.
    whole, split = off["compiles"][0], (compiles(off, 5), compiles(again, 5))
    check_parity(*split, compiles(on, 5))
    for case in [(off, again, compiles(on, whole + 1)), (off, compiles(again, whole + 1), on),
                 (*split, compiles(on, 7)), (*split, compiles(on, 6)), (*split, compiles(on, 4)),
                 (*split, compiles(on, 5, 1)), (*split, compiles(on, 4, 1))]:
        _refuses(check_parity, "compiles", *case)

    # And the same graphs, graph breaks and waits in each phase of each update.
    for update in (0, -1):
        for phase in ("forward", "backward", "optimizer"):
            for kind in ("graphs", "breaks", "waits"):
                bad = copy.deepcopy(on)
                bad["phases"][update][phase][kind] = (bad["phases"][update][phase][kind] or 0) + 1
                _refuses(check_parity, f"{phase}.*{kind}", off, again, bad)
                _refuses(check_parity, f"{phase}.*{kind}", off, {**bad, "records": None}, on)
    # The waits of a CUDA run come from its timeline: without one they are not known, which is no zero.
    _refuses(check_parity, "waits", *({**run, "device": "cuda"} for run in runs))


@torch.compiler.disable
def _apart(x):
    return x + 0


class Apart(nn.Linear):
    def forward(self, x):
        return super().forward(_apart(x))


class Split(Plain):
    """Dynamo stops inside each block, as it does at Liger's RoPE. It then compiles a block in parts, and a hook on the
    block by itself."""

    def __init__(self):
        super().__init__()
        for block in self.model.layers:
            block.self_attn = Apart(WIDTH, WIDTH, bias=False)


def _files(graph):
    """The files of the code that a graph's operations are from, their callers too, as Dynamo notes them."""
    stacks = [node.meta.get("stack_trace") or "" for node in graph.graph.nodes if node.op.startswith("call_")]
    return {line.split('"')[1] for stack in stacks for line in stack.splitlines() if line.startswith('  File "')}


def _hook_code():
    """The code of the hook that the public `init` puts on a block."""
    model = Plain()
    with tq.init(model, sink=tq.MemorySink(), layers=BLOCKS, heartbeat_seconds=None, stack_seconds=None):
        [hook] = model.get_submodule(BLOCKS[0])._forward_hooks.values()
    return hook.__code__


GRAPHS = "compiles|graphs|lowered|hook"  # what a refusal for a graph names


@pytest.mark.parametrize("lowers", [False, True], ids=["aot_eager", "inductor"])
def test_liger_parity_takes_one_graph_more_when_it_is_proven_the_hook(lowers, monkeypatch):
    """Dynamo really compiles the capture's hook by itself here, once for both blocks. `train` leaves that graph in its
    counts and names it in `hook_graphs`, as (update, phase, file, function) of the hook's own code, only when all of
    the graph is from there. The parity takes one, in the first forward of the captured run, and only while the model's
    own graphs, the breaks, the waits and the training are as they were. Inductor makes no code here."""
    from _liger_run import Inductor, check_parity, train

    seen, runs = [], []

    def looks(graph, inputs):
        seen[-1].append(_files(graph))
        return torch._dynamo.lookup_backend("aot_eager")(graph, inputs)

    def lower(graph, inputs, inner_compile):
        seen[-1].append(_files(graph))
        return inner_compile(graph, inputs)

    inductor = importlib.import_module("torch._inductor.compile_fx")
    monkeypatch.setattr(inductor, "compile_fx", lower)
    monkeypatch.setattr(inductor, "compile_fx_inner", lambda graph, inputs, **kwargs: graph)
    for sink in (None, None, tq.MemorySink()):
        torch.manual_seed(42)
        torch._dynamo.reset()
        seen.append([])
        runs.append(train(Split(), _batches(), sink=sink, backend=Inductor() if lowers else looks))
    off, again, on = runs
    code, parts, first = _hook_code(), len(seen[0]), off["phases"][0]["forward"]
    place = code.co_filename, code.co_name
    assert parts > 1 and [len(graphs) for graphs in seen] == [parts, parts, parts + 1]
    assert [graphs.count({code.co_filename}) for graphs in seen] == [0, 0, 1]  # as Dynamo tells, not the driver
    assert on["compiles"] == [off["compiles"][0] + 1, *off["compiles"][1:]]  # the raw counts keep it
    for kind in ("graphs", "lowered") if lowers else ("graphs",):
        assert on["phases"][0]["forward"][kind] == first[kind] + 1
    assert [run["hook_graphs"] for run in runs] == [[], [], [(0, "forward", *place)]]
    check_parity(off, again, on)

    def plus(run, update, phase, *place):
        """The same run with one graph more there: from the code at `place`, or nothing is known of it."""
        run = copy.deepcopy(run)
        run["compiles"][update] += 1
        for kind in {"graphs", "lowered"} & run["phases"][update][phase].keys():
            run["phases"][update][phase][kind] += 1
        run["hook_graphs"] += [(update, phase, *place)] if place else []
        return run

    bare = {**on, "compiles": off["compiles"], "phases": off["phases"], "hook_graphs": []}  # no graph of the hook alone
    check_parity(off, again, bare)
    check_parity(off, again, plus(bare, 0, "forward", *place))
    for bad in [
        *({**on, "hook_graphs": told} for told in ([], None, [(0, "forward", __file__, code.co_name)])),  # not proven
        {**bare, "hook_graphs": on["hook_graphs"]},  # in the place of one of the model's
        *(plus(run, update, phase) for run in (on, bare) for update in (0, 3) for phase in PHASES),  # the model's
        *(plus(on, update, phase, *place) for update in (0, 3) for phase in PHASES),  # the hook's, a second time
        *(plus(bare, *at, *place) for at in [(0, "backward"), (0, "optimizer"), (3, "forward")]),  # not at the start
    ]:
        _refuses(check_parity, GRAPHS, off, again, bad)
    for count in (0, 2):
        bad = {**on, "compiles": [off["compiles"][0] + count, *off["compiles"][1:]]}
        _refuses(check_parity, "compiles", off, again, bad)
    # A run without the capture has none of its hooks, and a graph more of the model's there is not made up for by one.
    hooked, larger = ([plus(run, 0, "forward", *at) for run in (off, again)] for at in (place, ()))
    for case in [(hooked[0], again, on), (off, hooked[1], on), (*hooked, on), (*hooked, bare), (*larger, on)]:
        _refuses(check_parity, GRAPHS, *case)

    for update, phase in [(0, "forward"), (3, "backward")]:
        for kind in first:
            bad = copy.deepcopy(on)
            bad["phases"][update][phase][kind] = (bad["phases"][update][phase][kind] or 0) + 1
            _refuses(check_parity, f"{phase}.*{kind}", off, again, bad)
    for key in ("losses", "logits", "gradients", "weights"):
        bad = copy.deepcopy(on)
        held, at = (bad[key][-1], "lm_head.weight") if isinstance(bad[key][-1], dict) else (bad[key], -1)
        held[at] = torch.nextafter(held[at], held[at] + 1)
        _refuses(check_parity, key, off, again, bad)
    check_parity(off, again, on)


@pytest.mark.parametrize("fault, named", [("another hook", 0), ("other code in it", 0), ("twice", 2), ("later", None)])
def test_liger_parity_refuses_a_real_graph_more_that_is_not_the_hook_once(fault, named, monkeypatch):
    """Each is really compiled. A hook that is not the capture's, and the capture's with work from another file in its
    graph, add one graph as well, and `hook_graphs` does not have it. The capture's hook alone, compiled for a second
    dtype in the first forward or for another length in a later update, is one too many."""
    from _liger_run import check_parity, train
    from tensorquill import capture_stats

    largest, first, runs = torch.zeros(()), capture_stats._first_tensor, []

    def hook(module, args, output):  # by name the capture's own
        torch._dynamo.graph_break()
        if sink is not None:
            largest.copy_(output.detach().abs().amax())

    def hidden(output, *, integer, tensor_readers=None, identify=False):
        return first(output + 0, integer=integer, tensor_readers=tensor_readers, identify=identify)

    for sink in (None, tq.MemorySink()):
        torch.manual_seed(42)
        model, batches = Split(), _batches()
        if fault == "another hook":  # break on both runs so only the extra hook work adds a graph
            model = Plain()
            model.model.norm.register_forward_hook(hook)
        elif fault == "other code in it":
            monkeypatch.setattr(capture_stats, "_first_tensor", hidden)
        elif fault == "twice":  # the second block gives FP64, in every run
            model.model.layers[1].register_forward_hook(lambda module, args, output: output.double())
            model.model.norm.register_forward_pre_hook(lambda module, args: (args[0].float(),))
        else:
            batches[3] = batches[3][:, :6]
        torch._dynamo.reset()
        runs.append(train(model, batches, sink=sink, backend="aot_eager"))
    off, on = runs
    more = [two - one for one, two in zip(off["compiles"], on["compiles"], strict=True)]
    assert [update for update, count in enumerate(more) if count] == ([0, 3] if fault == "later" else [0])
    assert more[0] == (2 if fault == "twice" else 1)
    if named is not None:
        assert len(on["hook_graphs"]) == named
    _refuses(check_parity, GRAPHS, off, off, on)


def test_liger_report_names_the_graph_of_the_hook(tmp_path, monkeypatch):
    """For a model that is compiled in parts, the report has the raw counts of all three trainings and, for the captured
    one, whose the one graph more is. Without that the same training is refused."""
    import _liger_run

    found, real = {}, _liger_run._trained
    monkeypatch.setattr(_liger_run, "_trained", lambda _, *rest: real(found, *rest))
    split = {"case": "layers", "mode": "inductor", "model": lambda child, model: Split()}
    _parity(monkeypatch, tmp_path, **split)
    off, again, on = (found[name] for name in ("off", "again", "on"))
    assert on["compiles"][0] - 1 == again["compiles"][0] == off["compiles"][0] > 1
    assert [len(run["hook_graphs"]) for run in (off, again, on)] == [0, 0, 1]
    _refuses(lambda: _parity(monkeypatch, tmp_path, **split, run=lambda child, run: {**run, "hook_graphs": []}), GRAPHS)


SUMMARIES = [("layers", BLOCKS[0]), ("layers", BLOCKS[1]), ("grad_norms", "lm_head.weight")]


def _actual(run):
    """What each record should say, worked out here by neither the driver nor the capture: the largest output of each
    block, from the weights the update began with, and the norm of the gradient that the head's weight was given."""
    torch.manual_seed(42)
    model, values = Plain(), []
    starts = [{name: p.detach().clone() for name, p in model.named_parameters()}, *run["weights"][:-1]]
    for ids, weights, gradients in zip(_batches(), starts, run["gradients"], strict=True):
        model.load_state_dict(weights)
        value = {"lm_head.weight": gradients["lm_head.weight"].double().pow(2).sum().sqrt().item()}
        with torch.no_grad():
            x = model.model.embed_tokens(ids)
            for name, block in zip(BLOCKS, model.model.layers, strict=True):
                x = block(x)
                value[name] = x.abs().max().item()
        values.append(value)
    return values


def _plant(records, field, name, factor):
    """Multiplies one value in each of these records, or takes it out when the factor is None."""
    for record in records:
        if factor is None:
            del record[field][name]
        elif field == "layers":
            record[field][name]["abs_max"] *= factor
        else:
            record[field][name] *= factor
    return records


def _wrong(field, name, factor):
    """A sink that is given one value wrong, in every record, as by a capture that reads it wrong. Nothing worked out
    from its records can tell."""
    class Wrong(tq.MemorySink):
        def write(self, records):
            super().write(_plant(copy.deepcopy(records), field, name, factor))

    return Wrong


@pytest.mark.parametrize("kind", [Plain, Bypassed])
@pytest.mark.parametrize("backend", [None, "aot_eager"])
def test_liger_records_are_held_to_the_values_that_were_there(kind, backend):
    """The capture's own values are the real ones, eager and compiled, and the parity refuses a record with another. A
    finite number above zero is not enough, and neither is a record without its layers because the run was compiled."""
    from _liger_run import check_parity, train

    def trained(sink=None):
        torch.manual_seed(42)
        torch._dynamo.reset()
        return train(kind(), _batches(), sink=sink, backend=backend)

    off, again, on = trained(), trained(), trained(tq.MemorySink())
    for record, values in zip(on["records"], _actual(on), strict=True):
        said = {name: record["layers"][name]["abs_max"] for name in BLOCKS}
        said["lm_head.weight"] = record["grad_norms"]["lm_head.weight"]
        assert said == pytest.approx(values, rel=1e-5, abs=1e-6)
    check_parity(off, again, on)

    for field, name in SUMMARIES:
        near = _plant(copy.deepcopy(on["records"]), field, name, 1 + 2e-6)  # as another order of FP32 sums may give
        check_parity(off, again, {**on, "records": near})
        for factor in (2, 0.5, 1.001, 0, None):
            for some in (slice(None), slice(0, 1), slice(5, 6)):
                bad = copy.deepcopy(on["records"])
                _plant(bad[some], field, name, factor)
                _refuses(check_parity, name, off, again, {**on, "records": bad})
        _refuses(check_parity, name, off, again, trained(_wrong(field, name, 2)()))
    stripped = [{**record, "layers": {}} for record in on["records"]]
    _refuses(check_parity, "model.layers", off, again, {**on, "records": stripped})
    check_parity(off, again, on)


CACHES = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
CHILD = ("import sys, _liger_run, test_liger_kernel\n"
         "test_liger_kernel._on_cpu(setattr, sys.argv[1], sys.argv[2])\n"
         "raise SystemExit(_liger_run.main(sys.argv[3:]))")


def _on_cpu(put, case, log, planted=lambda stage, value: value):
    """Gives the driver, by `put`, what its training needs a GPU and the packages for: the plain model, always from the
    same seed, its batches, a backend that builds no C++, and a list of what the device ran, which is made up. Each
    training adds to `log` the process it is in, its caches and the files they hold. `planted(stage, value)` may change
    the model, the batches and what the training gives."""
    import _liger_run

    real, kind = _liger_run.train, Plain if case == "layers" else Bypassed

    @contextmanager
    def patched(*_, **__):
        torch.manual_seed(42)
        yield planted("model", kind()), None, {}

    @contextmanager
    def compiler(mode):
        torch._dynamo.reset()
        yield None if mode == "eager" else "aot_eager"

    def train(model, batches, sink=None, backend=None, trace=None, **kwargs):
        caches = {name: os.environ.get(name) for name in CACHES}
        held = [str(file) for folder in caches.values() if folder for file in Path(folder).rglob("*") if file.is_file()]
        with open(log, "a") as file:
            print(json.dumps({"pid": os.getpid(), **caches, "held": held}), file=file)
        run = real(model, batches, sink, backend, **kwargs)
        launches = _update(case, "eager")["launches"]
        ran = [(update, *launch[:2]) for update in range(len(batches)) for launch in launches]
        return planted("run", {**run, "ran": ran})

    for name, stand_in in {"preflight": lambda *_, **__: [], "_patched": patched, "_compiler": compiler, "train": train,
                           "_batches": lambda *_: planted("batches", _batches())}.items():
        put(_liger_run, name, stand_in)


def _parity(monkeypatch, folder, case="layers", mode="eager", alone=False, **planted):
    """The driver's `_trained` on the CPU; gives what each training wrote to the log. The driver starts a child for each
    of its three trainings by `subprocess.run`, with its own file on the command line, as `_processes` does. Here that
    calls the driver's `main` in this process, with the child's arguments and environment and a PID that is made up;
    `alone` really starts it. `planted` has, by stage, a function of the child's number and the value there: its `pid`,
    whether it `starts`, its `model`, `batches` and `run`, and its exit `code`."""
    import _liger_run

    folder, start, started = Path(tempfile.mkdtemp(dir=folder)), subprocess.run, []
    log, out = folder / "log", folder / "out"
    out.mkdir()

    def change(stage, value):
        return planted[stage](len(started) - 1, value) if stage in planted else value

    def run(command, env=None, **kwargs):
        [at] = [at for at, part in enumerate(command) if Path(part).name == "_liger_run.py"]
        given, env = [str(part) for part in command[at + 1:]], dict(os.environ if env is None else env)
        started.append(given)
        if alone:
            env.update(PYTHONPATH=os.pathsep.join([str(TESTS.parent / "src"), str(TESTS)]), CUDA_VISIBLE_DEVICES="")
            return start([*command[:at], "-c", CHILD, case, str(log), *given], env=env, **kwargs)
        pid, code, said = change("pid", 2**22 + len(started)), 0, io.StringIO()
        with monkeypatch.context() as patch, mock.patch.dict(os.environ, env, clear=True), redirect_stdout(said):
            patch.setattr(os, "getpid", lambda: pid)
            patch.setattr(torch, "use_deterministic_algorithms", lambda *_, **__: None)
            if change("starts", True):
                code = _liger_run.main(given)
        return subprocess.CompletedProcess(command, change("code", code), said.getvalue(), "")

    with monkeypatch.context() as patch:
        _on_cpu(patch.setattr, case, log, change)
        patch.setattr(subprocess, "run", run)
        _liger_run._trained({}, case, mode, out)
    return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.mark.parametrize("case, mode, alone", [
    pytest.param("layers", "eager", True, id="real processes"),
    pytest.param("layers", "inductor", False, id="layers, compiled"),
    pytest.param("fused", "eager", False, id="fused"),
    pytest.param("fused", "inductor", False, id="fused, compiled"),
])
def test_liger_parity_trains_in_processes_of_their_own(case, mode, alone, tmp_path, monkeypatch):
    """The training without the capture, again without it, and with it: each in a new process, and with new caches of
    Inductor and Triton, so that none finds what another one compiled."""
    children = _parity(monkeypatch, tmp_path, case, mode, alone)
    assert len(children) == 3
    assert len({os.getpid(), *(child["pid"] for child in children)}) == 4
    for name in CACHES:
        assert all(child[name] for child in children) and len({child[name] for child in children}) == 3, name
    assert [child["held"] for child in children] == [[]] * 3


def _nudged(model):
    """One of the head's weights is the next number up."""
    with torch.no_grad():
        model.lm_head.weight[0, 0] = torch.nextafter(model.lm_head.weight[0, 0], torch.tensor(torch.inf))
    return model


@pytest.mark.parametrize("match, planted", [
    pytest.param("process", {"pid": lambda child, pid: 2**22 + child % 2}, id="two in one process"),
    pytest.param("process", {"pid": lambda child, pid: os.getpid() if child == 2 else pid}, id="one in the driver's"),
    *(pytest.param("process", {"code": lambda child, code, at=at: code or int(child == at)}, id=f"{at} failed")
      for at in range(3)),
    *(pytest.param("initial", {"model": lambda child, model, at=at: _nudged(model) if child == at else model},
                   id=f"other weights in {at}") for at in range(3)),
    *(pytest.param("inputs", {"batches": lambda child, ids, at=at: [*ids[:5], ids[5].flip(0)] if child == at else ids},
                   id=f"other inputs in {at}") for at in range(3)),
])
def test_liger_parity_refuses_children_that_are_not_alike_and_apart(match, planted, tmp_path, monkeypatch):
    """Each child makes the model and the batches itself, and tells which process it was and what it began with. One
    that fails proves nothing, whatever it has written by then."""
    _refuses(lambda: _parity(monkeypatch, tmp_path, **planted), match)
    _parity(monkeypatch, tmp_path)


@pytest.mark.parametrize("silent", range(3))
def test_liger_parity_refuses_a_child_that_tells_nothing(silent, tmp_path, monkeypatch):
    """It ends well, and there is nothing of its training. That of another child is not taken for it."""
    _parity(monkeypatch, tmp_path)
    with pytest.raises((AssertionError, OSError, ValueError, LookupError)):
        _parity(monkeypatch, tmp_path, starts=lambda child, starts: child != silent)


@pytest.mark.parametrize("case", ["layers", "fused"])
def test_liger_parity_wants_each_kernel_in_every_update_of_every_run(case, tmp_path, monkeypatch):
    """Training that fell back to PyTorch's own code, in one update of one run, says nothing of Liger's there. The
    backward of the fused loss is PyTorch's own, which is no fault."""
    paths, phases = (list(LAYERS), PHASES[:2]) if case == "layers" else ([FUSED], PHASES[:1])
    _parity(monkeypatch, tmp_path, case)

    def refuses(match, child, keep):
        def ran(at, run):
            return {**run, "ran": keep(run["ran"])} if at == child else run

        _refuses(lambda: _parity(monkeypatch, tmp_path, case, run=ran), match)

    for path in paths:
        for phase in phases:
            for child, update in enumerate((0, 3, 5)):
                refuses(path, child, lambda ran, lost=(update, phase, path): [entry for entry in ran if entry != lost])
    for child in range(3):
        refuses("|".join(paths), child, lambda ran: [entry for entry in ran if entry[0] == 0])  # the first update alone
        refuses("device", child, lambda ran: None)
    _parity(monkeypatch, tmp_path, case)


PLACES = ((0,), (3,), (5,), range(6))  # one record alone, at the start, inside and at the end, and all of them


@MODES
@pytest.mark.parametrize("case, places, changes", [
    pytest.param("layers", PLACES, [lambda record: record["layers"].pop("lm_head")], id="called, and no value"),
    pytest.param("layers", PLACES, [lambda record, factor=factor: _plant([record], "layers", "lm_head", factor)
                                    for factor in (2, 1.001, 0)], id="called, and another value"),
    pytest.param("fused", PLACES, [lambda record: record["layers"].update(lm_head=dict(record["layers"][BLOCKS[1]]))],
                 id="bypassed, and a value"),
    pytest.param("fused", PLACES[:1], [lambda record: record.pop("layers_named")], id="bypassed, and not named"),
    pytest.param("fused", PLACES, [lambda record: record.update(layers_not_read={"lm_head": "its hook raised"})],
                 id="bypassed, and another reason"),
])
def test_liger_parity_holds_the_head_to_what_the_training_did(case, places, changes, mode, tmp_path, monkeypatch):
    """The records of the captured training say of the head what its own forwards did, eager and compiled, with no probe
    to call it. Where they called it, each record has the largest of that update's logits. Where the loss went past it,
    no record has a value for it, and the evidence names it alone, with the reason and partial coverage. The three
    trainings are real. Only the records are changed, and the driver's step then reads the same three again."""
    import _liger_run

    runs = []

    def keep(child, run):
        runs.append(run)
        return run

    def again(records):
        told = iter([*runs[:2], {**runs[2], "records": records}])
        with monkeypatch.context() as patch:
            patch.setattr(_liger_run, "train", lambda *_, **__: next(told))
            _parity(monkeypatch, tmp_path, case, mode)

    _parity(monkeypatch, tmp_path, case, mode, run=keep)
    off, _, on = runs
    held = [record["layers"].get("lm_head", {}).get("abs_max") for record in on["records"]]
    if case == "layers":  # what the capture itself recorded, held to the logits of the training without it
        assert held == pytest.approx([float(logits.abs().max()) for logits in off["logits"]], rel=1e-5)
    else:
        assert held == off["logits"] == [None] * 6
    again(on["records"])
    for change in changes:
        for some in places:
            bad = copy.deepcopy(on["records"])
            for at in some:
                change(bad[at])
            _refuses(again, "^(lm_head|layers|reason): ", bad)
    again(on["records"])


@pytest.mark.parametrize("case", ["layers", "fused"])
@pytest.mark.parametrize("field, name", SUMMARIES)
def test_liger_heads_refuse_a_value_that_every_probe_has_wrong(field, name, case, tmp_path, monkeypatch):
    """The driver holds the records of its two probes against each other, and a capture that reads a value wrong does
    so in both."""
    import _liger_run

    def heads(factor):
        with monkeypatch.context() as patch:
            _on_cpu(patch.setattr, case, tmp_path / "log")
            patch.setattr(tq, "MemorySink", _wrong(field, name, factor))
            _liger_run._heads({}, case)

    heads(1)
    for factor in (2, 1.001, None):
        _refuses(heads, name, factor)
    heads(1)


def _trace():
    """The events of a profile of two updates, made up: the marks of its phases, and the rest. Liger's kernels run on
    stream 7, and so do the optimizer's, which are PyTorch's own: each phase has one kernel. The thread that trains, 1,
    puts a wait on stream 7 in the first backward, waits for stream 9 in the second forward, and in the last optimizer
    puts a wait on a stream that is not named. The one it puts on stream 9 there holds no training up, and thread 2 does
    not train."""
    marks = [{"cat": "user_annotation", "name": f"liger:{update}:{phase}", "tid": 1, "ts": 300 * update + 100 * at,
              "dur": 99} for update in range(2) for at, phase in enumerate(PHASES)]
    # Neither is a second mark: what PyTorch's optimizer says of its step, and the device's side of a mark.
    rest = [{**marks[2], "name": "Optimizer.step#AdamW.step"}, {**marks[0], "cat": "gpu_user_annotation", "tid": 7}]
    for at, thread, name, stream in [
        (10, 1, "cudaLaunchKernel", 7), (110, 1, "cudaLaunchKernel", 7), (120, 1, "cudaStreamWaitEvent", 7),
        (210, 1, "cudaLaunchKernel", 7), (310, 1, "cudaLaunchKernel", 7), (320, 1, "cudaStreamSynchronize", 9),
        (410, 1, "cudaLaunchKernel", 7), (505, 1, "cudaLaunchKernel", 7), (510, 1, "cudaStreamWaitEvent", None),
        (520, 1, "cudaStreamWaitEvent", 9), (530, 2, "cudaEventSynchronize", None),
    ]:
        rest.append({"cat": "cuda_runtime", "name": name, "tid": thread, "ts": at, "args": {"correlation": at}})
        if stream is not None:
            kernel = "_triton_rope" if at % 300 < 200 else "adamw"
            cat, what = ("kernel", kernel) if name == "cudaLaunchKernel" else ("cuda_sync", "wait")
            rest.append({"cat": cat, "name": what, "args": {"correlation": at, "stream": stream}})
    return marks, rest


def _waits(monkeypatch, folder, marks, rest):
    """The waits `train` gives for each phase of two updates, and those elsewhere, when its trace holds these events."""
    import _liger_run

    written = json.dumps({"traceEvents": [*marks, *rest]})
    profile = SimpleNamespace(export_chrome_trace=lambda path: Path(path).write_text(written))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(_liger_run, "_profile", lambda: nullcontext(profile))
    run = _liger_run.train(Plain(), _batches()[:2], trace=folder / "trace.json")
    return [[phases[phase]["waits"] for phase in PHASES] for phases in run["phases"]], run["elsewhere"]


@pytest.mark.parametrize("gone", ["calls and device", "device alone"])
def test_liger_waits_are_unknown_where_the_trace_has_no_work_on_the_device(gone, tmp_path, monkeypatch):
    """Every phase is marked, and the trace has lost what the device did in the second update, or in one phase, with or
    without the calls that launched it. A kernel in another phase does not make these complete: their waits are not
    known, which is no zero. What it tells of the others is still right, or not known either."""
    marks, rest = _trace()
    whole = [0, 1, 0, 1, 0, 1]
    assert list(chain(*_waits(monkeypatch, tmp_path, marks, rest)[0])) == whole
    for first, last in [(3, 6), *((at, at + 1) for at in range(6))]:
        lost = range(100 * first, 100 * last)
        left = [event for event in rest if event.get("args", {}).get("correlation") not in lost
                or (gone == "device alone" and event["cat"] == "cuda_runtime")]
        waits, _ = _waits(monkeypatch, tmp_path, marks, left)
        for at, (found, right) in enumerate(zip(chain(*waits), whole, strict=True)):
            known = [None] if first <= at < last else [None, right]
            assert found in known, f"phases {first} to {last - 1} lost: phase {at} has {found} waits"


@pytest.mark.parametrize("fault", ["one missing", "one twice", "no second update"])
def test_liger_waits_are_known_only_when_each_phase_is_marked_once(fault, tmp_path, monkeypatch):
    """`train` places the waits by the marks in its trace, and a marked phase without one has zero. When a mark is
    missing or is there twice, a wait may be in no phase: then the waits are not known, which is no zero."""
    marks, rest = _trace()

    def told(marks):
        return _waits(monkeypatch, tmp_path, marks, rest)

    assert told(marks) == ([[0, 1, 0], [1, 0, 1]], 1)
    bad = {"one missing": [marks[:at] + marks[at + 1:] for at in range(6)],
           "one twice": [[*marks, {**mark, "ts": 600}] for mark in marks],
           "no second update": [marks[:3]]}
    for left in bad[fault]:
        waits, _ = told(left)
        assert waits == [[None] * 3] * 2


@pytest.mark.parametrize("lost", [120, 320, 520])
def test_liger_waits_are_unknown_where_one_of_them_has_lost_its_call(lost, tmp_path, monkeypatch):
    """The trace still has the device's side of a wait, and no call of its correlation. Nothing tells then in which
    phase it was, on which thread, or whether the host waited: it may be one more in any phase, so none is known."""
    marks, rest = _trace()
    whole = [[0, 1, 0], [1, 0, 1]], 1
    assert _waits(monkeypatch, tmp_path, marks, rest) == whole
    [call] = [event for event in rest if event["cat"] == "cuda_runtime" and event["args"]["correlation"] == lost]
    waits, elsewhere = _waits(monkeypatch, tmp_path, marks, [event for event in rest if event is not call])
    assert waits == [[None] * 3] * 2 and elsewhere in (None, 1)
    assert _waits(monkeypatch, tmp_path, marks, rest) == whole


@pytest.mark.parametrize("lost, unknown", [
    pytest.param((10, 110, 310, 410), (1, 5), id="every kernel"),
    pytest.param((410,), (5,), id="one kernel"),
])
def test_liger_waits_are_unknown_where_a_kernel_has_lost_its_stream(lost, unknown, tmp_path, monkeypatch):
    """A wait put on a stream holds no training up when none of Liger's kernels runs there. While the stream of one of
    them is not known, neither is that: the wait is not elsewhere, and its phase has no number, least of all zero. What
    the trace tells of the other phases is still right, or not known either."""
    marks, rest = _trace()
    whole = [[0, 1, 0], [1, 0, 1]], 1
    assert _waits(monkeypatch, tmp_path, marks, rest) == whole
    bad = copy.deepcopy(rest)
    gone = [event["args"].pop("stream") for event in bad
            if event["name"] == "_triton_rope" and event["args"]["correlation"] in lost]
    assert gone == [7] * len(lost)
    waits, elsewhere = _waits(monkeypatch, tmp_path, marks, bad)
    for at, (found, right) in enumerate(zip(chain(*waits), chain(*whole[0]), strict=True)):
        assert found in ([None] if at in unknown else [None, right]), f"phase {at} has {found} waits, not {right}"
    assert elsewhere is None
    assert _waits(monkeypatch, tmp_path, marks, rest) == whole


@pytest.mark.parametrize("setup", ["optimizer", "compile", "profile", "profile entered"])
def test_liger_failed_setup_closes_the_session(setup, tmp_path, monkeypatch):
    """What `train` sets up once the capture has started may raise. The session is then closed, and the same model trains
    with a new capture as one that never failed. A closed session leaves its forward hooks for the next one, which puts
    no others on; one that was left open keeps them, and the next capture would add a second set."""
    import _liger_run

    def fresh():
        torch.manual_seed(42)
        return Plain()

    model, sink, opened, init = fresh(), tq.MemorySink(), [], tq.init
    before = _hooks(model)

    def opens(*args, **kwargs):
        opened.append(init(*args, **kwargs))
        assert _hooks(model) != before
        return opened[-1]

    def fails(*args, **kwargs):
        raise RuntimeError("planted")

    class Profile:
        __enter__ = fails

        def __exit__(self, *error):
            pass

    where = {"optimizer": (torch.optim, "AdamW", fails), "compile": (torch, "compile", fails),
             "profile": (_liger_run, "_profile", fails), "profile entered": (_liger_run, "_profile", Profile)}
    with monkeypatch.context() as patch:
        patch.setattr(tq, "init", opens)
        patch.setattr(*where[setup])
        with pytest.raises(RuntimeError, match="planted"):
            _liger_run.train(model, _batches(), sink, backend="eager", trace=tmp_path / "trace.json")
    [session] = opened
    try:
        assert session.closed
    finally:
        session.close()

    kept, held = _hooks(model), list(sink.records)
    off, again = (_liger_run.train(fresh(), _batches()) for _ in range(2))
    on = _liger_run.train(model, _batches(), tq.MemorySink())
    _liger_run.check_parity(off, again, on)
    assert _hooks(model) == kept and sink.records == held


@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
def test_liger_train_takes_off_the_hooks_of_its_capture_alone(fails):
    """Others may put hooks on the model before `train` and while it runs. When it ends, or raises, theirs are still on
    and are called, and none of the capture's is left."""
    from _liger_run import train

    model, called, others = Plain(), [], []
    model.lm_head.register_forward_hook(lambda *_: called.append("earlier"))
    before = _hooks(model)

    def watch(update, phase, output):
        if (update, phase) == (0, "backward"):
            assert _hooks(model) != before  # the capture's are on
            others.append(model.lm_head.register_forward_pre_hook(lambda *_: called.append("pre")))
            others.append(model.lm_head.register_forward_hook(lambda *_: called.append("post")))
        if fails and (update, phase) == (1, "optimizer"):
            raise RuntimeError("planted")

    with pytest.raises(RuntimeError, match="planted") if fails else nullcontext():
        train(model, _batches()[:2], tq.MemorySink(), probe=lambda model: model(input_ids=PROBE), watch=watch)
    called.clear()
    model(input_ids=PROBE)
    assert called == ["pre", "earlier", "post"]
    for handle in others:
        handle.remove()
    assert _hooks(model) == before


@pytest.mark.parametrize("fault", [7, 9, 12, "second hook"])
def test_liger_failed_replay_leaves_the_trained_model_as_it_was(fault, monkeypatch):
    """When its six updates are over, `train` puts the weights each began with back on the same model and runs the
    forward again, for the maxima. One of these forwards may raise, the seventh being the first, and so may the second
    block when its hook is put on. The model still has the weights the training ended with, and only the hooks that
    were there before."""
    from _liger_run import train

    def planted(*args, **kwargs):
        raise RuntimeError("planted")

    def fresh(change):
        torch.manual_seed(42)
        return Altered(change)

    ended = train(fresh(lambda output: output), _batches())["weights"][-1]  # without a capture nothing runs again

    def check(fault=None):
        forwards, sink = [], tq.MemorySink()

        def change(output):
            forwards.append(None)
            return planted() if len(forwards) == fault else output

        def watch(update, phase, output):  # the capture's hooks are on since `tq.init`: the next are the replay's
            if (fault, update, phase) == ("second hook", 5, "optimizer"):
                monkeypatch.setattr(model.model.layers[1], "register_forward_hook", planted)

        model = fresh(change)
        model.model.layers[0].register_forward_hook(lambda *_: None)  # someone else's
        before = _hooks(model)
        with pytest.raises(RuntimeError, match="planted") if fault else nullcontext():
            train(model, _batches(), sink, watch=watch)
        assert len(sink.records) == 6 and len(forwards) == {None: 12, "second hook": 6}.get(fault, fault)
        assert _hooks(model) == before
        assert [name for name, p in model.named_parameters() if not torch.equal(p, ended[name])] == []

    check()
    check(fault)
    check()


# Which kernel ran, and not only whose it is: the driver must refuse a kernel of the right path in the wrong phase, or
# in the place of one that does another job. The launches are made up, and go through the driver's own reading of
# Triton's hook and of the trace.

# What Liger 0.8.5 launches in one update of the driver's model. RoPE has one kernel for both phases. The backward of
# the fused loss launches `element_mul_kernel` only for a gradient other than 1, and the driver's loss gives it 1.
KERNELS = {
    "layers": {"forward": ["_triton_rope"] * 2 + ["_rms_norm_forward_kernel"] * 5 + ["_swiglu_forward_kernel"] * 2,
               "backward": ["_triton_rope"] * 2 + ["_rms_norm_backward_kernel"] * 5 + ["_swiglu_backward_kernel"] * 2},
    "fused": {"forward": ["liger_cross_entropy_kernel"] * 16, "backward": []},
}
# The driver looks at whose file launches a kernel, and by its name this is one of Liger's.
LAUNCH = compile("hook(name)", os.path.join(os.sep, "liger_kernel", "ops", "stand_in.py"), "exec")


def _check(monkeypatch, case, told, ran):
    """The driver's check of an update in which Triton's hook told of the kernels `told` and the device ran `ran`, each
    by phase. Both are read by `_dispatch`, with stand-ins for the model and the loop. The rest of it is good."""
    import _liger_run

    runtime = SimpleNamespace(launch_enter_hook=Chain())

    def train(*_, watch, **__):
        events = []
        for update in range(2):
            for phase in ("forward", "backward"):
                watch(update, phase, Output(torch.zeros(()), None))
                for name in told[phase]:
                    exec(LAUNCH, {"hook": runtime.launch_enter_hook, "name": name})
                start = 100 * len(events)
                events.append({"cat": "user_annotation", "name": f"liger:{update}:{phase}", "tid": 1, "ts": start,
                               "dur": 99})
                for at, name in enumerate(ran[phase], start + 1):
                    args = {"correlation": at, "stream": 7}
                    events += [{"cat": "cuda_driver", "name": "cuLaunchKernelEx", "tid": 1, "ts": at, "args": args},
                               {"cat": "kernel", "name": name, "args": args}]
        return {"ran": _liger_run._timeline(events)["ran"], "logits": [None] * 2, "weights": [{}] * 2,
                "gradients": [{}] * 2}

    stand_ins = {"train": train, "_functions": dict, "_library": dict, "bindings": lambda *_: {},
                 "_batches": lambda *_: [], "_patched": lambda *_: nullcontext((Plain(), None, {})),
                 "_entered": lambda *_: nullcontext([])}
    for name, stand_in in stand_ins.items():
        monkeypatch.setattr(_liger_run, name, stand_in)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(knobs=SimpleNamespace(runtime=runtime)))
    found = _liger_run._dispatch(case, "eager", None)
    _liger_run.check_dispatch({**_update(case, "eager"), "launches": found["launches"], "timeline": found["timeline"]})


@pytest.mark.parametrize("path, phase, kernel, other", [
    ("swiglu", "backward", "_swiglu_backward_kernel", "_swiglu_forward_kernel"),
    ("swiglu", "forward", "_swiglu_forward_kernel", "_swiglu_backward_kernel"),
    ("rms_norm", "backward", "_rms_norm_backward_kernel", "_rms_norm_forward_kernel"),
    ("rms_norm", "forward", "_rms_norm_forward_kernel", "_rms_norm_backward_kernel"),
    (FUSED, "forward", "liger_cross_entropy_kernel", "element_mul_kernel"),
])
def test_liger_refuses_another_kernel_of_the_same_path(monkeypatch, path, phase, kernel, other):
    case = "fused" if path == FUSED else "layers"
    good = KERNELS[case]
    bad = {**good, phase: [*good[phase], other]}
    bad[phase].remove(kernel)  # so each phase has as many launches of the path as before
    _check(monkeypatch, case, good, good)
    for told, ran in ((bad, good), (good, bad), (bad, bad)):  # either evidence is enough to refuse it
        _refuses(_check, f"{path}|{other}", monkeypatch, case, told, ran)
    _check(monkeypatch, case, good, good)


def test_liger_driver_does_not_start_without_its_checks(tmp_path):
    """They are asserts, which `python -O` leaves out: every step would pass."""
    command = [sys.executable, "-O", "-B", str(TESTS / "_liger_run.py"), "--cpu", "--out", "out"]
    env = dict(os.environ, PYTHONPATH=str(TESTS.parent / "src"), CUDA_VISIBLE_DEVICES="")
    done = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    said = done.stdout + done.stderr
    assert done.returncode == 2 and "-O" in said, said  # and not only for a package that is missing
    assert not (tmp_path / "out").exists(), said  # no step began
