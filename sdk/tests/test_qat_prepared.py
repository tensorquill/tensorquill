"""Training a model prepared for quantization-aware training, with fake quantization active, on the CPU.

What is held: in every completed update each weight of a prepared linear layer goes through its weight quantizer,
whose output was made by the rounding operation of the fake quantization, and the weight gets a finite nonzero
gradient and moves; fake quantization disabled after preparation fails that proof while the model still trains, also
when only the first layer's weight quantizer is disabled, which a walk from the loss alone would miss; observing the
quantizers changes nothing training computes; two fresh processes started from one saved preparation and calibration
state, capture off in one and on in the other, end equal in everything compared; capture's default selection reads
the prepared layers, keeps a list of blocks as blocks, and reads a prepared linear layer even with a learned scale;
compiled, capture off and on trace alike with the default selection; an update interrupted by an error, under
`python -W error`, reaches the caller unchanged, and capture closes its file as raised and leaves no thread; the
driver names what is wrong with one run and every difference between two.

`StandInQuantizedLinear` (in `_qat_run`) stands in for TorchAO's `FakeQuantizedLinear`: a linear layer whose input and
weight go through fake quantizers that round with a straight-through autograd function. The `torchao` cases prepare
the model with TorchAO's own `quantize_` and `QATConfig` where TorchAO can be imported, and skip elsewhere.
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
import _qat_run as qr
from _qat_run import (STAND_IN, Net, Quantizers, _RoundStraightThrough, differences, make_optimizer, state, train,
                      verdict)

STEPS = qr.STEPS
TESTS = Path(__file__).resolve().parent
SRC = str(TESTS.parent / "src")


def _env():
    """The environment of a child process: this tree's source first, as pytest's own import path has it."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (SRC, os.environ.get("PYTHONPATH")) if p)}
    env.pop("PYTHONWARNINGS", None)
    return env


def _torchao_qat():
    """TorchAO's preparation, or a skip that names the module that cannot be imported."""
    pytest.importorskip("torchao.quantization.qat",
                        reason="TorchAO's QAT module (torchao.quantization.qat) cannot be imported")
    pytest.importorskip("torchao.prototype.qat", reason="TorchAO's prototype QAT module (torchao.prototype.qat), "
                                                        "which QATConfig imports to prepare a model, cannot be imported")
    return qr.torchao_qat()


@pytest.fixture(params=["stand-in", "torchao"])
def qat(request):
    return STAND_IN if request.param == "stand-in" else _torchao_qat()


def _prepared(qat, row="dynamic", model=None):
    torch.manual_seed(0)
    model = qat.prepare(Net() if model is None else model, row)
    if row == "range":
        qat.calibrate(model, qr.calibration_batch())
    return model


def test_every_update_rounds_each_weight_through_its_quantizer_and_moves_it(qat):
    model = _prepared(qat)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    run = train(model, Quantizers(model, qat.rounding), steps=STEPS)
    assert verdict(run) == []
    for proof in run["proofs"]:
        assert proof == {"fc1.weight": "rounded", "fc2.weight": "rounded", "fc1.input": "changed",
                         "fc2.input": "rounded"}
    for update in run["grads"]:
        for name in ("fc1.weight", "fc2.weight"):
            assert torch.isfinite(update[name]).all() and update[name].abs().sum() > 0
    assert all(not torch.equal(p, start[n]) for n, p in model.named_parameters())
    assert len(run["losses"]) == STEPS and all(math.isfinite(v) for v in run["losses"])


def test_fake_quantization_disabled_after_preparation_fails_the_proof_while_the_model_trains(qat):
    model = _prepared(qat)
    qat.disable(model)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    run = train(model, Quantizers(model, qat.rounding), steps=STEPS)
    assert run["proofs"][0] == {"fc1.weight": "passed through", "fc2.weight": "passed through",
                                "fc1.input": "passed through", "fc2.input": "passed through"}
    assert verdict(run) == [f"update {s}: {n} passed through its quantizer unchanged" for s in range(STEPS)
                            for n in ("fc1.input", "fc1.weight", "fc2.input", "fc2.weight")]
    assert len(run["losses"]) == STEPS and all(math.isfinite(v) for v in run["losses"])
    assert all(not torch.equal(p, start[n]) for n, p in model.named_parameters())


def _walk_from_the_loss_rounds(loss, param, rounding):
    """Whether every path from the loss to `param` passes through `rounding`: the check a walk from the loss gives."""
    seen, stack = set(), [loss.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen or getattr(node, "_forward_cls", None) is rounding:
            continue
        seen.add(node)
        if getattr(node, "variable", None) is param:
            return False
        stack.extend(n for n, _ in node.next_functions)
    return True


def test_a_first_weight_quantizer_disabled_alone_is_named_where_a_walk_from_the_loss_sees_rounding(qat):
    model = _prepared(qat)
    model.fc1.weight_fake_quantizer.enabled = False
    quantizers = Quantizers(model, qat.rounding)
    quantizers.begin()
    x, y = qr.batches(1)[0]
    loss = nn.functional.cross_entropy(model(x), y)
    proof = quantizers.end()
    assert _walk_from_the_loss_rounds(loss, model.fc1.weight, qat.rounding)
    assert proof["fc1.weight"] == "passed through" and proof["fc2.input"] == "rounded"
    run = train(model, Quantizers(model, qat.rounding), steps=1)
    assert verdict(run) == ["update 0: fc1.weight passed through its quantizer unchanged"]


def test_observing_the_quantizers_changes_nothing_training_computes(qat):
    base = _prepared(qat)
    ends = {}
    for observed in (False, True):
        model = copy.deepcopy(base)
        run = train(model, Quantizers(model, qat.rounding) if observed else None, steps=STEPS)
        ends[observed] = state(model, run["optimizer"], run)
        del ends[observed]["proofs"]
    assert differences(ends[False], ends[True]) == []


@pytest.mark.parametrize("row", ["dynamic", "range"])
def test_capture_off_and_on_from_one_prepared_state_end_alike(tmp_path, qat, row):
    base = _prepared(qat, row)
    layers = ["fc1", "fc2"] if row == "range" else None
    ends = {}
    for mode in ("off", "on"):
        model = copy.deepcopy(base)
        session = None
        if mode == "on":
            session = tensorquill.init(model, run_id="qat", capture="full", every=1, weights=1, layers=layers,
                                       sink=tensorquill.JsonlSink(tmp_path / "on.jsonl"))
        run = train(model, Quantizers(model, qat.rounding), session=session, steps=STEPS)
        if session is not None:
            session.close()
        assert verdict(run) == []
        ends[mode] = state(model, run["optimizer"], run)
    assert differences(ends["off"], ends["on"]) == []
    records = tensorquill.load_records(tmp_path / "on.jsonl")
    assert [r["step"] for r in records] == list(range(STEPS))
    assert all(set(r["layers"]) == {"fc1", "fc2"} for r in records)
    assert [r["training_loss"]["value"] for r in records] == ends["on"]["losses"]


def test_full_capture_with_the_default_selection_reads_the_prepared_layers(tmp_path, qat):
    from tensorquill import evidence

    model = _prepared(qat)
    session = tensorquill.init(model, run_id="default", capture="full", every=1, weights=1,
                               sink=tensorquill.JsonlSink(tmp_path / "d.jsonl"))
    train(model, Quantizers(model, qat.rounding), session=session, steps=STEPS)
    session.close()
    assert session.layer_names == ["fc1", "fc2"]
    assert all(set(r["layers"]) == {"fc1", "fc2"} for r in tensorquill.load_records(tmp_path / "d.jsonl"))
    checks = evidence.build_evidence(str(tmp_path / "d.jsonl"))["kind_checks"]
    assert [checks[k]["value"] for k in ("activation_spike", "dead_activations", "activation_drift")] == [
        "checked"] * 3


def test_only_the_registered_prepared_type_owns_its_learned_quantizers(monkeypatch):
    from types import ModuleType

    model = _prepared(STAND_IN, "range")
    api = ModuleType("torchao.quantization.qat")
    monkeypatch.setitem(sys.modules, api.__name__, api)
    with tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None) as session:
        assert session.layer_names == ["fc1.weight_fake_quantizer", "fc2.weight_fake_quantizer"]
    api.FakeQuantizedLinear = type(model.fc1)
    for layers in (None, "all"):
        with tensorquill.init(copy.deepcopy(model), sink=tensorquill.MemorySink(), layers=layers,
                              every=1, heartbeat_seconds=None) as session:
            assert session.layer_names == ["fc1", "fc2"]
    with tensorquill.init(copy.deepcopy(model.fc1), sink=tensorquill.MemorySink(), heartbeat_seconds=None) as session:
        assert session.layer_names == [type(model.fc1).__name__]
    for layers in (["fc1.weight_fake_quantizer"], lambda name, _: name == "fc1.weight_fake_quantizer"):
        with tensorquill.init(copy.deepcopy(model), sink=tensorquill.MemorySink(), layers=layers,
                              heartbeat_seconds=None) as session:
            assert session.layer_names == ["fc1.weight_fake_quantizer"]


@pytest.mark.parametrize("qat", ["torchao"], indirect=True)
def test_range_learning_records_the_prepared_outputs_by_default_and_by_name(tmp_path, qat):
    model = _prepared(qat, "range")
    rows = []
    for layers in (None, "all", ["fc1", "fc2"]):
        copy_of_model = copy.deepcopy(model)
        sink = tensorquill.MemorySink()
        with tensorquill.init(copy_of_model, sink=sink, layers=layers, auto_step=False, every=1,
                              heartbeat_seconds=None) as session:
            out = copy_of_model(qr.calibration_batch())
            session.step()
        rows.append(sink.records[0]["layers"])
        assert list(rows[-1]) == ["fc1", "fc2"]
        assert rows[-1]["fc2"]["abs_max"] == out.detach().abs().max().item()
    assert rows[0] == rows[1] == rows[2]
    seen = _compiled_off_and_on(model, tmp_path, "range")
    assert seen["off"]["losses"] == seen["on"]["losses"]
    assert seen["off"]["graph_breaks"] == seen["on"]["graph_breaks"]
    assert seen["off"]["model_graphs"] == seen["on"]["model_graphs"]
    assert seen["on"]["hooks_changed"] == []
    assert qr.graph_problems(seen["off"], seen["on"]) + qr.compiled_again(seen["on"]) == []
    assert (seen["on"]["records"], seen["on"]["records_without_layers"]) == (STEPS, [])


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(64, 64), nn.Linear(64, 64)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class _Stack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block() for _ in range(2)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_a_prepared_model_with_a_list_of_blocks_keeps_its_blocks_by_default(qat):
    names = {}
    for prepared in (False, True):
        model = _Stack()
        if prepared:
            for block in model.blocks:
                qat.prepare(block, "dynamic")
        session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None)
        session.close()
        names[prepared] = session.layer_names
    assert names[True] == names[False] == ["blocks.0", "blocks.1"]


def _compiled_off_and_on(base, tmp_path, name):
    seen = {}
    for mode in ("off", "on"):
        model = copy.deepcopy(base)
        session = None
        if mode == "on":
            session = tensorquill.init(model, run_id="compiled", capture="full", every=1, weights=1,
                                       sink=tensorquill.JsonlSink(tmp_path / f"{name}.jsonl"))
        seen[mode] = qr.compiled_pass(model, session, backend="aot_eager", device="cpu")
    seen["on"].update(qr.layer_records(tmp_path / f"{name}.jsonl", {"fc1", "fc2"}))
    return seen


def test_compiled_with_the_default_selection_capture_off_and_on_trace_alike(tmp_path, qat):
    seen = _compiled_off_and_on(_prepared(qat), tmp_path, "c")
    assert seen["off"]["losses"] == seen["on"]["losses"]
    for mode in ("off", "on"):
        assert (seen[mode]["graph_breaks"], seen[mode]["capture_graphs"], seen[mode]["hooks_changed"]) == ({}, [], [])
        assert len(seen[mode]["model_graphs"]) == 1
    assert seen["off"]["model_graphs"] == seen["on"]["model_graphs"]
    assert qr.graph_problems(seen["off"], seen["on"]) + qr.compiled_again(seen["on"]) == []
    assert (seen["on"]["records"], seen["on"]["records_without_layers"]) == (STEPS, [])


class _BreakingLinear(qr.StandInQuantizedLinear):
    """A prepared layer whose forward breaks the graph between its two quantizers, by itself."""

    def forward(self, x):
        x = self.activation_fake_quantizer(x)
        torch._dynamo.graph_break()
        return torch.nn.functional.linear(x, self.weight_fake_quantizer(self.weight), self.bias)


def test_prepared_layers_of_different_widths_keep_the_models_graphs(monkeypatch, tmp_path):
    from types import ModuleType

    api = ModuleType("torchao.quantization.qat")
    monkeypatch.setitem(sys.modules, api.__name__, api)
    for layer in (qr.StandInQuantizedLinear, _BreakingLinear):
        torch.manual_seed(0)
        model = Net()
        api.FakeQuantizedLinear = layer
        model.fc1 = layer(model.fc1, learned=True)
        model.fc2 = layer(model.fc2, learned=True)
        STAND_IN.calibrate(model, qr.calibration_batch())
        seen = _compiled_off_and_on(model, tmp_path, layer.__name__)
        off, on = seen["off"], seen["on"]
        assert bool(off["graph_breaks"]) == (layer is _BreakingLinear)
        assert off["graph_breaks"] == on["graph_breaks"]
        assert off["model_graphs"] == on["model_graphs"]
        assert off["losses"] == on["losses"]
        assert on["hooks_changed"] == []
        assert qr.graph_problems(off, on) + qr.compiled_again(on) == []
        assert on["capture_graphs"] == []
        assert (on["records"], on["records_without_layers"]) == (STEPS, [])


def test_a_model_that_breaks_by_itself_compiles_alike_with_capture_off_and_on(tmp_path):
    torch.manual_seed(0)
    base = STAND_IN.prepare(Net(), "dynamic")
    base.fc1 = _BreakingLinear(base.fc1, learned=False)
    seen = _compiled_off_and_on(base, tmp_path, "b")
    assert seen["off"]["losses"] == seen["on"]["losses"]
    assert seen["off"]["graph_breaks"] == seen["on"]["graph_breaks"] != {}
    assert seen["off"]["model_graphs"] == seen["on"]["model_graphs"] and len(seen["off"]["model_graphs"]) > 1
    assert seen["off"]["capture_graphs"] == [] != seen["on"]["capture_graphs"]
    assert qr.graph_problems(seen["off"], seen["on"]) + qr.compiled_again(seen["on"]) == []
    assert (seen["on"]["records"], seen["on"]["records_without_layers"]) == (STEPS, [])


def test_a_compiled_parametrized_model_traces_alike_with_capture_off_and_on(tmp_path):
    from torch.nn.utils import parametrizations

    torch.manual_seed(0)
    base = Net()
    base.fc1 = parametrizations.weight_norm(base.fc1)
    base.fc2 = parametrizations.spectral_norm(base.fc2)
    seen = _compiled_off_and_on(base, tmp_path, "p")
    assert seen["off"]["losses"] == seen["on"]["losses"]
    assert seen["off"]["graph_breaks"] == seen["on"]["graph_breaks"]
    assert seen["off"]["model_graphs"] == seen["on"]["model_graphs"]
    assert qr.graph_problems(seen["off"], seen["on"]) + qr.compiled_again(seen["on"]) == []
    assert (seen["on"]["records"], seen["on"]["records_without_layers"]) == (STEPS, [])


def test_an_interrupted_update_reaches_the_caller_unchanged_and_leaves_the_same_state(tmp_path, qat):
    def interrupt(step, model):
        if step == 3:
            raise RuntimeError("interrupted at update 3")

    base = _prepared(qat)
    seen = {}
    for mode in ("off", "on"):
        model = copy.deepcopy(base)
        optimizer = make_optimizer(model)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                if mode == "off":
                    train(model, Quantizers(model, qat.rounding), steps=STEPS, optimizer=optimizer, before=interrupt)
                else:
                    with tensorquill.init(model, run_id="interrupted", capture="full", every=1, weights=1,
                                          sink=tensorquill.JsonlSink(tmp_path / "i.jsonl")) as session:
                        train(model, Quantizers(model, qat.rounding), session=session, steps=STEPS,
                              optimizer=optimizer, before=interrupt)
            except Exception as error:  # noqa: BLE001 the test compares whatever reaches the caller
                seen[mode] = (type(error), str(error), state(model, optimizer))
    assert seen["on"][:2] == seen["off"][:2] == (RuntimeError, "interrupted at update 3")
    assert differences(seen["off"][2], seen["on"][2]) == []
    assert max(r["step"] for r in tensorquill.load_records(tmp_path / "i.jsonl")) == 2
    end = json.loads((tmp_path / "i.end.json").read_text())
    assert (end["outcome"], end["exception"], end["last_step"]) == ("raised", "RuntimeError", 2)
    assert [t.name for t in threading.enumerate() if t.name.startswith("tensorquill")] == []


_INTERRUPTED = """
import json, sys, threading
sys.path.insert(0, sys.argv[1])
import tensorquill
import _qat_run as qr

def interrupt(step, model):
    if step == 3:
        raise RuntimeError("interrupted at update 3")

model = qr.STAND_IN.prepare(qr.Net(), "dynamic")
try:
    with tensorquill.init(model, run_id="interrupted", capture="full", every=1, weights=1,
                          sink=tensorquill.JsonlSink(sys.argv[2])) as session:
        qr.train(model, qr.Quantizers(model, qr.STAND_IN.rounding), session=session, steps=qr.STEPS, before=interrupt)
except RuntimeError as error:
    print(json.dumps({"type": type(error).__name__, "message": str(error),
                      "threads": [t.name for t in threading.enumerate() if t.name.startswith("tensorquill")]}))
"""


def test_an_interrupted_update_under_python_w_error_reaches_the_caller_and_capture_cleans_up(tmp_path):
    done = subprocess.run([sys.executable, "-B", "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c",
                           _INTERRUPTED, str(TESTS), str(tmp_path / "i.jsonl")], capture_output=True, text=True,
                          env=_env(), timeout=300)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {
        "type": "RuntimeError", "message": "interrupted at update 3", "threads": []}
    end = json.loads((tmp_path / "i.end.json").read_text())
    assert (end["outcome"], end["exception"], end["last_step"]) == ("raised", "RuntimeError", 2)


_MODE = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import _qat_run as qr
qat = qr.STAND_IN if sys.argv[4] == "stand-in" else qr.torchao_qat()
qr.run_mode(sys.argv[2], Path(sys.argv[3]), qat=qat, device="cpu", compile_backend="aot_eager", syncs=None)
"""


def _fresh(mode, out, kind):
    done = subprocess.run([sys.executable, "-B", "-c", _MODE, str(TESTS), mode, str(out), kind],
                          capture_output=True, text=True, env=_env(), timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads((out / "result.json").read_text())


def test_two_fresh_processes_from_one_saved_state_end_equal_with_capture_off_and_on(tmp_path, qat, capsys):
    kind = "stand-in" if qat is STAND_IN else "torchao"
    prepared = qr.run_mode("prepare", tmp_path / "p", qat=qat, device="cpu", compile_backend="aot_eager", syncs=None)
    assert qr.mode_verdict(prepared) == []
    off, on = _fresh("off", tmp_path / "p" / "off", kind), _fresh("on", tmp_path / "p" / "on", kind)
    assert qr.mode_verdict(off) == qr.mode_verdict(on) == []
    for row in qr.ROWS:
        assert off["rows"][row]["start"] == on["rows"][row]["start"] == prepared["digests"][row]
        assert off["rows"][row]["saved"] == on["rows"][row]["saved"] == prepared["digests"][row]
        assert on["rows"][row]["records"] == STEPS and on["rows"][row]["records_without_layers"] == []
        assert on["rows"][row]["compiled"]["graph_breaks"] == off["rows"][row]["compiled"]["graph_breaks"] == {}
        assert on["rows"][row]["compiled"]["model_graphs"] == off["rows"][row]["compiled"]["model_graphs"]
        assert len(on["rows"][row]["compiled"]["model_graphs"]) == 1 and on["rows"][row]["compiled"]["capture_graphs"] == []
        assert (on["rows"][row]["compiled"]["records"], on["rows"][row]["compiled"]["records_without_layers"]) == (STEPS, [])
    capsys.readouterr()
    assert qr.main(["--compare", str(tmp_path / "p" / "off"), str(tmp_path / "p" / "on")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"{row}.{name}: equal" for row in qr.ROWS for name in
                     ("start", *qr.COMPARED, "compiled.losses", "compiled.graph_breaks", "compiled.model_graphs",
                      "training_thread_syncs")]


def test_the_break_mode_shows_the_proof_refusing_every_quantizer_while_the_model_trains(tmp_path, qat):
    qr.run_mode("prepare", tmp_path / "p", qat=qat, device="cpu", compile_backend="aot_eager", syncs=None)
    result = qr.run_mode("break", tmp_path / "p" / "break", qat=qat, device="cpu", compile_backend="aot_eager",
                         syncs=None)
    assert qr.mode_verdict(result) == [] and not torch.are_deterministic_algorithms_enabled()
    for row in qr.ROWS:
        r = result["rows"][row]
        assert len(r["problems"]) == STEPS * 4 and r["not_moved"] == [] and all(map(math.isfinite, r["losses"]))
        assert r["records"] == STEPS and "compiled" not in r
    assert "on dynamic: update 0: fc1.input passed through its quantizer unchanged" in qr.mode_verdict(
        dict(result, mode="on"))


def test_the_on_mode_names_a_layer_statistic_the_capture_did_not_give(tmp_path, monkeypatch):
    from tensorquill import capture_stats

    qr.run_mode("prepare", tmp_path / "p", qat=STAND_IN, device="cpu", compile_backend="aot_eager", syncs=None)
    monkeypatch.setattr(capture_stats, "_holds_parameters_alone",
                        lambda m: not any(m.children()) and any(True for _ in m.parameters(recurse=False)))
    result = qr.run_mode("on", tmp_path / "p" / "on", qat=STAND_IN, device="cpu", compile_backend="aot_eager",
                         syncs=None)
    assert qr.mode_verdict(result) == [
        f"on dynamic: the compiled pass: {STEPS} records, without both layers at {list(range(STEPS))}",
        f"on dynamic: {STEPS} records, without both layers at {list(range(STEPS))}"]


@pytest.mark.parametrize("row", ["dynamic", "range"])
def test_a_row_loads_as_it_was_saved(tmp_path, qat, row):
    digests = qr.prepare_state(tmp_path / "prepared.pt", qat, "cpu")
    saved = torch.load(tmp_path / "prepared.pt", weights_only=True)
    model = qr.load_row(saved, row, qat, "cpu")
    assert qr.digest(model) == digests[row] == saved[row]["digest"]
    assert qr.digest(_prepared(qat, row)) == digests[row]
    learned = [n for n, _ in model.named_parameters() if "fake_quantizer" in n]
    assert learned == ([] if row == "dynamic" else ["fc1.weight_fake_quantizer.scale", "fc2.weight_fake_quantizer.scale"])


def test_the_digest_sees_a_value_a_switch_and_a_zero_point(qat):
    model = _prepared(qat, "range")
    first = qr.digest(model)
    with torch.no_grad():
        model.fc1.bias[0] += 1.0
    second = qr.digest(model)
    model.fc2.activation_fake_quantizer.enabled = False
    third = qr.digest(model)
    model.fc2.weight_fake_quantizer.zero_point = torch.ones(1)
    fourth = qr.digest(model)
    model.fc2.weight_fake_quantizer.zero_point = torch.ones(1, 1)
    fifth = qr.digest(model)
    model.fc2.activation_fake_quantizer.enabled = True
    model.fc1.activation_fake_quantizer.enabled = False
    assert len({first, second, third, fourth, fifth, qr.digest(model)}) == 6


def test_a_run_needs_the_prepared_state_a_new_folder_and_a_known_mode(tmp_path):
    with pytest.raises(FileNotFoundError, match="no prepared state at"):
        qr.run_mode("off", tmp_path / "off", qat=STAND_IN, device="cpu", compile_backend="aot_eager", syncs=None)
    qr.run_mode("prepare", tmp_path / "p", qat=STAND_IN, device="cpu", compile_backend="aot_eager", syncs=None)
    with pytest.raises(FileExistsError):
        qr.run_mode("prepare", tmp_path / "p", qat=STAND_IN, device="cpu", compile_backend="aot_eager", syncs=None)
    with pytest.raises(ValueError, match="unknown mode"):
        qr.run_mode("of", tmp_path / "p" / "of", qat=STAND_IN, device="cpu", compile_backend="aot_eager", syncs=None)


def _good(mode="on"):
    rows = {row: {"start": "d", "saved": "d", "losses": [1.0] * STEPS, "problems": [], "not_moved": [],
                  "records": STEPS, "records_without_layers": [],
                  "compiled": {"losses": [1.0] * STEPS, "hooks_changed": [], "capture_graphs": [], "records": STEPS,
                               "records_without_layers": []}} for row in qr.ROWS}
    return {"mode": mode, "deterministic": True, "rows": rows}


def _break_problems():
    return [f"update {s}: {n} passed through its quantizer unchanged" for s in range(STEPS)
            for n in ("fc1.input", "fc1.weight", "fc2.input", "fc2.weight")]


@pytest.mark.parametrize("change, problem", [
    (lambda r: r.update(deterministic=False), "on: deterministic algorithms were off"),
    (lambda r: r["rows"].pop("range"), "on: rows ['dynamic'], not ['dynamic', 'range']"),
    (lambda r: r["rows"]["dynamic"].update(start="e"), "on dynamic: the loaded state is not the saved one"),
    (lambda r: r["rows"]["dynamic"].update(losses=[1.0] * (STEPS - 1)), f"on dynamic: not {STEPS} finite losses"),
    (lambda r: r["rows"]["dynamic"].update(losses=[1.0] * (STEPS - 1) + [math.nan]),
     f"on dynamic: not {STEPS} finite losses"),
    (lambda r: r["rows"]["dynamic"]["compiled"].update(losses=[math.inf] * STEPS),
     f"on dynamic: the compiled pass has not {STEPS} finite losses"),
    (lambda r: r["rows"]["dynamic"]["compiled"].update(hooks_changed=[["fc1", "_forward_hooks", 3]]),
     "on dynamic: hooks changed after the first compiled call: [['fc1', '_forward_hooks', 3]]"),
    (lambda r: r["rows"]["dynamic"]["compiled"].pop("hooks_changed"),
     "on dynamic: hooks changed after the first compiled call: None"),
    (lambda r: r["rows"]["dynamic"].update(problems=["update 0: fc1.weight was changed without rounding"]),
     "on dynamic: update 0: fc1.weight was changed without rounding"),
    (lambda r: r["rows"]["dynamic"].update(not_moved=["fc1.bias"]), "on dynamic: did not move: fc1.bias"),
    (lambda r: r["rows"]["dynamic"].update(records=STEPS - 1),
     f"on dynamic: {STEPS - 1} records, without both layers at []"),
    (lambda r: r["rows"]["dynamic"].update(records_without_layers=[2]),
     f"on dynamic: {STEPS} records, without both layers at [2]"),
    (lambda r: r["rows"]["dynamic"]["compiled"].update(records_without_layers=[0, 1]),
     f"on dynamic: the compiled pass: {STEPS} records, without both layers at [0, 1]"),
    (lambda r: r["rows"]["dynamic"]["compiled"].update(records=0),
     "on dynamic: the compiled pass: 0 records, without both layers at []"),
    (lambda r: r["rows"]["dynamic"]["compiled"].update(capture_graphs=["capture_stats.py:hook"] * 2),
     "on dynamic: the compiled pass: capture's code was compiled more than once: capture_stats.py:hook"),
])
def test_the_mode_verdict_names_what_is_wrong_with_a_run(change, problem):
    assert qr.mode_verdict(_good()) == []
    result = _good()
    change(result)
    assert qr.mode_verdict(result) == [problem]


@pytest.mark.parametrize("change, problem", [
    (lambda r: r.update(problems=_break_problems()[1:]), "break dynamic: the proof did not refuse every quantizer on "
                                                          "every update"),
    (lambda r: r.update(problems=_break_problems() + ["update 0: the loss is not finite"]),
     "break dynamic: the proof did not refuse every quantizer on every update"),
    (lambda r: r.update(not_moved=["fc2.weight"]), "break dynamic: did not move: fc2.weight"),
])
def test_the_mode_verdict_names_what_is_wrong_with_the_break(change, problem):
    good = _good("break")
    for row in qr.ROWS:
        good["rows"][row]["problems"] = _break_problems()
    assert qr.mode_verdict(good) == []
    change(good["rows"]["dynamic"])
    assert qr.mode_verdict(good) == [problem]


def test_the_mode_verdict_of_prepare_needs_a_digest_for_each_row():
    assert qr.mode_verdict({"mode": "prepare", "digests": {"dynamic": "a", "range": "b"}}) == []
    assert qr.mode_verdict({"mode": "prepare", "digests": {"dynamic": "a"}}) == [
        "prepare: digests for ['dynamic'], not ['dynamic', 'range']"]


def _kept():
    one = {"parameters": {"w": torch.ones(2, 3)}, "buffers": {}, "optimizer": {"state": {}}, "quantizers": {},
           "losses": [1.0], "grads": [{"w": torch.ones(2, 3)}], "proofs": [{"fc1.weight": "rounded"}]}
    return {row: copy.deepcopy(one) for row in qr.ROWS}


def _ran():
    result = _good()
    for row in qr.ROWS:
        result["rows"][row].update(training_thread_syncs=0)
        result["rows"][row]["compiled"].update(graph_breaks={}, model_graphs=["_qat_run.py:forward"])
    return result


@pytest.mark.parametrize("change, line", [
    (lambda r, k: r["rows"]["range"].update(start="e", saved="e"), "range.start differs: 'd' against 'e'"),
    (lambda r, k: k["range"]["parameters"]["w"].__setitem__((1, 2), 1.5),
     "range.parameters.w differs: largest difference 0.5 at [1, 2]"),
    (lambda r, k: k["range"]["grads"][0]["w"].__setitem__((0, 1), -1.0),
     "range.grads[0].w differs: largest difference 2.0 at [0, 1]"),
    (lambda r, k: k["range"].update(losses=[1.25]), "range.losses[0] differs: 1.0 against 1.25"),
    (lambda r, k: k["range"].update(proofs=[{"fc1.weight": "passed through"}]),
     "range.proofs[0].fc1.weight differs: 'rounded' against 'passed through'"),
    (lambda r, k: r["rows"]["range"]["compiled"].update(graph_breaks={"a reason": 1}),
     "range.compiled.graph_breaks has other keys"),
    (lambda r, k: r["rows"]["range"]["compiled"].update(model_graphs=["_qat_run.py:forward", "_qat_run.py:forward"]),
     "range.compiled.model_graphs has another length"),
    (lambda r, k: r["rows"]["range"]["compiled"].update(capture_graphs=["capture_stats.py:hook"]),
     "range.compiled: capture's code was compiled apart from a model that compiles whole: capture_stats.py:hook"),
    (lambda r, k: r["rows"]["range"]["compiled"].update(losses=[1.0] * (STEPS - 1) + [2.0]),
     f"range.compiled.losses[{STEPS - 1}] differs: 1.0 against 2.0"),
    (lambda r, k: r["rows"]["range"].update(training_thread_syncs=3),
     "range.training_thread_syncs differs: 0 against 3"),
])
def test_compare_says_equal_or_the_largest_difference_and_where(change, line):
    x, xs = _ran(), _kept()
    lines = qr.compare(x, _ran(), xs, _kept())
    assert qr.agree(lines) and len(lines) == 2 * (len(qr.COMPARED) + 5)
    y, ys = _ran(), _kept()
    change(y, ys)
    lines = qr.compare(x, y, xs, ys)
    assert [entry for entry in lines if not entry.endswith(": equal")] == [line] and not qr.agree(lines)


def test_compare_adds_what_is_wrong_with_either_run():
    y = _ran()
    y["rows"]["dynamic"]["not_moved"] = ["fc1.bias"]
    lines = qr.compare(_ran(), y, _kept(), _kept())
    assert lines[-1] == "on dynamic: did not move: fc1.bias" and not qr.agree(lines)


def test_the_driver_refuses_to_run_without_a_cuda_device_or_a_mode_and_a_folder(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert qr.main(["--mode", "off", "--out", str(tmp_path / "off")]) == 2
    assert capsys.readouterr().out == "needs a CUDA device: this is the owner's hardware check\n"
    for argv in (["--mode", "off"], ["--out", str(tmp_path)], [], ["--compare", "a", "b", "--mode", "on"]):
        with pytest.raises(SystemExit) as stop:
            qr.main(argv)
        assert stop.value.code == 2


def test_the_driver_names_a_missing_torchao_and_a_missing_prepared_state(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "torchao", None)
    assert qr.main(["--mode", "off", "--out", str(tmp_path / "off")]) == 2
    assert capsys.readouterr().out.startswith("needs torchao 0.18.0 and NumPy: ")
    monkeypatch.setattr(qr, "torchao_qat", lambda: STAND_IN)
    monkeypatch.setitem(sys.modules, "torchao", type(sys)("torchao"))

    def missing(*a, **k):
        raise FileNotFoundError("no prepared state at here")

    monkeypatch.setattr(qr, "run_mode", missing)
    assert qr.main(["--mode", "off", "--out", str(tmp_path / "off")]) == 2
    assert capsys.readouterr().out == "cannot run: no prepared state at here\n"


def test_the_sync_counter_counts_warnings_of_its_own_thread_alone(monkeypatch):
    modes = []
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", modes.append)
    with qr.Syncs() as syncs:
        warnings.warn("called a synchronizing CUDA operation", stacklevel=1)
        other = threading.Thread(target=warnings.warn, args=("called a synchronizing CUDA operation",))
        other.start()
        other.join()
        warnings.warn("something else", stacklevel=1)
    assert syncs.count == 1 and modes == ["warn", "default"]


def _leaf():
    return torch.randn(4, 32, generator=torch.Generator().manual_seed(3), requires_grad=True)


@pytest.mark.parametrize("make, expected", [
    (lambda x, other: x, "passed through"),
    (lambda x, other: x * 1.0, "passed through"),
    (lambda x, other: _RoundStraightThrough.apply(x * 4) / 4, "rounded"),
    (lambda x, other: x * 0.5, "changed without rounding"),
    (lambda x, other: _RoundStraightThrough.apply(other * 4) / 4 + x * 2, "changed without rounding"),
    (lambda x, other: _RoundStraightThrough.apply(x * 4) / 4 + x * 1e-3, "changed without rounding"),
    (lambda x, other: _RoundStraightThrough.apply(other * 4) / 4, "changed without rounding"),
])
def test_observe_says_rounded_only_when_every_path_to_the_input_passes_through_the_rounding(make, expected):
    x, other = _leaf(), _leaf()
    assert qr.observe(make(x, other), x, _RoundStraightThrough) == expected


def test_observe_stops_at_the_input_of_a_quantizer_whose_input_was_rounded_upstream():
    upstream = _RoundStraightThrough.apply(_leaf() * 4) / 4
    assert qr.observe(upstream * 0.5, upstream, _RoundStraightThrough) == "changed without rounding"
    assert qr.observe(_RoundStraightThrough.apply(upstream * 8) / 8 + 0.25, upstream, _RoundStraightThrough) == "rounded"


def test_observe_reads_an_input_without_gradient_by_its_values():
    x = torch.randn(4, 32)
    assert qr.observe(torch.round(x * 4) / 4, x, _RoundStraightThrough) == "changed"
    assert qr.observe(x.clone(), x, _RoundStraightThrough) == "passed through"


class _Round(torch.autograd.Function):
    """Named as TorchAO's rounding function is, and not it."""

    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


def test_observe_matches_the_rounding_function_by_identity_not_by_its_name():
    x = _leaf()
    assert qr.observe(_Round.apply(x * 4) / 4, x, _RoundStraightThrough) == "changed without rounding"
    assert qr.observe(_Round.apply(x * 4) / 4, x, _Round) == "rounded"


def _one_run(**change):
    run = {"losses": [1.0], "names": ["fc1.input", "fc1.weight"],
           "proofs": [{"fc1.input": "changed", "fc1.weight": "rounded"}],
           "grads": [{"fc1.weight": torch.ones(2)}]}
    run.update(change)
    return run


@pytest.mark.parametrize("change, problem", [
    ({"losses": [float("nan")]}, "update 0: the loss is not finite"),
    ({"losses": [float("inf")]}, "update 0: the loss is not finite"),
    ({"proofs": [{"fc1.weight": "rounded"}]}, "update 0: fc1.input was not quantized"),
    ({"proofs": [{"fc1.input": "changed", "fc1.weight": "passed through"}]},
     "update 0: fc1.weight passed through its quantizer unchanged"),
    ({"proofs": [{"fc1.input": "changed", "fc1.weight": "changed without rounding"}]},
     "update 0: fc1.weight was changed without rounding"),
    ({"proofs": [{"fc1.input": "changed", "fc1.weight": ["rounded", "rounded"]}]},
     "update 0: fc1.weight was ['rounded', 'rounded']"),
    ({"grads": [{}]}, "update 0: fc1.weight has no finite nonzero gradient"),
    ({"grads": [{"fc1.weight": torch.zeros(2)}]}, "update 0: fc1.weight has no finite nonzero gradient"),
    ({"grads": [{"fc1.weight": torch.tensor([1.0, float("nan")])}]},
     "update 0: fc1.weight has no finite nonzero gradient"),
    ({"grads": [{"fc1.weight": torch.tensor([1.0, float("inf")])}]},
     "update 0: fc1.weight has no finite nonzero gradient"),
])
def test_the_verdict_names_what_is_wrong_with_one_run(change, problem):
    assert verdict(_one_run()) == []
    assert verdict(_one_run(**change)) == [problem]


def _one_state():
    return {"parameters": {"w": torch.ones(2)}, "quantizers": {"q": {"enabled": True, "scale": torch.ones(1)}},
            "optimizer": {"state": {0: {"step": torch.tensor(1.0)}}, "param_groups": [{"lr": 0.01, "params": [0]}]},
            "losses": [1.0, 2.0]}


@pytest.mark.parametrize("path, value, problem", [
    (("parameters", "w"), torch.tensor([1.0, 1.5]), "parameters.w differs: largest difference 0.5 at [1]"),
    (("parameters", "w"), torch.tensor([1.0, float("nan")]), "parameters.w differs: largest difference inf at [1]"),
    (("parameters", "w"), torch.ones(2, dtype=torch.float64),
     "parameters.w differs: torch.float32 (2,) against torch.float64 (2,)"),
    (("parameters", "w"), torch.ones(1, 2), "parameters.w differs: torch.float32 (2,) against torch.float32 (1, 2)"),
    (("parameters", "w"), [1.0, 1.0], "parameters.w differs: Tensor against list"),
    (("quantizers", "q", "enabled"), False, "quantizers.q.enabled differs: True against False"),
    (("quantizers", "q", "enabled"), 1, "quantizers.q.enabled differs: True against 1"),
    (("quantizers", "q", "scale"), None, "quantizers.q.scale differs: Tensor against NoneType"),
    (("quantizers", "q"), {"enabled": True}, "quantizers.q has other keys"),
    (("optimizer", "state", 0, "step"), torch.tensor(2.0),
     "optimizer.state.0.step differs: largest difference 1.0 at []"),
    (("losses",), [1.0], "losses has another length"),
    (("losses",), (1.0, 2.0), "losses differs: list against tuple"),
    (("losses",), [1.0, 2.5], "losses[1] differs: 2.0 against 2.5"),
])
def test_differences_names_each_place_where_matched_states_differ(path, value, problem):
    other = _one_state()
    target = other
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert differences(_one_state(), _one_state()) == []
    assert differences(_one_state(), other) == [problem]


def test_differences_takes_nan_beside_nan_and_an_infinity_beside_itself_as_equal():
    inf, nan = float("inf"), float("nan")
    assert differences(torch.tensor([1.0, nan, inf, -inf]), torch.tensor([1.0, nan, inf, -inf])) == []
    assert differences(torch.tensor([inf, 1.0]), torch.tensor([inf, 2.0])) == [
        "the state differs: largest difference 1.0 at [1]"]
    assert differences(torch.tensor([inf, 1.0]), torch.tensor([-inf, 1.0])) == [
        "the state differs: largest difference inf at [0]"]


def test_differences_names_an_integer_difference_a_double_cannot_hold():
    assert differences(torch.tensor([2**60, 1]), torch.tensor([2**60 + 1, 1])) == [
        "the state differs: largest difference 0.0 at [0]"]
    assert differences(torch.tensor([True, False]), torch.tensor([True, True])) == [
        "the state differs: largest difference 1.0 at [1]"]


def test_the_state_holds_each_quantizer_switch_and_parameters_and_the_optimizer(qat):
    model = _prepared(qat)
    run = train(model, Quantizers(model, qat.rounding), steps=1)
    end = state(model, run["optimizer"], run)
    assert set(end["quantizers"]) == {f"fc{i}.{r}_fake_quantizer" for i in (1, 2) for r in ("weight", "activation")}
    assert all(q["enabled"] is True and isinstance(q["scale"], torch.Tensor) for q in end["quantizers"].values())
    assert set(end["optimizer"]["state"]) == {0, 1, 2, 3} and end["losses"] == run["losses"]
    assert list(end["parameters"]) == ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
    assert all(torch.equal(end["parameters"][n], p) for n, p in model.named_parameters())
    assert differences(end["grads"], run["grads"]) == [] and end["proofs"] == run["proofs"]
    qat.disable(model)
    assert differences(end, state(model, run["optimizer"], run)) == [
        f"quantizers.fc{i}.{r}_fake_quantizer.enabled differs: True against False" for i in (1, 2)
        for r in ("activation", "weight")]


def test_the_state_holds_the_buffers_and_their_values():
    model = nn.BatchNorm1d(4)
    before = state(model, None)
    assert set(before["buffers"]) == {"running_mean", "running_var", "num_batches_tracked"}
    model(torch.randn(8, 4))
    assert [d.split(":")[0] for d in differences(before, state(model, None))] == [
        f"buffers.{n} differs" for n in ("running_mean", "running_var", "num_batches_tracked")]


class _Twice(Net):
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(torch.relu(self.fc1(x)))))


def test_a_quantizer_called_twice_in_one_update_is_named(qat):
    model = _prepared(qat, model=_Twice())
    run = train(model, Quantizers(model, qat.rounding), steps=1)
    assert run["proofs"][0]["fc1.weight"] == ["rounded", "rounded"]
    assert verdict(run) == ["update 0: fc1.input was ['changed', 'rounded']",
                            "update 0: fc1.weight was ['rounded', 'rounded']"]


def test_a_row_loads_the_saved_switches_and_quantization_parameters(tmp_path, qat):
    qr.prepare_state(tmp_path / "prepared.pt", qat, "cpu")
    saved = torch.load(tmp_path / "prepared.pt", weights_only=True)
    quantizers = saved["range"]["quantizers"]
    quantizers["fc1.activation_fake_quantizer"]["enabled"] = False
    quantizers["fc2.weight_fake_quantizer"]["zero_point"] = torch.full((8, 2), 3.0)
    initialized = quantizers["fc2.weight_fake_quantizer"]["initialized"]
    if initialized is not None:
        quantizers["fc2.weight_fake_quantizer"]["initialized"] = not initialized
    model = qr.load_row(saved, "range", qat, "cpu")
    assert model.fc1.activation_fake_quantizer.enabled is False
    assert torch.equal(model.fc2.weight_fake_quantizer.zero_point, torch.full((8, 2), 3.0))
    if initialized is not None:
        assert model.fc2.weight_fake_quantizer._initialized is (not initialized)
    assert isinstance(model.fc2.weight_fake_quantizer.scale, nn.Parameter)


def test_hooks_lists_each_hook_and_hooks_changed_names_one_added_or_removed():
    model = Net()
    first = qr.hooks(model)
    handle = model.fc1.register_forward_hook(lambda *a: None)
    added = qr.hooks(model)
    assert [h[:2] for h in set(added) - set(first)] == [("fc1", "_forward_hooks")]
    handle.remove()
    assert qr.hooks(model) == first
    assert qr.hooks_changed(first, first, first) == []
    assert qr.hooks_changed(first, added, first) == sorted(set(added) - set(first))
    assert qr.hooks_changed(added, added, first) == sorted(set(added) - set(first))


def test_a_run_whose_loaded_state_is_not_the_saved_one_is_named(tmp_path):
    qr.run_mode("prepare", tmp_path / "p", qat=STAND_IN, device="cpu", compile_backend="aot_eager", syncs=None)
    saved = torch.load(tmp_path / "p" / qr.PREPARED, weights_only=True)
    saved["dynamic"]["digest"] = "0" * 64
    torch.save(saved, tmp_path / "p" / qr.PREPARED)
    result = qr.run_mode("off", tmp_path / "p" / "off", qat=STAND_IN, device="cpu", compile_backend="aot_eager",
                         syncs=None)
    assert result["rows"]["dynamic"]["saved"] == "0" * 64
    assert qr.mode_verdict(result) == ["off dynamic: the loaded state is not the saved one"]


def test_a_run_whose_parameters_do_not_move_is_named(tmp_path, monkeypatch):
    qr.run_mode("prepare", tmp_path / "p", qat=STAND_IN, device="cpu", compile_backend="aot_eager", syncs=None)
    monkeypatch.setattr(qr, "LR", 0.0)
    result = qr.run_mode("off", tmp_path / "p" / "off", qat=STAND_IN, device="cpu", compile_backend="aot_eager",
                         syncs=None)
    assert qr.mode_verdict(result) == [
        "off dynamic: did not move: fc1.weight, fc1.bias, fc2.weight, fc2.bias",
        "off range: did not move: fc1.weight, fc1.bias, fc1.weight_fake_quantizer.scale, fc2.weight, fc2.bias, "
        "fc2.weight_fake_quantizer.scale"]


def test_the_driver_exits_by_the_verdict_of_its_run(tmp_path, capsys, monkeypatch):
    torchao = type(sys)("torchao")
    torchao.__version__ = "0.18.0"
    monkeypatch.setitem(sys.modules, "torchao", torchao)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "a device")
    monkeypatch.setattr(qr, "torchao_qat", lambda: STAND_IN)
    for result, code, said in ((_good("off"), 0, "off: shows what it must"),
                               (dict(_good("off"), deterministic=False), 1, "off: deterministic algorithms were off")):
        def run(mode, out, **options):
            out.mkdir(parents=True)
            return copy.deepcopy(result)

        monkeypatch.setattr(qr, "run_mode", run)
        out = tmp_path / f"run{code}"
        assert qr.main(["--mode", "off", "--out", str(out)]) == code
        assert capsys.readouterr().out == said + "\n"
        written = json.loads((out / "result.json").read_text())
        assert written["pins"] == qr.PINS and written["device"] == "a device"


def test_a_learned_stand_in_quantizer_refuses_to_run_uncalibrated():
    model = STAND_IN.prepare(Net(), "range")
    with pytest.raises(ValueError, match="calibrate the learned scale first"):
        model(torch.randn(2, 64))


def test_the_digest_sees_names_dtypes_and_shapes():
    def holding(name, value):
        module = nn.Module()
        module.register_buffer(name, value)
        return qr.digest(module)

    ones = torch.ones(2)
    assert len({holding("a", ones), holding("b", ones), holding("a", ones.reshape(1, 2)),
                holding("a", ones.view(torch.int32))}) == 4


def test_a_forward_outside_an_update_is_not_kept_in_the_next_proof():
    model = STAND_IN.prepare(Net(), "dynamic")
    quantizers = Quantizers(model, STAND_IN.rounding)
    model(torch.randn(2, 64))
    run = train(model, quantizers, steps=1)
    assert run["proofs"] == [{"fc1.weight": "rounded", "fc2.weight": "rounded", "fc1.input": "changed",
                              "fc2.input": "rounded"}]


def test_the_driver_compares_two_run_folders_and_exits_by_their_agreement(tmp_path, capsys):
    for name, kept in (("x", _kept()), ("y", _kept()), ("z", _kept())):
        (tmp_path / name).mkdir()
        if name == "z":
            kept["dynamic"]["parameters"]["w"][0, 0] = 3.0
        torch.save(kept, tmp_path / name / "state.pt")
        (tmp_path / name / "result.json").write_text(json.dumps(_ran()))
    assert qr.main(["--compare", str(tmp_path / "x"), str(tmp_path / "y")]) == 0
    assert set(capsys.readouterr().out.splitlines()) == {
        f"{row}.{n}: equal" for row in qr.ROWS for n in ("start", *qr.COMPARED, "compiled.losses",
                                                         "compiled.graph_breaks", "compiled.model_graphs",
                                                         "training_thread_syncs")}
    assert qr.main(["--compare", str(tmp_path / "x"), str(tmp_path / "z")]) == 1
    assert "dynamic.parameters.w differs: largest difference 2.0 at [0, 0]" in capsys.readouterr().out.splitlines()


def test_compare_allows_capture_its_own_hook_code_where_the_model_breaks_by_itself():
    hook = "capture_stats.py:hook"
    x, y = _ran(), _ran()
    for result in (x, y):
        result["rows"]["range"]["compiled"].update(graph_breaks={"in the model": 6},
                                                   model_graphs=["m.py:a", "m.py:b", "m.py:b"])
    y["rows"]["range"]["compiled"]["capture_graphs"] = [hook]
    assert qr.agree(qr.compare(x, y, _kept(), _kept()))
    y["rows"]["range"]["compiled"]["capture_graphs"] = [hook, hook]
    assert [line for line in qr.compare(x, y, _kept(), _kept()) if not line.endswith(": equal")] == [
        f"on range: the compiled pass: capture's code was compiled more than once: {hook}"]
    y["rows"]["range"]["compiled"].update(graph_breaks={"in the model": 6, "in capture": 1}, capture_graphs=[hook])
    assert [line for line in qr.compare(x, y, _kept(), _kept()) if not line.endswith(": equal")] == [
        "range.compiled.graph_breaks has other keys"]
