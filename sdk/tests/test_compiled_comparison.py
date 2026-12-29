"""Standalone numerical comparisons, through the public call and a fresh interpreter."""
import json

import pytest
import torch
from torch import nn

import tensorquill as tq


class Double(nn.Module):
    def forward(self, x):
        return x * 2


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return x * self.weight


class Last(nn.Module):
    def forward(self, x):
        return x + 1


def control():
    model = nn.Sequential(Double(), Scale(), Last())
    return model, [(torch.ones(n, 1), torch.ones(n, 1)) for n in (2, 4, 2)]


def compare(factory, **overrides):
    options = dict(blocks=["0", "1", "2"], backend="aot_eager", atol=0, rtol=0, lr=1/16)
    options.update(overrides)
    return tq.compare_compiled(f"{__name__}:{factory}", **options)


@pytest.fixture(scope="module")
def clean():
    return compare("control")


def test_repeated_shapes_and_changed_weights(clean):
    assert clean["status"] == "agree", clean
    assert [(c["state"], c["input_shape"]) for c in clean["cases"]] == [
        (s, [n, 1]) for s in (0, 1) for n in (2, 4, 2)]
    for case in clean["cases"]:
        assert case["first_difference"] is None
        assert [r["kind"] for r in case["comparisons"]] == [
            "block", "block", "block", "output", "loss", "gradient", "update"]
        for row in case["comparisons"]:
            assert row["status"] == "agree"
            assert row["max_abs"] == row["max_rel"] == row["outside"] == 0
    json.dumps(clean, allow_nan=False)


class PairedColumns(nn.Module):
    def forward(self, x):
        return x[:, 1] if torch.compiler.is_compiling() else x[:, 0]


def paired_errors():
    pairs = torch.tensor([[128., 132.], [64., 68.], [16., 18.], [8., 9.],
                          [4., 6.], [2., 3.], [1., 2.], [1., 0.]])
    return nn.Sequential(PairedColumns()), [(x, None) for x in (pairs, pairs.flip(0), pairs[:4], pairs[4:])]


def test_each_tolerance_class_has_actual_paired_extrema_and_support():
    report = compare("paired_errors", blocks=["0"], lr=None, rtol=0.25)
    assert report["status"] == "different", report
    inside = dict(count=4, pairs=[[4, 1/16], [2, 1/8]])
    outside = dict(count=4, pairs=[[2, 1/2], [1, 1]])
    empty = dict(count=0, pairs=[])
    for index, case in enumerate(report["cases"]):
        for row in case["comparisons"]:
            assert row["peaks"] == dict(inside=empty if index == 3 else inside,
                                         outside=empty if index == 2 else outside)
            assert row["max_abs"] == (2 if index == 3 else 4)
            assert row["max_rel"] == (1/8 if index == 2 else 1)
            assert row["outside"] == (0 if index == 2 else 4)


class Perturbed(Scale):
    def forward(self, x):
        result = super().forward(x)
        if torch.compiler.is_compiling():
            result = result + 0.25
        return result


def planted():
    model, pairs = control()
    model[1] = Perturbed()
    return model, pairs


def test_first_difference_is_the_perturbed_block():
    report = compare("planted")
    assert report["status"] == "different"
    assert len(report["cases"]) == 6
    for case in report["cases"]:
        assert case["status"] == "different"
        assert case["first_difference"] == "1"
        first, middle, last, output, loss, grad, update = case["comparisons"]
        assert first["status"] == "agree"
        assert middle["max_abs"] == last["max_abs"] == output["max_abs"] == 0.25
        assert middle["max_rel"] == (1/8, 1/4)[case["state"]]
        assert loss["max_abs"] == (17/16, 9/16)[case["state"]]
        assert grad["max_abs"] == 1 and update["max_abs"] == 1/16
        assert grad["name"] == update["name"] == "1.weight"
        assert all(row["outside"] == row["elements"] for row in case["comparisons"][1:])


def test_compiled_entries_include_reuse(clean):
    assert clean["backend"] == "aot_eager"
    assert clean["backend_callable"].endswith(".aot_eager")
    assert clean["device"] == "cpu" and clean["dtype"] == "float32"
    assert clean["graphs"] == 2 and clean["compiled_entries"] == 18
    assert [case["graphs"] for case in clean["cases"]] == [1, 1, 0, 0, 0, 0]
    for case in clean["cases"]:
        assert case["warmup_entries"] == 1
        assert case["compiled_entries"] == 2


def test_disabled_compilation_is_never_agreement(monkeypatch):
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    report = compare("control")
    assert report["status"] == "unavailable"
    assert report["reason"] == "no_compiled_entry"
    assert report["compiled_entries"] == 0


class Counting(Double):
    def __init__(self):
        super().__init__()
        self.register_buffer("running", torch.tensor(7))
        self.register_buffer("scratch", torch.tensor(7), persistent=False)

    def forward(self, x):
        self.running.add_(1)
        self.scratch.add_(1)
        return super().forward(x) + self.running + self.scratch


def with_buffers():
    model, cases = control()
    model[0] = Counting()
    model[2].eval()
    return model, cases


def test_buffers_modes_rng_and_next_step():
    import random

    model, cases = with_buffers()
    hook = model[1].register_forward_hook(lambda *unused: None)
    optimizer = torch.optim.SGD(model.parameters(), lr=1/16)
    model[1].weight.grad = torch.tensor(2.)
    rng = torch.get_rng_state()
    python_rng = random.getstate()
    from copy import deepcopy
    baseline = deepcopy(model)
    baseline[1].weight.grad = torch.tensor(2.)
    assert compare("bad_factory")["reason"] == "factory_failed"
    result = compare("with_buffers")
    assert result["status"] == "agree", result
    assert result["training"] == {"": True, "0": True, "1": True, "2": False}
    assert result["matmul_precision"] == "highest" and not result["autocast"]
    for case in result["cases"]:
        assert {r["name"] for r in case["comparisons"] if r["kind"] == "buffer"} == {
            "0.running", "0.scratch"}
    assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == python_rng
    assert list(model[1]._forward_hooks) == [hook.id]
    assert model[0].running == model[0].scratch == 7
    assert model[1].weight.grad == 2 and model[1].weight == 1
    assert not model[2].training
    x, target = cases[0]
    nn.functional.mse_loss(model(x), target).backward()
    optimizer.step()
    assert model[1].weight == 1 - (2 + 2 * 18 * 18) / 16
    assert model[0].running == model[0].scratch == 8
    nn.functional.mse_loss(baseline(x), target).backward()
    torch.optim.SGD(baseline.parameters(), lr=1/16).step()
    assert torch.equal(model[1].weight, baseline[1].weight)
    assert torch.equal(model[1].weight.grad, baseline[1].weight.grad)


class Draw(nn.Module):
    def forward(self, x):
        return x + torch.rand_like(x)


def stochastic():
    return nn.Sequential(Draw()), [(torch.ones(2), None)]


def test_rng_movement_refuses_even_reseeded_draws():
    result = compare("stochastic", blocks=["0"], lr=None)
    assert result["status"] == "unavailable" and result["reason"] == "rng_changed"


@pytest.mark.parametrize("option, value, reason", [
    ("blocks", ["0", "0"], "invalid_options"), ("blocks", [""], "invalid_options"),
    ("blocks", ["x" * 257], "limit_exceeded"), ("atol", -1, "invalid_options"),
    ("rtol", float("nan"), "invalid_options"), ("lr", True, "invalid_options"),
    ("backend", "eager", "unsupported_backend"),
])
def test_invalid_options_are_bounded(option, value, reason):
    report = compare("control", **{option: value})
    assert report["status"] == "unavailable" and report["reason"] == reason
    assert report["cases"] == []
    json.dumps(report, allow_nan=False)


def bad_factory():
    import warnings
    warnings.simplefilter("error")
    warnings.warn("private data" * 1000, stacklevel=1)


def test_a_failed_factory_does_not_leak_or_raise():
    report = compare("bad_factory")
    assert report["reason"] == "factory_failed" and report["status"] == "unavailable"
    assert "private" not in json.dumps(report)


def test_worker_errors_are_bounded(monkeypatch):
    import subprocess

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("worker", 300)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert compare("control")["reason"] == "timeout"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    assert compare("control")["reason"] == "worker_failed"


class Fault(nn.Module):
    def __init__(self, fault):
        super().__init__()
        self.fault = fault
        self.part = nn.Identity()
        self.count = 0

    def forward(self, x):
        if self.fault == "missing_block":
            return x * 2
        if self.fault == "repeated_block":
            self.part(x)
        if self.fault == "missing_output":
            return self.part(None)
        if self.fault == "unsupported_output":
            return self.part((x,))
        if self.fault == "shape_mismatch" and torch.compiler.is_compiling():
            x = x[:1]
        if self.fault == "state_changed":
            self.count += 1
        if self.fault == "nonfinite":
            x = x / 0
        if self.fault == "compile_failed":
            torch._dynamo.graph_break()
        return self.part(x + 1)


def invalid():
    import os

    fault = os.environ["COMPARISON_FAULT"]
    model = Fault(fault)
    x = torch.ones(2)
    if fault == "unsupported_model":
        model.part.register_forward_hook(lambda *args: None)
    if fault == "stochastic":
        model.part = nn.Dropout()
    if fault == "unsupported_device":
        x = x.to("meta")
    if fault == "unsupported_precision":
        x = x.half()
    if fault == "limit_exceeded":
        x = torch.ones(262145)
    if fault == "missing_gradient":
        model.unused = nn.Parameter(x.clone())
        return model, [(x, x.clone())]
    return model, [(x, None)]


@pytest.mark.parametrize("fault", [
    "missing_block", "repeated_block", "missing_output", "unsupported_output",
    "shape_mismatch", "state_changed", "nonfinite", "compile_failed", "unsupported_model",
    "stochastic", "unsupported_device", "unsupported_precision", "limit_exceeded", "missing_gradient",
])
def test_invalid_comparisons_are_named(fault, monkeypatch):
    monkeypatch.setenv("COMPARISON_FAULT", fault)
    report = compare("invalid", blocks=["part"], lr=1 if fault == "missing_gradient" else None)
    assert report["status"] == "unavailable" and report["reason"] == fault, report
    if fault == "missing_gradient":
        assert report["cases"][-1]["reason"] == "missing_reference"
    assert len(json.dumps(report, allow_nan=False)) < 4096


def test_wrong_block_order():
    result = compare("control", blocks=["1", "0"])
    assert result["status"] == "unavailable" and result["reason"] == "block_order"


class Unstable(nn.Module):
    calls = 0

    def forward(self, x):
        if not torch.compiler.is_compiling():
            Unstable.calls += 1
            return x + Unstable.calls
        return x + 1


def changing():
    return nn.Sequential(Unstable()), [(torch.ones(1), None)]


def test_repeated_reference_must_be_stable():
    report = compare("changing", blocks=["0"], lr=None)
    assert report["status"] == "unavailable" and report["reason"] == "unstable_repeat"


class Tiny(nn.Module):
    def forward(self, x):
        return x + (2**-20 if torch.compiler.is_compiling() else 0)


def tiny():
    return nn.Sequential(Tiny()), [(torch.zeros(1), None), (torch.zeros(2), torch.zeros(2))]


@pytest.mark.parametrize("atol, outside", [(2**-20, 0), (2**-21, 1)])
def test_absolute_tolerance_at_zero(atol, outside):
    report = compare("tiny", blocks=["0"], atol=atol, lr=None)
    first, second = report["cases"]
    assert [r["kind"] for r in first["comparisons"]] == ["block", "output"]
    assert [r["kind"] for r in second["comparisons"]] == ["block", "output", "loss"]
    row = first["comparisons"][0]
    assert row["max_abs"] == 2**-20
    assert row["max_rel"] == 953674.31640625
    assert row["outside"] == outside


class Incomplete(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Perturbed()
        self.later = nn.Identity()

    def forward(self, x):
        y = self.first(x)
        if x.size(0) == 2:
            self.later(y)
        return y


def partial():
    return Incomplete(), [(torch.ones(n), None) for n in (2, 4)]


def test_missing_later_output_keeps_the_first_observed_difference():
    result = compare("partial", blocks=["first", "later"], lr=None)
    assert result["status"] == "unavailable"
    first, second = result["cases"]
    assert first["status"] == "different"
    assert second["first_difference"] == "first"
    assert second["reason"] == "missing_block"
    row = second["comparisons"][1]
    assert row["name"] == "later" and row["status"] == "unavailable"
    assert row["max_abs"] is None and row["outside"] is None


def test_two_preflights_leave_session_and_compiler_alone():
    from concurrent.futures import ThreadPoolExecutor
    import warnings

    model, cases = control()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    sink = tq.MemorySink()
    active = tq.init(model, sink=sink, every=1, heartbeat_seconds=None, auto_step=False)
    disabled = tq.init(model, enabled=False)
    hooks = [tuple(m._forward_hooks) for m in model.modules()]
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    try:
        expected = compiled(cases[0][0])
        with warnings.catch_warnings(), ThreadPoolExecutor(2) as pool:
            warnings.simplefilter("error")
            success = pool.submit(compare, "control")
            failure = pool.submit(compare, "bad_factory")
            active.close()
            disabled.close()
            assert success.result()["status"] == "agree"
            assert failure.result()["reason"] == "factory_failed"
        assert torch.equal(compiled(cases[0][0]), expected)
        assert len(graphs) == 1 and not sink.records
        assert hooks == [tuple(m._forward_hooks) for m in model.modules()]
    finally:
        active.close()
        disabled.close()


def cuda_control():
    model, cases = control()
    return model.cuda(), [(x.cuda(), y.cuda()) for x, y in cases]


def cuda_planted():
    model, cases = cuda_control()
    model[1] = Perturbed().cuda()
    return model, cases


def _manual_cuda(arm):
    """Manual single-GPU driver. Compare fresh processes and inspect their kernel and sync traces."""
    from torch._dynamo.backends.registry import lookup_backend

    assert arm in ("off", "clean", "planted") and torch.cuda.is_available()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    model, cases = cuda_control()
    optimizer = torch.optim.SGD(model.parameters(), lr=1/16, foreach=False, fused=False)
    original = model[1].weight.detach().clone()
    hooks = [tuple(m._forward_hooks) for m in model.modules()]
    rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    if arm != "off":
        with torch.cuda.nvtx.range("preflight"):
            report = compare("cuda_planted" if arm == "planted" else "cuda_control", backend="inductor")
        print(json.dumps(report, allow_nan=False))
        assert report["device"] == "cuda:0" and report["graphs"] == 2
        assert report["compiled_entries"] == 18 and len(report["cases"]) == 6
        for case in report["cases"]:
            assert (case["warmup_entries"], case["compiled_entries"]) == (1, 2)
            assert case["status"] == ("different" if arm == "planted" else "agree")
            assert case["first_difference"] == ("1" if arm == "planted" else None)
            s = case["state"]
            expected = [0, .25, .25, .25, (17/16, 9/16)[s], 1, 1/16] if arm == "planted" else [0] * 7
            assert [row["max_abs"] for row in case["comparisons"]] == expected
    assert torch.equal(original, model[1].weight)
    assert torch.equal(rng, torch.get_rng_state()) and torch.equal(cuda_rng, torch.cuda.get_rng_state())
    assert hooks == [tuple(m._forward_hooks) for m in model.modules()]
    graphs, entries = [], []

    def backend(graph, inputs):
        graphs.append(graph)
        execute = lookup_backend("inductor")(graph, inputs, config_patches={"triton.cudagraphs": True})

        def run(*args):
            result = execute(*args)
            entries.append(len(graphs))
            return result

        return run

    compiled = torch.compile(model, fullgraph=True, backend=backend)
    x, target = cases[0]
    trajectory = []
    with torch.cuda.nvtx.range("training"):
        for _ in range(8):
            torch.compiler.cudagraph_mark_step_begin()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(compiled(x), target)
            loss.backward()
            optimizer.step()
            trajectory.append(torch.stack((loss.detach(), model[1].weight.grad, model[1].weight.detach())))
    actual = torch.stack(trajectory).tolist()
    print(json.dumps(dict(arm=arm, graphs=len(graphs), entries=entries, training=actual,
                          hooks_unchanged=hooks == [tuple(m._forward_hooks) for m in model.modules()])))
    assert len(graphs) == 1 and len(entries) == 8
    assert actual == [[4 * .25**n, 8 * .5**n, .5**(n+1)] for n in range(8)]


class WideBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.tensor(2**53))

    def forward(self, x):
        if torch.compiler.is_compiling():
            self.counter.add_(1)
        return x * 2


def wide():
    return nn.Sequential(WideBuffer()), [(torch.zeros(1), None)]


def test_large_integer_buffer_difference_is_exact():
    result = compare("wide", blocks=["0"], lr=None)
    block, final, buffer = result["cases"][0]["comparisons"]
    assert block["max_rel"] == final["max_rel"] == 0
    assert buffer["outside"] == buffer["max_abs"] == 1
    assert buffer["max_rel"] == 2**-53


class UnsignedBuffers(nn.Module):
    def __init__(self):
        super().__init__()
        high = 2**63 - 1
        self.register_buffer("near", torch.tensor([high, -high - 1]).view(torch.uint64))
        self.register_buffer("near_target", torch.tensor([-high - 1, high]).view(torch.uint64))
        self.register_buffer("top", torch.tensor([-2, -1]).view(torch.uint64))
        self.register_buffer("top_target", torch.tensor([-1, -2]).view(torch.uint64))
        self.register_buffer("far", torch.tensor([0, -1]).view(torch.uint64))
        self.register_buffer("far_target", torch.tensor([-1, 0]).view(torch.uint64))

    def forward(self, x):
        if torch.compiler.is_compiling():
            self.near.copy_(self.near_target)
            self.top.copy_(self.top_target)
            self.far.copy_(self.far_target)
        return x * 2


def unsigned_buffers():
    return nn.Sequential(UnsignedBuffers()), [(torch.zeros(1), None)]


def test_unsigned_buffer_changes_cross_the_signed_boundary_in_both_directions():
    result = compare("unsigned_buffers", blocks=["0"], lr=None)
    assert result["status"] == "different", result
    buffers = {row["name"]: row for row in result["cases"][0]["comparisons"] if row["kind"] == "buffer"}
    near, far = buffers["0.near"], buffers["0.far"]
    assert near["outside"] == 2 and near["max_abs"] == 1 and near["max_rel"] == 2**-63
    top = buffers["0.top"]
    assert top["outside"] == 2 and top["max_abs"] == 1 and top["max_rel"] == 2**-64
    assert far["outside"] == 2 and far["max_abs"] == 2**64 and far["max_rel"] == 2**64 / 1e-12


def hooked():
    model, cases = control()
    model[1].weight.register_hook(lambda g: g * 0)
    return model, cases


def aliased():
    model, cases = control()
    return model, [(cases[0][0], model[1].weight.view(1, 1))]


@pytest.mark.parametrize("factory", ["hooked", "aliased"])
def test_external_hooks_and_aliases_are_refused(factory):
    assert compare(factory)["reason"] == "unsupported_model"


def test_malformed_worker_cannot_claim_agreement(monkeypatch):
    from pathlib import Path
    import subprocess

    def pretend(cmd, **kwargs):
        Path(cmd[-1]).write_text('{"status":"agree","experimental":true}')

    monkeypatch.setattr(subprocess, "run", pretend)
    report = compare("control")
    assert report["status"] == "unavailable" and report["reason"] == "worker_failed"
    assert report["device"] is None and report["backend"] == "aot_eager"


def first_invalid():
    model, cases = partial()
    return model, [(cases[1][0], torch.ones(4)), (cases[0][0] * 2, torch.ones(2))]


def test_second_state_uses_first_complete_reference():
    result = compare("first_invalid", blocks=["first", "later"])
    assert result["status"] == "unavailable"
    # The only complete first-state case has x=2. Its gradient is 4, so w becomes 3/4.
    assert result["cases"][-1]["comparisons"][0]["max_rel"] == pytest.approx(1/6)


class BadFinal(Incomplete):
    def forward(self, x):
        y = self.first(x)
        if torch.compiler.is_compiling():
            return y[:1]
        return y


def bad_final():
    return BadFinal(), [(torch.ones(2), torch.ones(2))]


def test_incomparable_loss_does_not_hide_entries_or_block():
    result = compare("bad_final", blocks=["first"], lr=None)
    case, = result["cases"]
    assert case["reason"] == "shape_mismatch" and case["first_difference"] == "first"
    assert case["warmup_entries"] == 1 and case["compiled_entries"] == 2


def private_cache():
    import os

    if "shared-path" in os.environ["TORCHINDUCTOR_CACHE_DIR"]:
        raise RuntimeError
    return control()


def test_preflight_uses_its_own_cache(monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "shared-path")
    assert compare("private_cache")["status"] == "agree"


def no_backend():
    from torch._dynamo.backends import registry
    def unavailable(*args):
        raise LookupError
    registry.lookup_backend = unavailable
    return control()


def test_missing_registered_backend_is_named():
    assert compare("no_backend")["reason"] == "unsupported_backend"


def planted_counters():
    model, cases = with_buffers()
    model[1] = Perturbed()
    return model, cases


def test_second_state_includes_both_eager_buffer_updates():
    result = compare("planted_counters")
    assert result["status"] == "different"
    for case in result["cases"]:
        # Both counters reach 8, then 9. The first eager step takes w from 1 to -39.5.
        assert case["comparisons"][1]["max_rel"] == .25 / (18 if case["state"] == 0 else 790)


def shared_target():
    x = torch.ones(2, 1)
    return control()[0], [(x, x.view_as(x))]


def test_input_and_target_sharing_storage_are_refused():
    result = compare("shared_target")
    assert result["reason"] == "unsupported_model" and result["status"] == "unavailable"


def test_incomplete_child_results_cannot_pass_as_agreement(monkeypatch, clean):
    from copy import deepcopy
    from pathlib import Path
    import subprocess

    for fault in ("row", "state", "nonfinite", "missing_block", "wrong_status", "missing_peaks", "false_peak",
                  "wrong_support", "partial_report", "missing_relative"):
        report = deepcopy(clean)
        first = report["cases"][0]
        if fault == "row":
            first["comparisons"] = [None]
        elif fault == "state":
            report["cases"] = report["cases"][:3]
            report["compiled_entries"] = 9
        elif fault == "nonfinite":
            first["comparisons"][0]["max_abs"] = float("nan")
        elif fault == "missing_block":
            first["comparisons"].pop(1)
        elif fault == "wrong_status":
            first["comparisons"][0]["outside"] = 1
        elif fault == "missing_relative":
            first["comparisons"][0]["max_abs"] = 1
            first["comparisons"][0]["peaks"]["inside"]["pairs"] = [[1, 0]]
        elif fault == "false_peak":
            first["comparisons"][0]["peaks"]["inside"]["pairs"] = [[1, 1]]
        elif fault == "wrong_support":
            first["comparisons"][0]["peaks"]["inside"]["count"] = 1
        else:
            first["comparisons"][0].pop("peaks")
            if fault == "partial_report":
                report.update(status="unavailable", reason="missing_block")

        def pretend(cmd, **kwargs):
            Path(cmd[-1]).write_text(json.dumps(report))

        monkeypatch.setattr(subprocess, "run", pretend)
        result = compare("control")
        assert result["status"] == "unavailable" and result["reason"] == "worker_failed", fault
