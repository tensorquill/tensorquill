"""Ordered training calls and their paired evidence, independent of the update aggregates."""
import json

import pytest
import torch
from torch import nn

import tensorquill as tq


class Route(nn.Module):
    def forward(self, x):
        return (x[:, 0] < 0).long()


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.route = Route()

    def forward(self, x):
        self.route(x)
        return x


class Loop(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.shared = Shared()

    def forward(self, x):
        x = x * self.weight
        return self.shared(x) + self.shared(x.clamp(-1, 1) * 2) + self.shared(-x.clamp(-1, 1) * 3)


def capture(model, sink, **kwargs):
    return tq.init(model, sink=sink, every=2, layers=["shared"], heartbeat_seconds=None,
                   routers={"shared.route": tq.Router(2, point="requested")},
                   passes=tq.Passes("shared", expected=3, same_population=True), **kwargs)


def test_the_first_pass_peak_and_router_survive_accumulation():
    sink, model = tq.MemorySink(), Loop()
    x = torch.tensor([[1.]] * 8 + [[-1.]] * 2)
    with capture(model, sink, auto_step=False) as session:
        for i in range(32):
            model(x * (10 if i == 9 else 1)).sum().backward()
        session.step()
    row, = sink.records
    assert row["layers"]["shared"]["mean"] == pytest.approx(-1.8)
    assert row["layers"]["shared"]["abs_max"] == 10
    assert row["moe"]["shared.route"] == [576, 384]
    events = row["passes"]
    assert events["forwards"] == [3] * 32
    layer, route = events["targets"]
    assert len(layer["calls"]) == len(route["calls"]) == 96
    for i, (value, assignment) in enumerate(zip(layer["calls"], route["calls"], strict=True)):
        f, p = divmod(i, 3)
        assert value["forward"] == assignment["forward"] == f + 1
        assert value["ordinal"] == assignment["ordinal"] == p + 1
        assert value["amax"] == (10 if f == 9 and p == 0 else 1) * (p + 1)
        assert assignment["counts"] == ([2, 8] if p == 2 else [8, 2])


class Conditional(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1, 1, bias=False)
        self.proj.weight.data.fill_(1.)
        self.fused = nn.Identity()

    def forward(self, x, use="ordinary"):
        if use == "fused":
            return self.fused(nn.functional.linear(x, self.proj.weight))
        if use == "skip":
            return x
        return self.proj(x)


class ConditionalLoop(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = Conditional()

    def forward(self, *calls):
        return sum(self.shared(torch.tensor([[float(x)]]), mode) for x, mode in calls)


def test_conditional_calls_leave_holes_and_only_a_witness_identifies_a_bypass():
    model, sink = ConditionalLoop(), tq.MemorySink()
    passes = tq.Passes("shared", expected=3, same_population=True, bypasses={"shared.proj": "shared.fused"})
    with tq.init(model, passes=passes, layers=["shared", "shared.proj"], sink=sink, auto_step=False) as session:
        model((2, "ordinary"), (1, "skip"), (6, "ordinary"))
        model((0, "ordinary"), (5, "fused"), (4, "ordinary"))
        model((1, "ordinary"), (3, "ordinary"), (2, "skip"))
        model((1, "ordinary"), (3, "ordinary"))
        session.step()
    row, = sink.records
    detail = tq.pass_diagnostics(row)
    block, child = detail["targets"]
    assert (block["expected_calls"], block["observed"], block["readable"]) == (12, 11, 11)
    assert block["missing"] == 1
    assert (child["expected_calls"], child["observed"], child["readable"]) == (None, 8, 8)
    assert child["calls"][1]["reason"] == "unobserved"
    assert child["calls"][2]["pass"] == 3
    assert child["calls"][4]["reason"] == "bypassed"
    assert child["calls"][-1]["pass"] is None
    assert child["pairs"] == [
        {"forward": 1, "earlier": 2, "later": 6, "change": 4, "ratio": 3},
        {"forward": 2, "earlier": 0, "later": 4, "change": 4, "ratio": None, "reason": "zero_baseline"},
        {"forward": 3, "reason": "unobserved"},
        {"forward": 4, "reason": "unexpected_pass_count"},
    ]
    assert (child["paired"], child["omitted"], child["peak_ratio"]) == (1, 3, 3)
    assert set(detail["not_checked"]) == {"unobserved", "bypassed", "zero_baseline", "unexpected_pass_count"}


class Pairs(Loop):
    def forward(self, a, b):
        return self.shared(self.weight * a).sum() + self.shared(self.weight * b).sum()


def test_routing_compares_assignment_shares_only_on_matched_populations():
    model, sink = Pairs(), tq.MemorySink()
    x = torch.tensor([[1.]] * 8 + [[-1.]] * 2)
    with tq.init(model, sink=sink, routers={"shared.route": tq.Router(2, point="requested")},
                 passes=tq.Passes("shared", expected=2, same_population=True), auto_step=False) as session:
        model(x, -x)
        model(x, x.flip(0))
        model(x, x[:5])
        model(x[:0], x[:0])
        session.step()
    row, = sink.records
    detail = tq.pass_diagnostics(row)
    route, = detail["targets"]
    assert route["pairs"] == [
        {"forward": 1, "totals": [10, 10], "changes": [-6, 6], "distance": pytest.approx(.6)},
        {"forward": 2, "totals": [10, 10], "changes": [0, 0], "distance": 0},
        {"forward": 3, "reason": "population_mismatch"},
        {"forward": 4, "reason": "empty_population"},
    ]
    assert (route["paired"], route["omitted"]) == (2, 2)
    first, second = row["passes"]["targets"][0]["calls"][:2]
    second["point"] = "dispatched"
    assert tq.pass_diagnostics(row)["targets"][0]["pairs"][0]["reason"] == "incompatible_routing"
    second["point"] = first["point"]
    second["counts"] = [1, 8]
    assert tq.pass_diagnostics(row)["targets"][0]["pairs"][0]["reason"] == "incomplete_population"


def test_only_complete_forwards_survive_overflow_out_of_scope_calls_and_probes():
    model, sink = Loop(), tq.MemorySink()
    x = torch.ones(1, 1)
    with capture(model, sink, auto_step=False, probe=x * 1e4, probe_every=1) as session:
        for _ in range(65):
            model(x)
        session.step()
        model.shared(x)
        model(x)
        session.step()
        model.eval()
        with torch.no_grad():
            model(x * 1e5)
        model.train()
        model(x)
        session.step()
    overflow, outside, clean = map(tq.pass_diagnostics, sink.records)
    assert all("probe" in row for row in sink.records)
    assert overflow["forwards"] == [3] * 64
    assert overflow["not_checked"] == ["capture_limit"]
    assert outside["not_checked"] == ["ambiguous_boundary"]
    assert outside["forwards"] == [3]
    assert clean["not_checked"] == []
    assert clean["forwards"] == [3]
    assert clean["targets"][0]["by_pass"][2]["peak"] == 3


def test_no_total_or_malformed_measurement_can_supply_a_pass():
    model, sink = Loop(), tq.MemorySink()
    with capture(model, sink, auto_step=False) as session:
        model(torch.ones(1, 1))
        session.step()
    row, = sink.records
    assert tq.pass_diagnostics({"moe": row["moe"], "layers": row["layers"]}) is None
    source = row["passes"]
    first, second = source["targets"]
    call = first["calls"][0]
    router = second["calls"][0]
    for data, key, value in (
        (source, "expected", True), (source, "forwards", [3] * 65), (source, "same_population", 1),
        (source, "targets", [first, first]), (source, "not_checked", ["arbitrary"]),
        (first, "calls", [call, call]), (call, "l2", float("inf")), (call, "mean", 2**2048),
        (call, "ordinal", 4), (call, "forward", 0), (router, "counts", [True, 0]),
        (router, "counts", [-1, 1]), (router, "counts", []), (router, "form", "scores_bad"),
    ):
        saved = data[key]
        data[key] = value
        assert tq.pass_diagnostics(row) == {"not_checked": ["invalid_passes"]}
        data[key] = saved
    assert tq.pass_diagnostics(row)["not_checked"] == []


@pytest.mark.parametrize("compiled", [False, True])
def test_passes_do_not_change_gradients_rng_or_replay_64_microbatches(compiled):
    from torch.utils.checkpoint import checkpoint

    class Checkpointed(Loop):
        def forward(self, x):
            x = torch.nn.functional.dropout(x * self.weight, p=.125)
            return sum(checkpoint(self.shared, x * k, use_reentrant=False).sigmoid() for k in (9, 2, -1))

    def run(enabled):
        torch.manual_seed(7)
        torch._dynamo.reset()
        model, sink = Checkpointed(), tq.MemorySink()
        x = torch.tensor([[1.]] * 8 + [[-1.]] * 2)
        with tq.init(model, sink=sink, enabled=enabled, layers=["shared"],
                     routers={"shared.route": tq.Router(128, point="requested")}, every=1,
                     passes=tq.Passes("shared", expected=3, same_population=True), auto_step=False) as session:
            runner = torch.compile(model, fullgraph=True, backend="aot_eager") if compiled else model
            outputs = []
            for _ in range(64):
                out = runner(x)
                out.sum().backward()
                outputs.append(out.detach())
            session.step()
        return torch.stack(outputs), model.weight.grad, torch.random.get_rng_state(), sink.records

    try:
        bare = run(False)
        captured = run(True)
    finally:
        torch._dynamo.reset()
    for a, b in zip(bare[:3], captured[:3], strict=True):
        torch.testing.assert_close(a, b)
    assert bare[-1] == []
    row, = captured[-1]
    detail = tq.pass_diagnostics(row)
    assert detail["not_checked"] == []
    assert detail["forwards"] == [3] * 64
    block, router = detail["targets"]
    assert block["readable"] == router["readable"] == 192
    assert block["by_pass"][0]["peak"] == pytest.approx(9 / .875)
    assert len(router["calls"][0]["counts"]) == 128
    assert sum(router["calls"][0]["counts"]) == 10


def test_reports_reject_altered_values_and_private_names(tmp_path):
    from tensorquill.evidence_passes import checked_passes

    model = ConditionalLoop()
    path = tmp_path / "trial.rank0.jsonl"
    with tq.init(model, sink=tq.JsonlSink(path), run_id="trial", layers=["shared.proj"],
                 passes=tq.Passes("shared", expected=3, same_population=True), auto_step=False) as session:
        model((5, "ordinary"), (1, "skip"), (3, "ordinary"))
        session.step()
    row = json.loads(path.read_text())
    assert session.manifest["capture"]["passes"]["block"] == "shared"
    projected = tq.pass_diagnostics(row)
    assert checked_passes(json.loads(json.dumps(projected))) == projected
    assert projected["not_checked"] == ["unobserved"]
    projected["targets"][0]["pairs"][0]["ratio"] = .8
    assert checked_passes(projected) is None
    projected = tq.pass_diagnostics(row)
    projected["targets"][0]["calls"][1]["pass"] = True
    assert checked_passes(projected) is None
    row["passes"]["targets"][0]["name"] = "/home/alice/private/data"
    assert tq.pass_diagnostics(row) == {"not_checked": ["invalid_passes"]}


def test_a_prepared_accelerator_and_a_plain_loop_record_the_same_32_forwards():
    accelerate = pytest.importorskip("accelerate")
    from tensorquill.integrations.accelerator import watch_accelerator

    def run(accelerator=None):
        model, sink = Loop(), tq.MemorySink()
        optimizer = torch.optim.SGD(model.parameters(), lr=.001)
        if accelerator:
            model, optimizer = accelerator.prepare(model, optimizer)
        with capture(model, sink) as session:
            if accelerator:
                watch_accelerator(session, accelerator=accelerator, count_microbatches=True, loss_name=None)
            x = torch.tensor([[1.]] * 8 + [[-1.]] * 2)
            for index in range(32):
                data = x * (10 if index == 9 else 1)
                if accelerator:
                    with accelerator.accumulate(model):
                        accelerator.backward(model(data).sum())
                        optimizer.step()
                        optimizer.zero_grad()
                else:
                    (model(data).sum() / 32).backward()
            if accelerator is None:
                session.record_microbatches(32)
                optimizer.step()
        row, = sink.records
        assert row["microbatches"] == 32
        detail = tq.pass_diagnostics(row)
        assert detail["forwards"] == [3] * 32
        assert detail["targets"][0]["by_pass"][0]["peak_forward"] == 10
        return detail

    assert run(accelerate.Accelerator(cpu=True, gradient_accumulation_steps=32)) == run()


@pytest.mark.parametrize("reentrant", [False, True])
def test_backward_replaying_an_already_compiled_block_never_enters_the_pass_record(reentrant):
    from torch.utils.checkpoint import checkpoint

    class Nonlinear(Shared):
        def forward(self, x):
            return super().forward(x).sigmoid()

    class Replay(Loop):
        def forward(self, x):
            return sum(checkpoint(self.shared, x * self.weight * c, use_reentrant=reentrant) for c in (5, 2, 1))

    torch._dynamo.reset()
    model, sink = Replay(), tq.MemorySink()
    model.shared = Nonlinear()
    try:
        with capture(model, sink, auto_step=False) as session:
            model.shared.compile(backend="aot_eager", fullgraph=True)
            model(torch.ones(2, 1)).sum().backward()
            session.step()
    finally:
        torch._dynamo.reset()
    row, = sink.records
    detail = tq.pass_diagnostics(row)
    assert detail["not_checked"] == []
    assert detail["forwards"] == [3]
    assert [v["mean"] for v in detail["targets"][0]["calls"]] == torch.tensor([5., 2., 1.]).sigmoid().tolist()
    assert [v["counts"] for v in detail["targets"][1]["calls"]] == [[2, 0]] * 3


def test_unreadable_middle_output_survives_but_never_shifts_the_last_call():
    class SometimesReadable(nn.Module):
        def forward(self, x, read=True):
            return x if read else {"nested": [x]}

    class Model(Loop):
        def forward(self, x):
            x = x * self.weight
            return (self.shared(x) + self.shared(x * 20, False)["nested"][0] + self.shared(x * 3))

    model, sink = Model(), tq.MemorySink()
    model.shared = SometimesReadable()
    with tq.init(model, sink=sink, layers=["shared"], passes=tq.Passes("shared", 3, True),
                 auto_step=False) as session:
        out = model(torch.ones(1))
        out.sum().backward()
        session.step()
    assert model.weight.grad == 24
    row, = sink.records
    detail = tq.pass_diagnostics(row)
    assert detail["not_checked"] == ["unreadable"]
    target, = detail["targets"]
    assert (target["observed"], target["readable"]) == (3, 2)
    assert target["calls"][1]["reason"] == "unreadable"
    assert (target["calls"][2]["pass"], target["calls"][2]["mean"]) == (3, 3)
    assert target["pairs"][0]["ratio"] == 3


def test_concurrent_models_and_reinitialization_keep_attempts_and_held_steps_separate():
    model, other = Loop(), Loop()
    x = torch.ones(1, 1)
    first, peer, second, last = (tq.MemorySink() for _ in range(4))
    with capture(model, first, auto_step=False, run_id="reuse") as a, capture(other, peer, auto_step=False) as b:
        model(x * 9)
        other(x * 7)
        a.step()
        b.step()
        model(x * 11)
        a.step()
        a.flush()
        model(x * 83)
    with capture(model, second, auto_step=False, run_id="reuse") as s:
        with s.not_a_step():
            model(x * 73)
        model(x * 5)
        s.step()
    with tq.init(model, sink=last, layers=["shared"], routers={"shared.route": tq.Router(2, point="requested")},
                 passes=tq.Passes("shared", expected=2), auto_step=False) as s:
        model(x * 4)
        s.step()
    assert first.records[0]["attempt"] != second.records[0]["attempt"]
    assert first.records[0]["step"] == second.records[0]["step"]
    details = [tq.pass_diagnostics(r) for sink in (first, peer, second, last) for r in sink.records]
    assert [d["forwards"] for d in details] == [[3]] * 5
    assert [d["targets"][0]["calls"][0]["amax"] for d in details] == [9, 11, 7, 5, 4]
    assert details[-1]["not_checked"] == ["unexpected_pass_count"]


def test_a_second_conditional_child_call_keeps_both_values_without_arbitrarily_pairing_one():
    class Reuse(Conditional):
        def forward(self, x, use="ordinary"):
            if use == "twice":
                return self.proj(x) + self.proj(2 * x)
            return self.proj(x)

    model, sink = ConditionalLoop(), tq.MemorySink()
    model.shared = Reuse()
    with tq.init(model, sink=sink, layers=["shared", "shared.proj"], passes=tq.Passes("shared", 3, True),
                 auto_step=False) as s:
        model((3, "twice"), (4, "ordinary"), (6, "ordinary"))
        s.step()
    row, = sink.records
    detail = tq.pass_diagnostics(row)
    assert detail["not_checked"] == ["multiple_calls"]
    block, child = detail["targets"]
    assert block["pairs"][0]["ratio"] == pytest.approx(6 / 9)
    assert [v["mean"] for v in child["calls"]] == [3, 6, 4, 6]
    assert [v["invocation"] for v in child["calls"][:2]] == [1, 2]
    assert (child["observed"], child["readable"], child["missing"]) == (4, 4, 0)
    assert child["pairs"] == [{"forward": 1, "reason": "multiple_calls"}]


def test_known_absence_and_unknown_expectations_remain_distinct():
    class Skips(Loop):
        def forward(self, x):
            return self.weight * x

    model = Skips()
    for expected in (None, 0):
        sink = tq.MemorySink()
        with tq.init(model, sink=sink, layers=["shared"], auto_step=False, passes=tq.Passes("shared", expected)) as s:
            model(torch.ones(1))
            s.step()
        row, = sink.records
        detail = tq.pass_diagnostics(row)
        assert detail["forwards"] == [0]
        target, = detail["targets"]
        assert target["expected_calls"] == expected
        assert (target["observed"], target["paired"]) == (0, 0)
        assert detail["not_checked"] == (["unknown_expectation"] if expected is None else [])


def test_pass_write_failure_does_not_interrupt_training_or_remove_aggregates(monkeypatch):
    model, sink = Loop(), tq.MemorySink()
    fail = []

    def refuse(*args):
        fail.append(True)
        raise RuntimeError("sensitive exception detail")

    with capture(model, sink, auto_step=False) as s:
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "scatter_", refuse)
            model(torch.ones(2, 1)).sum().backward()
        s.step()
        model(torch.ones(2, 1))
        s.step()
    assert fail and model.weight.grad is not None
    broken, clean = sink.records
    assert broken["moe"] == clean["moe"] == {"shared.route": [4, 2]}
    assert broken["layers"] == clean["layers"]
    assert "sensitive" not in repr(broken)
    assert tq.pass_diagnostics(broken)["not_checked"]
    assert tq.pass_diagnostics(clean)["not_checked"] == []


def test_representable_pass_norms_survive_extreme_intermediate_squares():
    model, sink = Pairs(), tq.MemorySink()
    with tq.init(model, sink=sink, layers=["shared"], auto_step=False,
                 passes=tq.Passes("shared", 2, True)) as session:
        for value in (1e-30, 1e30):
            x = torch.full((2, 1), value)
            model(x, x * 2)
        session.step()
    row, = sink.records
    detail = tq.pass_diagnostics(row)
    assert detail["not_checked"] == []
    target, = detail["targets"]
    for pair, scale in zip(target["pairs"], (1e-30, 1e30), strict=True):
        assert pair["earlier"] == pytest.approx(2 ** .5 * scale, rel=1e-6, abs=0)
        assert pair["later"] == pytest.approx(2 ** 1.5 * scale, rel=1e-6, abs=0)
        assert pair["ratio"] == pytest.approx(2)
    assert row["layers"]["shared"]["abs_max"] == pytest.approx(2e30)


def test_nonzero_activation_outside_float32_range_cannot_supply_a_zero_baseline():
    model, sink = Pairs(), tq.MemorySink()
    with tq.init(model, sink=sink, layers=["shared"], auto_step=False,
                 passes=tq.Passes("shared", 2, True)) as session:
        x = torch.full((2, 1), 1e-90, dtype=torch.float64)
        model(x, torch.ones_like(x))
        model(torch.zeros_like(x), torch.ones_like(x))
        session.step()
    row, = sink.records
    target, = tq.pass_diagnostics(row)["targets"]
    assert [pair["reason"] for pair in target["pairs"]] == ["unreadable", "zero_baseline"]
    assert target["readable"] == 3


def test_ambiguous_reentry_preserves_the_outer_forward_position_and_expected_calls():
    class Reentrant(Pairs):
        def forward(self, a, b, nested=False):
            return self(a, b) if nested else super().forward(a, b)

    model, sink = Reentrant(), tq.MemorySink()
    x = torch.ones(2, 1)
    with tq.init(model, sink=sink, layers=["shared"], auto_step=False,
                 passes=tq.Passes("shared", 2, True)) as session:
        model(100 * x, 300 * x, nested=True)
        model(x, 2 * x)
        session.step()
    row, = sink.records
    detail = tq.pass_diagnostics(row)
    assert detail["forwards"] == [0, 2]
    assert detail["not_checked"] == ["ambiguous_boundary", "unexpected_pass_count"]
    target, = detail["targets"]
    assert (target["expected_calls"], target["observed"], target["missing"]) == (4, 2, 2)
    assert [value["forward"] for value in target["calls"]] == [2, 2]
    assert [item["peak_forward"] for item in target["by_pass"]] == [2, 2]
    assert (target["paired"], target["omitted"]) == (1, 1)
    assert target["pairs"][0] == {"forward": 1, "reason": "unexpected_pass_count"}
    assert target["pairs"][1]["ratio"] == pytest.approx(2)
    assert row["layers"]["shared"]["abs_max"] == 300


@pytest.mark.parametrize("place", ["marker", "append", "activation", "routing"])
def test_pass_capture_propagates_job_alarms_and_contains_local_timeouts(place, monkeypatch):
    import signal

    from tensorquill import capture_passes

    if not hasattr(signal, "SIGALRM"):
        pytest.skip("no SIGALRM on this platform")
    model, sink = Loop(), tq.MemorySink()
    x = torch.ones(2, 1)
    alarm = TimeoutError("job deadline")
    armed = place in ("marker", "append")

    def arm(module, args, output):
        nonlocal armed
        armed = True

    def handler(signum, frame):
        raise alarm

    def interrupt(send):
        nonlocal armed
        armed = place in ("marker", "append")
        owner, name = (capture_passes, "_evaluating") if place == "marker" else (torch.Tensor, "scatter_")
        original = getattr(owner, name)
        fired = []

        def once(*args, **kwargs):
            if armed and not fired:
                fired.append(True)
                if send:
                    signal.raise_signal(signal.SIGALRM)
                else:
                    raise alarm
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(owner, name, once)
            model(x)
        assert fired

    if place == "activation":
        model.shared.register_forward_hook(arm)
    elif place == "routing":
        model.shared.route.register_forward_hook(arm)
    previous = signal.signal(signal.SIGALRM, handler)
    try:
        with capture(model, sink, auto_step=False) as session:
            with pytest.raises(TimeoutError) as raised, session.not_a_step():
                interrupt(True)
            assert raised.value is alarm
            interrupt(False)
            session.step()
            model(x)
            session.step()
    finally:
        signal.signal(signal.SIGALRM, previous)
    local, clean = sink.records
    assert local["moe"] == clean["moe"] == {"shared.route": [4, 2]}
    assert local["layers"] == clean["layers"]
    gap = "ambiguous_boundary" if place == "marker" else "capture_limit"
    assert gap in tq.pass_diagnostics(local)["not_checked"]
    assert tq.pass_diagnostics(clean)["not_checked"] == []
