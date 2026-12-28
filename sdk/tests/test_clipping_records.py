"""What a step's record says of gradient clipping: `clip_calls` (wave AE, section 1), clipping inside
a compiled optimizer step (lane AD3), and a parameter unfrozen just before `clip_grad_norm_` (wave
AO, BUG-26).
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.flight import record_to_row, row_to_record
from tensorquill.sink import MemorySink


# ==== Lane AE5: WAVE_AE_CONTRACT.md section 1 =====================================================
# Section 1: `clip_calls` on a step's record when more than one `clip_grad_norm_` call covering the
# session's parameters ran in the step (lane AD3's `l20_two_clips.py`).


# Keys that differ between two runs of one loop whatever is captured.
_RUN_KEYS = {"ts", "attempt", "step_time", "data_wait", "run_id"}


def _same(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in _RUN_KEYS}


# --- Section 1: clip_calls -------------------------------------------------------------------


class _TwoGroups(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4, bias=False)
        self.b = nn.Linear(4, 1, bias=False)

    def forward(self, x):
        return self.b(self.a(x)).sum()


def _groups() -> _TwoGroups:
    torch.manual_seed(0)
    m = _TwoGroups()
    with torch.no_grad():
        m.a.weight.fill_(1.0)
        m.b.weight.fill_(0.05)  # gradient norms: a 0.40, b 16.0 (lane AD3's l20_two_clips.py)
    return m


def _clip(m: _TwoGroups, how: str) -> None:
    if how == "two":
        torch.nn.utils.clip_grad_norm_(m.a.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(m.b.parameters(), 1.0)
    elif how == "one":
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)


def _clip_run(plan: list[str], **init) -> list[dict]:
    m = _groups()
    sink = tensorquill.MemorySink()
    opt = torch.optim.SGD(m.parameters(), lr=0.0)  # weights stay, so every step clips the same norms
    with tensorquill.init(m, sink=sink, every=8, weights=False, **init):
        for how in plan:
            opt.zero_grad()
            m(torch.ones(2, 4)).backward()
            _clip(m, how)
            opt.step()
    return sink.records


def test_two_clip_calls_on_separate_groups_write_clip_calls():
    (record,) = _clip_run(["two"])
    assert record["clip_calls"] == 2
    assert record["clip_grad_norm"] == pytest.approx(math.sqrt(0.4**2 + 16.0**2), rel=1e-6)  # 16.0050, as on the base
    assert record["clip_grad_norm"] == pytest.approx(16.0050, abs=1e-4)


def test_one_clip_call_over_both_groups_writes_no_key():
    two, one = _clip_run(["two", "one"])
    assert two["clip_calls"] == 2  # the same run's step that clipped twice
    assert "clip_calls" not in one
    assert one["clip_grad_norm"] == pytest.approx(two["clip_grad_norm"], rel=1e-6)
    # With one call, the record is the one a run without the two-call step writes.
    (alone,) = _clip_run(["one"])
    assert _same(one) | {"step": 0} == _same(alone)


def test_a_step_that_does_not_clip_after_one_that_clipped_twice_has_no_key():
    records = _clip_run(["two", "none", "two", "two"])
    assert [r.get("clip_calls") for r in records] == [2, None, 2, 2]  # each step's own count
    assert "clip_grad_norm" not in records[1]


def test_clipping_inside_a_compiled_step_writes_no_clip_calls():
    torch._dynamo.reset()
    m = _groups()
    sink = tensorquill.MemorySink()
    opt = torch.optim.SGD(m.parameters(), lr=0.0)

    @torch.compile(backend="eager")
    def clip_twice():
        torch.nn.utils.clip_grad_norm_(m.a.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(m.b.parameters(), 1.0)

    with tensorquill.init(m, sink=sink, every=8, weights=False):
        for compiled in (True, True, False):
            opt.zero_grad()
            m(torch.ones(2, 4)).backward()
            clip_twice() if compiled else _clip(m, "two")
            opt.step()
    compiled_a, compiled_b, eager = sink.records
    # The count is not known in a compiled step: no key, whatever the number of calls.
    assert "clip_calls" not in compiled_a and "clip_calls" not in compiled_b
    assert compiled_a["clip_grad_norm"] == pytest.approx(16.0050, abs=1e-4)
    assert eager["clip_calls"] == 2


@pytest.mark.parametrize("plan", ["a", "b", "ab", "ba", "aba"])
def test_every_clip_call_inside_a_compiled_step_is_recorded_whichever_group_it_clips(plan):
    # Dynamo of PyTorch 2.11 (and, from the same wrong value in CI, 2.12 and 2.13) traces
    # `set.isdisjoint(iterator)` through a polyfill that compares the iterator with the set's first element alone,
    # so a compiled call was recorded only when it clipped the parameter that came first in the session's set of
    # ids: group b alone recorded nothing, and "ab" recorded group a's 0.40 for 16.005 (seen on PyTorch 2.11.0,
    # CPU, eager and inductor, Dec 27, 2026).
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    m = _groups()
    sink = tensorquill.MemorySink()
    opt = torch.optim.SGD(m.parameters(), lr=0.0)

    @torch.compile(backend="eager")
    def clip():
        for group in plan:
            torch.nn.utils.clip_grad_norm_(getattr(m, group).parameters(), 1.0)

    counters.clear()
    graphs = []
    with tensorquill.init(m, sink=sink, every=8, weights=False):
        for _ in range(3):
            opt.zero_grad()
            m(torch.ones(2, 4)).backward()
            before = counters["stats"]["unique_graphs"]
            clip()
            graphs.append(counters["stats"]["unique_graphs"] - before)
            opt.step()
    torch._dynamo.reset()
    norms = {"a": 0.4, "b": 16.0}
    expected = math.sqrt(sum(norms[group] ** 2 for group in plan))
    assert [r.get("clip_grad_norm") for r in sink.records] == pytest.approx([expected] * 3, rel=1e-6)
    assert all("clip_calls" not in r for r in sink.records)
    assert sum(graphs[1:]) == 0, graphs  # nothing compiles again after the first step


def test_clip_calls_and_step_skipped_part_travel_through_extra_json():
    record = {"schema_version": 1, "run_id": "r", "rank": 0, "step": 3, "clip_grad_norm": 16.005,
              "clip_calls": 2, "step_skipped": True, "step_skipped_by": "scaler",
              "step_skipped_part": {"skipped": 1, "of": 2}}
    row = record_to_row(record)
    assert "clip_calls" in row["extra_json"] and "step_skipped_part" in row["extra_json"]
    back = row_to_record(row)
    assert back["clip_calls"] == 2
    assert back["step_skipped_part"] == {"skipped": 1, "of": 2}
    assert back["step_skipped"] is True and back["step_skipped_by"] == "scaler"


# ==== Lane AD3 (wave AD), item 5 ==================================================================
# Clipping inside a compiled optimizer step no longer recompiles at every step. Every test here
# failed on `eb5a71b` and passes with the lane's change.


# --- Router counting in proportion to the assignments ----------------------------------------------





# --- Item 5: clipping inside a compiled optimizer step ---------------------------------------------


def test_clipping_inside_a_compiled_step_does_not_recompile_at_every_step():
    # Before, `record_grad_norm` read and wrote its call count while traced, Dynamo guarded on the
    # count, and the step recompiled at steps 1 to 7, then hit the recompile limit and ran eagerly.
    # The control without TensorQuill compiles once; so does the watched step now.
    from torch._dynamo.utils import counters

    def run(watched):
        torch._dynamo.reset()
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1))
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, sink=sink, every=5) if watched else None

        @torch.compile(backend="eager")
        def update():
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        counters.clear()
        graphs, truth = [], []
        for _ in range(10):
            model(torch.randn(4, 8)).pow(2).mean().backward()
            truth.append(math.sqrt(sum(float(p.grad.norm()) ** 2 for p in model.parameters())))
            before = counters["stats"]["unique_graphs"]
            update()
            graphs.append(counters["stats"]["unique_graphs"] - before)
            opt.zero_grad()
        if session is not None:
            session.close()
        torch._dynamo.reset()
        return graphs, [r.get("clip_grad_norm") for r in sink.records], truth

    control, _, _ = run(False)
    graphs, clips, truth = run(True)
    assert sum(graphs[1:]) == 0 and sum(control[1:]) == 0, (graphs, control)  # nothing compiles after the first step
    assert clips == pytest.approx(truth, rel=1e-5)  # and the recorded pre-clipping norm is the true one

    # The first step against the control. What was observed, on CPU with the `eager` backend (Nov 23, 2026):
    # - PyTorch 2.15.0: `clip_grad_norm_` compiled alone makes a graph, and the watched step compiles as
    #   many graphs as the control.
    # - PyTorch 2.6.0: `clip_grad_norm_` compiled alone makes no graph (Dynamo breaks on
    #   `_group_tensors_by_device_and_dtype`), and the watched step compiles one graph more than the
    #   control: TensorQuill's own reading of the pre-clipping norm, once (accepted by the author as a
    #   documented difference).
    # The clip alone was measured on these two versions only, so the rule follows what this PyTorch does
    # with the clip alone, not its version: where the clip compiles, exact parity with the control; where it compiles
    # nothing, the same count or one more, never more than one.
    def clip_alone() -> int:
        torch._dynamo.reset()
        plain = nn.Linear(4, 1)
        plain(torch.randn(2, 4)).sum().backward()
        counters.clear()
        torch.compile(lambda: torch.nn.utils.clip_grad_norm_(plain.parameters(), 1.0), backend="eager")()
        made = counters["stats"]["unique_graphs"]
        torch._dynamo.reset()
        return made

    clip_graphs = clip_alone()
    difference = graphs[0] - control[0]
    if clip_graphs >= 1:
        assert difference == 0, (graphs, control, clip_graphs)
    else:
        assert difference in (0, 1), (graphs, control, clip_graphs)


def test_a_fullgraph_compiled_clip_no_longer_raises_into_training_at_the_recompile_limit():
    # Before, each step recompiled on the call count, and under fullgraph=True the eighth step raised
    # FailOnRecompileLimitHit out of the user's training step. Now it compiles once.
    from torch._dynamo.utils import counters

    # PyTorch's own limit, checked with no TensorQuill session open: on PyTorch 2.6, Dynamo cannot trace
    # `clip_grad_norm_` under fullgraph=True at all (`_group_tensors_by_device_and_dtype` returns a dict).
    torch._dynamo.reset()
    plain = nn.Linear(4, 1)
    plain(torch.randn(2, 4)).sum().backward()
    try:
        torch.compile(lambda: torch.nn.utils.clip_grad_norm_(plain.parameters(), 1.0), backend="eager", fullgraph=True)()
    except Exception as error:  # noqa: BLE001  whatever Dynamo raises there
        torch._dynamo.reset()
        pytest.skip(f"this PyTorch cannot compile clip_grad_norm_ under fullgraph=True without TensorQuill either: {type(error).__name__}")

    torch._dynamo.reset()
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=5)

    @torch.compile(backend="eager", fullgraph=True)
    def clip():
        return torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    counters.clear()
    try:
        for _ in range(10):
            model(torch.randn(4, 8)).pow(2).mean().backward()
            clip()
            opt.step()
            opt.zero_grad()
    finally:
        session.close()
        torch._dynamo.reset()
    assert counters["stats"]["unique_graphs"] == 1
    assert len(sink.records) == 10 and all("clip_grad_norm" in r for r in sink.records)


# --- Item 7 (contract part 7): `layers_not_read` and `moe_source` on the record ---------------------





# ==== Wave AO, lane AO-1: BUG-26 ==================================================================
# Committed failing before its fix on `453f1e2`.


# ---- BUG-26, the clipping wrapper: a parameter unfrozen before `clip_grad_norm_` ------------------
#
# A parameter frozen at `init` joins the session's trainable ones at the optimizer's step
# (`_take_unfrozen`), after `clip_grad_norm_` ran, so the wrapper did not match it on the step it was
# unfrozen and `clip_grad_norm` was missing there. It counts once it is trainable, as at that step.


def _one_step(model, optimizer, clip, *, inputs=None):
    model(torch.ones(2, 4) if inputs is None else inputs).sum().backward()
    norm = clip()
    optimizer.step()
    optimizer.zero_grad()
    return norm


def _quiet_init(model, sink, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # every parameter frozen at `init` is warned of
        return tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, **options)


def test_a_parameter_unfrozen_just_before_clipping_has_its_norm_recorded_on_that_step():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    for p in model.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = MemorySink()
    with _quiet_init(model, sink):
        for p in model.parameters():
            p.requires_grad_(True)
        norm = _one_step(model, optimizer, lambda: torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5))
        _one_step(model, optimizer, lambda: torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5))
    assert [r["step"] for r in sink.records] == [0, 1]
    assert sink.records[0].get("clip_grad_norm") == pytest.approx(float(norm), rel=1e-6, abs=0)
    assert "clip_grad_norm" in sink.records[1]


def test_a_lora_like_model_clipping_only_its_newly_unfrozen_part_is_recorded():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    for p in model[1].parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = MemorySink()
    with _quiet_init(model, sink):
        for p in model[1].parameters():
            p.requires_grad_(True)
        norm = _one_step(model, optimizer, lambda: torch.nn.utils.clip_grad_norm_(model[1].parameters(), 0.5))
    assert sink.records[0].get("clip_grad_norm") == pytest.approx(float(norm), rel=1e-6, abs=0)


def test_a_clip_over_parameters_still_frozen_or_of_another_model_records_nothing():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    for p in model[1].parameters():
        p.requires_grad_(False)
    other = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model[0].parameters(), lr=0.01)
    sink = MemorySink()
    with _quiet_init(model, sink):
        def clip():
            torch.nn.utils.clip_grad_norm_(model[1].parameters(), 0.5)  # frozen still
            other(torch.ones(1, 4)).sum().backward()
            torch.nn.utils.clip_grad_norm_(other.parameters(), 0.5)  # not this model's
        _one_step(model, optimizer, clip)
    assert "clip_grad_norm" not in sink.records[0]


# --- A total norm that is a DTensor ----------------------------------------------------------------


@pytest.fixture
def one_rank():
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed and no process group yet")
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("enabled", [True, False])
def test_excluded_clipping_preserves_outer_markers_and_leaves_no_inner_marker(enabled):
    model = nn.Linear(1, 1)
    sink = MemorySink()
    with tensorquill.init(model, sink=sink, auto_step=False, enabled=enabled) as session:
        outer = session.before_clip(model.weight)
        with session.not_a_step():
            session.record_grad_norm(7)
        outer.record(3)
        session.step()
        with session.not_a_step():
            with session.not_a_step():
                inner = session.before_clip(model.weight)
        inner.record(4)
        session.step()
    assert [row.get("clip_grad_norm") for row in sink.records] == ([3, None] if enabled else [])


def _norm_as(placement: str):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Partial, Replicate

    mesh = init_device_mesh("cpu", (1,))
    return DTensor.from_local(torch.tensor(3.0), mesh, [Replicate() if placement == "replicate" else Partial()])


def _sub_mesh_rank(rank: int, out: str, port: str) -> None:
    """One of two Gloo ranks: a norm placed `Replicate` on the mesh of both ranks, then one placed `Replicate` on a
    mesh of this rank alone (a slice of a 2 x 1 mesh, as one pipeline stage holds), each given to `record_grad_norm`
    on a step of its own."""
    import os
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate

    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", port
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        world = init_device_mesh("cpu", (2,))
        stage = init_device_mesh("cpu", (2, 1), mesh_dim_names=("stage", "shard"))["shard"]
        model = nn.Linear(4, 1)
        session = tensorquill.init(model, run_id="r", sink=tensorquill.JsonlSink(f"{out}/r.{rank}.jsonl"),
                                   auto_step=False, every=1, heartbeat_seconds=None, stack_seconds=None, quiet=True)
        for step, mesh in enumerate((world, stage), start=1):
            model(torch.ones(1, 4)).sum().backward()
            session.record_grad_norm(DTensor.from_local(torch.tensor(3.0), mesh, [Replicate()]))
            session.step(step=step)
        session.close()
    finally:
        dist.destroy_process_group()


def test_a_norm_replicated_on_a_mesh_smaller_than_the_job_is_recorded_but_not_marked_the_jobs(tmp_path):
    """On two Gloo ranks, a norm `Replicate` on the mesh of both is the job's and is marked so; one `Replicate` on
    a mesh of one rank (one pipeline stage's) is that mesh's total, the same only on its own rank: it is recorded on
    each rank and not marked."""
    import json

    import torch.distributed as dist
    import torch.multiprocessing as mp
    from _ports import free_port

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("needs torch.distributed with Gloo")
    mp.start_processes(_sub_mesh_rank, args=(str(tmp_path), str(free_port())), nprocs=2, start_method="spawn")
    for rank in (0, 1):
        lines = (tmp_path / f"r.{rank}.jsonl").read_text().splitlines()
        records = [r for r in map(json.loads, lines) if "step" in r and r.get("seq") is None]
        assert [(r["step"], r["clip_grad_norm"], r.get("clip_grad_norm_whole")) for r in records] == [
            (1, 3.0, True), (2, 3.0, None)]


@pytest.mark.parametrize("placement", ["replicate", "partial"])
def test_a_total_norm_that_is_a_dtensor_is_the_jobs_when_replicated_and_not_recorded_when_partial(one_rank, placement):
    """A norm placed `Replicate` is the same on every rank of its mesh, the job's total (what `clip_grad_norm_`
    returns under FSDP2), so the record marks it so; one with a `Partial` placement holds only this rank's addend, so
    it is not recorded as the total, and the session says why once."""
    model = nn.Linear(4, 1)
    sink = MemorySink()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="r", sink=sink, auto_step=False, every=1, heartbeat_seconds=None,
                                   quiet=True)
        for step in (1, 2):
            model(torch.ones(1, 4)).sum().backward()
            session.record_grad_norm(_norm_as(placement))
            session.step(step=step)
        session.close()
    said = [str(w.message) for w in caught if "did not record a total gradient norm" in str(w.message)]
    if placement == "replicate":
        assert [(r["clip_grad_norm"], r["clip_grad_norm_whole"]) for r in sink.records] == [(3.0, True)] * 2
        assert said == []
    else:
        assert [r.get("clip_grad_norm") for r in sink.records] == [None, None]
        assert len(said) == 1 and "Partial" in said[0]


def test_watching_a_torch_call_does_not_read_its_scalar_arguments_again(monkeypatch):
    model = nn.Linear(1, 1)
    p = model.weight
    sink = MemorySink()
    reads = []
    norm_type = torch.tensor(2.0)
    limit = torch.tensor(1.0)
    original = torch.Tensor.__float__

    def read(value):
        if value is limit or value is norm_type:
            reads.append(id(value))
        return original(value)

    monkeypatch.setattr(torch.Tensor, "__float__", read)
    class NormType:
        def __float__(self):
            reads.append("custom")
            return 2.0

    p.grad = torch.ones_like(p)
    torch.nn.utils.clip_grad_norm_(p, limit, norm_type)
    torch.nn.utils.clip_grad_norm_(p, 1, NormType())
    expected = reads.copy()
    reads.clear()
    with tensorquill.init(model, sink=sink, auto_step=False) as session:
        p.grad.fill_(1)
        torch.nn.utils.clip_grad_norm_(p, limit, norm_type)
        torch.nn.utils.clip_grad_norm_(p, 1, NormType())
        session.step()
    assert reads == expected


def test_compiled_clip_keeps_parameters_with_missing_gradients_out_of_the_norm():
    from torch._dynamo.utils import counters

    def run(watched):
        torch._dynamo.reset()
        model = nn.Linear(1, 1)
        sink = MemorySink()

        @torch.compile(backend="eager")
        def clip():
            return torch.nn.utils.clip_grad_norm_(model.parameters(), 1)

        with tensorquill.init(model, sink=sink, enabled=watched, auto_step=False,
                              grads=False, weights=False, quiet=True) as session:
            results = []
            graphs = []
            counters.clear()
            for _ in range(3):
                model.weight.grad = torch.full_like(model.weight, 2)
                total = clip()
                results.append((total.item(), model.weight.grad.item(), model.bias.grad))
                session.step()
                graphs.append(counters["stats"]["unique_graphs"])
        torch._dynamo.reset()
        assert graphs == [graphs[0]] * 3
        return results, [record["clip_grad_norm"] for record in sink.records]

    control, _ = run(False)
    actual, norms = run(True)
    assert actual == control
    assert norms == [2] * 3


@pytest.mark.parametrize("details", [False, True])
def test_watched_clipping_preserves_generator_mode_and_exhaustion(details, monkeypatch):
    model = nn.Linear(1, 1)
    model.weight.grad = torch.full_like(model.weight, 2)
    modes = []

    def parameters():
        modes.append(torch.is_grad_enabled())
        yield model.weight

    def run():
        it = parameters()
        value = torch.nn.utils.clip_grad_norm_(it, 10)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.nn.utils.clip_grad_norm_(it, 10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                torch.nn.utils.clip_grad_norm_(it, 10)
            except Warning as error:
                failure = type(error), str(error)
            else:
                failure = None
        return value, [(w.category, str(w.message)) for w in caught], failure

    control = run()
    sink = MemorySink()
    with tensorquill.init(model, sink=sink, auto_step=False, clip_details=details) as session:
        actual = run()
        session.step()
    assert actual == control
    assert modes == [False, False]
    assert sink.records[0]["clip_grad_norm"] == 2

    events = []
    result = torch.tensor(3.0)

    def custom(params, limit):
        events.append(("begin", torch.is_grad_enabled()))
        with torch.no_grad():
            events.append(("consumed", list(params)))
        return result

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", custom)
    with tensorquill.init(model, sink=MemorySink(), auto_step=False, clip_details=details) as session:
        assert torch.nn.utils.clip_grad_norm_(parameters(), 1) is result
        session.step()
    assert events == [("begin", True), ("consumed", [model.weight])]
    assert modes[-1] is False


@pytest.mark.parametrize("details", [False, True])
def test_known_orders_contribute_once_and_an_opaque_order_cannot_leave_a_partial_total(details):
    class L2(float):
        pass

    class Opaque:
        def __init__(self):
            self.reads = 0

        def __float__(self):
            self.reads += 1
            return 2.0

    model = nn.Linear(1, 1)
    sink = MemorySink()
    opaque = Opaque()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tensorquill.init(model, sink=sink, auto_step=False, clip_details=details) as session:
            for order in (torch.tensor(2.), L2(2), opaque):
                model.weight.grad = torch.full_like(model.weight, 3)
                model.bias.grad = torch.full_like(model.bias, 4)
                torch.nn.utils.clip_grad_norm_(model.weight, 1)
                torch.nn.utils.clip_grad_norm_(model.bias, 1, order)
                session.step()
    one, two, unknown = sink.records
    for row in (one, two):
        assert row["clip_grad_norm"] == 5 and row["clip_calls"] == 2
        if details:
            assert row["clipping"]["calls"][1]["norm_type"] == 2
    assert opaque.reads == 1
    assert "clip_grad_norm" not in unknown and "clip_calls" not in unknown
    assert any("norm type" in str(w.message) for w in caught)
    if details:
        first, second = unknown["clipping"]["calls"]
        assert first["norm"] == 3 and second["norm"] == 4 and "norm_type" not in second


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("accelerator_first", [False, True])
def test_mixed_device_clipping_never_moves_norms_or_reports_a_partial_sum(monkeypatch, manual, accelerator_first):
    import threading

    other = "mps" if torch.backends.mps.is_available() else "cpu"
    devices = (other, "cpu") if accelerator_first else ("cpu", other)
    model = nn.ParameterList([nn.Parameter(torch.ones(1, device=device)) for device in devices])
    owner = threading.get_ident()
    transfers = []
    original = torch.Tensor.to

    def watch(value, *args, **kwargs):
        target = args[0] if args else kwargs.get("device")
        if isinstance(target, torch.Tensor):
            target = target.device
        if isinstance(target, (str, torch.device)) and value.device.type != torch.device(target).type:
            transfers.append(threading.get_ident())
        return original(value, *args, **kwargs)

    sink = MemorySink()
    with tensorquill.init(model, sink=sink, layers=(), auto_step=False, grads=False,
                          weights=False, clip_details=True, quiet=True) as session:
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", watch)
            for p, norm in zip(model, (3.0, 4.0)):
                p.grad = torch.full_like(p, norm)
                if manual:
                    session.record_grad_norm(p.grad.norm())
                else:
                    torch.nn.utils.clip_grad_norm_(p, 1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session.step()
    assert owner not in transfers
    (record,) = sink.records
    assert [c["norm"] for c in record["clipping"]["calls"]] == [3, 4]
    if other == "cpu":
        assert record["clip_grad_norm"] == 5 and record["clip_calls"] == 2
    else:
        assert "clip_grad_norm" not in record and "clip_calls" not in record
        assert any("different devices" in str(w.message) for w in caught)


def test_compiled_parameter_generator_runs_in_the_original_grad_mode():
    model = nn.Linear(1, 1)

    def run(enabled):
        torch._dynamo.reset()
        modes = []

        def params():
            modes.append(torch.is_grad_enabled())
            yield model.weight

        @torch.compile(backend="eager")
        def clip():
            return torch.nn.utils.clip_grad_norm_(params(), 1)

        with tensorquill.init(model, enabled=enabled, sink=MemorySink(), quiet=True):
            model.weight.grad = torch.full_like(model.weight, 2)
            result = clip()
        torch._dynamo.reset()
        return result, modes

    assert run(False) == run(True)


def test_custom_clip_receives_opaque_arguments_unchanged(monkeypatch):
    model = nn.Linear(1, 1)
    arguments = []
    result = torch.tensor(1.)

    def custom(params, limit, norm_type):
        arguments.append((params, limit, norm_type))
        return result

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", custom)
    params = list(model.parameters())
    order = torch.tensor(2.)
    huge = 10 ** 400
    with tensorquill.init(model, sink=MemorySink(), quiet=True, clip_details=True):
        assert torch.nn.utils.clip_grad_norm_(params, 1, order) is result
        assert torch.nn.utils.clip_grad_norm_(params, 1, huge) is result
    assert arguments[0][0] is params and arguments[0][2] is order
    assert arguments[1][2] is huge


@pytest.mark.parametrize("details", [False, True])
@pytest.mark.parametrize("source", ["partial", "meta", "device"])
def test_a_late_norm_refusal_cannot_erase_the_next_steps_total(monkeypatch, request, details, source):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    if source == "partial":
        request.getfixturevalue("one_rank")
        norm, reason = _norm_as("partial"), "Partial"
    elif source == "meta":
        norm, reason = torch.tensor(7., device="meta"), "meta"
    elif torch.backends.mps.is_available():
        norm, reason = torch.tensor(7., device="mps"), "different devices"
    else:
        norm, reason = torch.tensor([7.]).to_sparse(), "sparse"

    model = nn.Linear(1, 1)
    sink = MemorySink()
    entered, release = threading.Event(), threading.Event()
    detach = type(norm).detach

    def pause(value):
        if value is norm:
            entered.set()
            assert release.wait(5)
        return detach(value)

    with tensorquill.init(model, sink=sink, auto_step=False, clip_details=details) as session:
        aggregate = session._record_grad_norm

        def delayed(value, *, whole):
            if value is not norm:
                return aggregate(value, whole=whole)
            with monkeypatch.context() as patch:
                patch.setattr(type(norm), "detach", pause)
                return aggregate(value, whole=whole)

        with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
            patch.setattr(session, "_record_grad_norm", delayed)
            pending = pool.submit(session.record_grad_norm, norm)
            try:
                assert entered.wait(5)
                session.step()
                session.record_grad_norm(3)
            finally:
                release.set()
            pending.result(5)
        session.step()
        session.record_grad_norm(4)
        marker = session.before_clip(model.weight, norm_type=object())
        session.record_grad_norm(norm)
        marker.record(norm)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session.step()
    first, second, current = sink.records
    assert "clip_grad_norm" not in first and "clip_grad_norm" not in current
    assert second["clip_grad_norm"] == 3 and "clip_calls" not in second
    assert any(reason in str(w.message) for w in caught)
    if details:
        assert len(first["clipping"]["calls"]) == 1
        assert [call["norm"] for call in second["clipping"]["calls"]] == [3]
        assert len(current["clipping"]["calls"]) == 2 and current["clipping"]["omitted"] == 0
