"""Exercise clipping and device sampling together on a CPU training loop."""

import json
import threading
import weakref
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import tensorquill as tq
import test_system as driver
from tensorquill.evidence_clipping import clipping_update
from tensorquill.sink import end_marker_path, stop_notice_path


def _train(mode, compiled, system=False, details=False):
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    opts = [torch.optim.SGD(layer.parameters(), lr=0.1, momentum=0.9) for layer in model]
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    history, errors, graphs = [], [], []

    def forward(batch):
        return model(batch)

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    sink = tq.MemorySink()
    clips = nn.utils.clip_grad_norm_, nn.utils.clip_grad_value_
    with nullcontext() if mode is None else tq.init(
        model, enabled=mode != "disabled", sink=sink, every=2, quiet=True, scaler=scaler,
        capture="routers" if mode == "routers" else "full", routers={"0": tq.Router(4, top_k=1)},
        system=system, clip_details=details,
    ):
        if mode == "disabled":
            assert nn.utils.clip_grad_norm_ is clips[0]
        if mode == "disabled" or not details:
            assert nn.utils.clip_grad_value_ is clips[1]
        if compiled:
            torch._dynamo.reset()
        run = torch.compile(forward, fullgraph=True, backend=backend) if compiled else forward
        for step, overflow in enumerate([(), (1,), (0, 1), ()]):
            for opt in opts:
                opt.zero_grad()
            loss = run(torch.randn(3, 4)).sum()
            scaler.scale(loss).backward()
            for index in overflow:
                model[index].weight.grad[0, 0] = float("inf")
            norms = []
            for layer, opt in zip(model, opts, strict=True):
                scaler.unscale_(opt)
                if step != 3:
                    try:
                        norms.append(nn.utils.clip_grad_norm_(layer.parameters(), 0.5, error_if_nonfinite=True))
                    except RuntimeError as error:
                        errors.append((step, str(error)))
                assert scaler.step(opt) is None
            scaler.update()
            history.append(deepcopy((loss.detach(), norms, [p.grad for p in model.parameters()],
                                     model.state_dict(), [opt.state_dict() for opt in opts],
                                     scaler.state_dict(), torch.get_rng_state())))
    assert (nn.utils.clip_grad_norm_, nn.utils.clip_grad_value_) == clips
    assert len(graphs) == int(compiled)
    assert [step for step, _ in errors] == [1, 2, 2]
    return history, errors, sink.records


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("mode", ["full", "routers", "disabled"])
def test_collector_options_preserve_scaled_updates(mode, compiled):
    control, failures, _ = _train(None, compiled)
    for system, details in [(False, False), (True, False), (False, True), (True, True)]:
        history, errors, rows = _train(mode, compiled, system, details)
        torch.testing.assert_close(history, control, atol=0, rtol=0)
        assert errors == failures
        if mode == "disabled":
            assert rows == []
            continue
        updates = [clipping_update(row) for row in rows]
        assert [u.step for u in updates] == list(range(4))
        assert [u.application for u in updates] == ["applied", "partial", "skipped", "applied"]
        assert (updates[1].optimizers_skipped, updates[1].optimizers) == (1, 2)
        assert all(sum(row["moe"]["0"]) == 3 for row in rows)
        assert all(bool(row["layers"]) == (mode == "full") for row in rows)
        readings = [row["system"] for row in rows if "system" in row]
        assert len(readings) == int(system)
        if system:
            assert "unavailable" in readings[0]["nvml"]
        if details:
            assert [[c.outcome for c in u.calls] for u in updates] == [
                ["completed", "completed"], ["completed", "failed"], ["failed", "failed"], []]
            assert [c.norm for c in updates[0].calls] == [float(n) for n in control[0][1]]
            assert updates[2].result == "unknown" and updates[3].result == "no_call"
        else:
            assert all(u.incomplete == "absent" and u.result == "unknown" for u in updates)


@pytest.mark.filterwarnings("error")
def test_a_stalled_sink_keeps_detached_calls_and_the_last_written_step(tmp_path, monkeypatch, caplog):
    from tensorquill import capture

    entered, release = threading.Event(), threading.Event()

    class Stalled(tq.JsonlSink):
        def write(self, records):
            entered.set()
            assert release.wait(10)
            super().write(records)

    monkeypatch.setattr(capture, "QUEUE_STEPS", 2)
    path = tmp_path / "stall.rank0.jsonl"
    model = nn.Linear(1, 1, bias=False)
    failure = RuntimeError("training")
    with pytest.raises(RuntimeError) as caught, tq.init(
        model, run_id="stall", every=1, sink=Stalled(path), system=True, clip_details=True,
        auto_step=False, quiet=True,
    ) as session:
        try:
            session.step()
            session.flush()
            assert entered.wait(5)
            refs = []
            for value in range(1, 34):
                model.weight.grad = torch.tensor([[float(value)]])
                norm = nn.utils.clip_grad_norm_([model.weight], 0.5)
                refs.extend([weakref.ref(model.weight.grad), weakref.ref(norm)])
                norm.zero_()
                model.weight.grad.zero_()
                model.zero_grad(set_to_none=True)
                del norm
            session.step()
            session.flush()
            assert all(ref() is None for ref in refs)
            for value in (41, 42, 43):
                session.record_clip_call(value)
                session.step()
                session.flush()
            assert session.writer_error is not None
            raise failure
        finally:
            release.set()
    assert caught.value is failure
    assert sum("behind training" in message for message in caplog.messages) == 1
    rows = [clipping_update(json.loads(line)) for line in path.read_text().splitlines()]
    assert [row.step for row in rows] == [0, 1, 2]
    assert [call.norm for call in rows[1].calls] == list(range(1, 33))
    assert rows[1].omitted == 1
    assert [call.norm for call in rows[2].calls] == [41] and rows[2].omitted == 0
    notice = json.loads(stop_notice_path(path).read_text())
    assert (notice["step"], notice["reason"]) == (2, "writer_behind")
    assert not end_marker_path(path).exists()


cuda = driver.cuda
nvml = driver.nvml
activity = driver.activity


def test_closing_with_a_pending_poll_does_not_block_another_observer(activity, nvml, monkeypatch):
    from tensorquill import capture

    start, clock = activity
    monkeypatch.setattr(capture, "SystemReadings", lambda device, *, run_id:
                        driver.SystemReadings(driver.CUDA0, run_id=run_id))
    nvml.hang.add("activity")
    first = start()
    assert nvml.entered.wait(5)
    model = nn.Linear(1, 1, bias=False)
    sink, disabled = tq.MemorySink(), tq.MemorySink()
    session = tq.init(model, every=1, sink=sink, auto_step=False, system=True, clip_details=True, quiet=True)

    steps = []

    def flush(at):
        clock[0] = at
        model.weight.grad = torch.tensor([[float(at)]])
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        session.step()
        session.flush()
        driver._written(sink, len(steps) + 1)
        steps.append(at)

    try:
        with tq.init(nn.Linear(1, 1), sink=disabled, enabled=False, system=True, clip_details=True, quiet=True) as off:
            for at in (101, 102, 103):
                off.step()
                off.flush()
                flush(at)
                driver._settle(session._system)
        assert disabled.records == [] and nvml.calls.count("activity") == 1
        assert driver._closes_within(first, 1)
        nvml.release.set()
        assert driver._exits_within(first._thread, 5)
        assert first.write({}) is None
        flush(103.5)
        driver._settle(session._system)
        assert nvml.calls.count("activity") == 1

        # One observer stops consuming while another completes more than two new samples.
        clock[0] = 104
        paused = start()
        driver._settle(paused)
        for at in (105, 106, 107):
            nvml.rates = SimpleNamespace(gpu=at - 105, memory=87)
            flush(at)
            driver._settle(session._system)
        delayed = driver._next_nvml(paused)["activity"]
        assert (delayed["observed_at"], delayed["gpu_busy_pct"]) == (1104, 52)
        assert "activity" not in driver._next_nvml(paused)
        driver._settle(paused)
        paused.close()

        nvml.entered.clear()
        nvml.release.clear()
        flush(108)
        assert nvml.entered.wait(5)
        assert driver._closes_within(session, 1)
    finally:
        nvml.release.set()
        session.close()
    assert driver._exits_within(session._system._thread, 5)
    assert nvml.calls.count("activity") == 6 and threading.get_ident() not in nvml.threads
    assert [clipping_update(row).calls[0].norm for row in sink.records] == steps
    samples = [row["system"]["nvml"]["activity"] for row in sink.records
               if "activity" in row["system"].get("nvml", {})]
    assert [(s["observed_at"], s["gpu_busy_pct"], s["memory_activity_pct"]) for s in samples] == [
        (1105, 0, 87), (1106, 1, 87), (1107, 2, 87)]
