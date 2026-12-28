"""Host operation boundaries and observed loader activity in a plain training loop."""

from __future__ import annotations

import time

import pytest


def test_recorded_host_span_keeps_observation_time_separate_from_delivery():
    from tensorquill.capture_phases import PhaseRecorder

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append(args), rank=2, process=8)
    assert phases.record("forward", operation=5, batch=3, observed_step=1, start_ns=12, end_ns=20) is None
    assert entries == [("phase", {
        "source": "phases", "version": 1, "kind": "span",
        "value": {"rank": 2, "process": 8, "phase": "forward", "operation": 5, "batch": 3,
                  "observed_step": 1, "start_ns": 12, "end_ns": 20},
    })]


def test_timing_the_actual_fetch_and_update_never_redraws_or_changes_training():
    import torch
    from torch.utils.data import DataLoader

    import tensorquill as tq
    from tensorquill.capture_phases import PhaseRecorder

    class OnePass:
        passes = draws = 0

        def __iter__(self):
            self.passes += 1
            assert self.passes == 1
            for indices in ([4, 2], [3, 0], [1]):
                self.draws += 1
                yield indices

    def run(timed):
        torch.manual_seed(513)
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        source = OnePass()
        loader = DataLoader(torch.arange(5.0).view(-1, 1), batch_sampler=source)
        entries, progress = [], []
        sink = tq.MemorySink()
        recorder = PhaseRecorder((lambda *args: entries.append(args)) if timed else None, rank=0, process=1)
        before = time.monotonic_ns()
        with tq.init(model, sink=sink, layers=(), auto_step=False, data_wait=timed) as session:
            items = iter(session.watch_loader(loader, batch_refs=True))
            for step in range(3):
                ids = dict(operation=step, batch=step, observed_step=step)
                with recorder.span("step", **ids):
                    with recorder.span("wait", **ids):
                        batch = next(items)
                    optimizer.zero_grad()
                    with recorder.span("forward", **ids):
                        loss = model(batch).sum()
                    with recorder.span("backward", **ids):
                        loss.backward()
                    with recorder.span("optimizer", **ids):
                        optimizer.step()
                    progress.append((batch.tolist(), [(p.tolist(), p.grad.tolist()) for p in model.parameters()]))
                session.step()
        after = time.monotonic_ns()
        rows = [r for r in sink.records if "step" in r]
        assert (source.passes, source.draws) == (1, 3)
        assert [r["data"]["microbatches"][0]["ref"]["indices"] for r in rows] == [[4, 2], [3, 0], [1]]
        if timed:
            assert all(r["data_wait"] >= 0 for r in rows)
            values = [m["value"] for _, m in entries]
            assert [v["phase"] for v in values] == ["wait", "forward", "backward", "optimizer", "step"] * 3
            assert all(before <= v["start_ns"] <= v["end_ns"] <= after for v in values)
        else:
            assert not entries
        return progress, torch.get_rng_state().tolist()

    assert run(False) == run(True)


def test_an_interrupted_fetch_stays_open_and_capture_cannot_replace_an_exception():
    import pytest

    from tensorquill.capture_phases import PhaseRecorder

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append(args), rank=2, process=8)
    error = KeyboardInterrupt()

    def failing(name, entry):
        raise RuntimeError("not available")

    broken = PhaseRecorder(failing, rank=2, process=8)
    for recorder in phases, broken:
        with pytest.raises(KeyboardInterrupt) as result:
            with recorder.span("wait", operation=2, batch=7):
                raise error
        assert result.value is error
        with pytest.raises(StopIteration):
            with recorder.span("wait", operation=3, batch=8):
                next(iter(()))
    assert [m["kind"] for _, m in entries] == ["event", "event"]
    assert all("start_ns" in m["value"] and "end_ns" not in m["value"] for _, m in entries)
    with broken.span("forward", operation=1, batch=2):
        pass
    assert broken.record("forward", operation=1, batch=2, start_ns=0) == "capture_failed"


def test_refuse_unscoped_or_malformed_observations_without_converting_inputs():
    from tensorquill.capture_phases import PhaseRecorder

    class DeviceValue:
        def __int__(self):
            raise AssertionError("read a device value")

        __eq__ = __bool__ = __int__

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append(args), rank=2, process=8)
    base = dict(phase="wait", operation=2, batch=0, start_ns=3, end_ns=4)
    for change in (
        dict(observed_step=False), dict(batch=None), dict(batch=DeviceValue()), dict(batch=-1),
        dict(operation=2**63), dict(phase="path/to/a/file"), dict(phase=DeviceValue()),
        dict(checkpoint=0), dict(phase="save_submit"), dict(phase="save_complete"),
        dict(start_ns=None, end_ns=None), dict(start_ns=5), dict(end_ns=0.1),
    ):
        assert phases.record(**(base | change)) == "invalid"
    assert not entries


def test_save_completion_overlaps_evaluation_and_pairs_only_with_its_own_start():
    from concurrent.futures import Future
    from threading import Thread

    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.evidence_phases import read_phases

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append((1, 0, *args)), rank=0, process=1)
    future = Future()
    with phases.span("save_submit", operation=2, checkpoint=3):
        future.add_done_callback(lambda _: phases.record(
            "save_complete", operation=2, checkpoint=3, observed_step=4, end_ns=time.monotonic_ns()))
    assert not future.done()
    phases.record("save_complete", operation=2, checkpoint=3, observed_step=4, start_ns=time.monotonic_ns())
    with phases.span("evaluation", operation=2, checkpoint=3, observed_step=4):
        thread = Thread(target=future.set_result, args=(True,))
        thread.start()
        thread.join()
    assert future.result() is True
    result = read_phases(reversed(entries + entries))
    spans = {s.phase: s for s in result.spans}
    assert len(result.spans) == len(spans) == 3 and not result.reasons
    save, evaluation = spans["save_complete"], spans["evaluation"]
    assert spans["save_submit"].end_ns <= save.start_ns <= evaluation.start_ns
    assert evaluation.start_ns <= save.end_ns <= evaluation.end_ns
    assert save.elapsed_ms == (save.end_ns - save.start_ns) / 1_000_000
    assert save.observed_step == 4 and spans["save_submit"].observed_step is None

    start, end = entries[1:3]
    for attempt, rank, change in (
        (2, 0, {}), (1, 1, {}), (1, 0, {"process": 2}), (1, 0, {"checkpoint": 4}),
        (1, 0, {"operation": 1}), (1, 0, {"phase": "save_submit"}),
    ):
        other = end[3] | {"value": end[3]["value"] | {"rank": rank} | change}
        split = read_phases([start, (attempt, rank, "phase", other)])
        assert len(split.spans) == 2
        assert all(s.elapsed_ms is None and s.reason == "incomplete" for s in split.spans)


def test_conflicting_endpoints_are_unknown_regardless_of_replay_order():
    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.evidence_phases import read_phases

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append((1, 0, *args)), rank=0, process=1)
    for extra in (dict(end_ns=1), dict(start_ns=6), dict(observed_step=4, end_ns=8)):
        entries.clear()
        phases.record("wait", operation=1, batch=0, observed_step=3, start_ns=5, end_ns=8)
        phases.record("wait", operation=1, batch=0, **extra)
        result = read_phases(entries)
        assert result == read_phases(reversed(entries))
        assert result.spans[0].reason == "conflict" and result.spans[0].elapsed_ms is None
    entries.clear()
    phases.record("wait", operation=1, batch=0, start_ns=8)
    phases.record("wait", operation=1, batch=0, end_ns=7)
    assert read_phases(entries).spans[0].reason == "conflict"


def test_absent_unreadable_and_overflow_never_claim_complete_coverage():
    from itertools import repeat

    from tensorquill.evidence_phases import read_phases

    assert read_phases([]).reasons == ("absent",)
    value = dict(phase="step", rank=1, process=2, operation=3, batch=4, start_ns=0, end_ns=0)
    valid = dict(name="phase", source="phases", version=1, kind="span", value=value)
    row = (2, 1, "phase", valid)
    for bad in (None, {}, valid | {"name": "loader"}, valid | {"version": True}, valid | {"version": 2},
                valid | {"kind": "event"}, valid | {"source": "plain"}, valid | {"value": []},
                valid | {"value": value | {"rank": 0}}, valid | {"value": value | {"batch": True}},
                valid | {"value": value | {"extra": "private"}}):
        partial = read_phases([row, (2, 1, "phase", bad)])
        assert partial.reasons == ("unreadable",)
        assert len(partial.spans) == 1 and partial.spans[0].elapsed_ms == 0
    assert read_phases(repeat(row, 4096)).reasons == ()
    overflow = read_phases(repeat(row, 4097))
    assert overflow.reasons == ("overflow",) and not overflow.spans


def test_ready_is_never_consumed_and_a_carried_tail_counts_once_in_the_receiving_group():
    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.evidence_phases import read_phases

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append((4, 0, *args)), rank=0, process=1)
    for batch in range(6):
        identity = dict(operation=9, batch=batch, origin_pass=7)
        phases.loader("start", **identity, process=2, at_ns=50_000_000)
        phases.loader("ready", **identity, process=2, at_ns=80_000_000)
        if batch == 0:
            phases.loader("discard", **identity, at_ns=10)
        elif batch > 1:
            purpose = ("training", "warmup", "evaluation", "probe")[batch - 2]
            phases.loader("consume", **identity, at_ns=11, group=12, purpose=purpose)
    assert entries[0] == (4, 0, "loader", dict(
        source="phases", kind="event", version=1,
        value=dict(action="start", operation=9, batch=0, origin_pass=7, process=2, rank=0, at_ns=50_000_000)))
    result = read_phases(reversed(entries + entries))
    assert len(result.batches) == 6
    discarded, pending, carried, *_ = result.batches
    assert discarded.action == "discard" and discarded.trained_group is None
    assert pending.action is None and pending.reason == "incomplete"
    assert all(b.worker_ms == 30 and b.worker_process == 2 for b in result.batches)
    assert [(b.origin_pass, b.batch, b.trained_group) for b in result.batches
            if b.trained_group is not None] == [(7, 2, 12)]
    assert carried.process == 1 and carried.at_ns == 11 and carried.reason is None


def test_loader_ambiguity_never_claims_a_trained_group_or_a_cross_clock_duration():
    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.evidence_phases import read_phases

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append((4, 0, *args)), rank=0, process=1)
    ids = dict(operation=3, batch=1, origin_pass=0)
    for invalid in (dict(action="start", process=3), dict(action="ready", group=1),
                    dict(action="consume"), dict(action="consume", purpose="training"),
                    dict(action="consume", purpose="secret", group=0), dict(action="discard", at_ns=True)):
        assert phases.loader(**ids, **invalid) == "invalid"
    assert not entries
    phases.loader("consume", **ids, group=0, purpose="training")
    consumer, = read_phases(entries).batches
    assert consumer.reason == "missing_worker" and consumer.worker_ms is None and consumer.trained_group == 0
    phases.loader("start", **ids, process=2, at_ns=5)
    phases.loader("ready", **ids, process=3, at_ns=7)
    mixed, = read_phases(entries).batches
    assert mixed.worker_ms is None and mixed.reason == "conflict"
    for extra in (dict(action="discard"), dict(action="consume", purpose="training", group=1)):
        del entries[1:]
        phases.loader(**ids, **extra)
        both = read_phases(entries)
        assert both == read_phases(reversed(entries))
        assert both.batches[0].trained_group is None and both.batches[0].reason == "conflict"
    for ready in (4, 6):
        entries.clear()
        phases.loader("start", **ids, at_ns=5)
        phases.loader("ready", **ids, at_ns=ready)
        phases.loader("consume", **ids, at_ns=5, group=0, purpose="training")
        contradictory, = read_phases(entries).batches
        assert contradictory.reason == "conflict" and contradictory.trained_group is None


def test_active_wait_clips_and_unions_on_the_step_clock_even_without_worker_events():
    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.evidence_phases import read_phases

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append((1, 0, *args)), rank=0, process=1)
    for operation, (phase, left, right) in enumerate((
        ("step", 0, 10), ("wait", 1, 5), ("wait", 4, 7), ("pause", 3, 6),
        ("pause", 4, 6), ("evaluation", 2, 5), ("save_complete", 4, 12),
    )):
        scope = {"checkpoint": 4} if phase == "save_complete" else {"batch": 7}
        phases.record(phase, operation=operation, start_ns=left*10**6, end_ns=right*10**6, **scope)
    other = PhaseRecorder(lambda *args: entries.append((1, 0, *args)), rank=0, process=2)
    other.record("wait", operation=1, batch=7, start_ns=0, end_ns=10**7)
    other.record("pause", operation=2, batch=7, start_ns=0)
    evidence = read_phases(entries)
    step, = [s for s in evidence.spans if s.phase == "step"]
    timing = evidence.timing(step, pauses_known=True)
    assert timing.elapsed_ms == 10 and timing.active_ms == 7 and timing.wait_ms == 3
    assert timing.wait_fraction == 3 / 7 and timing.covered_ms == 8 and timing.reason is None
    unknown = evidence.timing(step)
    assert unknown.wait_fraction is None and unknown.reason == "unknown_pauses"
    assert unknown.elapsed_ms == 10 and unknown.active_ms is None
    phases.record("pause", operation=8, batch=7, start_ns=0, end_ns=10**7)
    paused = read_phases(entries).timing(step, pauses_known=True)
    assert paused.active_ms == 0 and paused.wait_fraction is None and paused.reason == "no_active_time"
    phases.record("pause", operation=9, batch=7, start_ns=0)
    incomplete = read_phases(entries).timing(step, pauses_known=True)
    assert incomplete.wait_fraction is None and incomplete.reason == "unknown_pauses"


def test_missing_or_partial_wait_is_not_a_measured_zero():
    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.evidence_phases import read_phases

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append((1, 0, *args)), rank=0, process=1)
    phases.record("step", operation=0, batch=1, start_ns=100, end_ns=200)
    step, = read_phases(entries).spans
    phases.record("wait", operation=0, batch=0, start_ns=50, end_ns=100)
    phases.record("pause", operation=1, batch=2, start_ns=200)
    missing = read_phases(entries).timing(step, pauses_known=True)
    assert missing.reason == "missing_wait" and missing.wait_ms is None and missing.wait_fraction is None
    assert missing.active_ms == 0.0001 and missing.covered_ms is None
    phases.record("wait", operation=1, batch=1, start_ns=100, end_ns=100)
    zero = read_phases(entries).timing(step, pauses_known=True)
    assert zero.wait_ms == zero.wait_fraction == 0 and zero.reason is None
    phases.record("wait", operation=2, batch=1, end_ns=150)
    partial = read_phases(entries).timing(step, pauses_known=True)
    assert partial.wait_fraction is None and partial.reason == "incomplete"
    corrupt = read_phases([*entries, (1, 0, "phase", {})]).timing(step, pauses_known=True)
    assert corrupt.wait_fraction is None and corrupt.reason == "unreadable"

    entries.clear()
    phases.record("step", operation=3, batch=2, start_ns=200, end_ns=200)
    empty = read_phases(entries)
    instant = empty.timing(empty.spans[0], pauses_known=True)
    assert instant.elapsed_ms == instant.active_ms == 0
    assert instant.wait_fraction is None and instant.reason == "no_active_time"


def test_the_host_times_a_compiled_call_once_and_tracing_records_nothing():
    import torch

    from tensorquill.capture_phases import PhaseRecorder

    entries, graphs = [], []
    recorder = PhaseRecorder(lambda *args: entries.append(args), rank=0, process=0)

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def forward(x):
        recorder.record("forward", operation=0, batch=0, start_ns=9)
        recorder.loader("ready", operation=1, batch=0, origin_pass=2)
        return x + 1

    compiled = torch.compile(forward, backend=backend, fullgraph=True)
    for i in range(2):
        with recorder.span("forward", operation=i, batch=1):
            result = compiled(torch.tensor(3))
        assert result.item() == 4
    assert len(graphs) == 1
    assert [m["kind"] for _, m in entries] == ["span", "span"]


def test_checkpoint_and_loader_publications_survive_a_concurrent_compilation():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import torch

    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.evidence_phases import read_phases

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append((1, 0, *args)), rank=0, process=1)
    phases.record("save_complete", operation=2, checkpoint=1, start_ns=5)
    compiling = Event()

    def publish():
        assert compiling.wait(20)
        phases.record("save_complete", operation=2, checkpoint=1, end_ns=12)
        phases.loader("ready", operation=3, batch=4, origin_pass=1, at_ns=9)

    def backend(graph, inputs):
        compiling.set()
        pending.result(timeout=20)
        return graph.forward

    with ThreadPoolExecutor(max_workers=1) as writer:
        pending = writer.submit(publish)
        compiled = torch.compile(lambda x: x + 1, backend=backend, fullgraph=True)
        assert compiled(torch.ones(1)).item() == 2
    result = read_phases(entries)
    assert result.spans[0].end_ns == 12 and result.batches[0].ready_ns == 9


def test_streamed_phase_and_loader_facts_survive_reused_and_cleared_input_buffers():
    from tensorquill.evidence_phases import read_phases

    def stream():
        fields = dict(rank=0, process=3, operation=1, batch=1, origin_pass=0, action="discard", at_ns=1)
        entry = dict(source="phases", version=1, kind="event", value=fields)
        yield 1, 0, "loader", entry
        fields.update(action="consume", batch=2, purpose="training", group=7, at_ns=2)
        yield 1, 0, "loader", entry
        fields.clear()
        fields.update(rank=0, process=3, operation=1, batch=2, phase="forward", start_ns=3)
        yield 1, 0, "phase", entry
        del fields["start_ns"]
        fields["end_ns"] = 7
        yield 1, 0, "phase", entry
        fields.clear()
        entry.clear()

    result = read_phases(stream())
    assert [(b.batch, b.trained_group) for b in result.batches] == [(1, None), (2, 7)]
    span, = result.spans
    assert (span.start_ns, span.end_ns) == (3, 7)


def test_a_span_preserves_frozen_training_exceptions_and_the_original_traceback():
    from dataclasses import dataclass

    from tensorquill.capture_phases import PhaseRecorder

    @dataclass(frozen=True)
    class TrainingError(Exception):
        reason: str

    def refuse(*args):
        raise RuntimeError("not recorded")

    for callback in (None, lambda *args: None, refuse):
        recorder = PhaseRecorder(callback, rank=0, process=1)
        original = TrainingError("interrupted")
        try:
            with recorder.span("backward", operation=1, batch=2):
                raise original
        except TrainingError as caught:
            assert caught is original
            assert caught.__traceback__.tb_next is None
        else:
            raise AssertionError("training exception was suppressed")


def test_each_span_reports_its_own_refusal_callback_or_clock_failure(monkeypatch):
    from tensorquill.capture_phases import PhaseRecorder

    entries = []

    def observe(name, entry):
        if entry["value"]["operation"] == 2:
            raise RuntimeError("private details")
        entries.append(entry["value"])

    phases = PhaseRecorder(observe, rank=0, process=4)
    with phases.span("step", operation=1, batch=1) as step:
        with phases.span("forward", operation=2, batch=1) as refused:
            pass
        with phases.span("optimizer", operation=3) as malformed:
            pass
    assert malformed.reason == "invalid" and refused.reason == "capture_failed"
    assert step.reason is None and [f["phase"] for f in entries] == ["step"]

    ticks = iter((None, 22, 30, None, None, None, None))

    def clock():
        tick = next(ticks)
        if tick is None:
            raise OSError("unavailable")
        return tick

    with monkeypatch.context() as patch:
        patch.setattr(time, "monotonic_ns", clock)
        with phases.span("forward", operation=4, batch=1) as missing_start:
            pass
        with phases.span("backward", operation=5, batch=1) as missing_end:
            pass
        with phases.span("optimizer", operation=6, batch=1) as no_clock:
            pass
        loader = phases.loader("start", operation=7, batch=1, origin_pass=0)
    assert loader == "capture_failed"
    assert missing_start.reason == missing_end.reason == no_clock.reason == "capture_failed"
    assert len(entries) == 3
    assert entries[1]["end_ns"] == 22 and "start_ns" not in entries[1]
    assert entries[2]["start_ns"] == 30 and "end_ns" not in entries[2]


def test_a_failed_compiler_probe_cannot_stop_training_or_mask_its_error(monkeypatch):
    import pytest
    import torch

    from tensorquill.capture_phases import PhaseRecorder

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append(args), rank=0, process=4)

    def unavailable():
        raise RuntimeError("probe failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch.compiler, "is_dynamo_compiling", unavailable)
        with phases.span("step", operation=1, batch=1) as failed_entry:
            result = phases.record("forward", operation=2, batch=1, start_ns=5)
            ready = phases.loader("ready", operation=2, batch=1, origin_pass=0)
    assert failed_entry.reason == result == ready == "capture_failed"
    original = ValueError("training")
    with monkeypatch.context() as patch, pytest.raises(ValueError) as caught:
        with phases.span("forward", operation=3, batch=1) as failed_exit:
            patch.setattr(torch.compiler, "is_dynamo_compiling", unavailable)
            raise original
    assert caught.value is original and failed_exit.reason == "capture_failed"
    assert not entries


def test_unreadable_observations_withhold_timing_only_on_possibly_affected_clocks():
    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.evidence_phases import read_phases

    entries = []
    phases = PhaseRecorder(lambda *args: entries.append((1, 0, *args)), rank=0, process=3)
    phases.record("step", operation=1, batch=1, start_ns=0, end_ns=10)
    phases.record("wait", operation=2, batch=1, start_ns=0, end_ns=2)
    step = next(s for s in read_phases(entries).spans if s.phase == "step")
    unknown = dict(source="phases", version=2, kind="event", value={})
    other = dict(source="phases", version=1, kind="event",
                 value=dict(rank=0, process=4, phase="pause", operation=2, batch=1, end_ns=False))
    for item in ((1, 1, "loader", unknown), (1, 0, "loader", unknown),
                 (2, 0, "phase", unknown), (1, 1, "phase", unknown), (1, 0, "phase", other)):
        evidence = read_phases([*entries, item])
        assert evidence.reasons == ("unreadable",)
        timing = evidence.timing(step, pauses_known=True)
        assert timing.wait_fraction == .2 and timing.active_ms == .00001 and timing.reason is None
    for item in (None, (1, 0, "phase", unknown), (1, 0, "phase", other | {"version": 2}),
                 (1, 0, "phase", other | {"value": other["value"] | {"process": False}}),
                 (1, 0, "phase", other | {"value": other["value"] | {"rank": 1}})):
        evidence = read_phases([*entries, item])
        timing = evidence.timing(step, pauses_known=True)
        assert timing.wait_fraction is None and timing.reason == "unreadable"


@pytest.mark.parametrize("boundary", ["callback", "probe", "clock"])
def test_phase_capture_propagates_the_installed_job_alarm_and_the_session_continues(boundary):
    _check_session_alarm(boundary, "original")


@pytest.mark.parametrize("boundary", ["callback", "probe", "clock"])
@pytest.mark.parametrize("handler", ["function", "method"])
def test_a_session_alarm_normalized_to_a_signal_member_propagates_unchanged(boundary, handler):
    _check_session_alarm(boundary, handler)


def _check_session_alarm(boundary, handler):
    from dataclasses import dataclass
    import json
    import re
    import signal

    import torch

    import tensorquill as tq
    from tensorquill.capture_phases import PhaseRecorder
    from tensorquill.measurements import read_measurements

    @dataclass(frozen=True)
    class Alarm(Exception):
        message: str

    def stop(signum, frame):
        signum = signal.Signals(signum)
        raise alarm

    class Job:
        def stop(self, signum, frame):
            if handler == "method":
                signum = signal.Signals(signum)
            raise alarm

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    alarm = Alarm("private job details")
    original = re.fullmatch
    fired = False

    def interrupt():
        nonlocal fired
        fired = True
        signal.raise_signal(signum)

    def validate(pattern, string, *args, **kwargs):
        if string == "phases" and not fired:
            interrupt()
        return original(pattern, string, *args, **kwargs)

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, layers=(), auto_step=False,
                 heartbeat_seconds=None, stack_seconds=None, quiet=True) as session:
        phases = PhaseRecorder(session.record_measurement, rank=0, process=1)
        previous = signal.signal(signum, stop if handler == "function" else Job().stop)
        caught = None
        patch = pytest.MonkeyPatch()
        try:
            if boundary == "callback":
                patch.setattr(re, "fullmatch", validate)
                phases.record("step", operation=1, batch=2, start_ns=5, end_ns=8)
            elif boundary == "probe":
                patch.setattr(torch.compiler, "is_dynamo_compiling", interrupt)
                with phases.span("backward", operation=1, batch=2):
                    pass
            else:
                patch.setattr(time, "monotonic_ns", interrupt)
                phases.loader("ready", operation=1, batch=2, origin_pass=0)
        except Exception as error:
            caught = error
        finally:
            signal.signal(signum, previous)
            patch.undo()
        assert fired and caught is alarm
        phases.record("step", operation=2, batch=3, start_ns=10, end_ns=20)
        session.step()
    assert not session.writer_error and alarm.message not in json.dumps(sink.records)
    row, = sink.records
    result = read_measurements(row)
    assert result.state == "present" and not result.omissions
    assert [entry["value"]["operation"] for entry in result.entries] == [2]


def test_a_phase_callback_preserves_job_signals_without_loading_torch(tmp_path):
    from pathlib import Path
    import subprocess
    import sys

    code = """
import signal
import sys
sys.path.insert(0, sys.argv[1])
from tensorquill.capture_phases import PhaseRecorder

signum = getattr(signal, "SIGUSR1", signal.SIGINT)
alarm = TimeoutError("job alarm")

def stop(signum, frame):
    raise alarm

def fail(*args):
    raise TimeoutError("observer failed")

def interrupt(*args):
    signal.raise_signal(signum)

previous = signal.signal(signum, stop)
try:
    phases = PhaseRecorder(fail, rank=0, process=0)
    assert phases.record("step", operation=2, batch=1, start_ns=0) == "capture_failed"
    phases = PhaseRecorder(interrupt, rank=0, process=0)
    try:
        with phases.span("step", operation=3, batch=1):
            pass
    except TimeoutError as error:
        assert error is alarm
    else:
        raise AssertionError("job alarm lost")
finally:
    signal.signal(signum, previous)
assert "torch" not in sys.modules
"""
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-B", "-S", "-c", code, str(src)], cwd=tmp_path, check=True)


@pytest.mark.parametrize("kind", ["fixed", "variadic", "mixed", "method", "inference"])
def test_shared_wrapper_code_does_not_turn_an_observer_error_into_a_job_signal(kind):
    import signal

    import torch

    from tensorquill.capture_phases import PhaseRecorder

    class Wrapper:
        def __init__(self, fn):
            self.fn = fn

        def call(self, *args):
            return self.fn(*args)

    def wrap(fn):
        def fixed(a, b):
            return fn(a, b)

        def variadic(*args, **kwargs):
            return fn(*args, **kwargs)

        def mixed(a, *args, option=False):
            return fn(a, *args)

        if kind == "inference":
            return torch.inference_mode()(fn)
        return {"fixed": fixed, "variadic": variadic, "mixed": mixed, "method": Wrapper(fn).call}[kind]

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    alarm = TimeoutError("job")
    training = LookupError("training")

    def stop(signum, frame):
        raise alarm

    def observe(name, entry):
        if entry["value"]["operation"] == 3:
            signal.raise_signal(signum)
        raise RuntimeError("observer")

    recorder = PhaseRecorder(wrap(observe), rank=0, process=1)
    previous = signal.signal(signum, wrap(stop))
    try:
        assert recorder.record("wait", operation=1, batch=1, start_ns=1) == "capture_failed"
        with pytest.raises(LookupError) as caught:
            with recorder.span("step", operation=2, batch=2) as handle:
                raise training
        assert caught.value is training and handle.reason == "capture_failed"
        with pytest.raises(TimeoutError) as caught:
            recorder.loader("ready", operation=3, batch=3, origin_pass=0)
        assert caught.value is alarm
    finally:
        signal.signal(signum, previous)


@pytest.mark.parametrize("mismatch", ["number", "frame", "receiver", "other_signal", "other_int"])
def test_an_ordinary_failure_with_handler_like_arguments_stays_local(mismatch):
    import signal
    import sys

    from tensorquill.capture_phases import PhaseRecorder

    class Handler:
        def __eq__(self, other):
            raise AssertionError("handler comparison")

        def fail(self, number, frame):
            raise RuntimeError("observer")

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    installed = Handler()
    observe = Handler() if mismatch == "receiver" else installed
    inspected = []

    class OtherInt(int):
        def __eq__(self, other):
            inspected.append("comparison")
            return True

        def __int__(self):
            inspected.append("conversion")
            return int(signum)

    def callback(name, entry):
        number = int(signum) + 1 if mismatch == "number" else int(signum)
        if mismatch == "other_signal":
            number = signal.SIGTERM
        if mismatch == "other_int":
            number = OtherInt(signum)
        frame = sys._getframe()
        observe.fail(number, frame.f_back if mismatch == "frame" else frame)

    previous = signal.signal(signum, installed.fail)
    try:
        recorder = PhaseRecorder(callback, rank=0, process=1)
        assert recorder.record("step", operation=1, batch=1, start_ns=1) == "capture_failed"
    finally:
        signal.signal(signum, previous)
    assert not inspected


def test_unreadable_signal_state_and_hostile_exception_attributes_do_not_escape(monkeypatch):
    import signal
    import torch

    from tensorquill.capture_phases import PhaseRecorder

    inspected = []

    class Refused(Exception):
        @property
        def __traceback__(self):
            inspected.append("called exception property")
            raise AssertionError

    def fail(*args):
        raise Refused()

    def broken(signum):
        raise RuntimeError("signal state unavailable")

    phases = PhaseRecorder(fail, rank=0, process=1)
    assert phases.record("wait", operation=1, batch=1, start_ns=1) == "capture_failed"
    assert not inspected
    monkeypatch.setattr(signal, "getsignal", broken)
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", fail)
    assert phases.loader("ready", operation=2, batch=2, origin_pass=1) == "capture_failed"


@pytest.mark.parametrize("boundary", ["probe", "clock"])
def test_wrapped_probe_and_clock_failures_are_distinct_from_real_alarms(monkeypatch, boundary):
    import signal

    import torch

    from tensorquill.capture_phases import PhaseRecorder

    def wrapper(fn):
        def run(*args):
            return fn(*args)
        return run

    def observe():
        if deliver:
            signal.raise_signal(signum)
        raise RuntimeError("ordinary observation failure")

    def job(number, frame):
        raise alarm

    alarm = TimeoutError("job")
    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    recorder = PhaseRecorder(lambda *_: None, rank=0, process=1)
    previous = signal.signal(signum, wrapper(job))
    try:
        with monkeypatch.context() as patch:
            if boundary == "clock":
                patch.setattr(time, "monotonic_ns", wrapper(observe))
            else:
                patch.setattr(torch.compiler, "is_dynamo_compiling", wrapper(observe))
            deliver = False
            assert recorder.loader("ready", operation=1, batch=1, origin_pass=1) == "capture_failed"
            deliver = True
            with pytest.raises(TimeoutError) as caught:
                recorder.loader("ready", operation=1, batch=1, origin_pass=1)
            assert caught.value is alarm
    finally:
        signal.signal(signum, previous)


def test_reusing_an_exception_does_not_repeat_a_previous_job_signal():
    import signal

    from tensorquill.capture_phases import PhaseRecorder

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    error = TimeoutError()

    def stop(number, frame):
        raise error

    def publish(name, entry):
        if entry["value"]["operation"] == 1:
            signal.raise_signal(signum)
        raise error

    phases = PhaseRecorder(publish, rank=0, process=1)
    previous = signal.signal(signum, stop)
    try:
        for _ in range(2):
            with pytest.raises(TimeoutError) as caught:
                phases.record("wait", operation=1, batch=1, start_ns=1)
            assert caught.value is error
            assert phases.record("wait", operation=2, batch=2, start_ns=2) == "capture_failed"
    finally:
        signal.signal(signum, previous)


@pytest.mark.parametrize("variadic", [False, True])
def test_a_wrapper_that_discarded_its_arguments_does_not_hide_an_intact_handler(variadic):
    import signal

    from tensorquill.capture_phases import PhaseRecorder

    def wrap(observer):
        def fixed(number, frame):
            if observer:
                del number, frame
                signal.raise_signal(signum)
            raise alarm

        def many(*args):
            if observer:
                del args
                signal.raise_signal(signum)
            raise alarm

        return many if variadic else fixed

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    alarm = TimeoutError()
    phases = PhaseRecorder(wrap(True), rank=0, process=1)
    previous = signal.signal(signum, wrap(False))
    try:
        with pytest.raises(TimeoutError) as caught:
            phases.record("step", operation=1, batch=1, start_ns=0)
        assert caught.value is alarm
    finally:
        signal.signal(signum, previous)
