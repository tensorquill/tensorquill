"""What a stopped session says it stored, and what `step`, `log` and `record_updates` take without stopping capture.

- A stop's step is the last step the writer wrote, not the last step training committed: after a sink failure
  with steps still queued, the stop notice, the beat file and the stream's end name a step the file holds.
- A writer a full queue behind: the warning promises only what `close()` waits for, and the notice the writer
  leaves once it ends names the last step it wrote.
"""

from __future__ import annotations

import json
import threading
import time
import warnings

import torch
from torch import nn

import tensorquill
from tensorquill import capture, evidence, sink

DEADLINE = 20.0


def _model():
    torch.manual_seed(0)
    model = nn.Linear(4, 4)
    return model, torch.optim.SGD(model.parameters(), lr=0.1)


def _steps(model, opt, n=1):
    for _ in range(n):
        opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()


def _stored_steps(path):
    return [record["step"] for record in map(json.loads, path.read_text().splitlines())
            if record.get("record") != "scalars"]


class GatedFailure(sink.JsonlSink):
    """Writes `good` blocks, then holds the next write until `release` is set and raises, as a full disk does
    while training runs ahead of the writer."""

    def __init__(self, path, good):
        super().__init__(path)
        self.good = good
        self.entered = threading.Event()
        self.release = threading.Event()
        self.failed = threading.Event()

    def write(self, records):
        if self.good <= 0:
            self.entered.set()
            self.release.wait(DEADLINE)
            self.failed.set()
            raise OSError(28, "No space left on device")
        self.good -= 1
        super().write(records)


def test_a_sink_failure_with_steps_queued_names_the_last_step_stored(tmp_path):
    model, opt = _model()
    path = tmp_path / "st1.rank0.jsonl"
    gated = GatedFailure(path, good=4)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="st1", every=1, sink=gated, heartbeat_seconds=None)
        try:
            _steps(model, opt, 6)  # the newest step is held for its late values, so six steps give five writes
            assert gated.entered.wait(DEADLINE), "the writer never reached the failing write"
            _steps(model, opt, 20)  # committed and queued behind the write that is about to fail
            gated.release.set()
            assert gated.failed.wait(DEADLINE)
            deadline = time.monotonic() + DEADLINE
            while not session._stopped and time.monotonic() < deadline:
                _steps(model, opt)
                time.sleep(0.01)
            assert session._stopped, "capture did not stop"
        finally:
            gated.release.set()
            session.close()
    assert [str(w.message) for w in said if "stopped capturing" in str(w.message)], said
    assert _stored_steps(path) == [0, 1, 2, 3]
    notice = json.loads(sink.stop_notice_path(path).read_text())
    assert (notice["reason"], notice["step"]) == ("sink_error", 3)
    read = sink.read_end_marker(path)
    assert (read["state"], read["step"]) == ("capture_stopped", 3)
    assert "after step 3)" in read["detail"]
    built = evidence.build_evidence(path)
    assert "after step 3)" in built["run_end"]["detail"]
    assert "after committing step 3)" in built["run_state"]["reasons"][0]["detail"]


class Held(sink.JsonlSink):
    """A sink that takes nothing until `release` is set, as a stalled network filesystem."""

    def __init__(self, path):
        super().__init__(path)
        self.release = threading.Event()

    def write(self, records):
        self.release.wait(DEADLINE)
        super().write(records)


def _wait(condition, timeout=DEADLINE):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def test_a_writer_behind_promises_only_what_close_waits_for_and_its_notice_names_what_was_written(tmp_path):
    model, opt = _model()
    path = tmp_path / "behind.rank0.jsonl"
    held = Held(path)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="behind", every=200, sink=held, heartbeat_seconds=None)
        try:
            deadline = time.monotonic() + DEADLINE
            while not session._stopped and time.monotonic() < deadline:
                _steps(model, opt, 50)
            assert session._stopped, "capture did not stop"
            committed = session._next_step - 1
            began = time.monotonic()
            session.close()
            waited = time.monotonic() - began
            # As a process that exits here finds it: nothing the writer was handed is in the file.
            assert _stored_steps(path) == []
            assert sink.read_end_marker(path)["state"] == "not_closed"
        finally:
            held.release.set()
            session.close()
    assert waited < capture.STOPPED_CLOSE_SECONDS + 2.0
    told = [str(w.message) for w in said if "stopped capturing" in str(w.message)]
    assert len(told) == 1 and "the writer fell 4 blocks (400 steps) behind training" in told[0]
    assert "are still written" not in told[0]
    assert ("the steps already handed to the writer are written only as the sink takes them, and close() waits "
            "no more than 1 s for it, so those it has not taken when the process ends are lost") in told[0]
    # The writer, let go, writes what was queued and then the notice, which names the last step it wrote.
    assert _wait(sink.stop_notice_path(path).exists), "the writer left no stop notice as it ended"
    stored = _stored_steps(path)
    assert stored == list(range(len(stored))) and 0 < len(stored) <= committed
    notice = json.loads(sink.stop_notice_path(path).read_text())
    assert (notice["reason"], notice["step"]) == ("writer_behind", stored[-1])
    assert stored[-1] < committed, "the block that found the queue full was never handed over"
    assert sink.read_end_marker(path)["step"] == stored[-1]
