"""What a stopped session says it stored, and what `step`, `log` and `record_updates` take without stopping capture.

- A stop's step is the last step the writer wrote, not the last step training committed: after a sink failure
  with steps still queued, the stop notice, the beat file and the stream's end name a step the file holds.
- A writer a full queue behind: the warning promises only what `close()` waits for, and the notice the writer
  leaves once it ends names the last step it wrote.
- A `skipped=` flag that holds no values to read (on `meta`, sparse) is recorded as a flag that was not read: the
  step is written, capture goes on, and nothing is raised, also under `python -W error`.
- A complex tensor given to `log` or `record_step` is refused with `TypeError`, as a Python complex is, with or
  without `-W error`, and `log_after_step` leaves it out as it does any invalid report: its imaginary part is
  never dropped behind a PyTorch warning.
- `record_updates` never raises, as it says: on a session made without `updates=True` it records nothing and
  says so once.
"""

from __future__ import annotations

import json
import threading
import time
import warnings

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import beatfile, capture, evidence, sink
from tensorquill.capture_updates import UpdateReader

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


def _wait(condition, timeout=DEADLINE):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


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


@pytest.mark.parametrize("every, stored", [(1, [0, 1, 2, 3]), (3, [0, 1, 2, 3, 4, 5])])
def test_a_sink_failure_with_steps_queued_names_the_last_step_stored(tmp_path, every, stored):
    """Four writes return and the fifth is held and then raises while training commits 20 more steps. At every=1 a
    write is one step; at every=3 a full ring is two writes, all but its newest step and then that step."""
    model, opt = _model()
    path = tmp_path / "st1.rank0.jsonl"
    beat = beatfile.beat_file_path(path)
    gated = GatedFailure(path, good=4)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        session = tensorquill.init(model, run_id="st1", every=every, sink=gated, heartbeat_seconds=0.2)
        try:
            deadline = time.monotonic() + DEADLINE
            while not gated.entered.wait(0.01) and time.monotonic() < deadline:
                _steps(model, opt)
            assert gated.entered.is_set(), "the writer never reached the failing write"
            _steps(model, opt, 20)  # committed, and queued behind the write that is about to fail
            committed = session._next_step - 1
            gated.release.set()
            assert gated.failed.wait(DEADLINE)
            while not session._stopped and time.monotonic() < deadline:
                _steps(model, opt)
                time.sleep(0.01)
            assert session._stopped, "capture did not stop"
            assert _wait(lambda: json.loads(beat.read_text()).get("capture_stopped") == "sink_error")
            assert json.loads(beat.read_text())["capture_stopped_step"] == stored[-1]
        finally:
            gated.release.set()
            session.close()
    assert [str(w.message) for w in said if "stopped capturing" in str(w.message)], said
    assert _stored_steps(path) == stored and committed >= stored[-1] + 20
    last = stored[-1]
    notice = json.loads(sink.stop_notice_path(path).read_text())
    assert (notice["reason"], notice["step"]) == ("sink_error", last)
    read = sink.read_end_marker(path)
    assert (read["state"], read["step"]) == ("capture_stopped", last)
    assert f"after step {last})" in read["detail"]
    built = evidence.build_evidence(path)
    assert f"after step {last})" in built["run_end"]["detail"]
    assert f"after committing step {last})" in built["run_state"]["reasons"][0]["detail"]


class Held(sink.JsonlSink):
    """A sink that takes nothing until `release` is set, as a stalled network filesystem."""

    def __init__(self, path):
        super().__init__(path)
        self.release = threading.Event()

    def write(self, records):
        self.release.wait(DEADLINE)
        super().write(records)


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


def _records(path):
    return [record for record in map(json.loads, path.read_text().splitlines()) if record.get("record") != "scalars"]


@pytest.mark.parametrize("flag_of", [lambda: torch.tensor(1.0, device="meta"), lambda: torch.tensor(1.0).to_sparse()],
                         ids=["meta", "sparse"])
@pytest.mark.parametrize("call", ["step", "record_step"])
def test_a_skip_flag_with_no_values_to_read_is_recorded_as_not_read_and_capture_goes_on(tmp_path, flag_of, call):
    model, opt = _model()
    path = tmp_path / "st2.rank0.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # as under python -W error: nothing may be raised into training
        session = tensorquill.init(model, run_id="st2", every=2, auto_step=False, sink=sink.JsonlSink(path),
                                   heartbeat_seconds=None, stack_seconds=None, quiet=True)
        for flag in (torch.tensor(1.0), flag_of(), torch.tensor(0.0), torch.tensor(0.0)):
            _steps(model, opt)
            getattr(session, call)(skipped=flag)
        assert not session._stopped and session.writer_error is None
        session.close()
    records = _records(path)
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    assert [r.get("step_skipped") for r in records] == [True, True, False, False]
    assert ["step_skipped_not_read" in r for r in records] == [False, True, False, False]
    why = records[1]["step_skipped_not_read"]
    assert ("on meta" in why) if flag_of().device.type == "meta" else ("sparse" in why)
    assert sink.read_end_marker(path)["state"] == "closed"
    not_checked = evidence.build_evidence(path)["not_checked"]
    assert [(entry["steps"], entry["first_step"], entry["reason"]) for entry in not_checked
            if entry["check"] == "skip_flag"] == [(1, 1, why)]


@pytest.mark.parametrize("flag_of", [lambda: torch.tensor(1.0, device="meta"), lambda: torch.tensor(1.0).to_sparse()],
                         ids=["meta", "sparse"])
def test_an_update_reader_s_skip_flag_with_no_values_to_read_is_recorded_as_not_read(tmp_path, flag_of):
    """The same flag handed over by an update reader (`UpdateReader.skipped`), with the optimizer hooks ending the
    steps: it stopped capture too."""
    model, opt = _model()
    path = tmp_path / "st2-reader.rank0.jsonl"

    class Reader(UpdateReader):
        def after(self, optimizer, before):
            return {parameter: torch.tensor(0.5) for parameter in model.parameters()}

        def skipped(self, optimizer):
            return flag_of()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session = tensorquill.init(model, run_id="st2-reader", every=2, updates=True, update_readers={opt: Reader()},
                                   sink=sink.JsonlSink(path), heartbeat_seconds=None, stack_seconds=None, quiet=True)
        _steps(model, opt, 4)
        assert not session._stopped and session.writer_error is None
        session.close()
    records = _records(path)
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    assert all(r["step_skipped"] is True and "not known; it is read as skipped" in r["step_skipped_not_read"]
               for r in records), records
    assert sink.read_end_marker(path)["state"] == "closed"


@pytest.mark.parametrize("strict", [True, False], ids=["W-error", "default-warnings"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_a_complex_tensor_is_refused_by_log_as_a_python_complex_is_and_capture_goes_on(tmp_path, caplog, strict,
                                                                                        dtype):
    model, opt = _model()
    path = tmp_path / "st5.rank0.jsonl"
    value = torch.tensor(1 + 2j, dtype=dtype)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("error" if strict else "always")
        session = tensorquill.init(model, run_id="st5", every=2, auto_step=False, sink=sink.JsonlSink(path),
                                   heartbeat_seconds=None, stack_seconds=None, quiet=True)
        with pytest.raises(TypeError, match="pycplx: expected a number or one-element tensor, got complex"):
            session.log({"pycplx": 1 + 2j})
        with pytest.raises(TypeError, match="cplx: .*complex"):
            session.log({"real": 1.0, "cplx": value})  # the whole call is refused: "real" is not recorded either
        with pytest.raises(TypeError, match="cplx: .*complex"):
            session.log(cplx=value, step=7)
        session.log(loss=torch.tensor(0.25))
        _steps(model, opt)
        with pytest.raises(TypeError, match="train/loss: .*complex"):
            session.record_step(loss=value)
        session.record_step(scalars={"kept": 2.0})
        session.log_after_step({"late": value})  # never raises: an invalid report is left out, and said
        session.log_after_step({"late": torch.tensor(3.0)})
        assert not session._stopped and session.writer_error is None
        session.close()
    left_out = "TensorQuill could not record the values passed to log_after_step()."
    assert [str(w.message) for w in said] == ([] if strict else [left_out])  # nothing of PyTorch's about a cast
    assert [r.getMessage() for r in caplog.records] == ([left_out] if strict else [])
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["step"], r.get("scalars")) for r in lines] == [(0, {"loss": 0.25, "kept": 2.0, "late": 3.0})]
    assert sink.read_end_marker(path)["state"] == "closed"


@pytest.mark.parametrize("strict", [True, False], ids=["W-error", "default-warnings"])
def test_record_updates_on_a_session_without_updates_says_so_once_and_never_raises(tmp_path, caplog, strict):
    model, opt = _model()
    path = tmp_path / "st6.rank0.jsonl"
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("error" if strict else "always")
        session = tensorquill.init(model, run_id="st6", every=2, auto_step=False, sink=sink.JsonlSink(path),
                                   heartbeat_seconds=None, stack_seconds=None, quiet=True)
        assert session.updates is False
        for _ in range(3):
            _steps(model, opt)
            assert session.record_updates(opt) is None
            session.step()
        assert not session._stopped and session.writer_error is None
        session.close()
    told = [r.getMessage() for r in caplog.records] if strict else [str(w.message) for w in said]
    assert len(told) == 1 and "record_updates()" in told[0] and "updates=True" in told[0], told
    assert [str(w.message) for w in said] == ([] if strict else told)
    records = _records(path)
    assert [r["step"] for r in records] == [0, 1, 2]
    assert all("update_rms" not in r and "update_not_read" not in r for r in records)
    assert sink.read_end_marker(path)["state"] == "closed"
