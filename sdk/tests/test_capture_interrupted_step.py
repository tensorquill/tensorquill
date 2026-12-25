"""An exception raised into the training thread part way through TensorQuill's end of a step.

A Python signal handler runs in the main thread between two bytecodes of whatever runs there, so the exception
it raises (`sys.exit` in a SIGTERM handler, Ctrl-C's KeyboardInterrupt, an alarm's timeout) can come out of
the middle of `Session._commit` or of a hand-over of the ring to the writer. Before, such a cut left the ring's
per-step lists of unequal lengths. A cut in `_commit` after `_steps.append` and before the last append gave
the close's flush a block whose `_decode` raised IndexError on the writer (`stamps[i]`, `amps[i]`, `waits[i]`,
`data_rows[i]` or `checkpoints[i]`, by where the cut came): capture stopped as if the sink had failed ("its sink
raised IndexError"), every step of the block was lost, and the file got a stop notice and no end marker. That
is what `test_sigterm_with_a_job_handler_that_raises_closes_the_session` showed on CI on Nov 29, 2026 (Python
3.11, PyTorch 2.6, Linux): exit 143, a records file of 0 bytes, `every=50` so no block had been written. A cut
in a hand-over (`_flush_ring`, `_hold_newest`, `_release_held`, `_put`, `_enqueue`) raised the same IndexError
later, lost a block under a closed marker, or dropped the step kept back. Now the cut step is taken back whole
in `_commit`, and a hand-over cut before its item is in the queue sets the ring back (`Session._hand_over`).

How the cut is forced, with no luck involved: `sys.settrace` raises at a chosen line of the function, for every
line that runs (the sweeps); and a real signal, raised by `signal.raise_signal` from the `time.time()` call that
`_commit` makes between two of its appends, in this process and in a job that exits by it, under `with session:`
and by the `atexit` close. The sweeps also go on training after the cut, and check that each record's learning
rate and logged value are its own step's; the round-2 sweeps compare every field of every record with an uncut run.

The rule for a cut in TensorQuill's end of a step (the optimizer's post-step hook, the `scaler.update()` wrapper once
the scaler's own update has returned, `session.step()`, through `_commit`): the step is taken back whole and the
exception goes on. Its record is not written, the next step takes its number, and what was pending for it is thrown
away (a value logged for it or a checkpoint note, with a warning), so the next record holds its own values only, and
no `step_time` (it would span two steps). An exception out of the job's own call (the scaler's update) takes nothing
back: the step has not ended, and the update made again ends it complete (round 3). A handler that calls
`close()` or `flush()` in the middle of a step's end takes that step back first (round 3). A `SystemExit` or
`KeyboardInterrupt` a handler raises always comes out as it was raised. An `Exception` subclass comes out when it
reaches the loop through unguarded code, or through a hand-over when the handler is a plain function, lambda or bound
method still installed (told by its traceback passing through the handler); otherwise (another handler shape, or
inside capture's own guarded calls: the probe, a gradient read, a hand-over's checks of layers and new parameters,
the pinned copy's start) it is taken as that call's failure.

A `close()` made on another thread while the training thread is in its end of a step (`_commit`, a hand-over or
a flush in it, a step taken back) is left to the training thread, which takes back a step not yet committed and
closes when its step end is over; a step end that begins while another thread's close is under way waits for that
close to be done with the ring (`test_a_close_from_another_thread_...` and the tests after it). A signal
that lands elsewhere in the iteration (forward, backward, pre-step and clipping hooks, `log`, `data`) and that the
job catches leaves that iteration's values to the next step's record, as before.
"""

from __future__ import annotations

import contextlib
import dis
import inspect
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture, capture_step
from tensorquill._batch_plan import SessionPlan
from tensorquill.sink import JsonlSink, end_marker_path, read_end_marker

from _said import nothing_said

SRC = str(Path(tensorquill.__file__).resolve().parents[1])

# A value logged for the cut step is lost with it, and a warning says so; a step a handler's close() or flush()
# took back is said once (the tests that count it record warnings themselves).
pytestmark = [pytest.mark.filterwarnings("ignore:TensorQuill left out"),
              pytest.mark.filterwarnings("ignore:TensorQuill took step")]


class Cut(BaseException):
    """What the tests raise into the training thread: not an Exception, as SystemExit and KeyboardInterrupt
    are not, so no `except Exception` of the capture path takes it."""


def _code_lines(name: str, owner: object = None) -> tuple[object, list[int]]:
    """`Session.<name>`'s (or `owner.<name>`'s) code object and the lines that hold code (the decorators' wrappers
    taken off)."""
    if owner is None:
        owner = capture.Session if hasattr(capture.Session, name) else capture_step._StepAccount
    func = inspect.unwrap(getattr(owner, name))
    code = func.__code__
    source = inspect.getsource(inspect.getmodule(func) or capture).splitlines()
    # A `try:` line is a NOP where the trace's line event comes before the protected block starts; no signal handler
    # runs there (CPython runs them at a call's return, a function's start and a backward jump), so it is left out.
    return code, sorted({line for _, line in dis.findlinestarts(code)
                         if line and line != code.co_firstlineno and source[line - 1].strip() != "try:"})


@contextlib.contextmanager
def _cut_at(code: object, line: int, fired: list[bool], action=None):
    """Raise `Cut` (or run `action`) in this thread when a frame of `code` is about to run `line`, once."""
    previous = sys.gettrace()

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == line and not fired[0]:
            fired[0] = True
            if action is None:
                raise Cut(f"line {line}")
            action()
        return local

    def calls(frame, event, arg):
        return local if frame.f_code is code and not fired[0] else None

    sys.settrace(calls)
    try:
        yield
    finally:
        sys.settrace(previous)


def _step(model: nn.Module, opt: torch.optim.Optimizer, session: tensorquill.Session, it: int) -> None:
    """One iteration: its learning rate and `it` logged for its step, and `evals` logged with an explicit step,
    a scalar-only record (`log(..., step=N)`), which goes to the writer with the next block."""
    for group in opt.param_groups:
        group["lr"] = 0.001 * (it + 1)
    session.log(it=it)
    session.log(evals=it, step=it)
    opt.zero_grad()
    model(torch.randn(3, 4)).sum().backward()
    opt.step()


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _run(tmp_path: Path, name: str, line: int, *, every: int, before: int, more: int, during: str = "step",
         **init) -> dict:
    """`before` steps, then one whose end is cut at `line` of `Session.<name>`, then `more` steps (the cut caught
    and training going on), then the session's close: by the cut itself when `more` is 0. With `during="flush"`
    the cut is in an explicit `flush()` after the `before` steps instead, with a scalar-only record pending;
    with `"flush_empty"` in one made with only that record pending (the ring written by a `flush()` before)."""
    code, _ = _code_lines(name)
    path = tmp_path / f"cut-{name}-{line}-{more}-{during}.jsonl"
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    fired = [False]
    with contextlib.suppress(Cut):
        with tensorquill.init(model, run_id="cut", every=every, sink=JsonlSink(path), heartbeat_seconds=None,
                              capture="full", **init) as session:
            for it in range(before):
                _step(model, opt, session, it)
            if during == "flush_empty":
                session.flush()
            if during != "step":
                session.log(flushed=1, step=before)
            try:
                with _cut_at(code, line, fired):
                    if during == "step":
                        _step(model, opt, session, before)
                    else:
                        session.flush()
            except Cut:
                if not more:
                    raise
            for it in range(before + 1, before + 1 + more):
                _step(model, opt, session, it)
    return {"fired": fired[0], "records": _records(path), "path": path, "session": session, "before": before,
            "more": more, "during": during}


def _judge(run: dict, where: str) -> None:
    """Every step before the cut written, one unbroken run of steps, each record with its own step's values
    (the learning rate set for the iteration whose value it logged), each scalar-only record logged before the
    cut or after it written once (the cut iteration's at most once), and the file closed with its marker."""
    records, session, before, more = run["records"], run["session"], run["before"], run["more"]
    rows = [r for r in records if r.get("seq") is None]
    steps = [r["step"] for r in rows]
    said = f"{where}: steps {steps}, writer_error {session.writer_error!r}"
    assert session.writer_error is None, said
    assert steps == list(range(len(steps))) and len(steps) >= before + more, said
    its = [r["scalars"]["it"] for r in rows]
    assert its == sorted(set(its)), said
    for record in rows:
        assert record["lr"] == [pytest.approx(0.001 * (record["scalars"]["it"] + 1))], f"{said}: {record}"
    evals = [r["scalars"]["evals"] for r in records if r.get("seq") is not None and "evals" in r["scalars"]]
    assert len(evals) == len(set(evals)), f"{said}: scalar-only records {evals}"
    logged = set(range(before)) | set(range(before + 1, before + 1 + more))  # the cut iteration's: at most once
    assert logged <= set(evals) <= logged | {before}, f"{said}: scalar-only records {evals}"
    flushed = [r for r in records if r.get("seq") is not None and "flushed" in r["scalars"]]
    if run["during"] != "step":
        assert len(flushed) == 1, f"{said}: {flushed}"
    marker = read_end_marker(run["path"])
    assert marker["state"] == "closed", f"{said}: {marker}"


def _sweep(tmp_path: Path, name: str, *, least: int = 3, **kwargs) -> None:
    _, lines = _code_lines(name)
    fired = 0
    for line in lines:
        run = _run(tmp_path, name, line, **kwargs)
        if kwargs.get("pinned_flush"):
            assert run["session"]._pinned_mode
        if not run["fired"]:
            continue  # a line this path does not run (another branch)
        fired += 1
        _judge(run, f"{name} cut before line {line} ({kwargs})")
    assert fired >= least, f"the cut reached {fired} lines of {name}"


# (function, every, steps before the step whose end is cut). With every=4 the ring fills at step 3, 7, 11, ...:
# step 11's commit flushes the ring and keeps step 11 back, step 12's commit releases it. With every=1 every
# commit releases the step kept back by the one before and keeps its own back.
SWEEPS = [
    ("commit", 50, 10),
    ("commit", 4, 11),
    ("commit", 1, 5),
    ("_flush_ring", 4, 11),
    ("_flush_ring", 1, 5),
    ("_gather_ring", 4, 11),
    ("_keep_newest_in_ring", 4, 11),
    ("_keep_newest_in_ring", 1, 5),
    ("_release_held", 4, 12),
    ("_release_held", 1, 5),
    ("_gather_held_release", 4, 12),
    ("_clear_ring_lists", 4, 12),
    ("_put", 4, 11),
    ("_put", 1, 5),
    ("_enqueue", 4, 11),
]


@pytest.mark.parametrize("more", [0, 6], ids=["closed_by_the_cut", "training_goes_on"])
@pytest.mark.parametrize(("name", "every", "before"), SWEEPS, ids=[f"{n}-every{e}" for n, e, _ in SWEEPS])
def test_a_cut_at_any_line_loses_no_step_before_it(tmp_path, name, every, before, more):
    """On db77478, a cut after `_steps.append` in `_commit` wrote no step at all (IndexError on the writer); in
    `_flush_ring` and `_hold_newest` the same, or 8 of 11 steps under a closed marker, or a gap; in
    `_release_held`, `_clear_ring_lists`, `_put` and `_enqueue`, the held step or a block lost."""
    _sweep(tmp_path, name, every=every, before=before, more=more)


# A cut in an explicit flush(): with steps in the ring (the scalar-only records go with the block, `_put`), and
# with only a scalar-only record pending (`_put_scalar_records`, a block with no steps).
FLUSH_SWEEPS = [
    ("_flush_ring", "flush"),
    ("_put", "flush"),
    ("_enqueue", "flush"),
    ("_put_scalar_records", "flush_empty"),
    ("_put", "flush_empty"),
]


@pytest.mark.parametrize("more", [0, 6], ids=["closed_by_the_cut", "training_goes_on"])
@pytest.mark.parametrize(("name", "during"), FLUSH_SWEEPS, ids=[f"{n}-{d}" for n, d in FLUSH_SWEEPS])
def test_a_cut_in_an_explicit_flush_writes_each_record_once(tmp_path, name, during, more):
    _sweep(tmp_path, name, every=50, before=10, more=more, during=during, least=2)


PINNED_SWEEPS = [
    ("_flush_ring", 4, 11, "step"),
    ("_gather_ring", 4, 11, "step"),
    ("_release_held", 4, 12, "step"),
    ("_gather_held_release", 4, 12, "step"),
    ("_enqueue_pending", 4, 11, "step"),
    ("_enqueue", 4, 11, "step"),
    ("_flush_ring", 1, 5, "step"),
    ("_release_held", 1, 5, "step"),
    ("_put_scalar_records_pinned", 50, 10, "flush_empty"),
    ("_enqueue_pending", 50, 10, "flush_empty"),
]


@pytest.mark.parametrize("more", [0, 6], ids=["closed_by_the_cut", "training_goes_on"])
@pytest.mark.parametrize(("name", "every", "before", "during"), PINNED_SWEEPS,
                         ids=[f"{n}-every{e}-{d}" for n, e, _, d in PINNED_SWEEPS])
def test_a_cut_on_the_pinned_path_loses_no_step_before_it(tmp_path, monkeypatch, name, every, before, during, more):
    """The pinned flush's training-thread half, with the CPU stand-in for the CUDA copier."""
    from test_pinned_flush import FakeCopies

    monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    _sweep(tmp_path, name, every=every, before=before, more=more, during=during, pinned_flush=True, least=1)


class _SignalingTime:
    """`capture.time` with a `time()` that raises `signum` in this process on the `at`-th call made by
    `_commit` (the one between its `_ring_lr` and `_ring_ts` appends): the handler runs as that call returns."""

    def __init__(self, at: int, signum: int) -> None:
        self.at, self.signum, self.calls = at, signum, 0

    def __getattr__(self, name: str):
        import time

        return getattr(time, name)

    def time(self) -> float:
        import time

        if sys._getframe(1).f_code.co_name == "commit":
            self.calls += 1
            if self.calls == self.at:
                signal.raise_signal(self.signum)
        return time.time()


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="no SIGTERM here")
def test_a_signal_whose_handler_raises_in_the_middle_of_a_step_end_loses_no_earlier_step(tmp_path, monkeypatch):
    """The CI failure's interleaving, in this process: SIGTERM arrives while `_commit` of step 9 is between two
    appends, and the handler raises. Steps 0 to 8 are written, the cut step 9 is not, and the file is closed
    with `outcome: raised`. On db77478 the file was empty and capture stopped by IndexError."""
    monkeypatch.setattr(capture_step, "time", _SignalingTime(at=10, signum=signal.SIGTERM))

    def stop(signum, frame):
        raise Cut("SIGTERM")

    previous = signal.signal(signal.SIGTERM, stop)
    path = tmp_path / "signal.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    try:
        with pytest.raises(Cut):
            with tensorquill.init(model, run_id="signal", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                                  capture="full") as session:
                for it in range(20):
                    _step(model, opt, session, it)
    finally:
        signal.signal(signal.SIGTERM, previous)
    records = _records(path)
    assert session.writer_error is None, repr(session.writer_error)
    rows = [r for r in records if r.get("seq") is None]
    assert [r["step"] for r in rows] == list(range(9))
    assert [r["scalars"]["it"] for r in rows] == list(range(9))
    marker = json.loads(end_marker_path(path).read_text())
    assert read_end_marker(path)["state"] == "closed" and marker["outcome"] == "raised"


_JOB = textwrap.dedent('''
    import signal, sys
    from pathlib import Path
    import torch
    from torch import nn
    import tensorquill
    from tensorquill import capture_step
    from tensorquill.sink import JsonlSink
    path, form = Path(sys.argv[1]), sys.argv[2]

    class SignalingTime:
        def __init__(self):
            self.calls = 0
        def __getattr__(self, name):
            import time
            return getattr(time, name)
        def time(self):
            import time
            if sys._getframe(1).f_code.co_name == "commit":
                self.calls += 1
                if self.calls == 10:
                    signal.raise_signal(signal.SIGTERM)
            return time.time()

    def stop(signum, frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    capture_step.time = SignalingTime()
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    def train(session):
        for i in range(10_000):
            opt.zero_grad()
            model(torch.randn(3, 4)).sum().backward()
            opt.step()

    session = tensorquill.init(model, run_id="term", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")
    if form == "with":
        with session:
            train(session)
    else:
        train(session)  # closed by the atexit close
''')


@pytest.mark.skipif(not hasattr(signal, "SIGTERM") or sys.platform == "win32", reason="no SIGTERM to a process here")
@pytest.mark.parametrize("form", ["with", "atexit"])
def test_a_job_whose_sigterm_handler_raises_inside_a_step_end_writes_every_earlier_step(tmp_path, form):
    """The CI job's shape (`every=50`, a handler that raises SystemExit(143)), with the signal sent from inside
    `_commit` of step 9 instead of after 0.2 s, under `-W error`: exit 143, steps 0 to 8 written and the file
    closed, both when `with session:` closes it and when the `atexit` close does. On db77478: a records file
    of 0 bytes, a stop notice, no end marker and "its sink raised IndexError" on standard error."""
    path = tmp_path / f"term-{form}.jsonl"
    env = {**os.environ, "PYTHONPATH": SRC}
    env.pop("PYTHONWARNINGS", None)
    job = subprocess.run([sys.executable, "-W", "error", "-W", "ignore:Failed to initialize NumPy", "-c", _JOB,
                          str(path), form], capture_output=True, text=True, env=env, timeout=120)
    said = f"exit {job.returncode}, standard error:\n{job.stderr}"
    assert job.returncode == 143, said
    assert [r["step"] for r in _records(path)] == list(range(9)), said
    assert read_end_marker(path)["state"] == "closed", said
    assert "IndexError" not in job.stderr and "stopped capturing" not in job.stderr, said


@pytest.mark.filterwarnings("ignore:TensorQuill stopped capturing")
def test_a_close_from_another_thread_in_the_middle_of_a_step_end_loses_no_earlier_step(tmp_path):
    """The same loss by another way in: `close()` made on another thread (README: a close on purpose while
    `train()` runs, "from another callback, or from another thread") while the training thread's `_commit` is
    between its appends. A thread switch can land there; it is forced here by running the close at that line.
    The close's flush hands the writer the half-made ring, `_decode` raises IndexError, and no step is written."""
    code, lines = _code_lines("commit")
    line = next(n for n in lines if "._ring_lr.append" in inspect.getsource(capture_step).splitlines()[n - 1])
    path = tmp_path / "thread.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    fired = [False]
    session = tensorquill.init(model, run_id="thread", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")

    def close_elsewhere():
        closer = threading.Thread(target=session.close)
        closer.start()
        closer.join(5)
        assert not closer.is_alive()

    for it in range(10):
        _step(model, opt, session, it)
    with _cut_at(code, line, fired, action=close_elsewhere):
        _step(model, opt, session, 10)
    assert fired[0] and session.closed
    session.close()
    assert session.writer_error is None, repr(session.writer_error)
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(10))


def _commit_line(text: str, after: str | None = None) -> tuple[object, int]:
    """`_StepAccount.commit`'s code object and its first line that holds `text` (after the first that holds `after`)."""
    code, lines = _code_lines("commit")
    source = inspect.getsource(capture_step).splitlines()
    start = next(n for n in lines if after in source[n - 1]) if after else 0
    return code, next(n for n in lines if n > start and text in source[n - 1])


def _closed_elsewhere_run(tmp_path: Path, text: str, *, after: str | None = None, manual: bool = False,
                          then_cut: bool = False, every: int = 50, calls: tuple[str, ...] = ("close",)) -> dict:
    """Ten steps, then an eleventh whose end runs, at the first line of `commit` that holds `text`, each of `calls`
    (`close()` or `flush()`) on a thread of its own that this thread joins (and with `then_cut`, raises `Cut` there
    after them), then two more steps and two more closes."""
    code, line = _commit_line(text, after)
    path = tmp_path / "elsewhere.jsonl"
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    session = tensorquill.init(model, run_id="elsewhere", every=every, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full", auto_step=not manual)
    fired, seen = [False], {}

    def step(it):
        _step(model, opt, session, it)
        if manual:
            session.step()

    def close():
        session.close()
        seen["closed"], seen["file closed"] = session.closed, end_marker_path(path).exists()

    def flush():
        session.flush()
        seen["flush left open"], seen["rows left"] = not session.closed, len(session._steps)

    def close_elsewhere():
        for call in calls:
            worker = threading.Thread(target=close if call == "close" else flush)
            worker.start()
            worker.join(timeout=30)
            seen["closer alive" if call == "close" else "flusher alive"] = worker.is_alive()
        if then_cut:
            raise Cut("after the close elsewhere")

    for it in range(10):
        step(it)
    try:
        with _cut_at(code, line, fired, action=close_elsewhere):
            step(10)
    except Cut:
        seen["cut came out"] = True
    if session.closed:
        session.close()
    marker_after_the_step = end_marker_path(path).exists()
    seen["rows after the step"] = len(session._steps)
    with nothing_said():
        step(11)
        step(12)
        session.close()
        session.close()
    return {"fired": fired[0], "seen": seen, "session": session, "path": path,
            "steps": [r["step"] for r in _records(path) if r.get("seq") is None],
            "marker after the step": marker_after_the_step}


def _judge_closed_elsewhere(run: dict, steps: list[int]) -> None:
    """The closer returned at once with the session closed and the file not yet closed; the training thread
    closed it when its step end was over; nothing after that is recorded; every record written once."""
    assert run["fired"]
    assert {k: v for k, v in run["seen"].items() if k not in ("cut came out", "rows after the step")} == {
        "closed": True, "file closed": False, "closer alive": False}
    assert run["marker after the step"]
    assert run["session"].writer_error is None, repr(run["session"].writer_error)
    assert run["session"].closed
    assert read_end_marker(run["path"])["state"] == "closed"
    assert run["steps"] == steps


@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual"])
@pytest.mark.parametrize("text", ["._ring_lr.append", "._commit_scalars()"])
def test_a_close_from_another_thread_before_the_commit_point_takes_the_step_back_and_closes_after_the_step(
        tmp_path, text, manual):
    with pytest.warns(RuntimeWarning, match="TensorQuill took step 10 back: close\\(\\) was called on another thread"):
        run = _closed_elsewhere_run(tmp_path, text, manual=manual)
    _judge_closed_elsewhere(run, list(range(10)))


def test_a_close_from_another_thread_during_the_hand_over_at_a_steps_start_takes_that_step_back(tmp_path):
    """With `every=5` the step before kept back the newest step when the ring filled, and step 10's end begins by
    handing it to the writer (`_release_held`): a close made there, before the step's number is set aside, takes
    step 10 back, and every earlier step is written once."""
    with pytest.warns(RuntimeWarning, match="TensorQuill took step 10 back"):
        run = _closed_elsewhere_run(tmp_path, "s._hand_over(s._release_held)", every=5)
    _judge_closed_elsewhere(run, list(range(10)))


def test_a_close_from_another_thread_during_the_flush_at_a_steps_end_keeps_the_step(tmp_path):
    """With `every=11` step 10 fills the ring, and its end hands the block to the writer after its commit point
    (`_flush(hold_newest=True)`): the step stands, and the close made there writes it with the others."""
    run = _closed_elsewhere_run(tmp_path, "s._flush(hold_newest=True)", after="self.commit_cut, self.consumed_now = None",
                                every=11)
    _judge_closed_elsewhere(run, list(range(11)))


def test_a_close_from_another_thread_after_the_commit_point_keeps_the_step_and_closes_after_it(tmp_path):
    run = _closed_elsewhere_run(tmp_path, "if probe_due:", after="self.commit_cut, self.consumed_now = None")
    _judge_closed_elsewhere(run, list(range(11)))


def test_a_cut_after_a_close_from_another_thread_takes_the_step_back_and_still_closes(tmp_path):
    """A signal's exception in the same step end after the close was left to it: the step is taken back by the
    exception, as any cut step is, the exception comes out, and the close asked for is still made on the way out."""
    run = _closed_elsewhere_run(tmp_path, "._ring_ts.append", then_cut=True)
    assert run["seen"]["cut came out"]
    _judge_closed_elsewhere(run, list(range(10)))


def _judge_flushed_elsewhere(run: dict, steps: list[int]) -> None:
    """The flusher returned at once with the session open and the ring not yet handed over (its rows still there);
    the training thread flushed when its step end was over (no row left after the step); training went on and
    every completed step is written once."""
    assert run["fired"]
    assert run["seen"]["flush left open"] and run["seen"]["rows left"] > 0 and not run["seen"]["flusher alive"]
    assert run["seen"]["rows after the step"] == 0
    assert not run["marker after the step"]
    assert run["session"].writer_error is None, repr(run["session"].writer_error)
    assert read_end_marker(run["path"])["state"] == "closed"
    assert run["steps"] == steps


@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual"])
@pytest.mark.parametrize("text", ["._ring_lr.append", "._commit_scalars()"])
def test_a_flush_from_another_thread_in_the_middle_of_a_step_end_lets_the_step_finish_and_flushes_after_it(
        tmp_path, text, manual):
    """The flush the training thread waits for (it joins the flushing thread) is made while its commit is half done:
    the flush is left to the training thread, the step is committed, the ring is handed over when the step's end is
    over, the session stays open and training goes on."""
    with nothing_said():
        run = _closed_elsewhere_run(tmp_path, text, manual=manual, calls=("flush",))
    _judge_flushed_elsewhere(run, list(range(13)))


@pytest.mark.parametrize("joined", [False, True], ids=["ordinary-close", "joined-close"])
def test_a_signal_at_ring_release_does_not_strand_a_close(tmp_path, joined):
    path, model, opt, session = _plain_run(tmp_path, "release")
    release, lines = _code_lines("give_ring")
    interrupted = [False]

    def close_elsewhere():
        worker = threading.Thread(target=session.close)
        worker.start()
        worker.join(5)
        assert not worker.is_alive()

    def interrupt():
        if joined:
            close_elsewhere()
        signal.raise_signal(signal.SIGINT)

    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with _cut_at(release, lines[0], interrupted, action=interrupt), pytest.raises(KeyboardInterrupt):
            if joined:
                _step(model, opt, session, 10)
            else:
                session.close()
    finally:
        signal.signal(signal.SIGINT, before)
    close_elsewhere()
    assert interrupted[0] and not session._worker.is_alive()
    assert read_end_marker(path)["state"] == "closed"
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(11 if joined else 10))


@pytest.mark.parametrize("later_hook", [False, True], ids=["blocked-writer", "another-global-hook"])
def test_a_joined_close_leaves_the_optimizer_hooks_and_the_writer_free_to_finish(tmp_path, later_hook):
    path, model, opt, session = _plain_run(tmp_path, "close-hook")
    writing, finished = threading.Event(), threading.Event()
    write = session._sink.write
    waits, seen = [], []
    producer, flushes = threading.get_ident(), []
    flush = session._flush

    def record_flush(**kwargs):
        flushes.append(threading.get_ident())
        flush(**kwargs)

    session._flush = record_flush

    def blocked(records):
        writing.set()
        waits.append(finished.wait(2))
        write(records)

    def request():
        closer = threading.Thread(target=session.close)
        closer.start()
        closer.join(5)
        assert not closer.is_alive() and session.closed

    session._sink.write = blocked
    handle = None
    if later_hook:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        def later(*args):
            seen.append("end")
            session.close()

        handle = register_optimizer_step_post_hook(later)
    try:
        code, line = _commit_line("._commit_scalars()")
        with _cut_at(code, line, [False], action=request):
            _step(model, opt, session, 10)
        assert writing.wait(5)
        _step(model, opt, session, 11)
    finally:
        finished.set()
        session.close()
        if handle is not None:
            handle.remove()
    assert waits and all(waits)
    assert flushes == [producer]
    assert seen == (["end", "end"] if later_hook else [])
    assert read_end_marker(path)["state"] == "closed"
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(10))


def test_a_cut_as_close_takes_the_ring_lets_another_thread_finish_the_close(tmp_path):
    path, _, _, session = _plain_run(tmp_path, "retry-close")
    code, lines = _code_lines("close")
    source = inspect.getsource(capture).splitlines()
    line = next(n for n in lines if "if self._not_a_step is not None:" in source[n - 1])
    with _cut_at(code, line, [False]), pytest.raises(Cut):
        session.close()
    closer = threading.Thread(target=session.close)
    closer.start()
    closer.join(5)
    assert not closer.is_alive()
    assert read_end_marker(path)["state"] == "closed"
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(10))


def test_a_step_end_that_begins_during_a_close_on_another_thread_waits_for_it_and_records_nothing(tmp_path):
    """The other way round: the close is under way on another thread, paused just after it took the ring and before
    it marks the session closed, when the training thread ends a step. The step end waits until the close is done
    with the ring (a short while here: the closer is let go 0.3 s later) and then finds the session closed."""
    path = tmp_path / "waits.jsonl"
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    session = tensorquill.init(model, run_id="waits", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")
    for it in range(10):
        _step(model, opt, session, it)
    code, lines = _code_lines("close")
    source = inspect.getsource(capture).splitlines()
    line = next(n for n in lines if "if self._not_a_step is not None:" in source[n - 1])
    paused, go, fired = threading.Event(), threading.Event(), [False]

    def pause():
        paused.set()
        go.wait(30)

    def close():
        with _cut_at(code, line, fired, action=pause):
            session.close()

    closer = threading.Thread(target=close)
    closer.start()
    assert paused.wait(30)
    threading.Timer(0.3, go.set).start()
    began = time.monotonic()
    _step(model, opt, session, 10)
    waited = time.monotonic() - began
    closer.join(30)
    assert not closer.is_alive() and fired[0]
    assert 0.2 < waited < capture_step.STEP_END_WAIT_SECONDS
    assert session.writer_error is None, repr(session.writer_error)
    assert read_end_marker(path)["state"] == "closed"
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(10))


_FLUSH_HOLDS = 'skip, abandon = self._step_account.entered_inside_step_end("flush()")'


def _paused_flush(session) -> tuple[threading.Thread, threading.Event, threading.Event, list[bool]]:
    """A `flush()` on a thread of its own, paused once it holds the ring until `go` is set."""
    code, lines = _code_lines("flush")
    source = inspect.getsource(capture).splitlines()
    line = next(n for n in lines if _FLUSH_HOLDS in source[n - 1])
    paused, go, fired = threading.Event(), threading.Event(), [False]

    def pause():
        paused.set()
        go.wait(30)

    def flush():
        with _cut_at(code, line, fired, action=pause):
            session.flush()

    flusher = threading.Thread(target=flush)
    flusher.start()
    assert paused.wait(30)
    return flusher, paused, go, fired


def _plain_run(tmp_path: Path, name: str):
    path = tmp_path / f"{name}.jsonl"
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    session = tensorquill.init(model, run_id=name, every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")
    for it in range(10):
        _step(model, opt, session, it)
    return path, model, opt, session


def test_a_step_end_that_begins_during_a_flush_on_another_thread_waits_for_it_and_records_the_step(tmp_path):
    """The flush holds the ring on another thread when the training thread ends step 10: the step end waits until
    the flush is done with it (the flusher is let go 0.3 s later), then records the step; the session stays open."""
    path, model, opt, session = _plain_run(tmp_path, "flush-first")
    flusher, _, go, fired = _paused_flush(session)
    threading.Timer(0.3, go.set).start()
    began = time.monotonic()
    with nothing_said():
        _step(model, opt, session, 10)
    waited = time.monotonic() - began
    flusher.join(30)
    assert not flusher.is_alive() and fired[0]
    assert 0.2 < waited < capture_step.STEP_END_WAIT_SECONDS
    assert not session.closed and session._steps == [10]
    with nothing_said():
        _step(model, opt, session, 11)
        session.close()
    assert session.writer_error is None, repr(session.writer_error)
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(12))


@pytest.mark.parametrize("calls", [("flush", "close"), ("close", "flush")], ids=["flush-then-close", "close-then-flush"])
def test_a_close_and_a_flush_from_other_threads_in_one_step_end_are_made_as_the_close(tmp_path, calls):
    with pytest.warns(RuntimeWarning, match="TensorQuill took step 10 back"):
        run = _closed_elsewhere_run(tmp_path, "._ring_lr.append", calls=calls)
    assert run["fired"] and not run["seen"]["closer alive"] and not run["seen"]["flusher alive"]
    assert run["seen"]["closed"] and not run["seen"]["file closed"] and run["seen"]["rows left"] > 0
    assert run["seen"]["flush left open"] is (calls[0] == "flush")
    assert run["marker after the step"]
    assert run["session"].writer_error is None, repr(run["session"].writer_error)
    assert run["steps"] == list(range(10))


def test_two_flushes_from_other_threads_in_one_step_end_flush_once_after_it(tmp_path):
    with nothing_said():
        run = _closed_elsewhere_run(tmp_path, "._ring_lr.append", calls=("flush", "flush"))
    _judge_flushed_elsewhere(run, list(range(13)))


def test_joined_flushes_during_a_flush_are_covered_by_that_flush(tmp_path):
    path, model, opt, session = _plain_run(tmp_path, "coalesced")
    flush, calls = session._flush, []

    def request():
        worker = threading.Thread(target=session.flush)
        worker.start()
        worker.join(5)
        assert not worker.is_alive()

    def while_flushing(**kwargs):
        calls.append(1)
        if len(calls) < 8:
            request()
        flush(**kwargs)

    session._flush = while_flushing
    code, line = _commit_line("._ring_lr.append")
    with _cut_at(code, line, [False], action=request):
        _step(model, opt, session, 10)
    del session._flush
    session.close()
    assert calls == [1]
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(11))


def test_a_cut_after_a_flush_from_another_thread_takes_the_step_back_and_still_flushes(tmp_path):
    """A signal's exception in the same step end after the flush was left to it: the step is taken back, the
    exception comes out, the flush is made on the way out, and training goes on (the next step takes number 10)."""
    run = _closed_elsewhere_run(tmp_path, "._ring_ts.append", then_cut=True, calls=("flush",))
    assert run["seen"]["cut came out"]
    _judge_flushed_elsewhere(run, list(range(12)))


@pytest.mark.parametrize("call", ["close", "flush"])
def test_a_call_from_another_thread_inside_the_step_ends_exception_handler_waits_for_the_take_back(tmp_path, call):
    """A cut in the commit, and in the optimizer hook's handler, as it takes the step back, a `close()` or
    `flush()` on a thread the training thread joins: the ring is still held there, so the call is left to the
    training thread and made after the take-back; no half-made step reaches the writer."""
    path, model, opt, session = _plain_run(tmp_path, f"handler-{call}")
    code, line = _commit_line("._ring_ts.append")
    account, cut, fired = session._step_account, [False], []
    take_back = account.take_back_step

    def in_the_handler(*args):
        if cut[0] and not fired:
            fired.append("handler")
            worker = threading.Thread(target=getattr(session, call))
            worker.start()
            worker.join(30)
            fired.append(f"worker alive {worker.is_alive()}")
        return take_back(*args)

    account.take_back_step = in_the_handler
    with _cut_at(code, line, cut), pytest.raises(Cut):
        _step(model, opt, session, 10)
    del account.take_back_step
    fired.insert(0, "cut" if cut[0] else "no cut")
    assert fired == ["cut", "handler", "worker alive False"]
    with nothing_said():
        _step(model, opt, session, 11)
        session.close()
    assert session.writer_error is None, repr(session.writer_error)
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(10 if call == "close" else 11))


def test_a_cut_before_the_step_end_has_the_ring_waits_for_a_flush_on_another_thread_before_taking_the_step_back(
        tmp_path):
    """A signal's cut as the optimizer hook asks for the ring a flush on another thread holds: its handler takes the
    ring (waiting until the flusher is let go, 0.3 s later) before it takes the step back, the exception comes out,
    and training goes on with the session open."""
    path, model, opt, session = _plain_run(tmp_path, "cut-waits")
    hook, lines = _code_lines("after_optimizer_step", capture_step._StepAccount)
    source = inspect.getsource(capture_step).splitlines()
    line = next(n for n in lines if "if not self.take_ring():" in source[n - 1])
    flusher, _, go, flushed = _paused_flush(session)
    threading.Timer(0.3, go.set).start()
    cut = [False]
    began = time.monotonic()
    with _cut_at(hook, line, cut), pytest.raises(Cut):
        _step(model, opt, session, 10)
    waited = time.monotonic() - began
    flusher.join(30)
    assert cut[0] and flushed[0] and not flusher.is_alive()
    assert 0.2 < waited < capture_step.STEP_END_WAIT_SECONDS
    assert not session.closed and session._steps == []
    with nothing_said():
        _step(model, opt, session, 11)
        session.close()
    assert session.writer_error is None, repr(session.writer_error)
    records = [r for r in _records(path) if r.get("seq") is None]
    assert [r["step"] for r in records] == list(range(11))
    assert records[10]["scalars"] == {"it": 11}


def test_a_flush_past_the_bound_keeps_completed_steps_and_stops_without_reusing_values(tmp_path, monkeypatch):
    """The caller gives up without touching the ring. The flusher finishes handing it over before capture stops."""
    monkeypatch.setattr(capture_step, "STEP_END_WAIT_SECONDS", 0.1)
    path, model, opt, session = _plain_run(tmp_path, "refused")
    flusher, _, go, fired = _paused_flush(session)
    second = threading.Thread(target=session.flush)
    second.start()
    second.join(2)
    with pytest.warns(RuntimeWarning, match="held the ring") as said:
        try:
            assert not second.is_alive()
            session.log(only_on_ten=42)
            _step(model, opt, session, 10)
            assert session._steps == list(range(10))
        finally:
            go.set()
            flusher.join(30)
        assert not flusher.is_alive() and fired[0]
        _step(model, opt, session, 11)
        session.close()
    records = [r for r in _records(path) if r.get("seq") is None]
    assert [r["scalars"] for r in records] == [{"it": i} for i in range(10)]
    assert [r["step"] for r in records] == list(range(10))
    assert len(said) == 1
    assert isinstance(session.writer_error, TimeoutError)
    assert not end_marker_path(path).exists()
    notice = read_end_marker(path)
    assert (notice["state"], notice["reason"], notice["step"]) == ("capture_stopped", "flush_error", 9)


@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual"])
def test_a_stalled_flush_does_not_skip_or_add_a_sharded_probe_pass(tmp_path, monkeypatch, manual):
    monkeypatch.setattr(capture_step, "STEP_END_WAIT_SECONDS", 0.1)
    path = tmp_path / "probe.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    other = torch.optim.SGD(nn.Linear(4, 1).parameters(), lr=0.001)
    passes = []

    def probe(m):
        passes.append(1)
        return m(torch.ones(1, 4))

    session = tensorquill.init(model, sink=JsonlSink(path), every=50, auto_step=not manual, heartbeat_seconds=None,
                               probe=probe, probe_every=2)
    session._probe_ranks = True

    def step(i):
        _step(model, opt, session, i)
        if manual:
            session.record_step(step=i)

    step(0)
    flusher, _, go, _ = _paused_flush(session)
    with pytest.warns(RuntimeWarning, match="held the ring"):
        try:
            step(1)
            other.step()
            step(2)
        finally:
            go.set()
            flusher.join(5)
    step(3)
    session.close()
    capture._retire_counting_sessions(model)
    assert len(passes) == 2 and session._step_ends == 4
    assert read_end_marker(path)["step"] == 0


# ---- every field of every record against a clean run ------------------------------------------------------------
#
# Round 2 (Nov 29, 2026): the sweeps above use SGD with no update sizes and look at the learning rate and one logged
# value. These run AdamW with update sizes, gradient norms and weight checks on every step, clipping, a logged value
# for the cut step only, a batch noted with `session.data`, data timing, and on the manual path a caller's skip, and
# compare every field of every record with the same run left uncut, iteration by iteration. Found by them on fa5b425
# (and by the review): a set-back hand-over wrote the newest step's update size on the block's first record (row 0 of
# the update ring was moved before the put and not set back); and a step taken back left what was pending for it to
# the next record (a clip norm and clip-call count over two steps, the cut step's gradient norms, two batches, a
# value logged for the cut step, a caller's skip, a data wait and step time over two steps).

# Differ between any two runs, or carry the step number, which shifts by one after a step taken back.
_VOLATILE = {"ts", "step", "attempt", "step_time", "data_wait", "system"}


class _Batches:
    def __init__(self, n: int) -> None:
        self.n = n

    def __iter__(self):
        import time

        for it in range(self.n):
            time.sleep(0.001)
            yield it


def _rich_run(tmp_path: Path, tag: str, cut: tuple | None, *, every: int, before: int, more: int,
              manual: bool = False, pinned: bool = False, variant: str = "full", retry: bool = False
              ) -> tuple[bool, list[dict], tensorquill.Session]:
    """`variant`: "full" (a linear layer, clipping), "moe" (a router counted, clipping's hook off), "routers"
    (`capture="routers"`: router counts only), "entropy" (router counts and the router's token entropy, read from
    its logits module, `token_entropy=True`) or "scaler" (a CPU `GradScaler` given to `init`, the step ended by
    `scaler.update()`)."""
    from conftest import ToyMoE

    torch.manual_seed(0)
    moe = variant in ("moe", "routers", "entropy")
    model = ToyMoE() if moe else nn.Linear(4, 2)
    xs = [torch.randn(16, 8) if moe else torch.randn(3, 4) for _ in range(before + more + 1)]
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cpu") if variant == "scaler" else None
    path = tmp_path / f"{tag}.jsonl"
    fired = [False]
    options: dict = {"capture": "full", "updates": True, "grads": 1, "weights": 1}
    if moe:
        options.update(routers={"router": 4}, clip_norm=False)
    if variant == "routers":
        options = {"capture": "routers", "routers": {"router": 4}}
    if variant == "entropy":
        options = {"capture": "routers", "routers": {"router.proj": 4}, "token_entropy": True}
    if scaler is not None:
        options["scaler"] = scaler
    session = tensorquill.init(model, run_id="rich", every=every, sink=JsonlSink(path), heartbeat_seconds=None,
                               auto_step=not manual, pinned_flush=pinned, **options)

    def one(it: int) -> None:
        for group in opt.param_groups:
            group["lr"] = 0.001 * (it + 1)
        session.log(it=it)
        if it == before:
            session.log(only_cut=it)
        session.data(indices=[it, it + 100])
        opt.zero_grad()
        loss = ((it + 1) * model(xs[it])).sum()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
            scaler.step(opt)
            scaler.update()
            return
        loss.backward()
        if not moe:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        opt.step()
        if manual:
            session.record_updates(opt)
            session.step(lr=[0.001 * (it + 1)], skipped=it % 3 == 0)

    with session:
        for it in session.time_data(_Batches(before + more + 1)):
            if it == before and cut is not None:
                code, line = cut
                try:
                    with _cut_at(code, line, fired):
                        one(it)
                except Cut:
                    if retry and scaler is not None and scaler._per_optimizer_states:
                        scaler.update()  # the scaler's update had not run: the job makes it again
            else:
                one(it)
    rows = [r for r in _records(path) if r.get("seq") is None]
    return fired[0], rows, session


def _differences(want, got, where=""):
    if isinstance(want, dict) and isinstance(got, dict):
        out = [f"{where}.{k}: only in the {'clean' if k in want else 'cut'} run"
               for k in sorted(set(want) ^ set(got))]
        for key in sorted(set(want) & set(got)):
            out += _differences(want[key], got[key], f"{where}.{key}")
        return out
    if isinstance(want, list) and isinstance(got, list) and len(want) == len(got):
        return [d for i, (a, b) in enumerate(zip(want, got)) for d in _differences(a, b, f"{where}[{i}]")]
    if isinstance(want, float) and isinstance(got, float):
        return [] if want == pytest.approx(got, rel=1e-9, abs=1e-12) else [f"{where}: clean {want!r}, cut {got!r}"]
    return [] if want == got else [f"{where}: clean {want!r}, cut {got!r}"]


def _judge_rich(clean: list[dict], rows: list[dict], session, before: int, where: str) -> None:
    assert session.writer_error is None, f"{where}: {session.writer_error!r}"
    steps = [r["step"] for r in rows]
    assert steps == list(range(len(steps))), f"{where}: steps {steps}"
    by_it = {r["scalars"]["it"]: r for r in clean}
    its = [r["scalars"]["it"] for r in rows]
    assert set(by_it) - {before} <= set(its) <= set(by_it), f"{where}: iterations {its}"
    problems = []
    for record in rows:
        it = record["scalars"]["it"]
        want = {k: v for k, v in by_it[it].items() if k not in _VOLATILE}
        got = {k: v for k, v in record.items() if k not in _VOLATILE}
        problems += [f"it={it}{d}" for d in _differences(want, got)]
        if "step_time" in record and record.get("data_wait") is not None:
            assert record["data_wait"] <= record["step_time"] + 1e-6, f"{where}: it={it} {record}"
    assert not problems, f"{where}:\n  " + "\n  ".join(problems[:20])
    if before not in its and before + 1 in its:
        after = rows[its.index(before + 1)]
        assert "step_time" not in after, f"{where}: the step after the one taken back has a step_time {after}"


# (function, owner, every, steps before the cut one, manual, pinned)
RICH_SWEEPS = [
    ("after_optimizer_step", capture_step._StepAccount, 4, 11, False, False),
    ("commit", capture_step._StepAccount, 4, 11, False, False),
    ("_flush_ring", None, 4, 11, False, False),
    ("_gather_ring", None, 4, 11, False, False),
    ("_keep_newest_in_ring", None, 4, 11, False, False),
    ("_move_newest_update", None, 4, 11, False, False),
    ("_release_held", None, 4, 12, False, False),
    ("_put", None, 4, 11, False, False),
    ("_enqueue", None, 4, 11, False, False),
    ("offer", capture._WriterQueue, 4, 11, False, False),
    ("manual_step", capture_step._StepAccount, 4, 11, True, False),
    ("commit", capture_step._StepAccount, 4, 11, True, False),
    ("_flush_ring", None, 4, 11, False, True),
    ("_gather_ring", None, 4, 11, False, True),
    ("_move_newest_update", None, 4, 11, False, True),
    ("_release_held", None, 4, 12, False, True),
    ("_gather_held_release", None, 4, 12, False, True),
    ("_enqueue_pending", None, 4, 11, False, True),
]


def _scaler_update_code() -> object:
    """The code of the wrapper that is `scaler.update` while a session watches the scaler (`_install_scaler_watch`)."""
    return next(const for const in capture_step._install_scaler_watch.__code__.co_consts
                if inspect.iscode(const) and const.co_name == "update")


# (function, owner, every, steps before the cut one, manual, pinned, variant); owner "scaler" names the wrapper.
RICH_SWEEPS = [(*row, "full") for row in RICH_SWEEPS] + [
    ("after_optimizer_step", capture_step._StepAccount, 4, 11, False, False, "moe"),
    ("commit", capture_step._StepAccount, 4, 11, False, False, "moe"),
    ("after_optimizer_step", capture_step._StepAccount, 4, 11, False, False, "routers"),
    ("commit", capture_step._StepAccount, 4, 11, False, False, "routers"),
    ("after_optimizer_step", capture_step._StepAccount, 4, 11, False, False, "entropy"),
    ("commit", capture_step._StepAccount, 4, 11, False, False, "entropy"),
    ("_flush_ring", None, 4, 11, False, True, "entropy"),
    ("_release_held", None, 4, 12, False, True, "entropy"),
    # A cut before the scaler's own update has run leaves the scaler mid-update (its next `unscale_` raises), so the
    # job makes the update again, as it must to go on: that step's record is then complete (round 3).
    ("update", "scaler", 4, 11, False, False, "scaler-retry"),
    ("scaler_before_update", capture_step._StepAccount, 4, 11, False, False, "scaler-retry"),
    ("scaler_after_update", capture_step._StepAccount, 4, 11, False, False, "scaler"),
    ("commit", capture_step._StepAccount, 4, 11, False, False, "scaler"),
]


@pytest.mark.parametrize(("name", "owner", "every", "before", "manual", "pinned", "variant"), RICH_SWEEPS,
                         ids=[f"{n}{'-manual' if m else ''}{'-pinned' if p else ''}-{v}"
                              for n, _, _, _, m, p, v in RICH_SWEEPS])
def test_a_cut_leaves_every_field_of_every_record_its_own_steps(tmp_path, monkeypatch, name, owner, every, before,
                                                                 manual, pinned, variant):
    """A cut at each line, training going on after it: every record equals the uncut run's record of the same
    iteration in every field but the step number, the time stamps and the timings, the cut iteration's record is
    the only one that may be missing, and the record after a step taken back has no step time."""
    if pinned:
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    more, retry = 5, False
    if variant.endswith("-retry"):
        variant, retry = variant[: -len("-retry")], True
    _, clean, _ = _rich_run(tmp_path, "clean", None, every=every, before=before, more=more, manual=manual,
                            pinned=pinned, variant=variant)
    assert clean[0].get("data") and clean[0].get("scalars")
    if variant == "full":
        assert clean[0].get("update_rms") and clean[0].get("clip_grad_norm") and clean[0].get("grad_norms")
    if variant in ("moe", "routers", "entropy"):
        assert clean[0].get("moe")
    if variant == "entropy":
        assert all(r["token_entropy"]["router.proj"]["tokens"] == 16 for r in clean)
    if variant == "scaler":
        assert "grad_scale" in clean[0] and clean[0].get("update_rms")
    if owner == "scaler":
        code = _scaler_update_code()
        source = inspect.getsource(capture_step).splitlines()
        lines = sorted({line for _, line in dis.findlinestarts(code)
                        if line and line != code.co_firstlineno and source[line - 1].strip() != "try:"})
    else:
        code, lines = _code_lines(name, owner)
    if name in ("step", "manual_step"):
        # Its checks of the arguments come first and raise before anything of the step is read; the rule starts
        # at the `try:` after them (the account takes the step back from the except).
        source, first = inspect.getsourcelines(inspect.unwrap(getattr(capture.Session if owner is None else owner, name)))
        start = first + next(i for i, text in enumerate(source) if text.strip() == "try:")
        lines = [line for line in lines if line > start]
    fired = 0
    for line in lines:
        hit, rows, session = _rich_run(tmp_path, f"cut-{line}", (code, line), every=every, before=before, more=more,
                                       manual=manual, pinned=pinned, variant=variant, retry=retry)
        if not hit:
            continue
        fired += 1
        _judge_rich(clean, rows, session, before, f"{name} cut before line {line}")
        assert read_end_marker(tmp_path / f"cut-{line}.jsonl")["state"] == "closed"
    assert fired >= 1, f"the cut reached no line of {name}"


# ---- an Exception a handler raises, and a lost queue lock -----------------------------------------------------------


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="no SIGTERM here")
def test_an_exception_a_signal_handler_raises_inside_a_hand_over_comes_out_unchanged(tmp_path, monkeypatch):
    """A handler that raises an `Exception` subclass (an alarm's `TimeoutError`) while the ring-full flush is handing
    the ring over (in the writer queue's put): the exception reaches the training loop, capture goes on, and every
    step is written, step 7 too, which was committed before its flush was cut (the flush is set back and made
    again at the next step). On fa5b425 the `except Exception` of `_flush` took it for
    the flush's own failure: capture stopped (`flush_error`) and the job never saw its timeout."""

    class Clock:
        def __init__(self) -> None:
            self.armed = False

        def __getattr__(self, name: str):
            import time

            return getattr(time, name)

        def monotonic(self) -> float:
            import time

            if self.armed and sys._getframe(1).f_code.co_name == "offer":
                self.armed = False
                signal.raise_signal(signal.SIGTERM)
            return time.monotonic()

    clock = Clock()
    monkeypatch.setattr(capture, "time", clock)

    def stop(signum, frame):
        raise TimeoutError("the job's own alarm")

    previous = signal.signal(signal.SIGTERM, stop)
    path = tmp_path / "alarm.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    seen = []
    try:
        with tensorquill.init(model, run_id="alarm", every=4, sink=JsonlSink(path), heartbeat_seconds=None,
                              capture="full") as session:
            for it in range(12):
                clock.armed = it == 7  # step 7 fills the ring: its flush puts a block
                try:
                    _step(model, opt, session, it)
                except TimeoutError as error:
                    seen.append((it, str(error)))
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert seen == [(7, "the job's own alarm")]
    assert session.writer_error is None and not session._stopped, repr(session.writer_error)
    rows = [r for r in _records(path) if r.get("seq") is None]
    assert [r["step"] for r in rows] == list(range(12))
    assert [r["scalars"]["it"] for r in rows] == list(range(12))
    assert read_end_marker(path)["state"] == "closed"


def test_a_writer_queue_lock_left_taken_stops_capture_instead_of_hanging_training(tmp_path, monkeypatch):
    """The queue's lock left taken for good (as a cut inside `queue.Queue.put`, at the return of
    `Condition.__enter__`, left it on fa5b425, where the next put or `holds` then waited for ever): the next
    hand-over waits at most `QUEUE_LOCK_SECONDS` for it, then capture stops with one warning and training goes on;
    `close()` returns within its bound."""
    import time

    monkeypatch.setattr(capture, "QUEUE_LOCK_SECONDS", 0.2)
    monkeypatch.setattr(capture, "STOPPED_CLOSE_SECONDS", 1.0)
    path = tmp_path / "lock.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    session = tensorquill.init(model, run_id="lock", every=4, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")
    for it in range(3):
        _step(model, opt, session, it)
    session._queue.mutex.acquire()  # lost: nothing in the session releases it
    try:
        started = time.monotonic()
        with pytest.warns(RuntimeWarning, match="lock stayed taken"):
            for it in range(3, 8):
                _step(model, opt, session, it)
        assert time.monotonic() - started < 5
        assert session._stopped and "lock stayed taken" in str(session.writer_error)
        started = time.monotonic()
        session.close()
        assert time.monotonic() - started < 5
        # The writer stays blocked on the lock, so no stop notice is written: the file reads as cut off.
        assert read_end_marker(path)["state"] == "not_closed"
    finally:
        session._queue.mutex.release()
    session._worker.join(5 * capture.WRITER_WAKE_SECONDS)
    assert not session._worker.is_alive()


def test_a_cut_while_the_queue_lock_is_lost_comes_out_and_writes_no_step_twice(tmp_path, monkeypatch):
    """A cut inside the hand-over's put when the queue's lock is lost: whether the block is in cannot be known
    (`holds` gives None after `QUEUE_LOCK_SECONDS`), so nothing is set back, capture stops, and the cut comes out
    to the training loop instead of waiting on the lock."""
    import time

    monkeypatch.setattr(capture, "QUEUE_LOCK_SECONDS", 0.2)
    monkeypatch.setattr(capture, "STOPPED_CLOSE_SECONDS", 1.0)
    code, lines = _code_lines("offer", capture._WriterQueue)
    line = lines[0]
    path = tmp_path / "lost.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    session = tensorquill.init(model, run_id="lost", every=4, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")
    for it in range(3):
        _step(model, opt, session, it)
    fired = [False]
    session._queue.mutex.acquire()
    try:
        started = time.monotonic()
        with pytest.raises(Cut), pytest.warns(RuntimeWarning, match="lock stayed taken"):
            with _cut_at(code, line, fired):
                _step(model, opt, session, 3)  # step 3 fills the ring: its flush puts a block
        assert fired[0] and time.monotonic() - started < 5
        assert session._stopped
        session.close()
        steps = [r["step"] for r in _records(path) if r.get("seq") is None]
        assert len(steps) == len(set(steps))
    finally:
        session._queue.mutex.release()
    session._worker.join(5 * capture.WRITER_WAKE_SECONDS)
    assert not session._worker.is_alive()


def test_a_wrong_lr_given_to_step_raises_and_takes_nothing_of_the_step_back(tmp_path):
    """`step(lr=<not a number>)` is the caller's error, raised before the take-back's `try`: the step's values stay
    pending, and the call made again with a right `lr` writes the same record as a run with no wrong call."""

    def run(wrong: bool) -> list[dict]:
        torch.manual_seed(0)
        model = nn.Linear(4, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        path = tmp_path / f"lr-{wrong}.jsonl"
        with tensorquill.init(model, run_id="lr", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                              capture="full", auto_step=False) as session:
            for it in range(3):
                session.log(it=it)
                opt.zero_grad()
                model(torch.randn(3, 4)).sum().backward()
                opt.step()
                if wrong and it == 1:
                    with pytest.raises(ValueError):
                        session.step(lr="not a number")
                session.step(lr=0.01)
        return [{k: v for k, v in r.items() if k not in _VOLATILE} for r in _records(path)]

    assert run(True) == run(False)


# ---- round 3: the job's own exception takes nothing back; a handler's own flush() or close() --------------------------


def _scaler_run(tmp_path: Path, tag: str, fail=None) -> list[dict]:
    """A CPU `GradScaler` run, `every=50`, clipping, a logged value and a batch a step. `fail(it, scaler)` makes that
    iteration's `scaler.update()` raise; the job then makes it again, the only way it can go on."""
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    xs = [torch.randn(3, 4) for _ in range(16)]
    scaler = torch.amp.GradScaler("cpu")
    path = tmp_path / f"{tag}.jsonl"
    with tensorquill.init(model, run_id="se", every=50, sink=JsonlSink(path), heartbeat_seconds=None, scaler=scaler,
                          capture="full") as session:
        for it in range(16):
            session.log(it=it)
            session.data(indices=[it])
            opt.zero_grad()
            scaler.scale((it + 1) * model(xs[it]).sum()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
            scaler.step(opt)
            if fail is not None and fail(it, scaler):
                scaler.update()
            else:
                scaler.update()
    return [{k: v for k, v in r.items() if k not in _VOLATILE} for r in _records(path) if r.get("seq") is None]


def test_the_jobs_own_scaler_update_that_raises_and_is_made_again_writes_a_complete_record(tmp_path):
    """`scaler.update(new_scale="bad")` raises AttributeError in the scaler's own code and the job calls
    `scaler.update()` again. The step had not ended, so nothing of it is taken back: every record equals the run
    with no error, field by field, as on db77478. On 8b0bbfe the take-back threw the pending values away and the
    update made again wrote `scalars: None`, `data: {"batches": 0}` (a false "no batch drawn") and no clip norm."""

    def fail(it: int, scaler) -> bool:
        if it != 10:
            return False
        with pytest.raises(AttributeError):
            scaler.update(new_scale="bad")
        return True

    assert _scaler_run(tmp_path, "bad", fail) == _scaler_run(tmp_path, "clean")


def test_a_cut_before_the_scalers_own_update_runs_and_the_update_made_again_writes_a_complete_record(tmp_path):
    """The cut at the wrapper's call of the scaler's own `update`, before it runs: the job makes the update again
    and the step's record is complete, every field as in the uncut run."""
    code = _scaler_update_code()
    source = inspect.getsource(capture_step).splitlines()
    line = next(n for n in range(code.co_firstlineno, code.co_firstlineno + 40) if "watch.original(" in source[n - 1])

    def fail(it: int, scaler) -> bool:
        if it != 10:
            return False
        fired = [False]
        with pytest.raises(Cut), _cut_at(code, line, fired):
            scaler.update()
        assert fired[0]
        return True

    assert _scaler_run(tmp_path, "cut", fail) == _scaler_run(tmp_path, "clean")


def _reentrant_run(tmp_path: Path, name: str, line: int | None, *, every: int, before: int, more: int, close: bool,
                   raises: bool, pinned: bool = False, replica: Any = None) -> dict:
    """`before` steps, then one whose end is entered at `line` of `Session.<name>` by what a signal handler does:
    `session.close()` or `session.flush()`, then raise (`Cut`) or return; then `more` steps, the cut caught."""
    code, _ = _code_lines(name)
    path = tmp_path / f"re-{name}-{line}-{close}-{raises}.jsonl"
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    fired = [False]
    extra = {} if replica is None else {"replica_group": replica, "replica_every": 1, "stack_seconds": None}
    session = tensorquill.init(model, run_id="re", every=every, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full", pinned_flush=pinned, **extra)

    def handler() -> None:
        session.close() if close else session.flush()
        if raises:
            raise Cut("the handler's exit")

    import warnings

    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for it in range(before):
            _step(model, opt, session, it)
        try:
            if line is None:
                _step(model, opt, session, before)
            else:
                with _cut_at(code, line, fired, action=handler):
                    _step(model, opt, session, before)
        except Cut:
            pass
        for it in range(before + 1, before + 1 + more):
            _step(model, opt, session, it)
        session.close()
    took_back = [w for w in said if "took step" in str(w.message)]
    return {"fired": fired[0], "records": _records(path), "path": path, "session": session, "took_back": took_back}


REENTRANT = [("commit", 50, 10), ("commit", 1, 5), ("commit", 4, 11), ("_flush_ring", 4, 11),
             ("_keep_newest_in_ring", 4, 11), ("_release_held", 4, 12)]


@pytest.mark.parametrize(("close", "raises"), [(True, True), (False, False), (False, True), (True, False)],
                         ids=["close_then_exit", "flush_then_return", "flush_then_exit", "close_then_return"])
@pytest.mark.parametrize(("name", "every", "before"), REENTRANT, ids=[f"{n}-every{e}" for n, e, _ in REENTRANT])
@pytest.mark.parametrize("pinned", [False, True], ids=["blocking", "pinned"])
def test_a_handler_that_closes_or_flushes_inside_a_step_end_loses_no_step_before_it(tmp_path, monkeypatch, name, every,
                                                                                   before, close, raises, pinned):
    """A SIGTERM handler that calls `session.close()` (or `flush()`) runs on the training thread, here at each line
    of the step's end. Every step before the cut is written, once, each record with its own step's values, no
    error on the writer, and the file closed; the cut step itself may be missing, and when it was taken back it
    is said once. With `flush()` and the handler returning, training goes on and every later step is written.
    On db77478 and 8b0bbfe, a close inside `_commit` handed the writer the half-written ring: IndexError, no step
    written (`every=50`) and a stop notice."""
    if pinned:
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    more = 0 if close else 4
    _judge_reentrant(tmp_path, name, every=every, before=before, more=more, close=close, raises=raises, pinned=pinned)


def _judge_reentrant(tmp_path: Path, name: str, **kwargs) -> None:
    """Each line of `Session.<name>` entered by the handler (`_reentrant_run`), every field of every record compared
    with the run with no signal (round 4: before, only the learning rate and logged value were, so a record that
    carried another step's gradient norms and activation statistics from a stale ring row went unseen)."""
    before, more = kwargs["before"], kwargs["more"]

    def kept(record: dict) -> dict:
        out = {k: v for k, v in record.items() if k not in _VOLATILE}
        if isinstance(out.get("replica"), dict):
            out["replica"] = {k: v for k, v in out["replica"].items() if k != "launch"}  # the launch's own id
        return out

    clean = {r["scalars"]["it"]: kept(r) for r in _reentrant_run(tmp_path, name, None, **kwargs)["records"]
             if r.get("seq") is None}
    _, lines = _code_lines(name)
    fired = 0
    for line in lines:
        run = _reentrant_run(tmp_path, name, line, **kwargs)
        if not run["fired"]:
            continue
        fired += 1
        rows = [r for r in run["records"] if r.get("seq") is None]
        steps = [r["step"] for r in rows]
        its = [r["scalars"]["it"] for r in rows]
        where = f"{name} line {line}: steps {steps}, its {its}, writer_error {run['session'].writer_error!r}"
        assert run["session"].writer_error is None, where
        assert steps == list(range(len(steps))), where
        assert its == sorted(set(its)), where
        for record in rows:
            assert record["lr"] == [pytest.approx(0.001 * (record["scalars"]["it"] + 1))], f"{where}: {record}"
        wanted = set(range(before)) | set(range(before + 1, before + 1 + more))
        assert wanted <= set(its) <= wanted | {before}, where
        assert len(run["took_back"]) <= 1, where
        if run["took_back"]:
            assert before not in its, where
        problems = [f"it={r['scalars']['it']}{d}" for r in rows for d in _differences(clean[r["scalars"]["it"]], kept(r))]
        assert not problems, f"{where}:\n  " + "\n  ".join(problems[:12])
        assert read_end_marker(run["path"])["state"] == "closed", where
    assert fired >= 1


@pytest.mark.parametrize(("close", "raises"), [(False, False), (True, True)], ids=["flush_then_return", "close_then_exit"])
def test_a_handler_inside_a_step_end_with_the_replica_observation_on_writes_each_steps_own_observation(tmp_path, close,
                                                                                                       raises):
    """With the replica observation made on every step (one rank, gloo): its row of the observation ring is written
    in the step's end too, so it is covered by the same mark (round 4: the row is read after the mark is stored)."""
    dist = torch.distributed
    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed with no process group yet")
    from datetime import timedelta

    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1,
                            timeout=timedelta(seconds=15))
    try:
        _judge_reentrant(tmp_path, "commit", every=4, before=11, more=0 if close else 4, close=close, raises=raises,
                         replica=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("again", ["close", "atexit"])
def test_a_close_cut_short_by_a_second_signal_can_be_closed_again(tmp_path, monkeypatch, again):
    """A SIGTERM handler's `close()` inside the step's end, and a second signal (Ctrl-C twice) whose exception comes
    out of that close's flush, before the writer was told to end: the close is undone, and the job's next `close()`,
    or the `atexit` close, writes every step before the cut and the end marker. Before round 4 `_closed` stayed set,
    every later close did nothing, and every unwritten step was lost (`every=50`: no step). The undone close stays
    closed to every other call and owes its end (`_close_owed`, round 5)."""
    code, lines = _code_lines("commit")
    source = inspect.getsource(capture_step).splitlines()
    line = next(n for n in lines if "._ring_ts.append" in source[n - 1])
    path = tmp_path / "twice.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    session = tensorquill.init(model, run_id="twice", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")
    real_flush_ring, second = capture.Session._flush_ring, [False]

    def flush_ring(self, **kwargs):
        if not second[0]:
            second[0] = True
            raise KeyboardInterrupt("the second signal, inside the handler's close")
        return real_flush_ring(self, **kwargs)

    def handler() -> None:
        monkeypatch.setattr(capture.Session, "_flush_ring", flush_ring)
        session.close()
        raise Cut("the handler's exit")

    for it in range(10):
        _step(model, opt, session, it)
    fired = [False]
    with pytest.raises(KeyboardInterrupt), _cut_at(code, line, fired, action=handler):
        _step(model, opt, session, 10)
    assert fired[0] and second[0] and session._closed and session._close_owed
    if again == "close":
        session.close()
    else:
        capture._close_open_sessions()
    assert session._closed and session.writer_error is None
    assert [r["step"] for r in _records(path) if r.get("seq") is None] == list(range(10))
    assert read_end_marker(path)["state"] == "closed"


def _undone_close(tmp_path: Path, tag: str, *, manual: bool = False):
    """Ten steps, a value pending, a scalar-only record, then a close() cut short in its flush (as by a second signal):
    the session, the model, the optimizer and the path."""
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    path = tmp_path / f"{tag}.jsonl"
    session = tensorquill.init(model, run_id="undone", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full", auto_step=not manual)
    for it in range(10):
        _step(model, opt, session, it)
        if manual:
            session.step(lr=0.001 * (it + 1))
    session.log(late=1.0)
    session.log(only=7.0, step=99)
    code, lines = _code_lines("_flush_ring")
    fired = [False]
    with pytest.raises(Cut), _cut_at(code, lines[0], fired):
        session.close()
    assert fired[0] and session._closed and session._close_owed
    return session, model, opt, path


def _closed_after_undo(path: Path, n: int = 10) -> list[dict]:
    records = _records(path)
    rows = [r for r in records if r.get("seq") is None]
    assert [r["step"] for r in rows] == list(range(n))
    assert [r["step"] for r in rows if "late" in r["scalars"]] == [n - 1]
    assert len([r for r in records if r.get("seq") is not None and "only" in r["scalars"]]) == 1
    assert read_end_marker(path)["state"] == "closed"
    return rows


@pytest.mark.parametrize("manual", [False, True], ids=["optimizer_hooks", "step_by_hand"])
def test_after_an_undone_close_nothing_new_is_recorded_and_the_pending_value_keeps_its_step(tmp_path, manual):
    """After a close() cut short and undone, the session records nothing: `log`, `data`, `flush()` and, on the manual
    path, `step()` are the no-ops they are on a closed session, so a value logged then cannot land on the last step
    and no step is added; what was pending when the close was cut stays pending for the close that finishes. On
    5cf8c24 `_closed` was set back to False: step 9 carried a value logged five iterations later, and
    `step()` recorded more steps."""
    session, model, opt, path = _undone_close(tmp_path, f"undone-{manual}", manual=manual)
    for it in range(10, 15):
        _step(model, opt, session, it)
        session.data(indices=[it])
        session.log(after=4.0)
        if manual:
            session.step(lr=0.001)
    session.flush()
    session.close()
    rows = _closed_after_undo(path)
    assert not [r for r in rows if "after" in r["scalars"] or r["scalars"]["it"] >= 10]
    assert not session._close_owed and session not in capture._open_sessions


@pytest.mark.parametrize("cuts", [1, 2])
@pytest.mark.parametrize("name", ["_attach_pending", "close"])
def test_a_close_cut_at_any_line_before_the_writer_is_told_to_end_keeps_what_was_pending(tmp_path, name, cuts):
    """A close() cut at each line of `_attach_pending` (and of `close()` from marking itself closed, round 6, up to the
    writer being told to end), once or
    twice, then the close that finishes: every step written once, the value pending at the first close on the newest
    step exactly once, the scalar-only record written once, and the file closed. On 5cf8c24 a cut in
    `_attach_pending` after it had taken the value out lost it."""
    code, lines = _code_lines(name)
    if name == "close":
        source = inspect.getsource(capture).splitlines()
        start = next(n for n in lines if source[n - 1].strip() == "self._closed, self._close_owed = True, False")
        end = next(n for n in lines if n > start and source[n - 1].strip() == "except BaseException:")
        lines = [n for n in lines if start <= n < end]
    fired = 0
    for line in lines:
        torch.manual_seed(0)
        model = nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.001)
        path = tmp_path / f"attach-{name}-{line}-{cuts}.jsonl"
        session = tensorquill.init(model, run_id="attach", every=50, sink=JsonlSink(path), heartbeat_seconds=None,
                                   capture="full")
        for it in range(10):
            _step(model, opt, session, it)
        session.log(late=1.0)
        session.log(only=7.0, step=99)
        hit = False
        for _ in range(cuts):
            once = [False]
            try:
                with _cut_at(code, line, once):
                    session.close()
            except Cut:
                pass
            hit = hit or once[0]
            if not once[0]:
                break
        session.close()
        if not hit:
            continue
        fired += 1
        assert session.writer_error is None, f"line {line}: {session.writer_error!r}"
        _closed_after_undo(path)
    assert fired >= 3


def test_a_warning_an_undone_close_held_is_given_by_the_close_that_finishes(tmp_path):
    """A value logged after `flush()` with no step in memory is left out at close with one warning, held until the
    writer has ended (`_close_said`). A close cut short after it had held that warning, in its scalar-only records,
    and undone: the close that finishes gives it. On b258a57 the undo dropped the held warning and the value was
    already marked said, so no close said it."""
    import warnings

    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "said.jsonl"
    session = tensorquill.init(model, run_id="said", every=50, sink=JsonlSink(path), heartbeat_seconds=None)
    for _ in range(3):
        opt.zero_grad()
        model(torch.randn(3, 4)).sum().backward()
        opt.step()
    session.flush()
    session.log(after_flush=1.0)
    code, lines = _code_lines("_put_scalar_records")
    fired = [False]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        with pytest.raises(Cut), _cut_at(code, lines[0], fired):
            session.close()
        assert fired[0] and session._close_owed
        session.close()
    left_out = [w for w in said if "left out" in str(w.message) and "after_flush" in str(w.message)]
    assert len(left_out) == 1, [str(w.message)[:80] for w in said]
    assert read_end_marker(path)["state"] == "closed"

# ---- the writer left asleep by a cut between a put and its notify; a warning cut before it was held --------------


def test_a_cut_between_a_put_and_its_notify_does_not_leave_the_writer_asleep(tmp_path, monkeypatch):
    """`offer` puts, then notifies. A close() cut between the two in a hand-over's put (undone), and again in the
    finishing close's put of the writer's end (past the undo, not undone): two items queued and no notify. The writer
    looks again within `WRITER_WAKE_SECONDS` and writes every step and the scalar-only record, then ends. On d041d94
    its `get()` had no timeout and it slept for good: no step written, the file not closed."""
    monkeypatch.setattr(capture, "CLOSE_SECONDS", 3.0)
    code, lines = _code_lines("offer", capture._WriterQueue)
    source = inspect.getsource(capture).splitlines()
    line = next(n for n in lines if source[n - 1].strip() == "self.not_empty.notify()")
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    path = tmp_path / "asleep.jsonl"
    session = tensorquill.init(model, run_id="asleep", every=4, sink=JsonlSink(path), heartbeat_seconds=None,
                               capture="full")
    for it in range(10):
        _step(model, opt, session, it)
    session.log(only=7.0, step=99)
    import time

    time.sleep(0.3)  # the writer has taken the blocks queued so far and sleeps on an empty queue
    for _ in range(4):
        fired = [False]
        with pytest.raises(Cut), _cut_at(code, line, fired):
            session.close()
        assert fired[0]
        if not session._close_owed:
            break  # the cut came in the put of the writer's end: past the undo
    assert not session._close_owed
    session.close()  # closed: nothing more to do
    session._worker.join(getattr(capture, "WRITER_WAKE_SECONDS", 1.0) + 3)  # its own wake-up: within a second
    assert not session._worker.is_alive()
    records = _records(path)
    assert [r["step"] for r in records if r.get("seq") is None] == list(range(10))
    assert len([r for r in records if r.get("seq") is not None and "only" in r["scalars"]]) == 1


@pytest.mark.parametrize("cuts", [1, 2])
def test_a_close_cut_inside_the_left_out_warning_says_it_once_when_made_again(tmp_path, cuts):
    """A value logged after `flush()` with no step in memory, left out at close with one warning: a close() cut at
    each line of `_no_step_for`, once or twice, then the close that finishes gives the warning exactly once. On
    d041d94 a cut after the warning was marked said and before it was held lost it."""
    import warnings

    code, lines = _code_lines("_no_step_for")
    fired = 0
    for line in lines:
        model = nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        path = tmp_path / f"said-{line}-{cuts}.jsonl"
        session = tensorquill.init(model, run_id="said", every=50, sink=JsonlSink(path), heartbeat_seconds=None)
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(3, 4)).sum().backward()
            opt.step()
        session.flush()
        session.log(after_flush=1.0)
        hit = False
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            for _ in range(cuts):
                once = [False]
                try:
                    with _cut_at(code, line, once):
                        session.close()
                except Cut:
                    pass
                hit = hit or once[0]
                if not once[0]:
                    break
            session.close()
        if not hit:
            continue
        fired += 1
        left_out = [w for w in said if "left out" in str(w.message) and "after_flush" in str(w.message)]
        assert len(left_out) == 1, f"line {line}: {[str(w.message)[:60] for w in said]}"
        assert read_end_marker(path)["state"] == "closed", f"line {line}"
    assert fired >= 3



@pytest.mark.parametrize("call", ["close", "flush"])
def test_a_handler_that_closes_or_flushes_inside_a_log_under_eval_raises_nothing(tmp_path, call):
    """AUDIT B-19 (stated by 2037d867's message): a signal handler that calls `close()` while `log` under "eval" is
    between reading the newest step's row and writing it back took the ring away, and the write raised IndexError out
    of the log into training. The handler is run at that line; the value is then left out, as one logged with no step
    in memory is, and every step already ended is written."""
    code, lines = _code_lines("_write_scalars")
    source = inspect.getsource(capture).splitlines()
    line = next(n for n in lines if "self._ring_scalars[-1] = {**row, **values}" in source[n - 1])
    path = tmp_path / f"{call}.jsonl"
    model = nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    session = tensorquill.init(model, run_id=call, every=50, sink=JsonlSink(path), heartbeat_seconds=None)
    for it in range(3):
        _step(model, opt, session, it)
    fired = [False]
    with session.phase("eval"), _cut_at(code, line, fired, action=getattr(session, call)):
        session.log({"eval/loss": 1.0})
    assert fired[0]
    session.close()
    steps = [r for r in _records(path) if r.get("seq") is None]
    assert [r["step"] for r in steps] == [0, 1, 2] and "eval/loss" not in steps[-1].get("scalars", {})


def _follower_run(tmp_path: Path, tag: str, cut: tuple | None, *, every: int, before: int, variant: str,
                  more: int = 4, handler: str | None = None) -> tuple[bool, list[dict], tensorquill.Session]:
    """Two optimizers on two halves of a model, `lead.step(); follower.step()` each iteration, so the follower steps
    after the lead ended the step and what it brings (its update sizes, its parameters' weight check, and with
    `variant` "replica" their drift observation, with "load" its snapshot after a checkpoint load) is written on that
    step's record. `cut` (code, line) raises `Cut` in the follower's `step()` of iteration `before` only; training goes
    on. "sgd": a lead whose update is not read, so the record's update row is the follower's alone. "pinned": the
    pinned flush with the CPU stand-in copier. "closure": the follower steps with `step(closure)`, its closure running
    the forward and backward again, so its gradients are read in its post-step hook, and no weight check, so that
    read is the only write on the step's gradient row. `handler` "close" or "flush": at the cut, what a signal handler does,
    `session.close()` or `session.flush()`, and then raise `Cut`; "close_return" or "flush_return": the same, and then
    return."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    xs = [torch.randn(3, 4) for _ in range(before + more + 1)]
    lead = (torch.optim.SGD if variant == "sgd" else torch.optim.AdamW)(model[0].parameters(), lr=0.001)
    follower = torch.optim.AdamW(model[1].parameters(), lr=0.002)
    path = tmp_path / f"follower-{tag}.jsonl"
    path.unlink(missing_ok=True)
    options: dict = {"capture": "full", "updates": True, "grads": 1, "weights": 0 if variant == "closure" else 1,
                     "pinned_flush": variant == "pinned"}
    if variant == "replica":
        options.update(replica_group=torch.distributed.group.WORLD, replica_every=1, stack_seconds=None)
    session = tensorquill.init(model, run_id="follower", every=every, sink=JsonlSink(path), heartbeat_seconds=None,
                               **options)
    fired = [False]

    def handle() -> None:
        getattr(session, handler.split("_")[0])()
        if not handler.endswith("_return"):
            raise Cut("the handler's exit")

    with session:
        for it in range(before + more + 1):
            if session._closed:
                break
            session.log(it=it)
            if variant == "load" and it == before:
                session.checkpoint({"model": model.state_dict(), "optimizer": [lead.state_dict(), follower.state_dict()]},
                                   event="load",
                                   model_state=model.state_dict())
            lead.zero_grad()
            follower.zero_grad()
            ((it + 1) * model(xs[it])).sum().backward()
            lead.step()

            def closure(it: int = it) -> torch.Tensor:
                follower.zero_grad()
                loss = ((it + 1) * model(xs[it])).sum()
                loss.backward()
                return loss

            given = (closure,) if variant == "closure" else ()
            try:
                if it == before and cut is not None:
                    with _cut_at(cut[0], cut[1], fired, action=handle if handler else None):
                        follower.step(*given)
                else:
                    follower.step(*given)
            except Cut:
                pass
    rows = [r for r in _records(path) if r.get("seq") is None]
    return fired[0], rows, session


def _kept_fields(record: dict) -> dict:
    out = {k: v for k, v in record.items() if k not in _VOLATILE}
    if isinstance(out.get("replica"), dict):
        out["replica"] = {k: v for k, v in out["replica"].items() if k != "launch"}
    return out


FOLLOWER_SWEEPS = [("adamw", 4, 11), ("adamw", 50, 10), ("sgd", 4, 11), ("sgd", 50, 10), ("pinned", 4, 11),
                   ("replica", 4, 11), ("replica", 50, 10), ("load", 4, 11), ("load", 50, 10), ("closure", 4, 11),
                   ("closure", 50, 10)]


@pytest.mark.parametrize(("variant", "every", "before"), FOLLOWER_SWEEPS,
                         ids=[f"{v}-every{e}" for v, e, _ in FOLLOWER_SWEEPS])
def test_a_cut_in_a_later_optimizers_step_leaves_the_ended_steps_record_whole_or_without_it(tmp_path, monkeypatch,
                                                                                             variant, every, before):
    """A cut at each line of a later optimizer's post-step hook and of what it calls to write on the step already
    ended (`_keep_late`, `_read_late_updates`, `_follow`, `_observe_again`): that step's record equals the uncut run's
    (all of the follower's part) or the run cut at the hook's first line (none of it), never a mix, and every other
    record equals the uncut run's. With every=4 the ended step is the one kept back when the ring filled; with 50 it
    is still in the ring. On ec26a106 a cut after the update sizes were merged and before the weight check was made
    gave a record with the follower's `update_rms` and its parameters' `weight_norms` from before its step, listed
    in `weights_unchanged`; with the drift observation on, the weight check without the observation; with an SGD lead
    and the step kept back, an `update_rms` key read from the row as it was before the merge. Under `step(closure)`
    the closure's forward runs after the step ended, so the step after a cut may hold its activations as the uncut
    run's does or not, as the run cut at the hook's first line does (a step taken back clears them)."""
    if variant == "pinned":
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    dist = torch.distributed
    if variant == "replica":
        if not dist.is_available() or dist.is_initialized():
            pytest.skip("needs torch.distributed with no process group yet")
        from datetime import timedelta

        dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1,
                                timeout=timedelta(seconds=15))
    try:
        kwargs = {"every": every, "before": before, "variant": variant}
        _, clean, _ = _follower_run(tmp_path, "clean", None, **kwargs)
        hook, hook_lines = _code_lines("after_optimizer_step")
        fired, none, _ = _follower_run(tmp_path, "none", (hook, hook_lines[0]), **kwargs)
        assert fired
        clean_by = {r["scalars"]["it"]: _kept_fields(r) for r in clean}
        none_by = {r["scalars"]["it"]: _kept_fields(r) for r in none}
        assert sorted(clean_by) == sorted(none_by) == list(range(len(clean)))
        cut_clean, cut_none = clean_by[before], none_by[before]
        assert cut_clean["update_rms"].get("1.weight") and "1.weight" not in (cut_none.get("update_rms") or {})
        if variant == "closure":
            assert "1.weight" in cut_clean["grad_norms"] and "1.weight" not in (cut_none.get("grad_norms") or {})
        else:
            assert "1.weight" in cut_none["weights_unchanged"] and "1.weight" not in cut_clean["weights_unchanged"]
        if variant == "replica":
            assert _differences(cut_clean["replica"], cut_none["replica"])
        if variant == "load":
            assert len(cut_clean["checkpoint"]["optimizers"]) > len(cut_none["checkpoint"].get("optimizers") or ())
        reached = 0
        for name in ("after_optimizer_step", "keep_late", "read_late_updates", "follow", "_observe_again"):
            code, lines = _code_lines(name)
            for line in lines:
                fired, rows, session = _follower_run(tmp_path, f"{name}-{line}", (code, line), **kwargs)
                if not fired:
                    continue
                reached += 1
                where = f"{name} cut before line {line}"
                assert session.writer_error is None, where
                got = {r["scalars"]["it"]: _kept_fields(r) for r in rows}
                assert sorted(got) == sorted(clean_by), where
                for it, record in got.items():
                    if it != before:
                        assert (not _differences(clean_by[it], record)
                                or (variant == "closure" and not _differences(none_by[it], record))), f"{where}: it={it}"
                as_clean = _differences(cut_clean, got[before])
                as_none = _differences(cut_none, got[before])
                assert not as_clean or not as_none, f"{where}:\n  " + "\n  ".join((as_none + as_clean)[:12])
        assert reached >= 20
    finally:
        if variant == "replica":
            dist.destroy_process_group()


@pytest.mark.parametrize("handler", ["close", "flush"])
@pytest.mark.parametrize(("variant", "every", "before"), [("adamw", 4, 11), ("adamw", 50, 10), ("pinned", 4, 11)],
                         ids=["adamw-every4", "adamw-every50", "pinned-every4"])
def test_a_handler_that_closes_or_flushes_inside_a_later_optimizers_writes_hands_over_the_record_whole_or_without(
        tmp_path, monkeypatch, variant, every, before, handler):
    """A signal handler that calls `close()` or `flush()` and then raises, at each line where a later optimizer
    writes on the step already ended: the record handed over is the uncut run's or the one without the follower's
    part, never a mix, and every other record written equals the uncut run's. On ec26a106 the handler handed over
    the record as far as the writes had got (the follower's `update_rms` with its parameters' weight check from
    before its step)."""
    if variant == "pinned":
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    kwargs = {"every": every, "before": before, "variant": variant}
    _, clean, _ = _follower_run(tmp_path, "clean", None, **kwargs)
    hook, hook_lines = _code_lines("after_optimizer_step")
    _, none, _ = _follower_run(tmp_path, "none", (hook, hook_lines[0]), **kwargs)
    clean_by = {r["scalars"]["it"]: _kept_fields(r) for r in clean}
    cut_none = {r["scalars"]["it"]: _kept_fields(r) for r in none}[before]
    reached = 0
    for name in ("read_late_updates", "follow"):
        code, lines = _code_lines(name)
        for line in lines:
            fired, rows, session = _follower_run(tmp_path, f"{handler}-{name}-{line}", (code, line), handler=handler,
                                                 **kwargs)
            if not fired:
                continue
            reached += 1
            where = f"{handler}() in {name} before line {line}"
            assert session.writer_error is None, where
            got = {r["scalars"]["it"]: _kept_fields(r) for r in rows}
            assert before in got, where
            for it, record in got.items():
                if it != before:
                    assert not _differences(clean_by[it], record), f"{where}: it={it}"
            as_clean = _differences(clean_by[before], got[before])
            as_none = _differences(cut_none, got[before])
            assert not as_clean or not as_none, f"{where}:\n  " + "\n  ".join((as_none + as_clean)[:12])
    assert reached >= 10


def _spares_made(tmp_path: Path, monkeypatch, *, weights: int, replica_every: int | None, updates: bool,
                 pinned: bool, steps: int = 23) -> int:
    """How many tensors `_keep_late` made, over `steps` iterations of a lead and a later optimizer
    (`opt1.step(); opt2.step()`), counted by wrapping `torch.empty_like` and taking the calls made from `_keep_late`."""
    made = [0]
    real = torch.empty_like

    def counted(*args, **kwargs):
        if sys._getframe(1).f_code.co_name == "keep_late":
            made[0] += 1
        return real(*args, **kwargs)

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    lead = torch.optim.AdamW(model[0].parameters(), lr=0.001)
    follower = torch.optim.AdamW(model[1].parameters(), lr=0.002)
    options: dict = {"capture": "full", "updates": updates, "grads": 1, "weights": weights, "pinned_flush": pinned}
    if replica_every is not None:
        options.update(replica_group=torch.distributed.group.WORLD, replica_every=replica_every, stack_seconds=None)
    session = tensorquill.init(model, run_id="spares", every=4, sink=JsonlSink(tmp_path / "spares.jsonl"),
                               heartbeat_seconds=None, **options)
    monkeypatch.setattr(torch, "empty_like", counted)
    try:
        with session:
            for it in range(steps):
                lead.zero_grad()
                follower.zero_grad()
                model(torch.randn(3, 4)).sum().backward()
                lead.step()
                follower.step()
    finally:
        monkeypatch.setattr(torch, "empty_like", real)
    assert session.writer_error is None
    return made[0]


@pytest.mark.parametrize("pinned", [False, True], ids=["blocking", "pinned"])
@pytest.mark.parametrize("updates", [True, False], ids=["updates", "no_updates"])
def test_the_spares_a_later_optimizers_step_keeps_its_rows_in_are_made_once_whatever_the_cadences(tmp_path, monkeypatch,
                                                                                                 updates, pinned):
    """`_keep_late` keeps each row it may write (the update row, the gradient row of the weight check, the gradient row
    read under `step(closure)`, the drift observation's row and sums) in a spare of its own, made the first time that
    row is kept and reused after: no more tensors made than there are such rows, over a grid of weight-check and
    observation cadences, with the drift observation on and off. On fd88dc38 the spares were held by position in the
    list of rows kept that step, so where the cadences differ the list changed from step to step and a spare was made
    again on the training thread (weights=3 with replica_every=2: on 15 of 23 steps, an independent review's count)."""
    if pinned:
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    dist = torch.distributed
    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed with no process group yet")
    from datetime import timedelta

    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1,
                            timeout=timedelta(seconds=15))
    try:
        found = {}
        for weights in (1, 2, 3, 5):
            for replica_every in (None, 1, 2, 3):
                found[(weights, replica_every)] = _spares_made(tmp_path, monkeypatch, weights=weights,
                                                               replica_every=replica_every, updates=updates,
                                                               pinned=pinned)
        rows = (1 if updates else 0) + 1
        assert {cell: made for cell, made in found.items() if made > rows + (2 if cell[1] else 0)} == {}
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("handler", ["flush_return", "close_return"])
@pytest.mark.parametrize(("variant", "every", "before"), [("adamw", 4, 11), ("adamw", 50, 10), ("pinned", 4, 11)],
                         ids=["adamw-every4", "adamw-every50", "pinned-every4"])
def test_a_handler_that_flushes_or_closes_and_returns_inside_a_later_optimizers_writes_does_not_stop_capture(
        tmp_path, monkeypatch, variant, every, before, handler):
    """A signal handler that calls `flush()` or `close()` and returns, at each line where a later optimizer writes on
    the step already ended. On ec26a106, fd88dc38 and b5edc31a the hook went on writing on the ring the handler had
    emptied, raised IndexError ("list assignment index out of range") and stopped capture, with a warning and the
    error kept as `writer_error`. Now a `flush()` there does nothing, so the writes finish, training goes on and
    every record equals the uncut run's; a `close()` hands over the step's record whole or without the follower's
    part, and what the hook goes on to do on the closed session is passed over: no stop, no warning of one, and the
    end marker reads closed."""
    import warnings

    if variant == "pinned":
        from test_pinned_flush import FakeCopies

        monkeypatch.setattr(capture, "_pinned_backend", lambda device: FakeCopies("late"))
    kwargs = {"every": every, "before": before, "variant": variant}
    _, clean, _ = _follower_run(tmp_path, "clean", None, **kwargs)
    hook, hook_lines = _code_lines("after_optimizer_step")
    _, none, _ = _follower_run(tmp_path, "none", (hook, hook_lines[0]), **kwargs)
    clean_by = {r["scalars"]["it"]: _kept_fields(r) for r in clean}
    cut_none = {r["scalars"]["it"]: _kept_fields(r) for r in none}[before]
    reached = 0
    for name in ("read_late_updates", "follow"):
        code, lines = _code_lines(name)
        for line in lines:
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                fired, rows, session = _follower_run(tmp_path, f"{handler}-{name}-{line}", (code, line),
                                                     handler=handler, **kwargs)
            if not fired:
                continue
            reached += 1
            where = f"{handler} in {name} before line {line}"
            stops = [str(w.message) for w in said if "stopped capturing" in str(w.message)]
            assert session.writer_error is None and not session._stopped and not stops, f"{where}: {stops}"
            assert read_end_marker(tmp_path / f"follower-{handler}-{name}-{line}.jsonl")["state"] == "closed", where
            got = {r["scalars"]["it"]: _kept_fields(r) for r in rows}
            if handler == "flush_return":
                assert sorted(got) == sorted(clean_by), where
            else:
                assert sorted(got) == list(range(before + 1)), where
            for it, record in got.items():
                if it != before or handler == "flush_return":
                    assert not _differences(clean_by[it], record), f"{where}: it={it}"
            as_clean = _differences(clean_by[before], got[before])
            as_none = _differences(cut_none, got[before])
            assert not as_clean or not as_none, f"{where}:\n  " + "\n  ".join((as_none + as_clean)[:12])
    assert reached >= 10


# ---- a cut inside the batch plan's part of a step's end --------------------------------------------------------------


def _planned_run(path: Path, cut: tuple | None, *, told: bool, flush: bool, more: bool) -> tuple[bool, dict]:
    """A step of one microbatch where the plan has two, so its update is whole only if its pass ended there. Then a step
    cut at `cut` (code, line), not made where `cut` is None, and with `more` a whole one. With `told` the loader ran
    out before the cut step, which trains the next pass's first batch. Without it the cut step trains the pass's last
    batch, and the loader runs out after it. Gives whether the cut came, and what the file and its reader say."""
    from torch.utils.data import DataLoader

    from test_batch_plan_capture import Stream, start, states

    path.parent.mkdir()
    model, session = start(sink=JsonlSink(path))
    loader = DataLoader(Stream(1 if told else 2), batch_size=1)
    fired = [False]

    def new_pass() -> tuple:
        return session.loader_pass(loader), iter(loader)

    def train(passed, batches) -> None:
        batch = next(batches)
        model(batch).sum().backward()
        passed.data(inputs=batch)

    def run_out(passed, batches) -> None:
        assert next(batches, None) is None
        passed.exhausted()

    first = new_pass()
    train(*first)
    session.step()
    if flush:
        session.flush()
    if told:
        run_out(*first)
    if cut is not None:
        train(*(new_pass() if told else first))
        with contextlib.suppress(Cut), _cut_at(*cut, fired):
            session.step()
        if not told:
            run_out(*first)
    if more:
        session.data(epoch=1)
        session.data(epoch=1)
        session.step()
    session.close()
    assert session.writer_error is None, repr(session.writer_error)
    return fired[0], {"units": [r["batch_units"] for r in _records(path) if "batch_units" in r],
                      "marker": read_end_marker(path).get("batch_pass_end"), "grouping": states(path)["grouping"]}


@pytest.mark.parametrize("more", [False, True], ids=["last_step", "another_step"])
@pytest.mark.parametrize("flush", [False, True], ids=["in_the_ring", "flushed"])
@pytest.mark.parametrize("told", [False, True], ids=["ends_after_the_cut", "ended_before_the_cut"])
def test_a_cut_in_the_batch_plans_step_leaves_each_pass_as_if_that_step_was_never_made(tmp_path, told, flush, more):
    """A cut at each line of `SessionPlan.step`: the file and its reader say what they say where that step was never
    made. An end known before the cut is kept, so the short update is whole, and is named once. The end of a pass whose
    last microbatch went with the cut step is not told. Before, by the line of the cut, the first end was lost or named
    twice, and the second was told."""
    kwargs = {"told": told, "flush": flush, "more": more}
    _, clean = _planned_run(tmp_path / "clean" / "plan.rank0.jsonl", None, **kwargs)
    assert clean["grouping"] == ("matched" if told else "unavailable")
    code, lines = _code_lines("step", SessionPlan)
    reached, wrong = 0, {}
    for line in lines:
        fired, got = _planned_run(tmp_path / str(line) / "plan.rank0.jsonl", (code, line), **kwargs)
        if not fired:
            continue  # a line this case does not run
        reached += 1
        if got != clean:
            wrong[line] = got
    assert reached >= 8, f"the cut reached {reached} lines of SessionPlan.step"
    assert not wrong, f"by line: {wrong}, and where the step was never made: {clean}"
