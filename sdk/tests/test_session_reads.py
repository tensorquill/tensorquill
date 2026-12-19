"""A plain training loop reads the session's phase, whether it is closed and the step it is on.

`session.current_phase`, `session.closed` and `session.next_step` are what the Lightning, Hugging Face and
Accelerate integrations read to pause capture for an evaluation, skip work on a closed session and tell whether
the step they are about to report was already recorded. Each is a read alone: it changes nothing, never raises
and says nothing, also on a closed or a disabled session, and from any thread.
"""

from __future__ import annotations

import inspect
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn

import tensorquill
from _said import nothing_said
from tensorquill import capture_step


def _session(**options):
    return tensorquill.init(nn.Linear(2, 2), sink=tensorquill.MemorySink(), **options)


def test_current_phase_follows_set_phase_and_nested_phases_and_comes_back_after_a_raise():
    session = _session()
    try:
        with nothing_said():
            assert session.current_phase == "train"
            with session.phase("eval"):
                assert session.current_phase == "eval"
                with pytest.raises(KeyError):
                    with session.phase("my_custom_phase"):
                        assert session.current_phase == "my_custom_phase"
                        raise KeyError("inside")
                assert session.current_phase == "eval"
            assert session.current_phase == "train"
            session.set_phase("checkpoint")
            assert session.current_phase == "checkpoint"
            session.set_phase()
            assert session.current_phase == "train"
            with session.not_a_step():
                assert session.current_phase == "not_a_step"
            assert session.current_phase == "train"
    finally:
        session.close()


def test_closed_is_false_until_close_and_a_stop_alone_leaves_it_open():
    session = _session()
    try:
        with nothing_said():
            assert session.closed is False
        with pytest.warns(RuntimeWarning, match="stopped capturing"):
            session.stop(RuntimeError("the code around it failed"))
        with nothing_said():
            assert session.closed is False
            session.close()
            assert session.closed is True
            session.close()
            assert session.closed is True
            assert session.current_phase == "train"
    finally:
        session.close()


@pytest.mark.parametrize("end", ["close", "with"])
def test_a_disabled_session_reads_train_no_step_and_closed_once_closed(end):
    with nothing_said():
        session = _session(enabled=False, start_step=5)
        assert session.current_phase == "train"
        assert session.closed is False
        assert session.next_step is None
        session.step()
        session.step(step=9)
        assert session.next_step is None
        with session.phase("eval"):
            session.set_phase("checkpoint")
            assert session.current_phase == "train"
        session.stop(RuntimeError("the code around it failed"))
        assert session.closed is False
        if end == "close":
            session.close()
        else:
            with session:
                assert session.closed is False
        assert session.closed is True
        session.close()
        assert session.closed is True
        assert session.current_phase == "train"
        assert session.next_step is None


class _Cut(BaseException):
    """Raised into a step end as a signal handler's exception is: no `except Exception` of capture takes it."""


def _cut_the_step_end_after_its_number_is_taken():
    """A trace that raises `_Cut` once, inside `_StepAccount.commit` just after the step's number is set aside for
    taking back, so the step end is cut short and taken back as an interrupted one is."""
    commit = inspect.unwrap(capture_step._StepAccount.commit)
    code = commit.__code__
    lines, first = inspect.getsourcelines(commit)
    line = first + next(i for i, text in enumerate(lines) if text.strip() == "row = len(s._steps)")
    fired = []

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == line and not fired:
            fired.append(line)
            raise _Cut()
        return local

    def calls(frame, event, arg):
        return local if frame.f_code is code and not fired else None

    return calls, fired


@pytest.mark.filterwarnings("ignore:TensorQuill left out")
def test_next_step_is_the_number_the_next_implicit_step_takes():
    sink = tensorquill.MemorySink()
    session = tensorquill.init(nn.Linear(2, 2), sink=sink, auto_step=False, start_step=100)
    try:
        with nothing_said():
            assert session.next_step == 100
            assert session.next_step == 100
            session.step()
            assert session.next_step == 101
            session.log({"loss": 1.0}, step=session.next_step - 1)
            session.step(step=200)
            assert session.next_step == 201
            session.step()
            assert session.next_step == 202
        trace, fired = _cut_the_step_end_after_its_number_is_taken()
        sys.settrace(trace)
        try:
            with pytest.raises(_Cut):
                session.step()
        finally:
            sys.settrace(None)
        assert fired
        with nothing_said():
            assert session.next_step == 202
            session.step()
            assert session.next_step == 203
            session.close()
            assert session.next_step == 203
            session.step()
            assert session.next_step == 203
    finally:
        session.close()
    assert [r["step"] for r in sink.records if "seq" not in r] == [100, 200, 201, 202]


def test_next_step_follows_the_count_of_a_stopped_session_that_writes_no_record():
    session = _session(auto_step=False, start_step=7)
    try:
        with pytest.warns(RuntimeWarning, match="stopped capturing"):
            session.stop(RuntimeError("the code around it failed"))
        with nothing_said():
            assert session.next_step == 7
            session.step()
            session.step()
            assert session.next_step == 9
    finally:
        session.close()


def _reads(session):
    return session.current_phase, session.closed, session.next_step


def _free_reader(session, stop, seen, errors):
    try:
        while not stop.is_set():
            seen.append(_reads(session))
    except BaseException as error:  # noqa: BLE001  kept for the test to fail on
        errors.append(error)


@pytest.mark.parametrize("enabled", [True, False], ids=["capturing", "disabled"])
def test_the_reads_from_another_thread_see_each_change_once_it_is_made(enabled):
    session = _session(auto_step=False, start_step=3, enabled=enabled)
    stop, seen, errors = threading.Event(), [], []
    free = threading.Thread(target=_free_reader, args=(session, stop, seen, errors), daemon=True)
    step = (lambda n: n) if enabled else (lambda n: None)
    phase = (lambda name: name) if enabled else (lambda name: "train")
    try:
        with nothing_said(), ThreadPoolExecutor(max_workers=1) as worker:
            def read():
                return worker.submit(_reads, session).result(timeout=10)

            free.start()
            assert read() == ("train", False, step(3))
            with session.phase("eval"):
                assert read() == (phase("eval"), False, step(3))
                session.set_phase("my_phase")
                assert read() == (phase("my_phase"), False, step(3))
            assert read() == ("train", False, step(3))
            for _ in range(20):
                session.step()
            assert read() == ("train", False, step(23))
            session.close()
            assert read() == ("train", True, step(23))
            stop.set()
            free.join(timeout=10)
    finally:
        stop.set()
        session.close()
    assert not free.is_alive()
    assert errors == []
    assert seen
    phases = {phase(name) for name in ("train", "eval", "my_phase")}
    steps = {step(n) for n in range(3, 24)}
    assert all(p in phases and c in (False, True) and n in steps for p, c, n in seen)
    closed_at = next((i for i, (_, c, _) in enumerate(seen) if c), len(seen))
    assert all(c for _, c, _ in seen[closed_at:])
    if enabled:
        numbers = [n for _, _, n in seen]
        assert numbers == sorted(numbers)


_PLAIN = (type(None), bool, int, float, str)


def _state(session, model):
    """The session's attributes, plain values by value and every other object by identity, and the model's
    hooks."""
    held = {name: value if isinstance(value, _PLAIN) else id(value) for name, value in vars(session).items()}
    hooks = [(name, dict(m._forward_hooks), dict(m._forward_pre_hooks), dict(m._backward_hooks))
             for name, m in model.named_modules()]
    return held, hooks


def test_the_reads_leave_the_session_its_timing_and_the_hooks_as_they_were():
    model = nn.Linear(2, 2)
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), auto_step=False, data_wait=True)
    try:
        with nothing_said():
            session.step()
            for _ in range(2):
                before = _state(session, model)
                for _ in range(100):
                    _reads(session)
                assert _state(session, model) == before
                session.set_phase("eval")
            session.set_phase()
            with session.phase("eval"):
                before = _state(session, model)
                for _ in range(100):
                    _reads(session)
                assert _state(session, model) == before
    finally:
        session.close()
