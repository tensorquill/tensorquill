"""A checkpoint save handed over from another thread once `close()` has begun is refused and said, once a session, by
the step it followed: the save in flight when `close()` runs, and a call made after it, from each of the three save
calls. On the session's own thread, a call after `close()` stays a silent no-op."""
from __future__ import annotations

import collections
import json
import threading
import warnings

import pytest
import torch

import tensorquill
from tensorquill import capture


def _said(step):
    return (f"TensorQuill: a checkpoint save after step {step} was handed over from another thread after close() "
            "began, so it is not on the records.")


def _session(tmp_path, steps=6):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    session = tensorquill.init(model, run_id="late", sink=tensorquill.JsonlSink(str(tmp_path / "late.rank0.jsonl")),
                               auto_step=False, every=4, heartbeat_seconds=None, quiet=True, system=False)
    for step in range(1, steps + 1):
        model(torch.randn(2, 4)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
        session.step(step=step)
    return model, session


def _saves(tmp_path):
    rows = [json.loads(line) for line in (tmp_path / "late.rank0.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "step" in r and r.get("seq") is None]
    return [(r["step"], save["after_step"]) for r in rows for save in
            [r.get("checkpoint", {}).get("save"), *r.get("checkpoint", {}).get("more_saves", [])] if save]


def _on_another_thread(call):
    raised = []

    def run():
        try:
            call()
        except BaseException as error:  # noqa: BLE001
            raised.append(repr(error))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    return raised


def test_a_save_in_flight_when_close_runs_is_said_once_and_on_no_record_and_nothing_is_left_queued(tmp_path,
                                                                                                    monkeypatch):
    """A save thread is held inside `checkpoint_files`, past its check that the session is open, while the training
    thread closes the session, and then goes on: it finds the session closed when it comes to hand the save over. The
    save is on no record, it is said once with its step, nothing is left in the session's queue of hand-overs, and
    nothing raises on either thread."""
    model, session = _session(tmp_path)
    entered, release, listed = threading.Event(), threading.Event(), capture.list_folder

    def held(text):
        if threading.current_thread() is not main:
            entered.set()
            release.wait()
        return listed(text)

    main = threading.current_thread()
    monkeypatch.setattr(capture, "list_folder", held)
    raised = []

    def save():
        try:
            session.checkpoint_files(tmp_path / "ckpt" / "step6", after_step=6)
        except BaseException as error:  # noqa: BLE001
            raised.append(repr(error))

    thread = threading.Thread(target=save)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thread.start()
        entered.wait()
        session.close()
        release.set()
        thread.join()
    assert raised == []
    assert [str(w.message) for w in caught if "TensorQuill" in str(w.message)] == [_said(6)]
    assert len(session._handed_checkpoints) == 0
    assert _saves(tmp_path) == []


@pytest.mark.parametrize("how", ["checkpoint_files", "checkpoint", "checkpoint_manifest"])
def test_a_save_handed_over_after_close_is_refused_and_said_once_a_session_and_its_own_thread_says_nothing(tmp_path,
                                                                                                          how):
    """Two saves handed over from another thread after `close()` returned, by `checkpoint_files` (after steps 5 and
    6), `checkpoint` or `checkpoint_manifest` (each after step 6, the newest step): neither is on a record, nothing
    raises, and one sentence says it, with the first one's step. The same call on the session's own thread after
    `close()` says nothing, as every call after `close()` does there."""
    model, session = _session(tmp_path)
    session.close()
    state = {"model": model.state_dict()}
    calls = {"checkpoint_files": lambda n: session.checkpoint_files(tmp_path / "ckpt" / f"step{n}", after_step=n),
             "checkpoint": lambda n: session.checkpoint(state),
             "checkpoint_manifest": lambda n: session.checkpoint_manifest(tensorquill.checkpoint_manifest(state))}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raised = _on_another_thread(lambda: calls[how](5)) + _on_another_thread(lambda: calls[how](6))
        calls[how](6)
    assert raised == []
    assert [str(w.message) for w in caught if "TensorQuill" in str(w.message)] == [
        _said(5 if how == "checkpoint_files" else 6)]
    assert _saves(tmp_path) == []


class _Same:
    """A value equal to every other `_Same`, so two manifests that hold one each are equal; `tag` tells them apart."""

    def __init__(self, tag):
        self.tag = tag

    def __eq__(self, other):
        return isinstance(other, _Same)

    __hash__ = None


class _Raises(_Same):
    """A value that raises when compared."""

    def __eq__(self, other):
        raise RuntimeError("compared")

    __hash__ = None


@pytest.mark.parametrize("value", [_Same, _Raises], ids=["equal", "raises-when-compared"])
def test_a_late_save_takes_itself_back_and_never_an_equal_one_handed_over_in_time(tmp_path, monkeypatch, value):
    """Two threads hand over saves after the same step whose manifests are equal, or hold a value that raises when
    compared. One hands its save over before `close()`; the other is held inside `checkpoint_files` until `close()`
    has begun and before `close()` takes the hand-overs in, so it hands its save over late and takes it back. The save
    in time is the one recorded (each manifest carries a value not compared to tell them apart, taken off before it is
    placed), the late one is said, nothing raises on either thread and nothing is left in the queue."""
    model, session = _session(tmp_path)
    folder = tmp_path / "ckpt" / "step6"
    made, listed, manifest = {}, capture.list_folder, capture.files_manifest
    entered, release, done = threading.Event(), threading.Event(), threading.Event()

    def held(text):
        if threading.current_thread().name == "late":
            entered.set()
            release.wait()
        return listed(text)

    def marked(*args, **kwargs):
        made[threading.current_thread().name] = tag = value(threading.current_thread().name)
        return {**manifest(*args, **kwargs), "marker": tag}

    placed, place = [], capture.Session._place_deferred

    def noting(self):
        for save in self._deferred_saves:
            if "marker" in save:
                placed.append(save.pop("marker"))
        return place(self)

    attach = capture.Session._attach_pending

    def closing(self):
        if self._closed and not release.is_set():
            release.set()
            done.wait()
        return attach(self)

    monkeypatch.setattr(capture, "list_folder", held)
    monkeypatch.setattr(capture, "files_manifest", marked)
    monkeypatch.setattr(capture.Session, "_place_deferred", noting)
    monkeypatch.setattr(capture.Session, "_attach_pending", closing)
    raised = []

    def save():
        try:
            session.checkpoint_files(folder, after_step=6)
        except BaseException as error:  # noqa: BLE001
            raised.append(repr(error))
        finally:
            if threading.current_thread().name == "late":
                done.set()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        in_time = threading.Thread(target=save, name="in time")
        in_time.start()
        in_time.join()
        late = threading.Thread(target=save, name="late")
        late.start()
        entered.wait()
        session.close()
        late.join()
    assert raised == []
    assert [str(w.message) for w in caught if "TensorQuill" in str(w.message)] == [_said(6)]
    assert len(placed) == 1 and placed[0] is made["in time"]
    assert len(session._handed_checkpoints) == 0
    assert [after for _, after in _saves(tmp_path)] == [6]


def test_a_late_save_taken_in_by_close_before_it_is_taken_back_is_recorded_once_and_not_said(tmp_path, monkeypatch):
    """The other order of the race: the save thread hands its save over after `close()` has begun, and `close()` takes
    it in before the thread can take it back. The save is recorded once, nothing is said and nothing raises."""
    model, session = _session(tmp_path)
    entered, release, appended, drained = (threading.Event() for _ in range(4))
    listed, place = capture.list_folder, capture.Session._place_handed

    def held(text):
        if threading.current_thread().name == "late":
            entered.set()
            release.wait()
        return listed(text)

    class Queue(collections.deque):
        def append(self, item):
            super().append(item)
            if threading.current_thread().name == "late":
                appended.set()
                drained.wait()

    def taking_in(self, later=False):
        if self._closed and not release.is_set():
            release.set()
            appended.wait()
            place(self, later)
            drained.set()
            return None
        return place(self, later)

    session._handed_checkpoints = Queue()
    monkeypatch.setattr(capture, "list_folder", held)
    monkeypatch.setattr(capture.Session, "_place_handed", taking_in)
    raised = []

    def save():
        try:
            session.checkpoint_files(tmp_path / "ckpt" / "step6", after_step=6)
        except BaseException as error:  # noqa: BLE001
            raised.append(repr(error))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        late = threading.Thread(target=save, name="late")
        late.start()
        entered.wait()
        session.close()
        late.join()
    assert raised == []
    assert [str(w.message) for w in caught if "TensorQuill" in str(w.message)] == []
    assert [after for _, after in _saves(tmp_path)] == [6]
    assert len(session._handed_checkpoints) == 0


def test_two_saves_refused_at_the_same_moment_are_said_once(tmp_path, monkeypatch):
    """Two threads hand over saves after `close()`, both held at the same point after the session found them late
    and before it says so, then let go together: one sentence is said, for the session, and nothing raises."""
    model, session = _session(tmp_path)
    session.close()
    together, local, ident = threading.Barrier(2), threading.local(), threading.get_ident

    def get_ident():
        if getattr(local, "armed", False):
            local.armed = False
            together.wait()
        return ident()

    monkeypatch.setattr(threading, "get_ident", get_ident)
    raised = []

    def save(step):
        try:
            local.armed = True
            session.checkpoint_files(tmp_path / "ckpt" / f"step{step}", after_step=step)
        except BaseException as error:  # noqa: BLE001
            raised.append(repr(error))
        finally:
            local.armed = False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        threads = [threading.Thread(target=save, args=(step,)) for step in (5, 6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    monkeypatch.undo()
    assert raised == []
    said = [str(w.message) for w in caught if "TensorQuill" in str(w.message)]
    assert said in ([_said(5)], [_said(6)])
