"""A save made while a recorded load still waits for its step is not one that load can have repeated.

A load goes on the record of the next step, and a save on the record of the step before it (or, after a flush, on the
load's own record), so the records alone cannot say whether a save after the same step as a load was made before the
load call or after it. A loop that loads a checkpoint and at once saves the restored state gave a save that the
readers took as one the load could have repeated: a load of a state no save recorded was placed by it and raised a
false `resume_data_mismatch`, and a load of a recorded save was not compared ("2 recorded saves"). Capture now marks
such a save `after_load: true`, and the readers leave it out for that load alone.

Held here: the four shapes the review reproduced, with the loader put back right and a batch late; a marked save kept
beside the unmarked one of the same step it would have replaced, with no warning; a second load before a step, which
takes the mark off the saves still in memory, and one after a flush that wrote the marked save, which keeps it; a step
taken back, which loses the load and takes the mark off too; a load left out at close and a load after the last step
beside a marked save; a save from another thread whose call starts before the load, whose reads the step's end comes
between, and one made at each point of the step's end; a save from another thread placed at a step end, `flush()` or
`close()`, and one still waiting to be handed over when a second load comes; `checkpoint_files(after_step=n)`; a note that brings its own
key; a closed session and one whose capture stopped; and the reader on records made by hand: a mark that is not
exactly true, one under `more_saves`, step numbers that skip, a later load that repeats the marked save, a kept
checkpoint not said moved on since a save made after its load, and the reason a load is not placed, which counts only
the saves it can repeat; and the judge's report of such a rollback read back as the server stores it.

Run on macOS with Python 3.12 and PyTorch 2.15.0, CPU only, Dec 19, 2026.
"""

from __future__ import annotations

import copy
import sys
import threading
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import capture, capture_step
from tensorquill import evidence as ev
from tensorquill.data_checks import UNPLACED, record_saves
from tensorquill.sink import MemorySink

from test_judge_report import _j5, _read_back
from test_rank_judge import _hold_the_prefix_rule
from test_save_before_the_first_step_is_read_as_before_every_step import _batch, _resume_findings


def _model():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    return model, torch.optim.Adam(model.parameters(), lr=0.01)


def _state(model, optimizer, position):
    return {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
            "dataloader": {"position": position}}


def _restore(session, model, optimizer, state):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    session.checkpoint(state, event="load", model_state=state["model"])


def _marks(records):
    """`(record's step, after_step, after_load)` of every save, oldest first, with None where the key is absent."""
    return [(record["step"], save.get("after_step"), save.get("after_load"))
            for record in records if record.get("seq") is None for save in record_saves(record)]


def _on_worker(call, *args):
    thread = threading.Thread(target=call, args=args)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive()


@pytest.mark.parametrize("late", [0, 1])
@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("how", ["main", "flush", "worker", "worker_occupied"])
def test_a_save_of_the_restored_state_at_once_is_not_taken_as_the_one_loaded(how, recorded, late):
    """Steps 0 to 3, a load of the state after step 1 (recorded as a save then, or not), at once a save of the restored
    state (on the training thread, after a flush, or from another thread, also when step 3's record already carries a
    save), then two steps with the loader put back right or a batch late. The save carries `after_load`. A recorded
    state places the load, and the late loader raises `resume_data_mismatch` from that save; a state no save recorded
    places nothing, and the data is not checked. At b1e05206 the unrecorded load was placed by the save after it and
    raised a false `resume_data_mismatch`, and the recorded one read "2 recorded saves" and was not compared."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="after-load", sink=sink, heartbeat_seconds=None)
    for number in (0, 1):
        _batch(session, model, optimizer, number)
    loaded = _state(model, optimizer, 2)
    if recorded:
        session.checkpoint(loaded)
    for number in (2, 3):
        _batch(session, model, optimizer, number)
    if how == "worker_occupied":
        session.checkpoint(_state(model, optimizer, 4))
    _restore(session, model, optimizer, loaded)
    if how == "flush":
        session.flush()
    if how.startswith("worker"):
        _on_worker(session.checkpoint, _state(model, optimizer, 2))
    else:
        session.checkpoint(_state(model, optimizer, 2))
    for number in (2, 3):
        _batch(session, model, optimizer, number + late)
    session.close()
    where = 4 if how in ("flush", "worker_occupied") else 3
    assert _marks(sink.records) == ([(1, 1, None)] if recorded else []) + (
        [(3, 3, None)] if how == "worker_occupied" else []) + [(where, 3, True)]
    incidents, unread = _resume_findings(ev.build_evidence(sink.records), 4)
    if recorded:
        assert (incidents, unread) == ([("resume_data_mismatch", {"step": 2, "from": "save"})] if late else [], [])
    else:
        assert incidents == [] and [(entry["check"], entry["reason"].endswith(UNPLACED)) for entry in unread] == [
            ("resume_data", True)]
    assert _hold_the_prefix_rule(f"{how} {recorded} {late}", sink.records) > 0


@pytest.mark.parametrize("back", [0, 1])
@pytest.mark.parametrize("flush", [False, True])
def test_a_marked_save_is_kept_beside_the_save_of_the_same_step_it_would_replace(flush, back):
    """A save after step 3, a load of it, and at once a save of the restored state, with no step between (after a flush
    or not). The newer save is marked and goes beside the first, with no warning of a replaced save: had it replaced
    the first, the load would have nothing left to be placed by. The load is placed by the first save at step 4, and a
    loader put back a batch raises `resume_data_mismatch` from it."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="beside", sink=sink, heartbeat_seconds=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for number in range(4):
            _batch(session, model, optimizer, number)
        if flush:
            session.flush()
        saved = _state(model, optimizer, 4)
        session.checkpoint(saved)
        _restore(session, model, optimizer, saved)
        session.checkpoint(_state(model, optimizer, 4))
        for number in (4, 5):
            _batch(session, model, optimizer, number - back)
        session.close()
    assert not [w for w in caught if "replaced" in str(w.message)]
    where = 4 if flush else 3
    assert _marks(sink.records) == [(where, 3, None), (where, 3, True)]
    found = _resume_findings(ev.build_evidence(sink.records), 4)
    assert found == ([("resume_data_mismatch", {"step": 4, "from": "save"})] if back else [], [])
    assert _hold_the_prefix_rule(f"beside {flush} {back}", sink.records) > 0


@pytest.mark.parametrize("where", ["in memory", "pending after a flush", "flushed before the second load"])
def test_a_second_load_before_a_step_takes_the_mark_off_the_saves_still_in_memory(where):
    """A load, a save of the restored state, and a second load of the same state, with no step between. The save was
    made before the second load, which is the one written: still in memory it loses the mark, so the two recorded saves
    that hold the facts the load repeats leave it not compared. One that a flush already handed to the writer keeps the
    mark, and the reader leaves it out: the load is placed by the other save."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="twice", sink=sink, heartbeat_seconds=None)
    for number in (0, 1):
        _batch(session, model, optimizer, number)
    loaded = _state(model, optimizer, 2)
    session.checkpoint(loaded)
    for number in (2, 3):
        _batch(session, model, optimizer, number)
    if where == "pending after a flush":
        session.flush()
    _restore(session, model, optimizer, loaded)
    session.checkpoint(_state(model, optimizer, 2))
    if where == "flushed before the second load":
        session.flush()
    _restore(session, model, optimizer, loaded)
    for number in (2, 3):
        _batch(session, model, optimizer, number)
    session.close()
    kept = where == "flushed before the second load"
    assert _marks(sink.records) == [(1, 1, None), (4 if where == "pending after a flush" else 3, 3, True if kept else None)]
    incidents, unread = _resume_findings(ev.build_evidence(sink.records), 4)
    if kept:
        assert (incidents, unread) == ([], [])
    else:
        assert incidents == [] and [entry["check"] for entry in unread] == ["resume_data"]
        assert "2 recorded saves give the facts it repeats" in unread[0]["reason"]


def test_a_step_taken_back_loses_the_load_and_takes_the_mark_off(monkeypatch):
    """A step end cut by an exception (a signal handler's) is taken back, and the load waiting for it is lost with it,
    said in the warning that lists what was lost. The save made after that load is then before every load still to
    come, and loses the mark."""
    real, calls = capture._StepAccount.commit, []

    def cut_the_fifth(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    monkeypatch.setattr(capture._StepAccount, "commit", cut_the_fifth)
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="cut", sink=sink, heartbeat_seconds=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for number in range(4):
            _batch(session, model, optimizer, number)
        loaded = _state(model, optimizer, 4)
        _restore(session, model, optimizer, loaded)
        session.checkpoint(_state(model, optimizer, 4))
        with pytest.raises(KeyboardInterrupt):
            _batch(session, model, optimizer, 4)
        _batch(session, model, optimizer, 4)
        session.close()
    assert any("checkpoint note (load" in str(w.message) for w in caught)
    assert not any("load" in (record.get("checkpoint") or {}) for record in sink.records)
    assert _marks(sink.records) == [(3, 3, None)]


@pytest.mark.parametrize("how", ["left out", "after the last step"])
def test_a_load_left_out_or_written_after_the_last_step_keeps_the_marked_save(how):
    """At close a load still waiting goes on the newest record as one after the last step (with its own
    `after_step`), or is left out with a warning where that record already carries a load. The save made after it
    keeps the mark either way and stays on the records, and a later attempt is judged from it as from any save."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="close", sink=sink, heartbeat_seconds=None)
    for number in range(3):
        _batch(session, model, optimizer, number)
    loaded = _state(model, optimizer, 3)
    session.checkpoint(loaded)
    if how == "left out":
        _restore(session, model, optimizer, loaded)
    _batch(session, model, optimizer, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _restore(session, model, optimizer, _state(model, optimizer, 4))
        session.checkpoint(_state(model, optimizer, 4))
        session.close()
    said = [str(w.message) for w in caught if "left out" in str(w.message)]
    assert len(said) == (1 if how == "left out" else 0)
    newest = sink.records[-1]["checkpoint"]
    assert ("after_step" in newest["load"]) == (how == "after the last step")
    assert _marks(sink.records) == [(2, 2, None), (3, 3, True)]
    later = MemorySink()
    resumed = tensorquill.init(model, run_id="close", sink=later, heartbeat_seconds=None, start_step=4)
    _batch(resumed, model, optimizer, 4)
    resumed.close()
    records = sink.records + later.records
    evidence = ev.build_evidence(records)
    assert [change["saved_after_step"] for incident in evidence["incidents"] if incident["kind"] == "resume_incomplete"
            for change in incident["changes"] if change["step"] == 4] == [3]
    assert _hold_the_prefix_rule(f"close {how}", records) > 0


@pytest.mark.parametrize("pause", ["before the step is read, with no load yet", "before the step is read",
                                   "after the step is read"])
def test_a_save_from_another_thread_is_marked_by_what_it_read_first(monkeypatch, pause):
    """A save from another thread reads whether a load waits, then the step. Forced here: its call starts before the
    load and the load is recorded between its two reads (no mark, the step before the load: it is a save before it);
    a load waits and the step's end comes between the reads (no mark, the load's own step: no load of this record can
    repeat it); a load waits and the step's end comes after both reads (the mark, the step before the load). Read in
    the other order, the last would have read no load and the step before it, and been taken for a save the load
    could repeat."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="threads", sink=sink, heartbeat_seconds=None)
    for number in (0, 1):
        _batch(session, model, optimizer, number)
    loaded = _state(model, optimizer, 2)
    for number in (2, 3):
        _batch(session, model, optimizer, number)
    real = session._checkpoint_step
    reached, go = threading.Event(), threading.Event()

    def paused():
        if threading.current_thread() is threading.main_thread():
            return real()
        if pause.startswith("before"):
            reached.set()
            go.wait(10)
            return real()
        step = real()
        reached.set()
        go.wait(10)
        return step

    monkeypatch.setattr(session, "_checkpoint_step", paused)
    if not pause.endswith("no load yet"):
        _restore(session, model, optimizer, loaded)
    worker = threading.Thread(target=session.checkpoint, args=(_state(model, optimizer, 2),))
    worker.start()
    assert reached.wait(10)
    if pause.endswith("no load yet"):
        _restore(session, model, optimizer, loaded)
    else:
        _batch(session, model, optimizer, 2)
    go.set()
    worker.join(10)
    if pause.endswith("no load yet"):
        _batch(session, model, optimizer, 2)
    _batch(session, model, optimizer, 3)
    session.close()
    assert _marks(sink.records) == {"before the step is read, with no load yet": [(3, 3, None)],
                                    "before the step is read": [(4, 4, None)],
                                    "after the step is read": [(3, 3, True)]}[pause]
    incidents, unread = _resume_findings(ev.build_evidence(sink.records), 4)
    assert incidents == [] and [(entry["check"], entry["reason"].endswith(UNPLACED)) for entry in unread] == [
        ("resume_data", True)]


_STEP_END_LINES = ["s._next_step = current + 1", "s._commit_scalars()", "s._load_waiting = None"]


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("line", _STEP_END_LINES)
def test_a_save_from_another_thread_made_inside_the_step_end_that_writes_the_load(line, first):
    """The step's end writes the load's record, then moves the step on, then counts it, then says no load waits. A
    save from another thread made whole at each of those points, after the first step or before it, reads a load
    waiting and the step before it (the mark) until the step has moved on, and the load's own step after (no mark): never
    no load with the step before it."""
    path = capture_step.__file__
    number = next(index for index, text in enumerate(Path(path).read_text().splitlines(), 1)
                  if text.strip() == line)
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="inside", sink=sink, heartbeat_seconds=None)
    if not first:
        for at in range(4):
            _batch(session, model, optimizer, at)
    _restore(session, model, optimizer, _state(model, optimizer, 0))
    done = []

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != path:
            return None

        def local(frame, event, arg):
            if event == "line" and frame.f_lineno == number and not done:
                done.append(1)
                _on_worker(session.checkpoint, _state(model, optimizer, 0))
            return local
        return local

    sys.settrace(tracer)
    try:
        _batch(session, model, optimizer, 4)
    finally:
        sys.settrace(None)
    _batch(session, model, optimizer, 5)
    session.close()
    assert done
    before = None if first else 3
    moved = line != _STEP_END_LINES[0]
    if first:
        mark = None if line == _STEP_END_LINES[2] else True
        assert _marks(sink.records) == [(0, 0 if mark is None else None, mark)]
    else:
        assert _marks(sink.records) == ([(4, 4, None)] if moved else [(3, before, True)])


@pytest.mark.parametrize("named", [3, 1])
def test_a_save_given_its_step_is_marked_only_for_the_step_the_waiting_load_followed(tmp_path, named):
    """`checkpoint_files(folder, after_step=n)` while a load waits: a save named with the step the load followed may
    have been made after the load, and is marked; one named with an earlier step was made before it, and is not."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="named", sink=sink, heartbeat_seconds=None)
    for number in range(4):
        _batch(session, model, optimizer, number)
    _restore(session, model, optimizer, _state(model, optimizer, 4))
    session.checkpoint_files(tmp_path, after_step=named)
    _batch(session, model, optimizer, 4)
    session.close()
    assert [(after, mark) for _, after, mark in _marks(sink.records)] == [(named, True if named == 3 else None)]


def test_no_save_made_with_no_load_waiting_carries_the_key_even_a_note_that_brings_it():
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="none", sink=sink, heartbeat_seconds=None)
    note = {"components": {"model": {"tensors": 2}}, "counters": {"step": 1}, "after_load": True}
    session.checkpoint_manifest(note)
    _batch(session, model, optimizer, 0)
    session.checkpoint(_state(model, optimizer, 1))
    _restore(session, model, optimizer, _state(model, optimizer, 1))
    _batch(session, model, optimizer, 1)
    session.checkpoint_manifest(note)
    _batch(session, model, optimizer, 2)
    session.close()
    assert note["after_load"] is True
    assert sorted(after for _, after, _ in _marks(sink.records) if after is not None) == [0, 1]
    assert len(_marks(sink.records)) == 3
    assert not [save for record in sink.records for save in record_saves(record) if "after_load" in save]


@pytest.mark.parametrize("state", ["closed", "stopped"])
def test_a_load_and_a_save_on_a_closed_or_stopped_session_raise_and_write_nothing(state):
    class Failing(MemorySink):
        def write(self, records):
            raise OSError("disk gone")

    model, optimizer = _model()
    sink = Failing() if state == "stopped" else MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session = tensorquill.init(model, run_id="off", sink=sink, heartbeat_seconds=None, every=1)
        _batch(session, model, optimizer, 0)
        if state == "closed":
            session.close()
        else:
            session.flush()
            for _ in range(200):
                if session._stopped:
                    break
                threading.Event().wait(0.01)
                _batch(session, model, optimizer, 1)
            assert session._stopped
        written = len(sink.records)
        _restore(session, model, optimizer, _state(model, optimizer, 0))
        session.checkpoint(_state(model, optimizer, 0))
        session.checkpoint_manifest({"components": {}})
        _on_worker(session.checkpoint, _state(model, optimizer, 0))
        _batch(session, model, optimizer, 2)
        session.close()
    assert len(sink.records) == written


# ---- the reader, on records made by hand ------------------------------------------------------------------------


def _rows(steps, attempt=1):
    return [{"step": s, "rank": 0, "attempt": attempt, "lr": [1e-3],
             "data": {"batches": 1, "batch_hash": f"{s + 1:016x}"}} for s in steps]


def _save(after, counter, **more):
    return {"components": {"data": {}}, "counters": {"step": counter}, "after_step": after, **more}


def _load(counter):
    return {"components": {"data": {}}, "counters": {"step": counter}}


@pytest.mark.parametrize("value", [True, "true", 1, 1.0, "yes", False, None])
def test_only_a_mark_that_is_exactly_true_leaves_a_save_out(value):
    """A save after step 1 and one after step 3 hold the facts a load at step 4 repeats, its loader a batch late. With
    the second marked `after_load: true` the load is placed by the first and the repeated batch is raised; a mark of
    any other value, as records no session wrote may hold, is read as absent: two saves, not compared."""
    rows = _rows(range(6))
    rows[1]["checkpoint"] = {"save": _save(1, 2)}
    rows[3]["checkpoint"] = {"save": _save(3, 2, **({} if value is None else {"after_load": value}))}
    rows[4]["checkpoint"] = {"load": _load(2)}
    rows[4]["data"] = rows[3]["data"]
    incidents, unread = _resume_findings(ev.build_evidence(rows), 4)
    if value is True:
        assert (incidents, unread) == ([("resume_data_mismatch", {"step": 2, "from": "save"})], [])
    else:
        assert incidents == [] and "2 recorded saves" in unread[0]["reason"]
    assert _hold_the_prefix_rule(f"mark {value!r}", rows) > 0


@pytest.mark.parametrize("shape", ["save", "more_saves"])
def test_a_marked_save_on_the_loads_own_record_is_left_out_also_under_more_saves(shape):
    rows = _rows(range(6))
    rows[1]["checkpoint"] = {"save": _save(1, 2)}
    marked = _save(3, 2, after_load=True)
    rows[4]["checkpoint"] = {"load": _load(2), **({"save": marked} if shape == "save" else
                                                   {"save": _save(3, 9), "more_saves": [marked]})}
    rows[4]["data"] = rows[3]["data"]
    assert _resume_findings(ev.build_evidence(rows), 4) == ([("resume_data_mismatch", {"step": 2, "from": "save"})], [])
    assert _hold_the_prefix_rule(f"marked {shape}", rows) > 0


def test_the_step_a_load_followed_is_the_records_before_it_when_step_numbers_skip():
    """Steps 0 to 3, then a load on the record of step 10 (`Session.step(step=10)`): the load followed step 3, the
    record before it, not step 9, so the save after step 3 marked for it is left out and the load is placed by the
    save after step 1."""
    rows = _rows([0, 1, 2, 3, 10, 11])
    rows[1]["checkpoint"] = {"save": _save(1, 2)}
    rows[3]["checkpoint"] = {"save": _save(3, 2, after_load=True)}
    rows[4]["checkpoint"] = {"load": _load(2)}
    rows[4]["data"] = rows[2]["data"]
    assert _resume_findings(ev.build_evidence(rows), 10) == ([], [])
    rows[4]["data"] = rows[3]["data"]
    assert _resume_findings(ev.build_evidence(rows), 10) == ([("resume_data_mismatch", {"step": 2, "from": "save"})],
                                                              [])
    assert _hold_the_prefix_rule("skipped numbers", rows) > 0


@pytest.mark.parametrize("late", [0, 1])
def test_a_later_load_can_repeat_the_marked_save(late):
    """A load at step 4 of a state no save recorded, and at once a save of it, marked; steps 4 to 6; a second load of
    that state at step 7. The marked save is left out for the first load alone: the second is placed by it, at step
    4, and its loader a batch late is raised."""
    rows = _rows(range(10))
    rows[3]["checkpoint"] = {"save": _save(3, 7, after_load=True)}
    rows[4]["checkpoint"] = {"load": _load(7)}
    rows[7]["checkpoint"] = {"load": _load(7)}
    rows[7]["data"] = rows[4 + late]["data"]
    evidence = ev.build_evidence(rows)
    assert _resume_findings(evidence, 7) == ([("resume_data_mismatch", {"step": 4, "from": "save"})] if late else [], [])
    assert _hold_the_prefix_rule(f"later {late}", rows) > 0


@pytest.mark.parametrize("marked", [True, False])
def test_a_load_is_not_said_moved_on_since_a_save_made_after_it(marked):
    """A kept checkpoint loaded again is said moved on since an earlier save of it (`changed_since_saved`) where training
    stepped its optimizer since: here a save after step 3 of the dict a load at step 10 records, the step numbers
    skipping between. Marked `after_load` for that load, the save came after it, and nothing is said."""
    live = {"state_id": "x", "shares_live": {"optimizer": 1}}
    rows = [{"step": s, "rank": 0, "attempt": 1, "lr": [1e-3]} for s in (0, 1, 2, 3, 10, 11)]
    rows[3]["checkpoint"] = {"save": {"components": {"optimizer": {"step": 4}}, "after_step": 3, **live,
                                      **({"after_load": True} if marked else {})}}
    rows[4]["checkpoint"] = {"load": {"components": {"optimizer": {"step": 6}}, **live}}
    found = [finding["finding"] for incident in ev.build_evidence(rows)["incidents"]
             if incident["kind"] == "resume_incomplete" for change in incident["changes"]
             for finding in change["findings"]]
    assert found == ([] if marked else ["changed_since_saved"])
    assert _hold_the_prefix_rule(f"moved on {marked}", rows) > 0


def test_the_reason_a_load_is_not_placed_counts_only_the_saves_it_can_repeat():
    """Saves after steps 0 and 1 and a marked one after step 3 hold the facts a load at step 4 repeats: the reason it
    is not compared names the two it could have repeated, not three."""
    rows = _rows(range(6))
    rows[0]["checkpoint"] = {"save": _save(0, 2)}
    rows[1]["checkpoint"] = {"save": _save(1, 2)}
    rows[3]["checkpoint"] = {"save": _save(3, 2, after_load=True)}
    rows[4]["checkpoint"] = {"load": _load(2)}
    rows[4]["data"] = rows[2]["data"]
    incidents, unread = _resume_findings(ev.build_evidence(rows), 4)
    assert incidents == [] and [entry["reason"].split(": ", 1)[1] for entry in unread] == [
        "2 recorded saves give the facts it repeats, so which one was loaded is not known"]


@pytest.mark.parametrize("then", ["a step", "flush()", "close()"])
def test_a_save_from_another_thread_after_the_load_keeps_the_mark_however_it_is_placed(then):
    """A save from another thread made while a load waits is handed to the training thread, which places it at its
    next step end, `flush()` or `close()`: it keeps the mark in each, on the record of the step the load followed (at
    close the load goes there too, as one after the last step)."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="handed", sink=sink, heartbeat_seconds=None)
    for number in range(4):
        _batch(session, model, optimizer, number)
    _restore(session, model, optimizer, _state(model, optimizer, 2))
    _on_worker(session.checkpoint, _state(model, optimizer, 2))
    if then == "a step":
        _batch(session, model, optimizer, 2)
    elif then == "flush()":
        session.flush()
        _batch(session, model, optimizer, 2)
    session.close()
    assert _marks(sink.records) == [(3, 3, True)]
    [(step, load)] = [(record["step"], record["checkpoint"]["load"]) for record in sink.records
                      if "load" in (record.get("checkpoint") or {})]
    assert (step, "after_step" in load) == ((3, True) if then == "close()" else (4, False))


def test_a_second_load_takes_the_mark_off_a_save_from_another_thread_still_handed_over():
    """A load, a save from another thread not yet placed by the training thread, and a second load: the save was made
    before the second load, and loses the mark although it was still waiting to be handed over."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="handed-twice", sink=sink, heartbeat_seconds=None)
    for number in range(4):
        _batch(session, model, optimizer, number)
    loaded = _state(model, optimizer, 2)
    _restore(session, model, optimizer, loaded)
    _on_worker(session.checkpoint, _state(model, optimizer, 2))
    assert len(session._handed_checkpoints) == 1
    _restore(session, model, optimizer, loaded)
    _batch(session, model, optimizer, 2)
    session.close()
    assert _marks(sink.records) == [(3, 3, None)]


@pytest.mark.parametrize("late", [0, 1])
def test_the_judges_report_reads_back_what_build_evidence_says_of_a_load_beside_a_marked_save(tmp_path, late):
    """The judge's report of a rollback whose record carries a marked save, read back as the server stores it, gives
    what `build_evidence` gives: the load placed by the save before it, and a loader a batch late raised from there."""
    model, optimizer = _model()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="read-back", sink=sink, heartbeat_seconds=None)
    for number in (0, 1):
        _batch(session, model, optimizer, number)
    loaded = _state(model, optimizer, 2)
    session.checkpoint(loaded)
    for number in (2, 3):
        _batch(session, model, optimizer, number)
    _restore(session, model, optimizer, loaded)
    session.flush()
    session.checkpoint(_state(model, optimizer, 2))
    for number in (2, 3):
        _batch(session, model, optimizer, number + late)
    session.close()
    got, want, _ = _read_back(tmp_path / "one", sink.records)
    assert _resume_findings(want, 4) == ([("resume_data_mismatch", {"step": 2, "from": "save"})] if late else [], [])
    assert _resume_findings(got, 4) == _resume_findings(want, 4)
    assert _j5(tmp_path / "two", sink.records) == []
