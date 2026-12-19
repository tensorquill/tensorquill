"""A save taken before a session's first step is read as earlier than every step of its attempt.

Such a save is written with `after_step` null and rides the first step's record, a later record when a save after the
first step took that one, or the newest record under `more_saves`. The readers took it as having followed the step of
the record that carries it, so a rollback to it inside the attempt was placed one step late or more: a loader put back
where the save stood raised a false `resume_data_mismatch`, and one put back a batch late raised nothing.

Held here, in a plain loop: the rollback in the three places the save can ride, in a run's first attempt from step 0,
in one that starts at step 5 and in a second attempt, with the loader put back right and a batch late; the prefix
rule; a resume at the next attempt's start that has only such a save to go by; a kept checkpoint moved on since it;
the order of a record's saves; a save with no `after_step` at all, which is read as before; and the two cases where
such a save stands at the step an earlier attempt's save stands at (a rollback to it, which is now placed, and a
third attempt that starts there, which is judged from it as the newest save at that step); a rollback to the early
save, carried on the load's record, followed at once by a save of the restored state, which carries `after_load` and
so leaves the load placed by the early save; a save marked so before an attempt's first step, from which the next
attempt is judged; and two saves with no step between, of which the records keep the newer,
with one warning where the two differ.

Run on macOS with Python 3.12 and PyTorch 2.15.0, CPU only, Dec 19, 2026.
"""

from __future__ import annotations

import copy
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.data_checks import record_saves
from tensorquill.sink import MemorySink

from test_checkpoint_load_position import COMPONENTS, FIRST, compared, load, rows
from test_judge_report import _read_back
from test_rank_judge import _hold_the_prefix_rule

SHAPES = ("first_record", "later_record", "more_saves")
STARTS = ("from_0", "from_5", "second_attempt")


def _batch(session, model, optimizer, number):
    session.data([3 * number, 3 * number + 1, 3 * number + 2])
    model(torch.full((3, 4), float(number + 1))).pow(2).mean().backward()
    optimizer.step()
    optimizer.zero_grad()


def _rollback(shape, start, late, *, worker=False):
    """A session saves before its first step, takes three steps, loads that save again and takes two more, its
    loader put back to the batch the save stood at, or one batch `late`. `shape` says where the early save rides:
    the first step's record, the next one's (a save after the first step took the first), or under `more_saves`
    (that save, then a flush). `start` says where the session starts: step 0, step 5 as a run's first attempt, or
    step 5 as the second attempt of a run whose first took steps 0 to 4. Returns the records, the session's first
    step and the step that carries the load."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    records = []
    if start == "second_attempt":
        sink = MemorySink()
        session = tensorquill.init(model, run_id="early", sink=sink, heartbeat_seconds=None)
        for number in range(5):
            _batch(session, model, optimizer, number)
        session.close()
        records += sink.records
    first = 0 if start == "from_0" else 5

    def state(position):
        return {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
                "dataloader": {"position": position}, "step": position}

    sink = MemorySink()
    session = tensorquill.init(model, run_id="early", sink=sink, heartbeat_seconds=None,
                               **({"start_step": first} if first else {}))
    early = state(first)
    if worker:
        thread = threading.Thread(target=session.checkpoint, args=(early,))
        thread.start()
        thread.join()
    else:
        session.checkpoint(early, event="save")
    _batch(session, model, optimizer, first)
    if shape != "first_record":
        session.checkpoint(state(first + 1), event="save")
    if shape == "more_saves":
        session.flush()
    _batch(session, model, optimizer, first + 1)
    _batch(session, model, optimizer, first + 2)
    model.load_state_dict(early["model"])
    optimizer.load_state_dict(copy.deepcopy(early["optimizer"]))
    session.checkpoint(early, event="load", model_state=early["model"])
    _batch(session, model, optimizer, first + late)
    _batch(session, model, optimizer, first + late + 1)
    session.close()
    return records + sink.records, first, first + 3


def _carried(records, first):
    """Where the session's saves ride: `(record's step, key, after_step)` each."""
    found = []
    for record in records:
        held = record.get("checkpoint") if isinstance(record.get("checkpoint"), dict) else {}
        if record.get("step", -1) >= first and record.get("seq") is None:
            found += [(record["step"], "save", held["save"]["after_step"])] if "save" in held else []
            found += [(record["step"], "more_saves", save["after_step"]) for save in held.get("more_saves", [])]
    return found


def _resume_findings(evidence, step):
    incidents = [(incident["kind"], change.get("position"))
                 for incident in evidence["incidents"] if incident["kind"].startswith("resume")
                 for change in incident["changes"] if change["step"] == step]
    unread = [entry for entry in evidence.get("not_checked", [])
              if str(entry.get("check", "")).startswith("resume") and entry.get("step") == step]
    return incidents, unread


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("worker", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_rollback_to_a_save_before_the_first_step_is_placed_at_the_attempts_first_step(shape, start, worker):
    records, first, loaded = _rollback(shape, start, late=0, worker=worker)
    assert _resume_findings(ev.build_evidence(records), loaded) == ([], [])
    assert _carried(records, first) == {
        "first_record": [(first, "save", None)],
        "later_record": [(first, "save", first), (first + 1, "save", None)],
        "more_saves": [(first, "save", first), (first, "more_saves", None)],
    }[shape]
    records, first, loaded = _rollback(shape, start, late=1, worker=worker)
    assert _resume_findings(ev.build_evidence(records), loaded) == (
        [("resume_data_mismatch", {"step": first, "from": "save"})], [])


@pytest.mark.parametrize("late", [0, 1])
def test_the_rollback_judged_in_pieces_is_build_evidence(late):
    records, _, _ = _rollback("later_record", "second_attempt", late)
    assert _hold_the_prefix_rule("early save", records) > 0


@pytest.mark.parametrize("steps, late", [(1, 0), (2, 1)])
@pytest.mark.parametrize("more", [False, True])
@pytest.mark.parametrize("continue_training", [False, True])
def test_a_rollback_can_be_placed_by_a_displaced_early_save_on_the_loads_own_record(
        steps, late, more, continue_training):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, sink=sink, heartbeat_seconds=None, start_step=5)
    early = _state(model, optimizer, 5)
    session.checkpoint(early)
    for number in range(5, 5 + steps):
        _batch(session, model, optimizer, number)
        session.checkpoint(_state(model, optimizer, number + 1))
    model.load_state_dict(early["model"])
    optimizer.load_state_dict(copy.deepcopy(early["optimizer"]))
    session.checkpoint(early, event="load", model_state=early["model"])
    _batch(session, model, optimizer, 5 + late)
    if more:
        session.checkpoint(_state(model, optimizer, 6 + late))
    if continue_training:
        _batch(session, model, optimizer, 6 + late)
    session.close()
    loaded = 5 + steps
    assert (loaded, "more_saves" if more else "save", None) in _carried(sink.records, 5)
    assert "load" in sink.records[steps]["checkpoint"]
    expected = [("resume_data_mismatch", {"step": 5, "from": "save"})] if late else []
    assert _resume_findings(ev.build_evidence(sink.records), loaded) == (expected, [])
    assert _hold_the_prefix_rule("displaced save and load", sink.records) > 0


@pytest.mark.parametrize("flush", [False, True])
def test_a_load_on_the_next_step_can_use_the_save_even_if_the_previous_record_was_flushed(flush):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, sink=sink, heartbeat_seconds=None)
    _batch(session, model, optimizer, 0)
    if flush:
        session.flush()
    saved = _state(model, optimizer, 1)
    session.checkpoint(saved)
    session.checkpoint(saved, event="load", model_state=saved["model"])
    _batch(session, model, optimizer, 0)
    session.close()
    assert _carried(sink.records, 0) == [(1 if flush else 0, "save", 0)]
    assert _resume_findings(ev.build_evidence(sink.records), 1) == (
        [("resume_data_mismatch", {"step": 1, "from": "save"})], [])
    assert _hold_the_prefix_rule("save after a flush", sink.records) > 0


def test_a_rollback_followed_at_once_by_a_save_of_the_restored_state_is_placed_by_the_early_save():
    """A save before the first step, a flush, a step, a load of that save with the loader put back to it and at once a
    save of the restored state, two steps and a save. The second save takes step 0's record and the early one rides
    the load's, and both hold the facts the load repeats; the second was made while the load waited, so it carries
    `after_load` and the load is placed by the early save alone, at step 0, and compared. Before the mark it was not
    compared ("2 recorded saves give the facts it repeats"), and before the readers kept a save on the load's own
    record for it, the load was placed after step 0 by the second save alone, and the repeated batch raised a false
    `resume_data_mismatch`."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, sink=sink, heartbeat_seconds=None)
    early = _state(model, optimizer, 0)
    session.checkpoint(early)
    session.flush()
    _batch(session, model, optimizer, 0)
    model.load_state_dict(early["model"])
    optimizer.load_state_dict(copy.deepcopy(early["optimizer"]))
    session.checkpoint(early, event="load", model_state=early["model"])
    session.checkpoint(_state(model, optimizer, 0))
    _batch(session, model, optimizer, 0)
    _batch(session, model, optimizer, 1)
    session.checkpoint(_state(model, optimizer, 2))
    session.close()
    assert _carried(sink.records, 0) == [(0, "save", 0), (1, "save", None), (2, "save", 2)]
    assert "load" in sink.records[1]["checkpoint"]
    assert [save.get("after_load") for row in sink.records for save in record_saves(row)] == [True, None, None]
    assert _resume_findings(ev.build_evidence(sink.records), 1) == ([], [])
    assert _hold_the_prefix_rule("a save of the restored state at once", sink.records) > 0


@pytest.mark.parametrize("where, when", [("before the first step", "before the first step"),
                                         ("after a step still in memory", "after step 0"),
                                         ("after a step already flushed", "after step 0")])
def test_a_second_save_at_the_same_place_keeps_the_newest_and_says_so_once(where, when):
    """Two different saves with no step between keep the newer in the records, and one warning says so, whether the
    step before them is still in memory, has been flushed, or has not been taken."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="twice", sink=sink, heartbeat_seconds=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if where != "before the first step":
            _batch(session, model, optimizer, 0)
        if where == "after a step already flushed":
            session.flush()
        session.checkpoint(_state(model, optimizer, 100))
        session.checkpoint(_state(model, optimizer, 101))
        _batch(session, model, optimizer, 1)
        session.close()
    assert [str(w.message) for w in caught if "replaced" in str(w.message)] == [
        f"TensorQuill: a newer checkpoint save {when} replaced the earlier one in the records"]
    assert [w.filename for w in caught if "replaced" in str(w.message)] == [__file__]
    assert [save["counters"] for row in sink.records for save in record_saves(row)] == [{"step": 101}]


class _EqualityRaises:
    def __eq__(self, other):
        raise RuntimeError("compared")

    __hash__ = None


@pytest.mark.parametrize("held", ["a tensor", "a value whose comparison raises", "a list that holds itself"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("where", ["before the first step", "after a step still in memory", "after a step already flushed"])
def test_two_notes_that_cannot_be_compared_raise_nothing_also_with_warnings_as_errors(where, strict, held):
    """`checkpoint_manifest` records the dict it is given, and two of them with no step between are compared for the
    warning of a replaced save. A note that holds a tensor of several elements, or any value whose `==` raises, as two
    other objects, counts as differing from the one before without being compared, and so does one that holds itself:
    the newer is kept, the warning is given, and nothing is raised into training."""
    def note(tag):
        if held == "a list that holds itself":
            value = []
            value.append(value)
        else:
            value = torch.ones(3) if held == "a tensor" else _EqualityRaises()
        return {"mine": value, "components": {"model": {"tensors": 2}}, "counters": {"step": tag}}

    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="twice", sink=sink, heartbeat_seconds=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error" if strict else "always")
        if where != "before the first step":
            _batch(session, model, optimizer, 0)
        if where == "after a step already flushed":
            session.flush()
        session.checkpoint_manifest(note(100))
        session.checkpoint_manifest(note(101))
        _batch(session, model, optimizer, 1)
        session.close()
    assert [save["counters"] for row in sink.records for save in record_saves(row)] == [{"step": 101}]
    assert len([w for w in caught if "replaced" in str(w.message)]) == (0 if strict else 1)


class _Recorded(torch.Tensor):
    calls: list[str] = []

    def __eq__(self, other):
        _Recorded.calls.append("__eq__")
        return super().__eq__(other)

    def __ne__(self, other):
        _Recorded.calls.append("__ne__")
        return super().__ne__(other)

    __hash__ = torch.Tensor.__hash__


class _RecordedObject:
    def __init__(self):
        self.calls = []

    def __eq__(self, other):
        self.calls.append("__eq__")
        return True

    def __ne__(self, other):
        self.calls.append("__ne__")
        return False

    __hash__ = object.__hash__


@pytest.mark.parametrize("value", ["nan", "the same tensor", "two tensors", "the same object", "two objects"])
@pytest.mark.parametrize("where", ["before the first step", "after a step still in memory", "after a step already flushed"])
def test_two_notes_are_compared_by_their_plain_values_alone(where, value):
    """The warning of a replaced save compares the two notes' plain values: two notes alike but for a NaN in each are
    the same save, and say nothing. A tensor, or any other object, is the same only where both notes hold that very
    object, and its values are never read: on a GPU that comparison would wait for the device."""
    _Recorded.calls = []
    shared = {"the same tensor": torch.ones(3).as_subclass(_Recorded), "the same object": _RecordedObject()}.get(value)
    made = []

    def held():
        if value == "nan":
            return float("nan")
        if shared is not None:
            return shared
        made.append(torch.ones(3).as_subclass(_Recorded) if value == "two tensors" else _RecordedObject())
        return made[-1]

    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="plain", sink=sink, heartbeat_seconds=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if where != "before the first step":
            _batch(session, model, optimizer, 0)
        if where == "after a step already flushed":
            session.flush()
        for _ in range(2):
            session.checkpoint_manifest({"mine": [held(), {"loss": float("nan")}], "counters": {"step": 100}})
        session.close()
    said = [w for w in caught if "replaced" in str(w.message)]
    assert len(said) == (1 if value.startswith("two") else 0)
    objects = [shared] if isinstance(shared, _RecordedObject) else [o for o in made if isinstance(o, _RecordedObject)]
    assert _Recorded.calls == [] and [o.calls for o in objects] == [[] for _ in objects]


@pytest.mark.parametrize("flush", [False, True])
def test_the_same_save_twice_with_no_step_between_says_nothing(flush):
    """A framework that writes one state to two files (Lightning's top-k checkpoint and `last.ckpt`) builds the dict
    twice over the same live tensors and records the same save twice: the records lose nothing and no warning is
    given. (Two deep copies are not the same save: their optimizer state's tensors differ, which `state_id` records
    and a load is matched by.)"""

    def live():
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "dataloader": {"position": 100},
                "rng": torch.get_rng_state(), "step": 100}

    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="twice", sink=sink, heartbeat_seconds=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _batch(session, model, optimizer, 0)
        if flush:
            session.flush()
        session.checkpoint(live())
        session.checkpoint(live())
        _batch(session, model, optimizer, 1)
        session.close()
    assert [str(w.message) for w in caught if "replaced" in str(w.message)] == []
    assert [save["counters"] for row in sink.records for save in record_saves(row)] == [{"step": 100}]


def test_a_save_with_no_after_step_at_all_is_read_as_following_its_records_step():
    """A save with no `after_step`, as in records no session wrote, followed its record's step; that reading stays."""
    records, first, loaded = _rollback("first_record", "from_0", late=0)
    [carrier] = [r for r in records if "save" in (r.get("checkpoint") or {})]
    del carrier["checkpoint"]["save"]["after_step"]
    assert _resume_findings(ev.build_evidence(records), loaded) == (
        [("resume_data_mismatch", {"step": first + 1, "from": "save"})], [])


def test_a_records_saves_are_given_oldest_first_with_one_before_the_first_step_first():
    record = {"checkpoint": {"more_saves": [{"after_step": 0, "n": 1}, {"after_step": None, "n": 0}],
                             "save": {"after_step": 1, "n": 2}}}
    assert [save["n"] for save in record_saves(record)] == [0, 1, 2]
    record = {"checkpoint": {"more_saves": [{"after_step": 6, "n": 1}, {"after_step": None, "n": 0}],
                             "save": {"after_step": 5, "n": 2}}}
    assert [save["n"] for save in record_saves(record)] == [0, 2, 1]


def _two_attempts(first):
    """An attempt that saves the model alone before its first step and takes three steps, then one that records no
    load: the resume is judged from the save."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    records = []
    for start, steps, save in ((first, 3, True), (first + 3, 2, False)):
        sink = MemorySink()
        session = tensorquill.init(model, run_id="early", sink=sink, heartbeat_seconds=None,
                                   **({"start_step": start} if start else {}))
        if save:
            session.checkpoint({"model": model.state_dict(), "step": start}, event="save")
        for _ in range(steps):
            model(torch.randn(3, 4)).pow(2).mean().backward()
            optimizer.step()
            optimizer.zero_grad()
        session.close()
        records += sink.records
    return records


@pytest.mark.parametrize("first, named, said", [
    (0, None, "(assuming it loaded the save before the first step)"),
    (5, 4, "(assuming it loaded the save after step 4)"),
])
def test_a_resume_with_only_a_save_before_the_first_step_names_no_step_before_0(first, named, said):
    evidence = ev.build_evidence(_two_attempts(first))
    [incident] = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    [change] = incident["changes"]
    assert (change["step"], change["source"], change["saved_after_step"]) == (first + 3, "save", named)
    assert said in ev.incident_summary(evidence)


@pytest.mark.parametrize("after, named, said", [
    ({"after_step": None}, None, "the one saved before the first step"),
    ({"after_step": 0}, 0, "the one saved after step 0"),
    ({}, 0, "the one saved after step 0"),
])
def test_a_kept_checkpoint_saved_before_the_first_step_and_moved_on_since_names_no_step(after, named, said):
    held = {**COMPONENTS, "optimizer": {"entries": 2, "param_groups": 1, "keys": ["optimizer"]}}
    records = rows([(FIRST, range(30))], {(FIRST, 25): {**load(compared(), held), "state_id": "a1",
                                                        "shares_live": {"optimizer": 2}}})
    records[0]["checkpoint"] = {"save": {"components": copy.deepcopy(held), "state_id": "a1",
                                         "shares_live": {"optimizer": 2}, **after}}
    evidence = ev.build_evidence(records)
    [incident] = [i for i in evidence["incidents"] if i["kind"] == "resume_incomplete"]
    [moved] = [f for f in incident["changes"][0]["findings"] if f["finding"] == "changed_since_saved"]
    assert moved["saved_after_step"] == named
    assert said in ev.incident_summary(evidence)


def _state(model, optimizer, position, whole=True):
    state = {"model": copy.deepcopy(model.state_dict()), "step": position}
    if whole:
        state.update({"optimizer": copy.deepcopy(optimizer.state_dict()), "dataloader": {"position": position},
                      "rng": torch.get_rng_state()})
    return state


def _first_attempt_saved_after_step_4():
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="early", sink=sink, heartbeat_seconds=None)
    for number in range(5):
        _batch(session, model, optimizer, number)
    saved = _state(model, optimizer, 5)
    session.checkpoint(saved, event="save")
    session.close()
    return model, optimizer, saved, sink.records


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("missing", [False, True])
def test_loading_weights_after_a_short_resume_checks_only_the_loaded_tensors(steps, missing):
    model, optimizer, saved, records = _first_attempt_saved_after_step_4()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="early", sink=sink, heartbeat_seconds=None, start_step=5)
    for number in range(5, 5 + steps):
        _batch(session, model, optimizer, number)
    weights = dict(saved["model"])
    if missing:
        del weights["bias"]
    model.load_state_dict(weights, strict=False)
    session.checkpoint({"model": weights}, event="load", model_state=weights)
    session.close()
    records += sink.records
    evidence = ev.build_evidence(records)
    changes = [change for incident in evidence["incidents"] if incident["kind"] == "resume_incomplete"
               for change in incident["changes"]]
    assert [finding["finding"] for change in changes for finding in change["findings"]] == (
        ["missing_tensors"] if missing else [])
    if missing:
        assert changes[0]["after_step"] is True and changes[0]["step"] == 4 + steps
    assert _hold_the_prefix_rule("load after the last step", records) > 0


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("folder", [True, False])
def test_a_worker_save_keeps_the_step_at_call_even_if_a_step_ends_during_the_read(first, folder, tmp_path):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, sink=sink, heartbeat_seconds=None, start_step=5)
    if not first:
        _batch(session, model, optimizer, 5)
    at = 5 if first else 6
    entered, release = threading.Event(), threading.Event()

    class SlowState(dict):
        def items(self):
            entered.set()
            assert release.wait(10)
            return super().items()

    class SlowFolder:
        def __fspath__(self):
            entered.set()
            assert release.wait(10)
            return str(tmp_path)

    saved = _state(model, optimizer, at)
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = (worker.submit(session.checkpoint_files, SlowFolder()) if folder else
                  worker.submit(session.checkpoint, SlowState(saved)))
        try:
            assert entered.wait(10)
            _batch(session, model, optimizer, at)
        finally:
            release.set()
        future.result(timeout=10)
    _batch(session, model, optimizer, at + 1)
    if not folder:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
        session.checkpoint(saved, event="load", model_state=saved["model"])
        _batch(session, model, optimizer, at)
    session.close()
    assert _carried(sink.records, 5) == [(5, "save", None if first else 5)]
    if not folder:
        assert _resume_findings(ev.build_evidence(sink.records), at + 2) == ([], [])


@pytest.mark.parametrize("late", [0, 1])
def test_a_rollback_to_a_save_that_stands_where_the_save_resumed_from_stands_is_placed(late):
    """The second attempt loads the save after step 4 and saves again before its first step: both stand at step 5
    with the same facts, and a load of either resumes there (it read "2 recorded saves", not compared)."""
    model, optimizer, saved, records = _first_attempt_saved_after_step_4()
    sink = MemorySink()
    session = tensorquill.init(model, run_id="early", sink=sink, heartbeat_seconds=None, start_step=5)
    session.checkpoint(saved, event="load", model_state=saved["model"])
    early = _state(model, optimizer, 5)
    session.checkpoint(early, event="save")
    for number in (5, 6, 7):
        _batch(session, model, optimizer, number)
    model.load_state_dict(early["model"])
    optimizer.load_state_dict(copy.deepcopy(early["optimizer"]))
    session.checkpoint(early, event="load", model_state=early["model"])
    _batch(session, model, optimizer, 5 + late)
    _batch(session, model, optimizer, 6 + late)
    session.close()
    found = _resume_findings(ev.build_evidence(records + sink.records), 8)
    assert found == ([("resume_data_mismatch", {"step": 5, "from": "save"})] if late else [], [])


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("threads", ["main", "main-worker", "worker-main", "worker-worker"])
@pytest.mark.parametrize("flush", [False, True])
def test_a_third_attempt_is_judged_from_the_newest_save_that_stands_at_its_first_step(whole, threads, flush):
    """The first attempt saves a whole checkpoint after step 4; the second starts at 5 and saves before its first
    step; the third starts at 5 and records no load. The newest save that stands at step 5 is the second attempt's,
    as the newest of two saves after one step is: where it holds the model alone the resume is `resume_incomplete`
    (before, that save was read as following step 5 and the resume was judged from the first attempt's)."""
    model, optimizer, _, records = _first_attempt_saved_after_step_4()
    for attempt in (2, 3):
        sink = MemorySink()
        session = tensorquill.init(model, run_id="early", sink=sink, heartbeat_seconds=None, start_step=5)
        if attempt == 2:
            with ThreadPoolExecutor(max_workers=1) as worker:
                for index, thread in enumerate(threads.split("-")):
                    state = _state(model, optimizer, 5, whole if index or threads == "main" else not whole)
                    if thread == "worker":
                        worker.submit(session.checkpoint, state).result(timeout=10)
                    else:
                        session.checkpoint(state)
        for number in (5, 6):
            _batch(session, model, optimizer, number)
            if flush and number == 5:
                session.flush()
        session.close()
        if attempt == 2 and "-" in threads:
            assert [("optimizer" in save["components"]) for row in sink.records
                    for save in record_saves(row)] == [not whole, whole]
        records += sink.records
    second, third = records[-3]["attempt"], records[-1]["attempt"]
    evidence = ev.build_evidence(records)
    assert not [change for incident in evidence["incidents"] if incident["kind"] == "resume_incomplete"
                for change in incident["changes"] if change["attempt"] == second]
    found = [(change["source"], change["saved_after_step"], sorted(f["component"] for f in change["findings"]))
             for incident in evidence["incidents"] if incident["kind"] == "resume_incomplete"
             for change in incident["changes"] if change["attempt"] == third]
    assert found == ([] if whole else [("save", 4, ["data", "optimizer", "rng"])])


def test_a_save_marked_after_a_load_before_the_first_step_is_a_save_like_any_other_for_the_next_attempt():
    """The second attempt starts at step 5 with a load and at once saves, before its first step: that save carries
    `after_load`, which binds it to that load alone. A third attempt that starts at step 5 and loads a checkpoint is
    judged from it as the newest save that stands at step 5: its scheduler, at the first attempt's `last_epoch`, is
    out of place against the marked save's."""
    def note(last_epoch):
        return {"components": {"model": {"tensors": 2}, "optimizer": {"entries": 2, "step": 5},
                               "scheduler": {"last_epoch": last_epoch}, "rng": {}, "data": {}}, "counters": {"step": 5}}

    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    records = []
    for attempt, start in ((1, 0), (2, 5), (3, 5)):
        sink = MemorySink()
        session = tensorquill.init(model, run_id="early", sink=sink, heartbeat_seconds=None,
                                   **({"start_step": start} if start else {}))
        if attempt > 1:
            session.checkpoint_manifest(note(5), event="load")
        if attempt == 2:
            session.checkpoint_manifest(note(7))
        for number in range(start, start + (5 if attempt == 1 else 2)):
            _batch(session, model, optimizer, number)
        if attempt == 1:
            session.checkpoint_manifest(note(5))
        session.close()
        if attempt == 2:
            assert [(save["after_step"], save.get("after_load")) for row in sink.records
                    for save in record_saves(row)] == [(None, True)]
        records += sink.records
    third = records[-1]["attempt"]
    evidence = ev.build_evidence(records)
    found = [finding for incident in evidence["incidents"] if incident["kind"] == "resume_incomplete"
             for change in incident["changes"] if change["attempt"] == third for finding in change["findings"]]
    assert {"component": "scheduler", "finding": "position", "last_epoch": 5, "saved_last_epoch": 7} in found
    assert _hold_the_prefix_rule("a marked early save at the next attempt", records) > 0


def test_a_save_named_with_no_step_reads_the_same_back_from_the_judges_report(tmp_path):
    got, want, report = _read_back(tmp_path, _two_attempts(0))
    [incident] = [i for i in want["incidents"] if i["kind"] == "resume_incomplete"]
    assert incident["changes"][0]["saved_after_step"] is None
    assert [i for i in got["incidents"] if i["kind"] == "resume_incomplete"] == [incident]
    [sent] = [i for i in report["incidents"] if i["kind"] == "resume_incomplete"]
    assert sent["sentence"] == ev.incident_line(incident)


@pytest.mark.parametrize("strict", [False, True])
def test_saves_left_out_at_close_before_the_first_step_and_after_a_named_step_are_said_once(tmp_path, strict):
    """A save named with the step it followed (`checkpoint_files(folder, after_step=3)`) and a save before the first
    step, then `close()` with no step taken: no record carries either, and one warning names both, before the first
    step and after step 3; with warnings as errors nothing is raised."""
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    sink = MemorySink()
    session = tensorquill.init(model, run_id="left", sink=sink, heartbeat_seconds=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error" if strict else "always")
        session.checkpoint_files(tmp_path, after_step=3)
        session.checkpoint(_state(model, optimizer, 0))
        session.close()
    assert not [save for row in sink.records for save in record_saves(row)]
    assert [str(w.message) for w in caught if "left out" in str(w.message)] == ([] if strict else [
        "TensorQuill: checkpoint saves recorded before the first step and after steps 3 were left out of the records:"
        " no step in memory to carry them"])
