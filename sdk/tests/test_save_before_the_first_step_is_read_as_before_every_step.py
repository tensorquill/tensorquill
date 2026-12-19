"""A save taken before a session's first step is read as earlier than every step of its attempt.

Such a save is written with `after_step` null and rides the first step's record, a later record when a save after the
first step took that one, or the newest record under `more_saves`. The readers took it as having followed the step of
the record that carries it, so a rollback to it inside the attempt was placed one step late or more: a loader put back
where the save stood raised a false `resume_data_mismatch`, and one put back a batch late raised nothing.

Held here, in a plain loop: the rollback in the three places the save can ride, in a run's first attempt from step 0,
in one that starts at step 5 and in a second attempt, with the loader put back right and a batch late; the prefix
rule; a resume at the next attempt's start that has only such a save to go by; a kept checkpoint moved on since it;
the order of a record's saves; and a save with no `after_step` at all, which is read as before.

Run on macOS with Python 3.12 and PyTorch 2.15.0, CPU only, Dec 19, 2026.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import evidence as ev
from tensorquill.data_checks import record_saves
from tensorquill.sink import MemorySink

from test_checkpoint_load_position import COMPONENTS, FIRST, compared, load, rows
from test_rank_judge import _hold_the_prefix_rule

SHAPES = ("first_record", "later_record", "more_saves")
STARTS = ("from_0", "from_5", "second_attempt")


def _batch(session, model, optimizer, number):
    session.data([3 * number, 3 * number + 1, 3 * number + 2])
    model(torch.full((3, 4), float(number + 1))).pow(2).mean().backward()
    optimizer.step()
    optimizer.zero_grad()


def _rollback(shape, start, late):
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
@pytest.mark.parametrize("shape", SHAPES)
def test_a_rollback_to_a_save_before_the_first_step_is_placed_at_the_attempts_first_step(shape, start):
    records, first, loaded = _rollback(shape, start, late=0)
    assert _carried(records, first) == {
        "first_record": [(first, "save", None)],
        "later_record": [(first, "save", first), (first + 1, "save", None)],
        "more_saves": [(first, "save", first), (first, "more_saves", None)],
    }[shape]
    assert _resume_findings(ev.build_evidence(records), loaded) == ([], [])
    records, first, loaded = _rollback(shape, start, late=1)
    assert _resume_findings(ev.build_evidence(records), loaded) == (
        [("resume_data_mismatch", {"step": first, "from": "save"})], [])


@pytest.mark.parametrize("late", [0, 1])
def test_the_rollback_judged_in_pieces_is_build_evidence(late):
    records, _, _ = _rollback("later_record", "second_attempt", late)
    assert _hold_the_prefix_rule("early save", records) > 0


def test_a_save_with_no_after_step_at_all_is_read_as_following_its_records_step():
    """A build that wrote no `after_step` put a save on the record of the step it followed; that reading stays."""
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
