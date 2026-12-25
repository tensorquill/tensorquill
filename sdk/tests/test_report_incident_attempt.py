"""The attempt that each rank incident of a judge's report names: the attempt whose records hold the incident's step, so
that a reader can tell a finding of a rolled-back attempt from the one written again at the same step. Readers of the
evidence leave it out, as they leave out `sentence` and `proven`."""

from __future__ import annotations

import pytest

from tensorquill import evidence_common
from tensorquill import evidence_status as ev_status
from tensorquill import judge as jd

from _judge_harness import JUDGE_REVISION
from test_incident_batches import BAD, row
from test_whole_norms_judge import OBJECT, REPORTS, Store

ROLLED = 12480
FIRST, SECOND = 101, 202


def _rows(first_bad: int | None, second_bad: int | None) -> list[dict]:
    """Attempt FIRST writes steps 12,478 to 12,482; attempt SECOND resumes at 12,480 and writes it to 12,483. A NaN loss
    is planted at the step each names."""
    first = [row(step, attempt=FIRST, run_id="r", **(BAD if step == first_bad else {})) for step in range(ROLLED - 2, ROLLED + 3)]
    second = [row(step, attempt=SECOND, run_id="r", **(BAD if step == second_bad else {})) for step in range(ROLLED, ROLLED + 4)]
    return first + second


def _store(tmp_path, monkeypatch, rows):
    """The hand-written store, whose parts are JSON lines: the rollback makes the judge check each part's footer, as
    it does before judging a rank again from its first part."""
    store = Store(tmp_path, monkeypatch, rows)
    monkeypatch.setattr(jd, "_read_footer", lambda part: None)
    return store


def _non_finite(report):
    [found] = [i for i in report["incidents"] if i["kind"] == "non_finite"]
    return found


def test_a_finding_written_again_after_a_rollback_names_the_attempt_that_wrote_it_again(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, _rows(ROLLED, ROLLED))
    store.restart()
    report = store.read(REPORTS[0])
    found = _non_finite(report)
    assert (found["step"], found["attempt"], found["batch"]["attempt"]) == (ROLLED, SECOND, SECOND)
    assert all(type(incident["attempt"]) is int for incident in report["incidents"]), report["incidents"]


def test_a_finding_before_the_rollback_keeps_the_attempt_that_holds_its_step(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, _rows(ROLLED - 1, None))
    store.restart()
    found = _non_finite(store.read(REPORTS[0]))
    assert (found["step"], found["attempt"]) == (ROLLED - 1, FIRST)


def test_readers_of_the_evidence_leave_the_added_attempt_out(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, _rows(ROLLED, ROLLED))
    store.restart()
    look = ev_status.read_server_report(store.file(REPORTS[0]).parent)
    assert look["state"] == "current", look
    found = _non_finite(look["report"])
    assert "attempt" not in found
    assert found["batch"]["attempt"] == SECOND


def test_an_incident_that_names_its_own_attempt_keeps_it():
    plan = {"kind": "batch_plan_mismatch", "rank": 0, "step": ROLLED, "attempt": FIRST, "category": "total_updates"}
    packed = {"kind": "packed_position_mismatch", "rank": 0, "step": ROLLED, "attempt": FIRST, "mb": 0, "train_mb": 0}
    undated = {"kind": "stalled_weights", "rank": 0, "step": None}
    early = {"kind": "stalled_weights", "rank": 0, "step": ROLLED - 10}
    made = jd._with_attempts({"incidents": [dict(plan), dict(packed), dict(undated), dict(early)]},
                             [(ROLLED - 2, FIRST), (ROLLED, SECOND)])
    assert made["incidents"] == [plan, packed, undated, early]
    assert [evidence_common._without_added_attempt(i) for i in made["incidents"]] == [plan, packed, undated, early]
    held = jd._with_attempts({"incidents": [{"kind": "stalled_weights", "rank": 0, "step": ROLLED + 1}]}, [(ROLLED - 2, FIRST), (ROLLED, SECOND)])
    assert held["incidents"][0]["attempt"] == SECOND


def test_a_report_of_an_older_mark_is_read_as_it_is_and_made_again_once(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, _rows(ROLLED, ROLLED))
    store.restart()
    right = store.read(REPORTS[0])
    older = {**right, "judge_revision": jd._JUDGE_REVISION - 2,
             "incidents": [{k: v for k, v in i.items() if k != "attempt"} for i in right["incidents"]]}
    store.write(REPORTS[0], older)
    look = ev_status.read_server_report(store.file(REPORTS[0]).parent)
    assert look["state"] == "current" and "attempt" not in _non_finite(look["report"])
    sent, reads = store.restart()
    assert (sent, sorted(set(reads))) == ([REPORTS[0], OBJECT], store.parts)
    assert store.read(REPORTS[0]) == right
    assert store.restart() == ([], [])


@pytest.mark.parametrize("mark", [1, 2, 3, 4], ids=["complete report before the attempt", "report without batches before it",
                                                    "complete report before the guidance",
                                                    "report without batches before the guidance"])
def test_reports_stored_before_the_attempt_was_named_are_made_again_once(tmp_path, monkeypatch, mark):
    """The marks as stored before, written out: 1 on a rank report and on the cross-rank object, 2 on a rank report left
    without its batches, both before the attempt was named; 3 and 4 the same with the attempt, before the guidance was
    stored, 3 also on the cross-rank object. The current mark is `JUDGE_REVISION`."""
    store = _store(tmp_path, monkeypatch, _rows(ROLLED, ROLLED))
    store.restart()
    right, whole = store.read(REPORTS[0]), store.read(OBJECT)
    assert right["judge_revision"] == JUDGE_REVISION and whole["replica"]["made_with"]["judge_revision"] == JUDGE_REVISION
    drop = ({"attempt"} if mark < 3 else set()) | ({"batch"} if mark in (2, 4) else set()) | {"guidance"}
    store.write(REPORTS[0], {**right, "judge_revision": mark,
                             "incidents": [{k: v for k, v in i.items() if k not in drop} for i in right["incidents"]]})
    older = jd._without_guidance(whole)
    store.write(OBJECT, {**older, "replica": {**older["replica"], "made_with": {**older["replica"]["made_with"],
                                                                               "judge_revision": 1 if mark < 3 else 3}}})
    sent, reads = store.restart()
    assert (sent, sorted(set(reads))) == ([REPORTS[0], OBJECT], store.parts)
    assert (store.read(REPORTS[0]), store.read(OBJECT)) == (right, whole)
    assert store.restart() == ([], [])


def test_a_cross_rank_object_stored_before_the_guidance_is_made_again_once(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, _rows(ROLLED, ROLLED))
    store.restart()
    whole = store.read(OBJECT)
    older = jd._without_guidance(whole)
    store.write(OBJECT, {**older, "replica": {**older["replica"], "made_with": {**older["replica"]["made_with"], "judge_revision": 3}}})
    sent, reads = store.restart()
    assert (sent, sorted(set(reads))) == ([OBJECT], store.parts)
    assert store.read(OBJECT) == whole
    assert store.restart() == ([], [])


def test_a_cross_rank_object_stored_before_the_attempt_was_named_is_made_again_once(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, _rows(ROLLED, ROLLED))
    store.restart()
    whole = store.read(OBJECT)
    store.write(OBJECT, {**whole, "replica": {**whole["replica"], "made_with": {**whole["replica"]["made_with"], "judge_revision": 1}}})
    sent, reads = store.restart()
    assert (sent, sorted(set(reads))) == ([OBJECT], store.parts)
    assert store.read(OBJECT) == whole
    assert store.restart() == ([], [])
