"""The attempt that each rank incident of a judge's report names: the attempt whose records hold the incident's step, so
that a reader can tell a finding of a rolled-back attempt from the one written again at the same step. Readers of the
evidence leave it out, as they leave out `sentence` and `proven`."""

from __future__ import annotations

import json

import pytest

import tensorquill as tq
from tensorquill import evidence_common
from tensorquill import evidence_rank as ev_rank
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


class _Judged:
    """A rank's judge as `Judge.report` asks it: the evidence of a guidance case and the first step of each attempt."""

    def __init__(self, evidence, starts):
        self._made, self._attempt_steps, self.count = evidence, list(starts), 10

    def evidence(self):
        return self._made

    def moe_flagged(self):
        return {"samples": 0, "last_step": None}


def _stored_guidance(tmp_path, kind, starts, also_at=None):
    """The report `Judge.report` makes of a guidance case's one-rank evidence holding one `kind` incident after step 4
    (and, with `also_at`, the same finding at that step), with the attempts starting at `starts`: each such incident's
    attempt and stored guidance."""
    import copy

    import _guidance_cases as cases

    evidence = cases.COMPLETE[kind]()
    if also_at is not None:
        [hit] = [i for i in evidence["incidents"] if i["kind"] == kind]
        evidence["incidents"].append({**copy.deepcopy(hit), "step": also_at})
    state = jd._Rank()
    state.judge, state.read = _Judged(evidence, starts), {"attempt=1/part-00000000-00000009.parquet"}
    made = jd.Judge(tmp_path, "127.0.0.1:1", "token", log=lambda line: None).report(tmp_path, state)
    return [(i.get("attempt"), i.get("guidance")) for i in made["incidents"] if i["kind"] == kind], evidence


def _readers(evidence, starts, kind):
    """What the guidance reader gives for each `kind` incident as a report carries it: with the attempt it names."""
    from tensorquill import evidence_guidance as guide
    from tensorquill import manifest

    dated = jd._with_attempts({**evidence, "incidents": [dict(i) for i in evidence["incidents"]]}, starts)
    found = guide._read_guidance(dated, sanitize=manifest.sanitize_text, freshness="static_snapshot", tolerant=True)
    return [made for incident, made in zip(dated["incidents"], found) if incident["kind"] == kind]


@pytest.mark.parametrize("kind", ["loss_scale_trouble"])
def test_the_stored_guidance_names_the_attempt_its_report_gives_the_incident(tmp_path, kind):
    """In a first attempt, and after a restart beside the earlier attempt's finding, the guidance stored with an
    incident whose report names its attempt is scoped to that attempt and does not say the incident names none."""
    from tensorquill import evidence_guidance_common as common

    for starts, also_at, attempts in (([(0, 1)], None, [1]), ([(0, 1), (4, 2)], 3, [2, 1])):
        found, evidence = _stored_guidance(tmp_path, kind, starts, also_at)
        assert [attempt for attempt, _ in found] == attempts
        assert [guidance for _, guidance in found] == _readers(evidence, starts, kind)
        for attempt, guidance in found:
            assert (guidance["location"]["attempt"], guidance["location"]["attempt_known"]) == (attempt, True)
            assert common._NO_ATTEMPT not in json.dumps(guidance)


@pytest.mark.parametrize("kind", ["loss_scale_trouble"])
def test_an_incident_its_report_gives_no_attempt_keeps_the_no_attempt_sentence(tmp_path, kind):
    """A step before the first start judged leaves the incident without an attempt: its guidance says so, and is true."""
    from tensorquill import evidence_guidance_common as common

    [(attempt, guidance)], _ = _stored_guidance(tmp_path, kind, [(10**9, 1)])
    assert attempt is None and (guidance["location"]["attempt"], guidance["location"]["attempt_known"]) == (None, False)
    assert common._NO_ATTEMPT in guidance["coverage_limits"]["scope_limit"]


def test_a_finding_across_ranks_keeps_its_scope_limit_whatever_attempt_its_incident_names():
    """The no-attempt sentence is left out only where the location names one rank's attempt: a finding across ranks
    names none, so its words stay as its form gives them."""
    from tensorquill import evidence_guidance_common as common
    from tensorquill import manifest

    limit = "One limit. " + common._NO_ATTEMPT
    across = common._Look({"kind": "replica_drift", "ranks": [0, 1], "attempt": 3, "step": 5}, {}, manifest.sanitize_text,
                          rank=None, ranks=[0, 1], freshness="static_snapshot")
    one = common._Look({"kind": "repeated_steps", "attempt": 3, "step": 5}, {}, manifest.sanitize_text,
                       rank=0, ranks=[0], freshness="static_snapshot")
    none = common._Look({"kind": "repeated_steps", "step": 5}, {}, manifest.sanitize_text,
                        rank=0, ranks=[0], freshness="static_snapshot")
    assert common._attempt_scoped(across, limit) == limit and common._attempt_scoped(none, limit) == limit
    assert common._attempt_scoped(one, limit) == "One limit."


A, B, C = 1766000000101, 1766000000202, 1766000000303
TWICE = [0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9]


def _written(attempt, steps, **fields):
    """Rows of `attempt` at `steps`, in that order."""
    return [row(step, attempt=attempt, run_id="r", **fields) for step in steps]


# Each setup: the rows, and the step and attempt the incident names: the attempt that first wrote that step again.
REPEAT_SETUPS = {
    "a second attempt resumes below the repeat": (lambda: _written(A, TWICE) + _written(B, range(5, 10)), 7, A),
    "a second attempt restarts from 0": (lambda: _written(A, TWICE) + _written(B, range(10)), 0, B),
    "a third attempt rolls the repeat back": (
        lambda: _written(A, TWICE) + _written(B, range(9, 13)) + _written(C, range(5, 13)), 7, A),
    "the repeat is below the rollback": (lambda: _written(A, TWICE) + _written(B, range(8, 10)), 7, A),
    "the repeat is in an attempt a later one rolls back whole": (
        lambda: _written(A, range(7)) + _written(B, [7, 7, 8, 9]) + _written(C, range(5, 10)), 7, B),
}


def _repeat(incidents):
    [found] = [i for i in incidents if i["kind"] == "repeated_steps"]
    return found


def _texts(value):
    """Every string in `value`, nested."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    if isinstance(value, list):
        return [text for item in value for text in _texts(item)]
    return []


@pytest.mark.parametrize("setup", list(REPEAT_SETUPS))
def test_a_repeated_step_names_the_attempt_that_first_wrote_it_again(tmp_path, monkeypatch, setup):
    """The rule reads the rows of every attempt, so the attempt that holds a repeated step after the rollbacks need not
    be the one that wrote it again: the incident names the one that did, in the judge's report, its stored guidance,
    the report read back and `build_evidence`."""
    from tensorquill import evidence_guidance_common as common

    make, step, wrote = REPEAT_SETUPS[setup]
    store = _store(tmp_path, monkeypatch, make())
    store.restart()
    found = _repeat(store.read(REPORTS[0])["incidents"])
    assert (found["step"], found["attempt"]) == (step, wrote)
    assert (found["guidance"]["location"]["attempt"], found["guidance"]["location"]["attempt_known"]) == (wrote, True)
    assert common._NO_ATTEMPT not in json.dumps(found["guidance"])
    look = ev_status.read_server_report(store.file(REPORTS[0]).parent)
    assert _repeat(look["report"]["incidents"])["attempt"] == wrote
    built = _repeat(tq.build_evidence(make())["incidents"])
    assert (built["step"], built["attempt"]) == (step, wrote)


@pytest.mark.parametrize("setup", list(REPEAT_SETUPS))
def test_a_repeated_step_s_attempt_does_not_depend_on_how_the_rows_are_fed(setup):
    """`evidence()` equals `build_evidence` with the rows fed in chunks of 1, 2 and 3, and in two chunks split at the
    row that first wrote the incident's step again."""
    make, step, _ = REPEAT_SETUPS[setup]
    rows = make()
    whole = tq.build_evidence([dict(r) for r in rows])["incidents"]
    again = [i for i, r in enumerate(rows) if r["step"] == step][1]
    for cuts in ([*range(0, len(rows), 1)], [*range(0, len(rows), 2)], [*range(0, len(rows), 3)], [0, again]):
        spans = list(zip(cuts, [*cuts[1:], len(rows)]))
        judge = ev_rank.RankJudge(rank=0)
        assert judge.feed_all(lambda: ([dict(r) for r in rows[a:b]] for a, b in spans)) == "ok"
        assert judge.evidence()["incidents"] == whole, cuts


def test_one_incident_over_repeats_by_two_attempts_names_the_first_writer_of_its_own_step(tmp_path, monkeypatch):
    """Attempt A writes step 3 twice; attempt B starts the numbering again at 0, so steps 0 to 4 repeat, step 3 by both.
    The incident's step is 0, which B wrote again first, and no sentence of the report gives B to another step."""
    store = _store(tmp_path, monkeypatch, _written(A, [0, 1, 2, 3, 3, 4]) + _written(B, range(5)))
    store.restart()
    found = _repeat(store.read(REPORTS[0])["incidents"])
    assert (found["step"], found["attempt"], found["steps"]) == (0, B, [0, 1, 2, 3, 4])
    assert not [text for text in [found["sentence"], *_texts(found["guidance"])] if str(B) in text]


def test_the_first_writer_is_taken_in_the_order_the_rows_were_written():
    """A writes steps 0 to 4, B starts the numbering again at 0, and a late row of A writes step 0 a second time: both
    wrote step 0 again, B's row first. The order the rows were written decides, never a clock: B, though A's rows
    came first and its late row carries the larger time."""
    rows = _written(A, range(5)) + _written(B, range(5)) + [row(0, attempt=A, run_id="r", ts=10**6)]
    found = _repeat(tq.build_evidence(rows)["incidents"])
    assert (found["step"], found["attempt"]) == (0, B)


# Each order of attempts: the rows, written in that order, and the step and attempt the incident names.
ORDERS = {
    "a second attempt restarts from 0": ([(A, range(10)), (B, range(10))], 0, B),
    "a second attempt resumes below a step written twice": (
        [(A, [*range(10), 9, 10, 11, 12]), (B, range(6, 15))], 9, A),
    "a third attempt rolls the step written twice back": (
        [(A, [*range(10), 9, 10, 11, 12]), (B, range(11, 16)), (C, range(4, 17))], 9, A),
    "a step written twice in an attempt a later one rolls back whole": (
        [(A, range(6)), (B, [6, 7, 7, 8]), (C, range(4, 11))], 7, B),
    "a step written twice in the only attempt": ([(A, [0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9])], 3, A),
    "a late row of the first attempt at a step the second started again at": (
        [(A, range(5)), (B, range(5)), (A, [0])], 0, B),
    "a late row of the first attempt below where it started": ([(A, range(5, 10)), (B, [2, 3]), (A, [2])], 2, B),
    "a resume, then a restart": ([(A, range(10)), (B, range(5, 10)), (C, range(10))], 0, C),
    "a resume whose own steps go back below the first attempt's": (
        [(A, range(3, 10)), (B, [5, 6, 7, 8, 9, 1])], 5, B),
    "a step written twice before a restart": ([(A, [0, 0, 1, 2, 3, 4]), (B, range(5))], 0, A),
    "a resume above the first step, then one that writes its first step twice": (
        [(A, range(10)), (B, range(5, 10)), (C, [7, 7, 8])], 7, C),
    "the second attempt's rows on both sides of the first attempt's second row of its step": (
        [(A, range(5)), (B, [0, 1]), (A, [0]), (B, [2, 3, 4])], 0, B),
    "an attempt that rolls back twice within itself": ([(A, [*range(10), *range(6, 10), *range(2, 10)])], 2, A),
}


@pytest.mark.parametrize("order", list(ORDERS))
def test_each_order_of_attempts_names_the_attempt_the_rule_places_first(order):
    """An attempt that wrote the incident's step twice is placed by its second row of it; one that started the
    numbering again and holds the step, which an attempt before it holds too, by its own first row; the first placed is
    named. An attempt that resumed above the first attempt's first step is never placed by its first row. Rows of two
    attempts that lie between each other, as two writers on one file give, are taken in the order written. `evidence()`
    with the rows fed one at a time equals `build_evidence`."""
    segments, step, wrote = ORDERS[order]
    rows = [r for attempt, steps in segments for r in _written(attempt, steps)]
    found = _repeat(tq.build_evidence([dict(r) for r in rows])["incidents"])
    assert (found["step"], found["attempt"]) == (step, wrote)
    judge = ev_rank.RankJudge(rank=0)
    assert judge.feed_all(lambda: ([dict(r)] for r in rows)) == "ok"
    assert _repeat(judge.evidence()["incidents"]) == found


def test_the_rule_keeps_no_place_for_each_row_it_reads():
    """Beside how often each step was written and each attempt's steps, the rule keeps at most one entry of a kind for
    each rank and attempt (its first row's place, and the step and place of the second row of the lowest step it wrote
    twice), however many rows each attempt writes: 30 attempts, each resuming 50 steps back and writing its first step
    twice, keep no more."""
    from tensorquill import evidence_steps as ev_steps

    rows = [r for n in range(30) for r in _written(A + n, [n * 50, *range(n * 50, n * 50 + 100)])]
    rule = ev_steps._RepeatedSteps().feed(rows)
    beside = {name: len(getattr(rule, name)) for name in rule.__slots__
              if name not in ("seen", "attempts") and isinstance(getattr(rule, name), dict)}
    assert beside and max(beside.values()) <= 30, beside
    assert rule.result()["attempt"] == A


def test_a_rank_with_one_attempt_names_it_and_a_row_without_an_attempt_is_attempt_0():
    """The usual run: one attempt, a step written twice, names that attempt. Records without `attempt` are attempt 0,
    as every reader numbers them: the incident names 0, read from the records and not guessed."""
    assert _repeat(tq.build_evidence(_written(A, TWICE))["incidents"])["attempt"] == A
    plain = [{k: v for k, v in r.items() if k != "attempt"} for r in _written(A, TWICE)]
    found = _repeat(tq.build_evidence(plain)["incidents"])
    assert (found["step"], found["attempt"]) == (7, 0)


def _records_file(folder, rows):
    """`rows` as a run's records file of rank 0, named by their run."""
    folder.mkdir()
    path = folder / f"{rows[0]['run_id']}.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_watch_and_the_mcp_replies_give_the_repeated_step_s_attempt(tmp_path):
    """The watcher writes the evidence of a records file and the MCP replies read it: both give the attempt the rule
    names, here the one a later attempt resumed below."""
    from tensorquill import mcp_server as mcp
    from tensorquill.evidence_watch import watch

    make, step, wrote = REPEAT_SETUPS["a second attempt resumes below the repeat"]
    path = _records_file(tmp_path / "run", make())
    out = watch(path, tmp_path / "watched.json", polls=1, interval=0.01)
    assert _repeat(json.loads(out.read_text(encoding="utf-8"))["incidents"])["attempt"] == wrote
    source = mcp.Source(path)
    [item] = [i for i in mcp.list_incidents(source, {})["incidents"] if i["kind"] == "repeated_steps"]
    assert mcp.get_incident(source, {"id": item["id"]})["incident"]["attempt"] == wrote


def test_run_comparison_takes_repeated_steps_in_differently_numbered_attempts_as_one_finding(tmp_path):
    """Run comparison matches two runs' findings by what they name, never by the attempt: a step written twice in each
    run, in attempts numbered differently, is one entry found in both runs."""
    from tensorquill.compare import compare_runs

    first = _records_file(tmp_path / "one", _written(A, TWICE))
    second = _records_file(tmp_path / "two", [dict(r, run_id="s") for r in _written(B, TWICE)])
    entries = [e for e in compare_runs(first, second)["incidents"]["entries"] if e["kind"] == "repeated_steps"]
    assert [len(e["in"]) for e in entries] == [2]


RESUME_KINDS = ("resume_lr_change", "resume_data_mismatch", "resume_incomplete", "resume_config_mismatch")


def _loaded(kind):
    """Ten steps of attempt 1 whose record of step 7 carries a checkpoint load that raises `kind` there: the shared
    guidance cases of a load inside an attempt, and for `resume_config_mismatch` a load whose saved learning rate
    differs from the current one."""
    import _guidance_data_cases as cases

    if kind == "resume_config_mismatch":
        held = cases.config(cases.SAVED, cases.CURRENT, "model", "optimizer", "rng", "data")
        return cases.inside_records(held["checkpoint"]["load"])
    return cases.INSIDE[kind]()


def _again(rows, attempt, low):
    """Attempt `attempt` writes `rows` again from step `low` on, without the load."""
    return [{**{k: v for k, v in r.items() if k != "checkpoint"}, "attempt": attempt} for r in rows if r["step"] >= low]


# Each setup: the rows around attempt 1's load at step 7, and the attempt that wrote the load's record.
LOAD_SETUPS = {
    "a second attempt resumes below the load": (lambda rows: rows + _again(rows, 2, 5), 1),
    "a second attempt restarts from 0": (lambda rows: rows + _again(rows, 2, 0), 1),
    "a third attempt rolls the load back": (lambda rows: rows + _again(rows, 2, 9) + _again(rows, 3, 5), 1),
    "the load is below the rollback": (lambda rows: rows + _again(rows, 2, 8), 1),
    "the load resumes an attempt a later one rolls back whole": (
        lambda rows: [r for r in rows if r["step"] < 7] + [{**r, "attempt": 2} for r in rows if r["step"] >= 7]
        + _again(rows, 3, 5), 2),
}


@pytest.mark.parametrize("setup", list(LOAD_SETUPS))
@pytest.mark.parametrize("kind", RESUME_KINDS)
def test_a_resume_incident_names_the_attempt_its_own_change_names(tmp_path, monkeypatch, kind, setup):
    """The resume rules read the rows of every attempt, so a load in a stretch a later attempt rolled back keeps its
    incident at the load's step, which the later attempt holds: the report names the attempt that wrote the load's
    record, as the incident's change at its step does, and its stored guidance is scoped to that attempt."""
    make, wrote = LOAD_SETUPS[setup]
    store = _store(tmp_path, monkeypatch, make(_loaded(kind)))
    store.restart()
    [found] = [i for i in store.read(REPORTS[0])["incidents"] if i["kind"] == kind]
    named = next(c for c in found["changes"] if c["step"] == found["step"])
    assert (found["step"], named["attempt"], found["attempt"]) == (7, wrote, wrote)
    assert found["guidance"]["location"]["attempt"] == wrote


def test_the_change_at_the_incident_s_step_names_its_attempt_and_the_first_of_two_there():
    """The attempt is read from the incident's own change at its step, the first there as the incident lists them; a
    change there that names none, and an incident whose changes stand elsewhere, are placed by the step."""
    starts = [(0, FIRST), (5, SECOND)]
    listed = {"kind": "resume_incomplete", "rank": 0, "step": 7, "resumes": 3,
              "changes": [{"step": 3, "attempt": 7}, {"step": 7, "attempt": FIRST}, {"step": 7, "attempt": SECOND}]}
    unnamed = {"kind": "resume_incomplete", "rank": 0, "step": 7, "changes": [{"step": 7, "rank": 0}]}
    elsewhere = {"kind": "resume_lr_change", "rank": 0, "step": 7, "changes": [{"step": 3, "attempt": FIRST}]}
    made = jd._with_attempts({"incidents": [dict(listed), dict(unnamed), dict(elsewhere)]}, starts)
    assert [i["attempt"] for i in made["incidents"]] == [FIRST, SECOND, SECOND]
    assert made["incidents"][0]["changes"] == listed["changes"]
