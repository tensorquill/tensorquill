"""The batch plan rule on record sets written by hand: every state it can end in, however the records are fed, and the
readers of one records file once its run ends."""
import copy
import json
import random
from pathlib import Path

import pytest

import tensorquill as tq
from _guidance_data_cases import total_records
from tensorquill import _batch_plan as bp
from tensorquill import evidence_batch as eb
from tensorquill import evidence_rank, mcp_source
from tensorquill.compare import _looked, open_run
from tensorquill.evidence_watch import watch
from tensorquill.flight_rows import COLUMNS_NOT_READ, ColumnsNotRead
from tensorquill.sink import END_MARKER, end_marker_path

KIND = eb.KIND
FLUSH, DROP, CARRY = ({"microbatches": 2, "tail": tail} for tail in ("flush", "drop", "carry"))
A, B, C = "loader:1", "loader:2", "loader:3"
CLEAN = {"state": "closed", "outcome": "closed"}


def note(key=A, n=2, rows=8, end=False, **units):
    return {"pass": key, "n": n, "rows": rows, "examples": units.get("examples"), "indices": rows,
            **({"end": True} if end else {})}


def rows(plan, *updates, attempt=7, completed=0, start=None, world=1, rank=0, first=True, **fields):
    """One attempt's records: an update is its groups, or `(groups, more fields)`."""
    kept = bp.checked_plan(plan)
    start = completed if start is None else start
    made = []
    for at, update in enumerate(updates):
        groups, more = update if isinstance(update, tuple) else (update, {})
        more = dict(more)
        units = {"plan": bp.digest(kept), "groups": groups, **({"ended": more.pop("ended")} if "ended" in more else {})}
        step = more.pop("step", start + at)
        record = {"step": step, "rank": rank, "attempt": attempt, "run_id": "r", "ts": 100.0 + attempt + at,
                  "batch_units": units, **({"microbatches": sum(g["n"] for g in groups)} if groups else {})}
        if at == 0 and first:
            record["batch_plan"] = {"v": 1, "digest": bp.digest(kept), "plan": kept, "world_size": world,
                                    "completed": completed}
        made.append({**record, **fields, **more})
    return made


def judged(records, end=None):
    return eb.BatchPlan().feed(records).result(end)


def states(found):
    return {category: state for category, state in found["categories"].items() if state != "not_declared"}


def hits(found):
    return [(i["category"], i["step"], i["planned"], i["observed"]) for i in found["incidents"]]


def gaps(found):
    return {(g["category"], g["check"]) for g in found["not_checked"]}


def closed(records, **fields):
    return {**CLEAN, "attempt": records[-1]["attempt"], "last_step": records[-1]["step"], **fields}


# --- groups ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("updates", [
    ([note()], [note()], [note(n=1, rows=2, end=True)], [note(B)]),
    ([note()], [note(n=1)], ([note(B)], {"ended": [A]})),
], ids=["known-at-the-step", "known-after-it"])
def test_a_flushed_tail_is_legitimate_only_where_its_pass_ended(updates):
    found = judged(rows(FLUSH, *updates))
    assert states(found) == {"grouping": "matched", "plan_inconsistent": "matched"}
    assert found["block"]["tails"] == {"legitimate": 1, "unresolved": 0}


def test_a_short_update_whose_pass_goes_on_is_a_mismatch_at_its_own_step():
    found = judged(rows(FLUSH, [note()], [note(n=1)], [note()], [note(n=1, end=True)]))
    assert hits(found) == [("grouping", 1, 2, 1)] and not found["not_checked"]


def test_a_pass_that_goes_on_after_it_was_said_to_have_ended_is_a_mismatch():
    found = judged(rows(FLUSH, [note(n=1, end=True)], [note()]))
    assert hits(found) == [("grouping", 0, 2, 1)] and found["block"]["tails"]["legitimate"] == 0


def test_a_loop_that_leaves_a_pass_early_stays_unresolved():
    found = judged(rows(FLUSH, [note(n=1)], [note(B)]))
    assert not found["incidents"] and gaps(found) == {("grouping", eb.PASS_UNKNOWN)}
    assert found["not_checked"][0]["step"] == 0


@pytest.mark.parametrize("end, state", [(None, "pending"), ("closed", "unavailable"), ("raised", "unavailable")])
def test_no_end_of_the_run_makes_an_open_tail_legitimate(end, state):
    records = rows(FLUSH, [note()], [note(n=1)])
    found = judged(records, end and closed(records, outcome=end))
    assert found["categories"]["grouping"] == state and not found["incidents"]
    assert (found["records"] >= found["records_needed"]) is (state != "pending")


def test_a_short_tail_of_no_known_pass_is_settled_by_nothing():
    records = rows(FLUSH, [note(None)], [note(None, n=1)], [note(None)])
    assert gaps(judged(records)) == {("grouping", eb.PASS_UNKNOWN)}


@pytest.mark.parametrize("plan, groups, hit", [
    (FLUSH, [note(n=3)], (2, 3)), (FLUSH, [note(n=1, end=True), note(B, n=1)], (2, 2)),
    (DROP, [note(n=1)], (2, 1)), (DROP, [note(n=1, end=True), note(B, n=1)], (2, 1)),
    (DROP, [note(n=2, end=True), note(B)], (2, 2)), (CARRY, [note(n=1)], (2, 1)), (CARRY, [note(n=3)], (2, 3)),
    ({"microbatches": 1}, [note(n=2)], (1, 2)),
])
def test_a_group_the_policy_never_permits_is_a_mismatch_at_once(plan, groups, hit):
    assert hits(judged(rows(plan, groups))) == [("grouping", 0, *hit)]


@pytest.mark.parametrize("plan, groups", [
    (DROP, [note(n=1, end=True), note(B)]), (CARRY, [note(n=1, end=True), note(B, n=1)]), (CARRY, [note(n=1), note(B, n=1)]),
])
def test_what_drop_and_carry_permit(plan, groups):
    found = judged(rows(plan, [note()], groups))
    assert states(found)["grouping"] == "matched" and not found["incidents"] and not found["not_checked"]


@pytest.mark.parametrize("plan, groups", [
    (DROP, [note(n=1), note(B)]), (DROP, [note(None, n=3)]), (FLUSH, [note(n=1), note(B, n=1)]),
])
def test_a_leftover_of_a_pass_not_known_to_have_ended_is_not_judged(plan, groups):
    found = judged(rows(plan, groups))
    assert gaps(found) == {("grouping", eb.PASS_UNKNOWN)} and not found["incidents"]


def test_an_update_with_no_microbatch_is_a_mismatch_once_notes_were_seen():
    assert hits(judged(rows(FLUSH, [note()], [], [note()]))) == [("grouping", 1, 2, 0)]
    first = judged(rows(FLUSH, [], [note()]))
    assert not first["incidents"] and gaps(first) == {("grouping", eb.COUNT_UNKNOWN)}


def test_counts_that_disagree_are_compared_in_neither_category():
    found = judged(rows({**FLUSH, "rows": 8}, ([note(n=3)], {"microbatches": 2, "microbatches_noted": 3})))
    assert not found["incidents"]
    assert gaps(found) == {("grouping", eb.COUNTS_DISAGREE), ("units", eb.COUNTS_DISAGREE)}


# --- units -----------------------------------------------------------------------------------------


def test_each_category_keeps_its_own_result():
    """A hit in one category stands beside a gap in another, and neither hides the other."""
    found = judged(rows({**FLUSH, "rows": 8, "examples": 20}, [note(rows=6)], [note(rows=6)], [note(n=1, rows=None)],
                        [note(B, rows=8, examples=20)]))
    assert hits(found) == [("units", 0, 8, 6)]
    assert gaps(found) == {("units", eb.UNITS_UNKNOWN), ("grouping", eb.PASS_UNKNOWN)}
    [units] = [g for g in found["not_checked"] if g["category"] == "units"]
    assert units["units"] == ["rows", "examples"] and "rows and examples" in units["reason"] and units["records"] == 3


@pytest.mark.parametrize("groups, hit", [([note(rows=9)], (8, 9)), ([], (8, 0))])
def test_units_over_or_none(groups, hit):
    assert hits(judged(rows({"rows": 8}, [note()], groups))) == [("units", 1, *hit)]


def test_a_smaller_last_batch_is_legitimate_at_the_end_of_its_pass_alone():
    assert states(judged(rows({"rows": 8}, [note(rows=6, end=True)], [note(B)])))["units"] == "matched"
    assert hits(judged(rows({"rows": 8}, [note(rows=6)], [note()]))) == [("units", 0, 8, 6)]
    assert states(judged(rows({"rows": 8, **DROP}, [note(n=1, rows=None, end=True), note(B)])))["units"] == "matched"


def test_a_job_wide_plan_waits_for_the_other_ranks():
    found = judged(rows({"rows": 16, "scope": "job"}, [note()], world=2))
    assert found["pending"] == ["units"] and found["block"]["categories"]["units"]["waits_for"] == eb.RANKS_MISSING
    assert hits(judged(rows({"rows": 16, "scope": "job"}, [note()], [note()], world=1))) == [("units", 0, 16, 8)]


# --- totals ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("end, state, code", [
    ({}, "mismatch", None), ({"outcome": "raised"}, "unavailable", eb.INCOMPLETE),
    ({"state": "capture_stopped"}, "unavailable", eb.INCOMPLETE), ({"attempt": 8}, "unavailable", eb.INCOMPLETE),
    ({"last_step": 5}, "unavailable", eb.INCOMPLETE), ({"last_step": None}, "unavailable", eb.INCOMPLETE),
    ({"state": "not_closed"}, "pending", None), ({"state": "written_after_close"}, "pending", None),
])
def test_a_shortfall_is_a_mismatch_only_after_a_verified_clean_end(end, state, code):
    records = rows({"updates": 3}, [note()], [note()])
    found = judged(records, closed(records, **end))
    assert found["categories"]["total_updates"] == state
    assert hits(found) == ([("total_updates", 1, 3, 2)] if state == "mismatch" else [])
    assert gaps(found) == ({("total_updates", code)} if code else set())
    if state == "pending":
        assert found["block"]["categories"]["total_updates"]["waits_for"] == eb.INCOMPLETE
        assert (found["records"], found["records_needed"]) == (2, 3)


def test_restored_progress_counts_once():
    first = rows({"updates": 7}, *[[note()]] * 5)
    again = rows({"updates": 7}, *[[note()]] * 4, attempt=8, completed=3)
    whole = tq.build_evidence([*first, *again])["batch_plan"]
    assert whole["updates"]["attempted"] == 7 and whole["updates"]["before_session"] == 3
    assert whole["updates"]["recorded"] == 7 and whole["categories"]["total_updates"]["state"] == "matched"
    alone = judged(again, closed(again))["block"]["updates"]
    assert (alone["attempted"], alone["recorded"], alone["before_session"]) == (7, 4, 3)


def test_a_loop_that_counts_from_one_is_not_a_hole():
    first = rows({"updates": 5}, [note()], [note()], start=1)
    second = rows({"updates": 5}, *[[note()]] * 3, attempt=8, completed=2, start=3)
    assert states(judged([*first, *second], closed(second))) == {"total_updates": "matched", "plan_inconsistent": "matched"}


@pytest.mark.parametrize("records", [
    [*rows({"updates": 9}, [note()], [note()]), *rows({"updates": 9}, [note()], attempt=8, completed=5)],
    rows({"updates": 9}, [note()], ([note()], {"step": 4})), rows({"updates": 9}, [note()], completed=0, start=500),
    [*rows({"updates": 9}, [note()], [note()]), *rows({"updates": 9}, [note()], attempt=8, completed=2, start=3)],
], ids=["between-attempts", "inside-an-attempt", "a-start-not-stated", "one-lost-at-the-resume"])
def test_updates_the_records_do_not_hold_are_named(records):
    found = judged(records, closed(records))
    assert not found["incidents"] and gaps(found) == {("total_updates", eb.STEPS_MISSING)}


def test_more_than_planned_and_a_plan_already_passed():
    assert hits(judged(rows({"updates": 1}, [note()], [note()]))) == [("total_updates", 1, 1, 2)]
    past = judged(rows({"updates": 3}, [note()], completed=5))
    assert ("plan_inconsistent", 5, 3, 5) in hits(past)


def test_outcomes_stay_apart_and_applied_is_never_assumed():
    records = rows({"updates": 6}, [note()], ([note()], {"step_skipped": False}), ([note()], {"step_skipped": True}),
                   ([note()], {"step_skipped": True, "step_skipped_part": {"skipped": 1, "of": 2}}),
                   ([note()], {"step_skipped": True, "step_skipped_not_read": "why"}),
                   ([note()], {"step_skipped": True, "step_skipped_part": {"skipped": 2, "of": 2}}))
    updates = judged(records)["block"]["updates"]
    assert {k: updates[k] for k in eb.OUTCOMES} == {"applied": 1, "skipped": 2, "partly_skipped": 1, "unknown": 2}
    assert updates["attempted"] == updates["planned"] == 6


def test_tokens_are_totalled_only_where_every_note_was_training():
    data = {"batches": 2, "train_batches": 2, "coverage_complete": True, "input_tokens": 10, "pad_tokens": 3, "loss_tokens": 5}
    records = rows(FLUSH, ([note()], {"data": data}), ([note()], {"data": {**data, "batches": 3}}),
                   ([note()], {"data": {**data, "coverage_complete": False}}), [note()])
    assert judged(records)["block"]["observed"]["tokens"] == {
        "input": 10, "padding": 3, "supervised": 5, "updates_counted": 1, "updates_not_counted": 3}


# --- the stored plan -------------------------------------------------------------------------------


def test_a_plan_lost_in_one_attempt_is_not_asked_of_the_next_one_s_total():
    lost = rows({"updates": 9}, [note()], first=False)
    found = judged([*lost, *rows({"updates": 2}, [note()], attempt=8, completed=1)])
    assert found["categories"] == {"grouping": "unavailable", "units": "unavailable", "total_updates": "matched",
                                   "plan_inconsistent": "unavailable"}
    changed = rows({"updates": 2}, [note()], [note()])
    changed[1]["batch_units"]["plan"] = "0" * 8
    assert judged(changed)["categories"]["total_updates"] == "unavailable"


def test_a_hole_is_not_forgotten_at_a_resume():
    holed = rows({"updates": 9}, [note()], ([note()], {"step": 4}))
    again = rows({"updates": 6}, [note()], attempt=8, completed=5)
    assert gaps(judged([*holed, *again], closed(again))) == {("total_updates", eb.STEPS_MISSING)}


def test_units_that_waited_for_other_ranks_still_wait_after_the_scope_changed():
    first = rows({"rows": 16, "scope": "job"}, [note()], world=2)
    assert judged([*first, *rows({"rows": 8}, [note()], attempt=8, completed=1, world=2)])["pending"] == ["units"]


def test_records_whose_plan_is_gone_are_never_clear():
    lost = judged(rows({**FLUSH, "updates": 2}, [note()], [note()], first=False))
    assert set(lost["categories"].values()) == {"unavailable"} and {g["check"] for g in lost["not_checked"]} == {eb.MISSING}
    whole = tq.build_evidence(rows(FLUSH, [note()], first=False))
    assert whole["kind_checks"][KIND]["value"] == "unavailable" and whole["run_state"]["state"] == "degraded"


def test_a_plan_changed_between_attempts_is_shown_and_each_attempt_judged_by_its_own():
    second = rows({"microbatches": 1}, [note(n=1)], [note(n=1)], attempt=8, completed=1)
    found = judged([*rows(FLUSH, [note()]), *second])
    assert not found["incidents"] and not found["not_checked"]
    assert [p["plan"]["microbatches"] for p in found["block"]["plans"]] == [2, 1]


def test_an_attempt_without_a_plan_keeps_what_was_found_before_it():
    bare = [{"step": 2, "rank": 0, "attempt": 8, "run_id": "r", "ts": 1.0}]
    found = judged([*rows({**FLUSH, "updates": 9}, [note(n=3)], [note()]), *bare])
    assert hits(found) == [("grouping", 0, 2, 3)] and found["categories"]["total_updates"] == "not_declared"


def test_a_column_that_could_not_be_read_makes_the_kind_unavailable():
    records = rows({**FLUSH, "updates": 3}, [note()], [note()], [note()])
    records[1] = {"step": 1, "rank": 0, "attempt": 7, "run_id": "r", "ts": 1.0,
                  COLUMNS_NOT_READ: ColumnsNotRead({"extra_json": "broken"})}
    evidence = tq.build_evidence(records)
    assert evidence["kind_checks"][KIND]["value"] == "unavailable"
    assert evidence["batch_plan"]["updates"]["attempted"] == 3 and not evidence["incidents"]
    assert evidence["batch_plan"]["observed"]["rows"] is None
    assert evidence["batch_plan"]["observed"]["tokens"]["updates_not_counted"] == 3


JUNK = [None, 0, -1, 1.5, True, "x", [], {}, [None], {"n": 1}, float("nan"), 2**70, {"v": 1}, [{"n": -1}], b"x"]


def test_no_malformed_value_raises_or_reads_clear():
    rng = random.Random(7)
    good = rows({**FLUSH, "rows": 8, "updates": 4}, *[[note()]] * 4)
    for _ in range(600):
        records = copy.deepcopy(good)
        for record in rng.sample(records, rng.randint(1, 3)):
            where = rng.choice([record, record.get("batch_plan"), record["batch_units"], record["batch_units"]["groups"][0]])
            if where is None:
                continue
            fields = [k for k in where if k not in ("step", "rank", "attempt", "run_id", "ts")]
            where[rng.choice([*fields, "microbatches", "microbatches_noted", "data", "step_skipped_part"])] = rng.choice(JUNK)
        found = judged(records, rng.choice([None, closed(records), {}, {"state": None}]))
        json.dumps(tq.build_evidence(records)["batch_plan"], default=str)
        assert set(found["categories"].values()) <= set(eb.STATES)
        assert all(v is None or v >= 0 for k, v in found["block"]["observed"].items() if k != "tokens")
    for field in ("batch_plan", "batch_units"):
        for junk in JUNK:
            records = copy.deepcopy(good)
            records[0][field] = junk
            check = tq.build_evidence(records)["kind_checks"][KIND]
            assert check["value"] == "unavailable", (field, junk)


# --- the rank judge --------------------------------------------------------------------------------


def _run(rng):
    """A random run as it would be written: attempts that resume, plans that change, steps lost and rows made worse."""
    records, completed = [], 0
    for attempt in range(1, rng.randint(2, 4)):
        plan = rng.choice([FLUSH, DROP, CARRY, {"rows": 8}, {**FLUSH, "rows": 8, "updates": rng.randint(1, 12)},
                           {"updates": 6}, {**CARRY, "examples": 4, "scope": "job"}])
        passes, updates = 1, []
        for _ in range(rng.randint(1, 6)):
            groups = [note(f"loader:{passes}", rng.randint(1, 3), rng.choice([8, 8, 6, None]), rng.random() < 0.3)
                      for _ in range(rng.choice([1, 1, 1, 0, 2]))]
            more = {"step_skipped": rng.random() < 0.5} if rng.random() < 0.5 else {}
            if rng.random() < 0.3:
                more["ended"] = [f"loader:{passes}"]
            if rng.random() < 0.4:
                passes += 1
            updates.append((groups, more))
        made = rows(plan, *updates, attempt=attempt, completed=completed, world=rng.choice([1, 2]),
                    first=rng.random() < 0.9)
        if rng.random() < 0.2:
            made.pop(rng.randrange(len(made)))
        if made and rng.random() < 0.2:
            bad = rng.choice(made)
            for key in ("batch_plan", "batch_units", "microbatches"):
                bad.pop(key, None)
            bad[COLUMNS_NOT_READ] = ColumnsNotRead({"extra_json": "broken"})
        records += made
        completed = max(rng.randint(completed - 2, completed + len(updates)), 0)
    return records


def test_the_judge_equals_the_whole_read_on_every_prefix():
    started_over = 0
    for seed in range(150):
        rng = random.Random(seed)
        records = _run(rng)
        judge, at = evidence_rank.RankJudge(), 0
        while at < len(records):
            upto = min(at + rng.randint(1, 4), len(records))
            if judge.feed(copy.deepcopy(records[at:upto])) == "start_over":
                started_over += 1
                judge = evidence_rank.RankJudge()
                judge.feed_all(lambda: iter([copy.deepcopy(records[:upto])]))
            at = upto
            assert judge.evidence() == tq.build_evidence(copy.deepcopy(records[:upto])), seed
    assert started_over


def test_a_judge_told_of_the_end_differs_only_in_what_it_settles():
    records = rows({"updates": 3}, [note()], [note()])
    judge = evidence_rank.RankJudge()
    judge.feed(records)
    open_, over = judge.evidence(), judge._evidence(closed(records))
    assert over["batch_plan"]["categories"]["total_updates"]["state"] == "mismatch" and "run_end" not in over
    assert judge.evidence() == open_ == tq.build_evidence(records)
    changed = {"incidents", "kind_checks", "batch_plan", "run_state", "compute_at_risk"}
    assert {k: v for k, v in open_.items() if k not in changed} == {k: v for k, v in over.items() if k not in changed}


def test_a_live_shortfall_is_named_and_degrades_nothing():
    evidence = tq.build_evidence(rows({"updates": 3}, [note()], [note()]))
    check = evidence["kind_checks"][KIND]
    assert (check["value"], check["records"], check["records_needed"], check["enough_history"], check["pending"]) == (
        "checked", 2, 3, False, ["total_updates"])
    assert evidence["batch_plan"]["categories"]["total_updates"]["waits_for"] == eb.INCOMPLETE
    assert evidence["run_state"]["state"] == "healthy" and "not_checked" not in evidence
    assert _looked(evidence, KIND) == "not_enough_history"


def test_a_run_with_no_plan_has_no_trace_of_one():
    records = [{"step": s, "rank": 0, "attempt": 1, "run_id": "r", "ts": 1.0 + s, "microbatches": 2} for s in range(3)]
    evidence = tq.build_evidence(records)
    assert "batch_plan" not in evidence and evidence["kind_checks"][KIND] == {
        "value": "not_configured", "records": 0, "records_needed": 1, "enough_history": False,
        "needs": "a batch plan (batch_plan=) and the training batches noted"}


@pytest.mark.parametrize("entry, found", [
    ({"ended": CLEAN, "attempt": 7, "last_step": 1}, "clean"), ({"state": "finished", "attempt": 7, "last_step": 1}, "incomplete"),
    ({"state": "active", "attempt": 7, "last_step": 1}, None),
    ({"ended": {**CLEAN, "outcome": "raised"}, "attempt": 7, "last_step": 1}, "incomplete"),
    ({"capture_stopped": {"reason": "sink_error"}, "attempt": 7, "last_step": 1}, "incomplete"),
    ({"ended": CLEAN, "attempt": 6, "last_step": 1}, None), ({"ended": CLEAN, "attempt": 8, "last_step": 1}, "incomplete"),
    ({"ended": {"state": "without_notice"}, "attempt": 7, "last_step": 1}, "incomplete"),
])
def test_the_status_says_a_rank_ended_only_by_its_end(entry, found):
    status = {"ranks": [{"rank": 1, "ended": CLEAN}, {"rank": 0, **entry}]}
    assert eb.verified_end(eb.ended_entry(status, 0), 7, 1, attempts=(6, 7)) == found
    assert eb.ended_entry(status, 5) is None and eb.ended_entry(None, 0) is None


@pytest.mark.parametrize("rank", [None, 0])
def test_one_rank_read_beside_its_status_takes_the_end_from_it(tmp_path, rank):
    plan = bp.checked_plan({"microbatches": 1, "updates": 3})
    digest = bp.digest(plan)
    records = [{"step": s, "rank": 0, "attempt": 1, "run_id": "r", "ts": 1.0 + s, "microbatches": 1, "batch_units": {
        "plan": digest, "groups": [{"pass": 1, "n": 1, "rows": None, "examples": None, "indices": None}]}} for s in range(2)]
    records[0]["batch_plan"] = {"v": 1, "digest": digest, "plan": plan, "world_size": 1, "completed": 0}
    status = tmp_path / "watchdog.json"
    status.write_text(json.dumps({"schema_version": 1, "ranks": [
        {"rank": 0, "ended": CLEAN, "attempt": 1, "last_step": 1}]}), encoding="utf-8")
    total = tq.build_evidence(records, rank=rank, watchdog=status)["batch_plan"]["categories"]["total_updates"]
    assert total["state"] == "mismatch"


# --- the readers of a records file -----------------------------------------------------------------


def write(path, records, end=None):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if end is not None:
        mark(path, end)
    return path


def mark(path, end):
    end_marker_path(path).write_text(json.dumps({
        "marker": END_MARKER, "records_bytes": path.stat().st_size, **end}), encoding="utf-8")


def total(evidence):
    return evidence["batch_plan"]["categories"]["total_updates"]["state"]


@pytest.fixture
def short(tmp_path):
    return rows({"updates": 3}, [note()], [note()]), tmp_path / "r.rank0.jsonl"


def watched(path, polls=1, between=None):
    """The total's state in each evidence `--watch` writes, with `between` called after the first."""
    seen = []

    def update(evidence, _):
        seen.append(total(evidence))
        if between is not None and len(seen) == 1:
            between()

    watch(path, polls=polls, interval=0.01, output=path.with_name("w.json"), on_update=update)
    return seen


def test_every_reader_of_a_file_settles_the_total_when_it_closes(short):
    records, path = short
    write(path, records)
    source = mcp_source.Source(path)

    def readers():
        return {"file": total(tq.build_evidence(path)), "mcp": total(source.capture_evidence(path, 0)),
                "watch": watched(path)[0], "compare": total(open_run(path)["evidence"])}

    assert set(readers().values()) == {"pending"}
    mark(path, closed(records))
    assert set(readers().values()) == {"mismatch"}
    found = source.capture_evidence(path, 0)
    assert found["run_state"]["state"] == "unhealthy" and found["run_end"]["outcome"] == "closed"
    mark(path, closed(records, outcome="raised"))
    assert set(readers().values()) == {"unavailable"}


def test_a_watcher_writes_again_when_only_the_end_changed(short):
    records, path = short
    write(path, records)
    assert watched(path, polls=4, between=lambda: mark(path, closed(records))) == ["pending", "mismatch"]


def test_a_watcher_of_a_store_writes_again_when_the_status_says_the_rank_ended(short):
    records, path = short
    status = path.with_name("status.json")

    def said(**more):
        status.write_text(json.dumps({"schema_version": 1, "source": "tensorquill-server", "summary": "finished", "ranks": [
            {"rank": 0, "attempt": 7, "last_step": 1, **more}]}), encoding="utf-8")

    said(state="active")
    seen = []

    def update(evidence, _):
        seen.append(evidence["batch_plan"]["categories"]["total_updates"]["state"])
        said(state="finished", ended=CLEAN)

    folder = path.with_name("rank=0") / "attempt=7"
    folder.mkdir(parents=True)
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from tensorquill.flight import _row, flight_schema

    pq.write_table(pa.Table.from_pylist([_row(r) for r in records], schema=flight_schema()),
                   folder / "part-00000000-00000001.parquet")
    watch(folder.parent, polls=4, interval=0.01, output=path.with_name("w.json"), on_update=update, watchdog=status)
    assert seen == ["pending", "mismatch"]


def test_a_run_of_several_files_reads_each_rank_s_own_end(tmp_path):
    for rank in (0, 1):
        records = rows({"updates": 3}, *[[note()]] * (3 if rank else 2), rank=rank, attempt=7 + rank, world=2)
        write(tmp_path / f"r.rank{rank}.jsonl", records, closed(records))
    view = open_run("r", tmp_path)["evidence"]
    [group] = [g for g in view["incident_groups"] if g["incident"]["kind"] == KIND]
    assert group["ranks"] == [0] and group["incident"]["observed"] == 2


def listed(folder):
    [row] = tq.list_runs(folder)
    return row


def evidence_beside(path):
    evidence = tq.build_evidence(path)
    path.with_suffix(".evidence.json").write_text(json.dumps(evidence), encoding="utf-8")


@pytest.mark.parametrize("ranks", [1, 2])
def test_an_evidence_file_from_before_the_end_does_not_list_as_healthy(tmp_path, ranks):
    paths = []
    for rank in range(ranks):
        records = rows({"updates": 3}, [note()], [note()], rank=rank, world=ranks)
        records[0]["batch_units"]["launch"] = "one"
        paths.append((write(tmp_path / f"r.rank{rank}.jsonl", records), records))
        evidence_beside(paths[-1][0])
    assert listed(tmp_path)["run_state"] == "healthy"
    for path, records in paths:
        mark(path, closed(records))
    row = listed(tmp_path)
    assert row["run_state"] == "unknown" and "before the run ended" in row["evidence"]["detail"]
    for path, _ in paths:
        evidence_beside(path)
    row = listed(tmp_path)
    assert row["run_state"] == "unhealthy" and "before the run ended" not in str(row["evidence"].get("detail"))


# --- cases the reviews of Dec 23, 2026 found ----------------------------------------------------------


def again(made, *steps):
    """`made` with the rows of `steps` written again after them, as a loop that went back does."""
    return [*made, *({**row, "ts": row["ts"] + 100} for row in made if row["step"] in steps)]


def test_steps_done_again_inside_an_attempt_count_once():
    twice = again(rows({"updates": 5}, *[[note()]] * 5), 2, 3, 4)
    found = tq.build_evidence(twice)["batch_plan"]
    assert found["updates"]["attempted"] == found["updates"]["recorded"] == 5
    assert found["categories"]["total_updates"]["state"] == "matched"
    tailed = rows({"microbatches": 2, "tail": "flush"}, [note(n=2)], [note(n=1, end=True)], [note(B, n=2)])
    replayed = tq.build_evidence(again(tailed, 1, 2))
    assert replayed["batch_plan"]["categories"]["grouping"]["state"] == "matched"
    assert replayed["batch_plan"]["observed"]["microbatches"] == 5


def test_a_run_that_counts_from_one_goes_on_from_its_next_number():
    first = rows({"updates": 8}, *[[note()]] * 4, start=1, completed=0)
    second = rows({"updates": 8}, *[[note()]] * 4, attempt=8, completed=5, start=5)
    found = tq.build_evidence([*first, *second])["batch_plan"]
    assert found["updates"]["attempted"] == 8 and found["updates"]["before_session"] == 4
    assert found["categories"]["total_updates"]["state"] == "matched"
    done = tq.build_evidence([*rows({"updates": 4}, *[[note()]] * 4, start=1, completed=0),
                              *rows({"updates": 4}, [note()], attempt=8, completed=5, start=5)])
    assert hits({"incidents": done["incidents"]}) == [("total_updates", 5, 4, 5)], "the plan was not passed before it"


def test_a_lost_update_does_not_hide_one_too_many():
    made = rows({"updates": 3}, *[[note()]] * 6)
    del made[1]
    assert hits(judged(made)) == [("total_updates", 4, 3, 4)]


def test_a_session_that_goes_back_below_its_start_counts_from_there():
    first = rows({"updates": 8}, *[[note()]] * 5)
    second = rows({"updates": 8}, *[[note()]] * 5, attempt=8, completed=3, start=3)
    for row in second:
        if "batch_plan" in row:
            row["batch_plan"]["completed"] = 5
    found = tq.build_evidence([*first, *second])
    assert found["batch_plan"]["updates"]["attempted"] == 8
    assert found["batch_plan"]["categories"]["total_updates"]["state"] == "matched"


def test_a_pass_that_nothing_names_is_never_the_same_pass():
    unnamed = lambda **more: note(None, **more)
    legit = judged(rows({"microbatches": 2, "tail": "flush", "rows": 8}, [unnamed(n=2, rows=8)], [unnamed(rows=4, end=True)],
                        [unnamed(n=2, rows=8)]))
    assert not legit["incidents"] and legit["block"]["tails"] == {"legitimate": 1, "unresolved": 0}
    dropped = judged(rows({"microbatches": 2, "tail": "drop", "rows": 8}, [unnamed(n=2, rows=8)], [unnamed(n=3, rows=12)]))
    assert not dropped["incidents"] and gaps(dropped) == {("grouping", eb.PASS_UNKNOWN), ("units", eb.PASS_UNKNOWN)}


@pytest.mark.parametrize("tail", ["flush", "drop", "carry"])
def test_two_loaders_drawn_together_are_no_leftovers(tail):
    one = lambda key, **more: note(key, n=1, rows=4, **more)
    pair = [one(A), one(B)]
    found = judged(rows({"microbatches": 2, "tail": tail, "rows": 8}, pair, pair, [one(A, end=True), one(B, end=True)]))
    assert not found["incidents"], found["incidents"]
    if tail == "carry":
        assert not found["not_checked"]
    turns = [*pair, *pair]
    whole = judged(rows({"microbatches": 4, "tail": tail, "rows": 16}, turns, turns))
    assert not whole["incidents"] and not whole["not_checked"]


def test_the_first_faulty_step_is_named_whichever_is_settled_first():
    found = judged(rows({"microbatches": 2, "tail": "flush"}, [note(n=1)], ([], {"microbatches": 0}), [note(n=2)]))
    assert hits(found) == [("grouping", 0, 2, 1)] and found["incidents"][0]["affected_updates"] == 2


def test_a_whole_pass_too_large_under_drop_is_certain():
    found = judged(rows({"microbatches": 2, "tail": "drop"}, [note(n=2)], [note(n=1), note(B, n=3)]))
    assert hits(found) == [("grouping", 1, 2, 3)]


def test_an_earlier_pass_s_end_does_not_explain_a_short_batch_of_the_next():
    plan = {"microbatches": 2, "tail": "carry", "rows": 8}
    short = [note(A, n=1, rows=4, end=True), note(B, n=1, rows=2)]
    assert hits(judged(rows(plan, short, [note(B, n=2, rows=8)]))) == [("units", 0, 8, 6)]
    partial = [note(A, n=1, rows=2, end=True), note(B, n=1, rows=4)]
    assert not judged(rows(plan, partial, [note(B, n=2, rows=8)]))["incidents"]


def test_an_end_told_after_a_lost_step_proves_nothing():
    made = rows({"microbatches": 2, "tail": "flush"}, [note(n=2)], [note(n=1)], [note(n=2)], [note(B, n=2)])
    made[3]["batch_units"]["ended"] = [A]
    assert hits(judged(made)) == [("grouping", 1, 2, 1)]
    del made[2]
    found = judged(made)
    assert not found["incidents"] and gaps(found) == {("grouping", eb.PASS_UNKNOWN)}


def test_a_short_group_left_open_by_an_attempt_that_resumed_is_unresolved():
    first = rows({"microbatches": 2, "tail": "flush"}, [note()], [note(n=1)])
    found = judged([*first, *rows({"microbatches": 2, "tail": "flush"}, [note(B)], attempt=8, completed=2)])
    assert states(found)["grouping"] == "unavailable" and gaps(found) == {("grouping", eb.PASS_UNKNOWN)}


def test_microbatches_known_only_by_their_count_have_unknown_rows():
    found = judged(rows({"microbatches": 2, "tail": "flush", "rows": 8}, [note()], ([], {"microbatches": 2})))
    assert not found["incidents"] and gaps(found) == {("units", eb.UNITS_UNKNOWN)}


def test_a_session_started_at_the_planned_total_contradicts_nothing():
    found = judged(rows({"updates": 3}, [note()], completed=3))
    assert states(found) == {"plan_inconsistent": "matched", "total_updates": "mismatch"}


def test_two_whole_groups_without_an_update_are_certain_under_drop_where_no_pass_is_named():
    found = judged(rows({"microbatches": 2, "tail": "drop"}, [note(None, n=4)]))
    assert hits(found) == [("grouping", 0, 2, 4)] and not found["not_checked"]


def test_an_earlier_pass_s_end_explains_fewer_rows_where_only_rows_are_planned():
    found = judged(rows({"rows": 8, "tail": "carry"}, [note(A, n=1, rows=2, end=True), note(B, n=1, rows=4)], [note(B)]))
    assert not found["incidents"] and found["block"]["tails"]["legitimate"] == 1


def test_a_category_with_a_fault_and_a_gap_reads_as_the_fault():
    found = judged(rows({"microbatches": 2, "tail": "flush"}, [note(n=3)], [note(None, n=1)]))
    assert states(found)["grouping"] == "mismatch" and gaps(found) == {("grouping", eb.PASS_UNKNOWN)}


# --- a stream's workers ----------------------------------------------------------------------------


def streamed(count, workers, missing, key=A):
    return {**note(key, n=1, rows=count), "stream": [workers, missing]}


def test_a_worker_s_last_batch_accounts_for_exactly_the_rows_it_lacks():
    plan = {"microbatches": 1, "rows": 4}
    whole = note(n=1, rows=4)
    found = judged(rows(plan, [whole], [streamed(3, 3, 1)], [streamed(2, 3, 2)], [whole]))
    assert states(found)["units"] == "matched" and not found["not_checked"]
    assert hits(judged(rows(plan, [whole], [streamed(2, 3, 1)], [whole]))) == [("units", 1, 4, 2)]


def test_short_batches_beyond_one_a_worker_are_a_mismatch():
    plan, whole, short = {"microbatches": 1, "rows": 4}, streamed(4, 2, None), streamed(3, 2, None)
    found = judged(rows(plan, [whole], [short], [short], [whole]))
    assert not found["incidents"] and gaps(found) == {("units", eb.PASS_UNKNOWN)}
    assert hits(judged(rows(plan, [whole], [short], [short], [short], [whole]))) == [("units", 3, 4, 3)]
    again = [streamed(3, 2, None, B)] * 2
    found = judged(rows(plan, [short], [short], *([one] for one in again), [streamed(4, 2, None, B)]))
    assert not found["incidents"], "each pass has its own"


def test_a_job_that_shrank_to_one_rank_concludes_nothing_of_its_batch():
    plan = {"rows": 16, "scope": "job"}
    records = [*rows(plan, [note()], world=2), *rows(plan, [note(rows=8)], attempt=8, completed=1, world=1)]
    found = judged(records)
    assert not found["incidents"] and gaps(found) == {("units", eb.RANKS_MISSING)}


def test_resuming_twice_from_a_one_based_prefix_counts_completed_updates_once():
    plan = {"updates": 14}
    first = rows(plan, [note()], [note()], start=11, completed=10)
    second = rows(plan, [note()], [note()], attempt=8, start=13, completed=12)
    unplanned = [{"step": i, "rank": 0, "attempt": 7, "run_id": "r", "ts": float(i)} for i in range(1, 13)]
    for records in (second, first + second, unplanned + second):
        found = tq.build_evidence(records)["batch_plan"]
        assert found["updates"]["before_session"] == 12
        assert found["updates"]["attempted"] == 14
        assert found["categories"]["total_updates"]["state"] == "matched"


def test_restored_plan_consistency_uses_the_same_prefix_as_attempted():
    first = rows({"updates": 5}, *[[note()]] * 5, start=1)
    second = rows({"updates": 4}, [note()], attempt=8, completed=5, start=6)
    assert ("plan_inconsistent", 6, 4, 5) in hits(judged(first + second))
    first = rows({"updates": 6}, *[[note()]] * 6)
    second = rows({"updates": 5}, [note()], [note()], attempt=8, completed=6, start=3)
    found = tq.build_evidence(first + second)
    assert found["batch_plan"]["updates"]["before_session"] == 3
    assert not any(i["kind"] == KIND for i in found["incidents"])


@pytest.mark.parametrize("first, completed, second, planned, before, state", [
    ([0, 1, 2, 3], 1, [4, 5], 5, 4, "mismatch"), ([1, 2, 3, 4], 1, [5, 6], 5, 4, "mismatch"),
    ([0, 1, 2, 3], 0, [4, 5], 5, 4, "mismatch"), ([0, 1, 2, 3], 4, [4, 5], 5, 4, "mismatch"),
    ([0, 3], 2, [4, 5], 4, 2, "unavailable"), ([0, 3], 2, [4, 5], 3, 2, "mismatch"),
    ([0, 1, 2, 3], 2, [2, 3, 4], 5, 2, "matched"),
], ids=["lower", "lower, from 1", "not told", "right", "after a hole", "after a hole, one too many", "rolled back"])
def test_a_lower_count_at_a_resume_hides_no_update_the_records_hold(
        tmp_path, first, completed, second, planned, before, state):
    """Records without a hole before the resume say how many updates there were, whatever count the session was given.
    After a number that was passed over they do not, and the lower count stands."""
    def made(labels, **more):
        return rows({"updates": planned}, *(([note()], {"step": label}) for label in labels), **more)

    records = [*made(first), *made(second, attempt=8, completed=completed)]
    judge = evidence_rank.RankJudge()
    for upto, record in enumerate(records, 1):
        if judge.feed([record]) == "start_over":
            judge = evidence_rank.RankJudge()
            judge.feed_all(lambda: [records[:upto]])
    attempted = before + len(second)
    for evidence in (judge.evidence(), tq.build_evidence(write(tmp_path / "r.rank0.jsonl", records))):
        updates = evidence["batch_plan"]["updates"]
        assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (before, attempted, attempted)
        found = {"incidents": [i for i in evidence["incidents"] if i["kind"] == KIND]}
        assert hits(found) == ([("total_updates", second[-1], planned, attempted)] if state == "mismatch" else [])
        category = evidence["batch_plan"]["categories"]["total_updates"]
        assert (category["state"], category.get("not_checked")) == (
            state, [eb.STEPS_MISSING] if state == "unavailable" else None)


def test_a_lower_count_stands_over_a_hole_in_records_without_a_plan():
    """No update of an attempt without a plan is counted, so the number passed over there must still be seen."""
    bare = [{"step": step, "rank": 0, "attempt": 7, "run_id": "r", "ts": 1.0 + step} for step in (0, 3)]
    found = judged([*bare, *rows({"updates": 4}, [note()], [note()], attempt=8, completed=2, start=4)])
    assert found["block"]["updates"]["attempted"] == 4 and gaps(found) == {("total_updates", eb.STEPS_MISSING)}


def test_a_missing_batch_units_record_cannot_clear_the_plan():
    records = rows({**DROP, "rows": 8}, [note()], [note(n=3, rows=12)])
    del records[1]["batch_units"]
    evidence = tq.build_evidence(records)
    assert evidence["run_state"]["state"] == "degraded"
    assert {g["category"] for g in evidence["not_checked"] if KIND in g.get("kinds", ())} == {"units", "grouping"}


def test_an_incomplete_end_at_the_target_does_not_prove_the_total(tmp_path):
    records = rows({"updates": 1}, [note()])
    path = write(tmp_path / "r.rank0.jsonl", records)
    evidence_beside(path)
    mark(path, closed(records))
    assert listed(tmp_path)["run_state"] == "healthy"
    for end in (closed(records, last_step=2), closed(records, outcome="raised"),
                closed(records, outcome="unknown"), closed(records, state="capture_stopped")):
        assert gaps(judged(records, end)) == {("total_updates", eb.INCOMPLETE)}
        if end["state"] == "closed":
            mark(path, end)
            assert listed(tmp_path)["run_state"] != "healthy"
    assert states(judged(records, closed(records)))["total_updates"] == "matched"


def test_a_stale_end_is_identified_by_history_even_when_the_clock_went_back():
    first = rows({"updates": 4}, [note()], attempt=8)
    second = rows({"updates": 4}, [note()], attempt=7, completed=1)
    for records, end, state in ((first + second, closed(first), "pending"), (first, closed(second), "unavailable")):
        rank = evidence_rank.RankJudge(rank=0)
        rank.feed_all(lambda: [records])
        assert rank._evidence(end)["batch_plan"]["categories"]["total_updates"]["state"] == state


def test_a_short_row_tail_cannot_excuse_missing_examples_from_the_next_pass():
    updates = [[note(A, 1, 3, True, examples=5), note(B, 1, 4, examples=2)], [note(B, examples=10)]]
    for plan in (CARRY, {**CARRY, "rows": 8}):
        found = judged(rows({**plan, "examples": 10}, *updates))
        assert hits(found) == [("units", 0, 10, 7)]


def test_an_exhausted_stream_cannot_have_more_short_updates_than_workers():
    short = streamed(3, 2, None)
    for end in (True, False):
        records = rows({"rows": 4}, [short], [short], [{**short, "end": end}])
        if not end:
            records.extend(rows({"rows": 4}, ([note(B)], {"ended": [A]}), first=False, start=3))
        assert hits(judged(records)) == [("units", 2, 4, 3)]


def test_input_counts_includes_the_newest_planned_update():
    from tensorquill.evidence_checks import input_counts

    for n in (1, 2, 5):
        records = rows(FLUSH, *[[note()]] * n)
        assert input_counts(records)["batch_plan"] == tq.build_evidence(records)["kind_checks"][KIND]["records"] == n


# --- a total that is only the least there can have been --------------------------------------------


def least_counts():
    """Records under a plan of three updates, one microbatch each, whose count past the plan is only the least there can
    have been, each beside the records of a run whose count is exact and whose document is otherwise the same (None
    where there is no such run)."""
    count = total_records
    return {
        # Steps 0, 2, 3 and 4: step 1 has no record, so step 4 holds at least the fifth update. From 1, the fourth.
        "passed over": ([record for record in count(steps=5, start=0) if record["step"] != 1], count(steps=4, start=1)),
        # A first attempt that says it does not know its count; the second gives 4 from step 8.
        "later count": (count(steps=4, completed=0, known=False) + count(steps=3, completed=4, start=8, attempt=2),
                        count(steps=4) + count(steps=3, completed=4, start=8, attempt=2)),
        # The same first attempt; the second gives 4 at step 4, which is taken: nothing is left unjudged after it.
        "later count taken": (
            count(steps=4, completed=0, known=False) + count(steps=3, completed=4, known=True, start=4, attempt=2),
            count(steps=4) + count(steps=3, completed=4, known=True, start=4, attempt=2)),
        # Five records of such an attempt; the second says nothing and goes on at the next step.
        "goes on": (count(steps=5, completed=0, known=False) + count(steps=3, start=5, attempt=2), None),
        # The second gives 0 at step 5, fewer than the five records before it: not taken, the records' count shown.
        "refused": (
            count(steps=5, completed=0, known=False) + count(steps=3, completed=0, known=True, start=5, attempt=2),
            count(steps=5) + count(steps=3, start=5, attempt=2)),
    }


def bounds(evidence):
    """Each batch-plan incident's category, attempt, step, observed and `lower_bound`, None where it is left out."""
    return [(i["category"], i["attempt"], i["step"], i["observed"], i.get("lower_bound")) for i in evidence["incidents"]
            if i["kind"] == KIND]


def least_and_exact(name):
    """The incidents of a shape and of its exact twin, whose document is the shape's but for `lower_bound`."""
    least, exact = least_counts()[name]
    found = tq.build_evidence(copy.deepcopy(least))
    if exact is None:
        return bounds(found), None
    twin = tq.build_evidence(copy.deepcopy(exact))
    stripped = copy.deepcopy(found)
    for incident in stripped["incidents"]:
        incident.pop("lower_bound", None)
    assert stripped == twin and not any("lower_bound" in incident for incident in twin["incidents"])
    return bounds(found), bounds(twin)


def test_a_total_past_a_step_number_without_a_record_is_a_lower_bound():
    least, exact = least_and_exact("passed over")
    assert least == [("total_updates", 1, 4, 4, True)] and exact == [("total_updates", 1, 4, 4, None)]


def test_a_later_attempt_does_not_clear_an_earlier_lower_bound():
    # The count the second attempt was given is its own, so its restored count is exact and carries no key.
    for name, start in (("later count", 8), ("later count taken", 4)):
        least, exact = least_and_exact(name)
        assert least == [("total_updates", 1, 3, 4, True), ("plan_inconsistent", 2, start, 4, None)], name
        assert exact == [("total_updates", 1, 3, 4, None), ("plan_inconsistent", 2, start, 4, None)], name
    least, _ = least_and_exact("goes on")
    assert least == [("total_updates", 1, 3, 4, True), ("plan_inconsistent", 2, 5, 5, True)]


def test_a_count_refused_below_the_records_keeps_the_lower_bound():
    least, exact = least_and_exact("refused")
    assert least == [("total_updates", 1, 3, 4, True), ("plan_inconsistent", 2, 5, 5, True)]
    assert exact == [("total_updates", 1, 3, 4, None), ("plan_inconsistent", 2, 5, 5, None)]


def test_an_exact_total_carries_no_lower_bound():
    rules = json.loads((Path(__file__).parent / "fixtures" / "rules" / "cases.json").read_text())["cases"]
    case = rules["batch_plan_one_update_too_many"]
    exact = [case["records"], total_records(start=1), total_records(completed=0, known=True, start=0),
             total_records(steps=6) + total_records(steps=3, start=6, attempt=2),
             total_records(steps=6) + total_records(steps=3, completed=6, known=True, start=6, attempt=2),
             total_records(completed=10, known=True, start=10, plan=11)]
    found = [bounds(tq.build_evidence(copy.deepcopy(records))) for records in exact]
    assert all(found) and not any(hit[4] is not None for hits_ in found for hit in hits_)
    assert judged(copy.deepcopy(case["records"]))["incidents"] == [case["expected"]["incident"]]
    # A total that falls short is judged only where every step number has a record and the count was taken.
    short = total_records(steps=2, start=0)
    found = eb.BatchPlan().feed(short).result(closed(short))
    assert [(i["category"], i["observed"], "lower_bound" in i) for i in found["incidents"]] == [
        ("total_updates", 2, False)]


def test_the_judge_fed_one_record_at_a_time_gives_the_lower_bound_of_the_whole_read():
    for name, shapes in least_counts().items():
        for records in filter(None, shapes):
            judge = evidence_rank.RankJudge()
            for upto in range(1, len(records) + 1):
                if judge.feed(copy.deepcopy(records[upto - 1:upto])) == "start_over":
                    judge = evidence_rank.RankJudge()
                    judge.feed_all(lambda: [copy.deepcopy(records[:upto])])
                assert judge.evidence() == tq.build_evidence(copy.deepcopy(records[:upto])), (name, upto)
            assert bounds(judge.evidence()) == bounds(tq.build_evidence(copy.deepcopy(records))), name
            assert any(hit[4] for hit in bounds(judge.evidence())) is (records is shapes[0]), name
