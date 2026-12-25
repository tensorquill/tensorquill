"""What a reader is told of a declared batch plan: the summary's sentences, the MCP server's answers, the trigger, the
comparison of runs and their listing.

Records are written by hand, so each category's state is known: a plan of four updates of two microbatches."""
from __future__ import annotations

import json

import pytest

import tensorquill as tq
from tensorquill import _batch_plan as plans
from tensorquill import mcp_server
from tensorquill.compare import summary_text
from tensorquill.evidence import incident_summary, write_evidence
from tensorquill.evidence_summary import _describe
from tensorquill.judge import incident_sentence
from tensorquill.runs_listing import list_runs
from tensorquill.sink import write_end_marker
from tensorquill.trigger import Trigger

KIND = "batch_plan_mismatch"
PLAN = plans.checked_plan({"microbatches": 2, "tail": "flush", "rows": 8, "updates": 4})


def records(*groups, plan=PLAN):
    """One record an update; a group is its microbatches and rows, all of one pass."""
    out = []
    for step, (n, rows) in enumerate(groups):
        units = {"plan": plans.digest(plan), "groups": [{"pass": "loader:1", "n": n, "rows": rows, "examples": None, "indices": rows}]}
        first = {"batch_plan": {"v": 1, "digest": plans.digest(plan), "plan": plan, "world_size": 1, "completed": 0}}
        out.append({"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": step, "ts": float(step),
                    "step_skipped": step == 1, "microbatches": n, "batch_units": units, **(first if step == 0 else {})})
    return out


def test_each_category_is_said_with_its_numbers_and_an_attempted_update_is_never_called_applied():
    evidence = tq.build_evidence(records((2, 8), (1, 6), (2, 8), (2, 8), (2, 8)))
    said = {i["category"]: _describe(i) for i in evidence["incidents"] if i["kind"] == KIND}
    assert set(said) == {"grouping", "units", "total_updates"}
    assert "at step 1 on rank 0: 1 microbatches in the update, 2 planned" in said["grouping"]
    assert "at step 1 on rank 0: 6 rows in the update, 8 planned" in said["units"]
    assert "at step 4 on rank 0: 5 attempted updates, 4 planned" in said["total_updates"]
    assert not any("applied" in text for text in said.values())
    past = {"kind": KIND, "category": "plan_inconsistent", "step": 9, "rank": 0, "planned": 4, "observed": 9, "unit": "updates", "reason": "r"}
    assert "9 attempted updates before the session, 4 planned in all" in _describe(past)
    summary = incident_summary(evidence)
    assert "5 attempted updates of 4 planned; of the 5 recorded, 4 applied, 1 skipped, 0 partly skipped, 0 not known" in summary


def test_a_count_that_is_only_the_least_there_can_have_been_is_said_as_at_least():
    total = {"kind": KIND, "category": "total_updates", "step": 4, "rank": 0, "planned": 4, "observed": 5, "unit": "updates",
             "reason": "r"}
    past = {**total, "category": "plan_inconsistent", "step": 9, "observed": 9}
    for incident, words in ((total, "at step 4 on rank 0: {}5 attempted updates, 4 planned"),
                            (past, "at step 9 on rank 0: {}9 attempted updates before the session, 4 planned in all")):
        assert words.format("") in _describe(incident) and "at least" not in _describe(incident)
        least = {**incident, "lower_bound": True}
        assert words.format("at least ") in _describe(least)
        assert incident_sentence(least) == _describe(least)


def test_the_mcp_list_copies_lower_bound_and_the_summary_says_at_least(tmp_path):
    exact = records(*[(2, 8)] * 5)
    least = [record for record in records(*[(2, 8)] * 6) if record["step"] != 1]  # step 1 has no record
    for held, step, said in ((exact, 4, "at step 4 on rank 0: 5 attempted updates, 4 planned"),
                             (least, 5, "at step 5 on rank 0: at least 5 attempted updates, 4 planned")):
        path = tmp_path / f"{step}.jsonl"
        path.write_text("".join(json.dumps(record) + "\n" for record in held))
        brief = next(i for i in mcp_server.list_incidents(mcp_server.Source(path), {})["incidents"]
                     if i.get("category") == "total_updates")
        assert (brief["step"], brief["observed"], brief.get("lower_bound")) == (step, 5, True if held is least else None)
        assert ("lower_bound" in brief) is (held is least)
        assert said in incident_summary(tq.build_evidence(held))


def test_a_pending_category_says_what_it_waits_for_and_is_not_counted_as_settled(tmp_path):
    held = records((2, 8), (2, 8))
    evidence = tq.build_evidence(held)
    line = next(line for line in incident_summary(evidence).splitlines() if line.startswith("Batch plan"))
    assert "total updates pending, waiting for the rest of the planned attempted updates" in line
    assert "grouping matched" in line and evidence["run_state"]["state"] == "healthy"
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in held))
    listed = mcp_server.list_incidents(mcp_server.Source(path), {})
    assert KIND not in listed["kinds"]["checked"] and KIND in listed["kinds"]["not_enough_history"]


def test_the_mcp_answer_names_the_category_and_its_numbers(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records((2, 8), (1, 8), (2, 8))))
    source = mcp_server.Source(path)
    brief = next(i for i in mcp_server.list_incidents(source, {})["incidents"] if i["kind"] == KIND)
    assert (brief["category"], brief["planned"], brief["observed"], brief["unit"]) == ("grouping", 2, 1, "microbatches")
    found = mcp_server.get_incident(source, {"id": brief["id"]})
    assert found["batch_plan"]["categories"]["total_updates"]["state"] == "pending"


@pytest.mark.parametrize("restart", [False, True])
def test_two_categories_at_one_step_each_fire_once(tmp_path, restart):
    evidence = tq.build_evidence(records((2, 8), (1, 6), (2, 8)))
    assert [(i["category"], i["step"]) for i in evidence["incidents"]] == [("grouping", 1), ("units", 1)]
    path = tmp_path / "r.evidence.json"
    trigger = Trigger("true")
    trigger.look(evidence, path)
    if restart:
        trigger.close(wait=5)
        trigger = Trigger("true")
    trigger.look(evidence, path)
    trigger.close(wait=5)
    assert [d["category"] for d in trigger.deliveries] == ["grouping", "units"]
    assert len({d["id"] for d in trigger.deliveries}) == 2


def rank_file(folder, run, rank, rows, plan, *, world=2, launch="one", **more):
    """One rank's records file of one microbatch an update, closed, with its evidence file; `launch` None has none."""
    held = [{**record, "run_id": run, "rank": rank, "data": {"batch_hash": f"v2:{record['step']}-{rank}"}} for record in records(*((1, n) for n in rows), plan=plans.checked_plan(plan))]
    held[0]["batch_plan"]["world_size"] = world
    if launch is not None:
        held[0]["batch_units"]["launch"] = launch
    path = folder / f"{run}.rank{rank}.jsonl"
    path.write_text("".join(json.dumps({**record, "step_skipped": False, **more}) + "\n" for record in held))
    write_end_marker(path, run_id=run, rank=rank, attempt=1, last_step=len(rows) - 1)
    write_evidence(tq.build_evidence(path), path.with_suffix(".evidence.json"))
    return path


def test_a_comparison_names_the_category_of_each_run(tmp_path):
    for run, groups in (("a", ((2, 8), (1, 8), (2, 8))), ("b", ((2, 8), (2, 6), (2, 8))), ("both", ((2, 8), (1, 6), (2, 8)))):
        (tmp_path / f"{run}.jsonl").write_text("".join(json.dumps({**r, "run_id": run}) + "\n" for r in records(*groups)))
    result = tq.compare_runs("a", "b", source=tmp_path)
    assert sorted((e["in"], e["where"][e["in"][0]]) for e in result["incidents"]["entries"] if e["kind"] == KIND) == [
        (["A"], {"category": "grouping"}), (["B"], {"category": "units"})]
    text = summary_text(result)
    assert "category grouping" in text and "category units" in text
    twice = [e["where"]["A"] for e in tq.compare_runs("both", "b", source=tmp_path)["incidents"]["entries"] if "A" in e["in"]]
    assert sorted(w["category"] for w in twice) == ["grouping", "units"]


OWN, JOB = {"microbatches": 1, "rows": 8}, {"microbatches": 1, "rows": 16, "scope": "job"}
LISTED = {
    "a wrong sum of the job": ([dict(rows=[8, 8], plan=JOB), dict(rows=[8, 12], plan=JOB)], "unhealthy"),
    "a right sum of the job": ([dict(rows=[8, 8], plan=JOB), dict(rows=[8, 8], plan=JOB)], "healthy"),
    "ranks with different plans": ([dict(rows=[8, 8], plan=OWN), dict(rows=[9, 9], plan={**OWN, "rows": 9})], "unhealthy"),
    "ranks of two launches": ([dict(rows=[8, 8], plan=OWN), dict(rows=[8, 8], plan=OWN, launch="two")], "degraded"),
    "ranks of no known launch": ([dict(rows=[8, 8], plan=OWN, launch=None)] * 2, "degraded"),
}


@pytest.mark.parametrize("name", LISTED)
def test_the_listing_never_reads_healthy_what_it_did_not_compare_across_ranks(tmp_path, name):
    files, compared = LISTED[name]
    for rank, given in enumerate(files):
        rank_file(tmp_path, "r", rank, **given)
        rank_file(tmp_path, "other", rank, [8, 8], OWN)
    states = {run["run_id"]: run["run_state"] for run in tq.compare_runs("r", "other", source=tmp_path)["runs"]}
    assert states == {"r": compared, "other": "healthy"}
    rows = {row["run_id"]: row for row in list_runs(tmp_path)}
    assert rows["r"]["run_state"] == "unknown"
    assert "batch plan" in rows["r"]["evidence"]["detail"] and "not compared" in rows["r"]["evidence"]["detail"]
    # One plan, one launch and every rank there: each rank's own verdict is the run's.
    assert rows["other"]["run_state"] == "healthy" and "detail" not in rows["other"]["evidence"]


def test_the_listing_of_one_rank_s_file_says_its_job_s_plan_was_not_compared(tmp_path):
    rank_file(tmp_path, "r", 0, [8, 8], JOB)
    [row] = list_runs(tmp_path)
    assert row["run_state"] == "unknown" and "not compared" in row["evidence"]["detail"]
