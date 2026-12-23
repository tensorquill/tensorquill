"""What a reader is told of a declared batch plan: the summary's sentences, the MCP server's answers and the trigger.

Records are written by hand, so each category's state is known: a plan of four updates of two microbatches."""
from __future__ import annotations

import json

import pytest

import tensorquill as tq
from tensorquill import _batch_plan as plans
from tensorquill import mcp_server
from tensorquill.evidence import incident_summary
from tensorquill.evidence_summary import _describe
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
