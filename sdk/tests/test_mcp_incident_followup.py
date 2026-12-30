"""Following an incident into its evidence through the MCP tools: `get_incident`'s guidance, its `look_next` calls and
`look_next_target`, and the `freshness` of `list_incidents` and `get_all_ranks_status`.

- The follow-up names the rank and the attempt of the incident and reads 20 steps on either side of its step, cut at
  the attempt's first and last recorded step and at 0. Every call given is run here through `call_tool` and reaches
  the row the incident is about: on a records file the capture's sink wrote, on saved evidence with and without its
  records beside it, and on a store the real server wrote, with and without pyarrow.
- Freshness is `tensorquill report`'s own: each rank's row is a row of the report's `progress.ranks`, and a store is
  read once, with the report's rules, by every tool.
- Under a reply too long the guidance loses its supporting measurements, then its hypotheses, then its notes, and
  never the incident's identity, what was observed, its timing, its place, its limits, its next check or what cannot
  be concluded; the calls are kept whole.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tensorquill import evidence_report as rep
from tensorquill import evidence_report_store as store_report
from tensorquill import mcp_context, mcp_incidents, mcp_render, mcp_server

from _real_server_readers import _Server, needs_binary, needs_pyarrow
from test_mcp_bounded_replies import CAP, MARGINS, rank_evidence, wire
from test_mcp_incident_continuation import AS_WRITTEN, of_fixed_length, storm
from test_mcp_step_context import FIRST, SECOND, RUN, _row, _rollback, _send, _write
from test_stored_judgment_report import A2, PLANTED, finished, make_case, no_pyarrow, rank_folder, rows, run_folder
from test_stored_judgment_report import stored_report

assert no_pyarrow

SEVEN = ("observed", "location", "timing", "coverage_limits", "next_check", "cannot_conclude")
LEFT_OUT_OF_A_ROW = ("report_state", "report_reason", "judge_revision", "report_written_at_utc", "last_known")
SIGNED = ("https://bucket.s3.amazonaws.com/private/w.parquet?X-Amz-Credential=not-a-key%2F20261225"
          "&X-Amz-Signature=fefefefefefefefe")


def ask(source, tool, request_id=1, margin=0, **arguments):
    reply = mcp_server.call_tool(source, request_id, {"name": tool, "arguments": arguments}, margin)
    return reply, None if reply["result"]["isError"] else json.loads(reply["result"]["content"][0]["text"])


def answer(source, tool, **arguments):
    reply, found = ask(source, tool, **arguments)
    assert found is not None, reply["result"]["content"][0]["text"]
    return found


def run_calls(source, calls):
    """Each call as given, through `call_tool`: every one is accepted."""
    return [answer(source, call["tool"], **call["arguments"]) for call in calls]


def evidence_beside(capture: Path, incidents: list[dict], rank: int = 0) -> Path:
    """Saved evidence of one rank beside `capture`, whose records the server then reads."""
    path = capture.with_name(capture.name[: -len(".jsonl")] + ".evidence.json")
    path.write_text(json.dumps({"schema_version": 1, "run_id": RUN, "rank": rank, "samples": [],
                                "incidents": incidents}), encoding="utf-8")
    return path


@pytest.fixture
def rolled(tmp_path) -> Path:
    """Attempt FIRST wrote steps 11995 to 12490; attempt SECOND resumed at 12000 and wrote 12000 to 12485, with a NaN
    loss and blocks.0 abs_max 4.0 at 12480, where FIRST's row has 1.0."""
    return _write(tmp_path / "out", _rollback())


# --- Acceptance 1: the follow-up ----------------------------------------------------------------------------------


def test_an_incident_of_the_rolled_back_attempt_at_an_equal_step_is_followed_to_its_own_row(rolled):
    source = mcp_server.Source(evidence_beside(rolled, [{"kind": "grad_spike", "step": 12480, "attempt": FIRST,
                                                         "layers": ["blocks.0"]}]))
    found = answer(source, "get_incident", id="grad_spike@12480")
    assert found["look_next_target"] == {
        "rank": 0, "attempt": FIRST, "step": 12480, "verified": True, "occurrences_at_step": 1, "rolled_back": True,
        "window": {"start": 12460, "end": 12490, "cut_at_attempt_start": False, "cut_at_attempt_end": True}}
    assert found["look_next"] == [
        {"tool": "get_step_context", "arguments": {"step": 12480, "rank": 0, "attempt": FIRST}},
        {"tool": "get_series", "arguments": {"name": "blocks.0", "kind": "layer", "rank": 0, "start": 12460,
                                             "end": 12490, "attempt": FIRST}}]
    context, series = run_calls(source, found["look_next"])
    assert (context["location"]["attempt"], context["location"]["step"], context["location"].get("rolled_back")) == (
        FIRST, 12480, True)
    assert series["steps"] == list(range(12460, 12491))
    assert series["values"]["abs_max"][series["steps"].index(12480)] == 1.0


def test_the_detector_s_own_incident_is_followed_to_the_attempt_that_holds_its_step(rolled):
    source = mcp_server.Source(rolled)
    found = answer(source, "get_incident", id="non_finite@12480")
    assert found["look_next_target"] == {
        "rank": 0, "attempt": SECOND, "step": 12480, "verified": True, "occurrences_at_step": 1,
        "window": {"start": 12460, "end": 12485, "cut_at_attempt_start": False, "cut_at_attempt_end": True}}
    assert found["look_next"][0] == {"tool": "get_step_context",
                                     "arguments": {"step": 12480, "rank": 0, "attempt": SECOND}}
    assert all(call["arguments"]["attempt"] == SECOND and (call["arguments"]["start"], call["arguments"]["end"]) == (
        12460, 12485) for call in found["look_next"][1:])
    reached = run_calls(source, found["look_next"])
    assert reached[0]["location"]["attempt"] == SECOND and "rolled_back" not in reached[0]["location"]
    assert all(series["steps"] == list(range(12460, 12486)) for series in reached[1:])


def test_a_window_at_an_attempt_s_first_step_is_cut_there_and_reads_none_of_another_attempt(rolled):
    source = mcp_server.Source(evidence_beside(rolled, [{"kind": "grad_spike", "step": 12010, "attempt": SECOND,
                                                         "layers": ["blocks.0"]}]))
    found = answer(source, "get_incident", id="grad_spike@12010")
    assert found["look_next_target"]["window"] == {"start": 12000, "end": 12030, "cut_at_attempt_start": True,
                                                   "cut_at_attempt_end": False}
    series = run_calls(source, found["look_next"])[1]
    assert series["steps"] == list(range(12000, 12031)) and series["attempt"] == SECOND


def test_a_window_near_step_0_is_cut_at_0_without_saying_an_attempt_cut_it(tmp_path):
    capture = _write(tmp_path / "out", [_row(step, 5) for step in range(3, 31)])
    source = mcp_server.Source(evidence_beside(capture, [{"kind": "grad_spike", "step": 4, "attempt": 5,
                                                          "layers": ["blocks.1"]}]))
    found = answer(source, "get_incident", id="grad_spike@4")
    assert found["look_next_target"]["window"] == {"start": 3, "end": 24, "cut_at_attempt_start": True,
                                                   "cut_at_attempt_end": False}
    alone = tmp_path / "alone.evidence.json"
    alone.write_text(json.dumps({"schema_version": 1, "run_id": RUN, "rank": 0, "samples": [], "incidents": [
        {"kind": "grad_spike", "step": 4, "attempt": 5, "layers": ["blocks.1"]}]}), encoding="utf-8")
    unread = answer(mcp_server.Source(alone), "get_incident", id="grad_spike@4")["look_next_target"]
    assert unread["window"] == {"start": 0, "end": 24, "cut_at_attempt_start": False, "cut_at_attempt_end": False}


def test_an_attempt_that_did_not_write_the_step_is_not_verified_and_gets_no_step_context(rolled):
    source = mcp_server.Source(evidence_beside(rolled, [{"kind": "grad_spike", "step": 11996, "attempt": SECOND,
                                                         "layers": ["blocks.0"]}]))
    found = answer(source, "get_incident", id="grad_spike@11996")
    assert found["look_next_target"] == {
        "rank": 0, "attempt": SECOND, "step": 11996, "verified": False,
        "reason": f"attempt {SECOND} of rank 0 wrote no training row at step 11996",
        "window": {"start": 11976, "end": 12016, "cut_at_attempt_start": False, "cut_at_attempt_end": False}}
    assert [call["tool"] for call in found["look_next"]] == ["get_series"]
    series = run_calls(source, found["look_next"])[0]
    assert series["steps"] == list(range(12000, 12017))


def test_saved_evidence_with_no_records_beside_it_gives_only_calls_its_tools_accept(tmp_path):
    path = tmp_path / "two.evidence.json"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "two", "rank": 0, "samples": [], "incidents": [
        {"kind": "grad_spike", "step": 40, "attempt": 7, "parameters": [{"name": "a.weight"}]}]}), encoding="utf-8")
    source = mcp_server.Source(path)
    found = answer(source, "get_incident", id="grad_spike@40")
    assert found["look_next_target"]["verified"] is False
    assert found["look_next_target"]["reason"].startswith("the evidence file") and "look_next" not in found


def test_two_incidents_of_one_kind_at_one_step_each_follow_their_own_names(rolled):
    source = mcp_server.Source(evidence_beside(rolled, [
        {"kind": "grad_spike", "step": 12100, "attempt": SECOND, "layers": ["blocks.0"]},
        {"kind": "grad_spike", "step": 12100, "attempt": SECOND, "layers": ["blocks.1"]}]))
    for wanted, name in (("grad_spike@12100", "blocks.0"), ("grad_spike@12100#2", "blocks.1")):
        found = answer(source, "get_incident", id=wanted)
        assert [call["arguments"].get("name") for call in found["look_next"]] == [None, name]
        assert all(call["arguments"]["attempt"] == SECOND for call in found["look_next"])
        run_calls(source, found["look_next"])


def test_two_incidents_of_one_kind_at_one_step_each_get_their_own_entry_s_guidance(rolled):
    evidence = evidence_beside(rolled, [
        {"kind": "grad_spike", "step": 12100, "attempt": SECOND, "layers": ["blocks.0"], "ratio": 9.0},
        {"kind": "grad_spike", "step": 12100, "attempt": SECOND, "layers": ["blocks.1"], "ratio": 5.0}])
    wanted = [i["guidance"] for i in _report_of(evidence)["incidents"] if (i["kind"], i["step"]) == ("grad_spike", 12100)]
    source = mcp_server.Source(evidence)
    given = [answer(source, "get_incident", id=wanted_id)["guidance"]
             for wanted_id in ("grad_spike@12100", "grad_spike@12100#2")]
    assert given == wanted and given[0] != given[1]


def test_a_list_id_and_its_lookup_id_give_the_same_guidance_target_and_calls(rolled):
    source = mcp_server.Source(rolled)
    by_list = answer(source, "get_incident", id="non_finite@12480")
    by_lookup = answer(source, "get_incident", id=f"{RUN}/rank0/non_finite@12480")
    for key in ("guidance", "look_next_target", "look_next"):
        assert by_list[key] == by_lookup[key]
    assert by_list["guidance"]["kind"] == "non_finite" and by_list["guidance"]["location"]["step"] == 12480


def test_a_member_of_a_group_is_followed_on_its_own_attempt(tmp_path):
    view = {"view": "all_ranks", "run_id": RUN, "written_at_ms": 1, "incident_groups": [{
        "incident": {"kind": "grad_spike", "step": 40, "attempt": 3, "layers": ["blocks.0"],
                     "batch": {"rank": 0, "attempt": 3, "step": 40, "incomplete": []}},
        "kind": "grad_spike", "step": 40, "ranks": [0, 1], "incident_rank": 0, "on_all_judged_ranks": True,
        "numbers_differ": False, "batches_by_rank": [{"rank": 0, "attempt": 3, "step": 40, "incomplete": []},
                                                     {"rank": 1, "attempt": 5, "step": 40, "incomplete": []}]}],
        "run_incidents": [], "ranks": [], "rank_count": 2, "world_size": 2}
    path = tmp_path / "view.evidence.json"
    path.write_text(json.dumps(view), encoding="utf-8")
    source = mcp_server.Source(path)
    for rank, attempt in ((0, 3), (1, 5)):
        target = answer(source, "get_incident", id="grad_spike@40", rank=rank)["look_next_target"]
        assert (target["rank"], target["attempt"], target["verified"]) == (rank, attempt, False)
        assert target["window"] == {"start": 20, "end": 60, "cut_at_attempt_start": False, "cut_at_attempt_end": False}


def test_an_old_stall_keeps_its_answer_with_no_guidance_and_no_calls(tmp_path):
    path = tmp_path / "stall.evidence.json"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "s", "rank": 0, "samples": [], "incidents": [
        {"kind": "job_stalled", "step": 50}]}), encoding="utf-8")
    source = mcp_server.Source(path)
    old = answer(source, "get_incident", id="s/rank0/job_stalled@20")
    assert old["result"] == "original_incident_no_longer_identifiable" and old["current_stall"]["id"] == "job_stalled@50"
    assert not {"guidance", "look_next", "look_next_target", "incident"} & set(old)


def test_a_stall_of_the_run_has_the_all_ranks_status_as_its_one_call(tmp_path):
    path = tmp_path / "view.evidence.json"
    path.write_text(json.dumps({"view": "all_ranks", "run_id": "s", "written_at_ms": 1, "incident_groups": [],
                                "run_incidents": [{"kind": "job_stalled", "step": 50, "ranks": [0]}], "ranks": [],
                                "rank_count": 1, "world_size": 1}), encoding="utf-8")
    source = mcp_server.Source(path)
    found = answer(source, "get_incident", id="job_stalled@50")
    assert found["look_next"] == [{"tool": "get_all_ranks_status", "arguments": {}}]
    run_calls(source, found["look_next"])


@needs_pyarrow
@needs_binary
def test_the_calls_reach_their_rows_on_a_store_the_real_server_wrote(tmp_path, monkeypatch):
    capture = _write(tmp_path / "out", _rollback())
    server = _Server(tmp_path / "store")
    try:
        _send(capture, server.endpoint)
    finally:
        server.close()
    source = mcp_server.Source(tmp_path / "store" / "runs" / RUN)
    entry = {"incident": {"kind": "grad_spike", "step": 12480, "attempt": FIRST, "layers": ["blocks.0"]}, "rank": 0}
    calls, target = mcp_incidents._follow_up(source, entry, 0)
    assert target["verified"] is True and target["attempt"] == FIRST and target["rolled_back"] is True
    context, series = run_calls(source, calls)
    assert (context["location"]["attempt"], context["location"]["step"]) == (FIRST, 12480)
    assert series["values"]["abs_max"][series["steps"].index(12480)] == 1.0
    monkeypatch.setitem(__import__("sys").modules, "pyarrow", None)
    monkeypatch.setitem(__import__("sys").modules, "pyarrow.parquet", None)
    unread_calls, unread = mcp_incidents._follow_up(mcp_server.Source(tmp_path / "store" / "runs" / RUN), entry, 0)
    assert unread["verified"] is False and "pyarrow" in unread["reason"] and unread_calls == []


# --- Acceptance 2: freshness ----------------------------------------------------------------------------------------


def _report(folder):
    found, _ = store_report._store_document(folder, generated_at_utc="2026-12-25T00:00:00Z")
    return found["progress"]


def _row_of(row):
    return {key: value for key, value in row.items() if key not in LEFT_OUT_OF_A_ROW}


@pytest.mark.parametrize("case", sorted(PLANTED))
def test_each_rank_s_freshness_is_the_report_s_own_in_both_tools(tmp_path, no_pyarrow, case):
    folder = make_case(tmp_path, case)
    progress = _report(folder)
    rows = [_row_of(row) for row in progress["ranks"]]
    for row in rows:
        current, why, judged, stored, unjudged, unreadable = PLANTED[case][row["rank"]]
        assert (row["current"], row["why"], row["unjudged_steps"]) == (current, why, unjudged)
        assert (row["judged_place"] and (row["judged_place"]["attempt"], row["judged_place"]["step"])) == (judged or None)
        assert (row["stored_place"]["attempt"], row["stored_place"]["step"]) == stored
        assert row.get("order_unreadable", False) is unreadable
    source = mcp_server.Source(folder)
    listed = answer(source, "list_incidents")["freshness"]
    status = answer(source, "get_all_ranks_status")
    not_current = sum(1 for row in rows if not row["current"])
    assert {k: v for k, v in listed.items() if k not in ("ranks", "ranks_omitted", "ranks_not_current")} == progress["freshness"]
    assert listed["ranks"] == sorted(rows, key=lambda row: (row["current"], row["rank"]))
    assert listed["ranks_not_current"] == not_current and "ranks_omitted" not in listed
    assert {k: v for k, v in status["freshness"].items() if k != "ranks_not_current"} == progress["freshness"]
    assert [entry["freshness"] for entry in status["per_rank"]] == rows
    for row in rows:
        assert answer(source, "list_incidents", rank=row["rank"])["freshness"]["ranks"] == [row]
        assert answer(source, "get_all_ranks_status", rank=row["rank"])["rank"]["freshness"] == row


@pytest.mark.parametrize("case", ["thresholds_changed", "unreadable_order"])
def test_a_store_is_read_once_with_the_report_s_rules_by_every_tool(tmp_path, no_pyarrow, case):
    folder = make_case(tmp_path, case)
    progress = _report(folder)
    source = mcp_server.Source(folder)
    listed = answer(source, "list_incidents")
    status = answer(source, "get_all_ranks_status")
    assert listed["incidents"] == [] and listed["incident_count"] == 0
    assert status["incidents"] == [] and status["ranks"]["judged"]["count"] == 0
    states = {"thresholds_changed": "other_thresholds", "unreadable_order": "earlier_attempt"}[case]
    assert [(entry["rank"], entry["report"], entry["judged"]) for entry in status["per_rank"]] == [
        (row["rank"], states, False) for row in progress["ranks"]]
    assert [row["report_state"] for row in progress["ranks"]] == [states] * len(progress["ranks"])
    for row in progress["ranks"]:
        rank = row["rank"]
        one = answer(source, "get_all_ranks_status", rank=rank)["rank"]
        assert (one["detection"]["state"], one["detection"]["reason"]) == (row["report_state"], row["report_reason"])
        mine = answer(source, "list_incidents", rank=rank)
        assert (mine["rank"]["report"], mine["rank"]["reason"], mine["incidents"]) == (
            row["report_state"], row["report_reason"], [])
        reply, _ = ask(source, "get_incident", id="non_finite@12460", rank=rank)
        assert reply["result"]["isError"] is True
        said = mcp_context._not_judged(source.open(rank), rank, 12470)
        assert said is not None and said.startswith(f"Rank {rank}'s stored report is not current ({states})")


def test_twenty_ranks_list_those_not_current_first_and_at_most_sixteen_rows(tmp_path, no_pyarrow):
    run = "run-many"
    behind = {2, 7, 13}
    folder = run_folder(tmp_path, run, [finished(n, A2, 12480) for n in range(20)], world_size=20)
    for n in range(20):
        last = 12460 if n in behind else 12480
        rank_folder(folder, n, [(A2, 12000, last), *([(A2, last + 1, 12480)] if n in behind else [])],
                    stored_report(rows(run, n, A2, 12000, last), attempt=A2, last_step=last), order=(A2,))
    found = answer(mcp_server.Source(folder), "list_incidents")["freshness"]
    assert [row["rank"] for row in found["ranks"]] == [2, 7, 13, *[n for n in range(20) if n not in behind][:13]]
    assert found["ranks_omitted"] == 4 and found["ranks_not_current"] == 3
    assert [row["why"] for row in found["ranks"][:3]] == ["records_newer"] * 3
    assert [row["unjudged_steps"] for row in found["ranks"][:3]] == [20] * 3


def test_a_missing_peer_is_a_rank_not_current_and_the_run_is_not_said_current(tmp_path, no_pyarrow):
    run = "run-peer"
    folder = run_folder(tmp_path, run, [finished(0, A2, 12480)], world_size=2)
    rank_folder(folder, 0, [(A2, 12000, 12480)], stored_report(rows(run, 0, A2, 12000, 12480), attempt=A2,
                                                               last_step=12480), order=(A2,))
    source = mcp_server.Source(folder)
    for found in (answer(source, "list_incidents")["freshness"], answer(source, "get_all_ranks_status")["freshness"]):
        assert (found["current"], found["why"], found["ranks_not_current"]) == (False, "nothing_judged", 1)
    rows_given = answer(source, "list_incidents")["freshness"]["ranks"]
    assert [(row["rank"], row["current"], row["why"], row["stored_place"]) for row in rows_given] == [
        (1, False, "nothing_judged", None), (0, True, None, {"attempt": A2, "step": 12480})]
    assert answer(source, "get_all_ranks_status", rank=1)["rank"]["freshness"] == rows_given[0]

def test_an_unjudged_suffix_is_never_said_clean(tmp_path, no_pyarrow):
    folder = make_case(tmp_path, "judged_behind")
    found = answer(mcp_server.Source(folder), "list_incidents", rank=0)
    assert found["freshness"]["ranks"] == [{
        "rank": 0, "current": False, "why": "records_newer", "judged_place": {"attempt": A2, "step": 12460},
        "stored_place": {"attempt": A2, "step": 12480}, "thresholds_match": True, "unjudged_steps": 20,
        "attempt_order": "first_seen"}]
    assert found["incidents"] == [] and found["run_state"]["state"] != "healthy"
    assert "does not mean it has none" in found["rank"]["note"]


def test_freshness_of_saved_evidence_and_of_a_capture_is_the_report_s(tmp_path, rolled):
    progress, _ = rep._rank_file_report(rolled, generated_at_utc="2026-12-25T00:00:00Z")
    on_capture = answer(mcp_server.Source(rolled), "list_incidents")["freshness"]
    assert on_capture == progress["progress"]["freshness"]
    assert on_capture["judged_to_step"] == on_capture["records_to_step"] == 12485
    saved = tmp_path / "saved.evidence.json"
    evidence = {"schema_version": 1, "run_id": "s", "rank": 0, "samples": [], "incidents": [],
                "freshness": {"current": False, "why": "records_newer", "judged_to_step": 9, "records_to_step": 29}}
    saved.write_text(json.dumps(evidence), encoding="utf-8")
    report = rep._summary(evidence, generated_at_utc="2026-12-25T00:00:00Z")["progress"]["freshness"]
    assert answer(mcp_server.Source(saved), "list_incidents")["freshness"] == report
    assert report["unjudged_steps"] == 20 and report["current"] is False


# --- Acceptance 3: the list stays compact, and what a long reply loses ----------------------------------------------


def test_the_list_s_entries_hold_no_guidance_and_no_new_key(rolled):
    """Each entry is its brief, with only the note an incident's `batch` carries in every MCP answer."""
    source = mcp_server.Source(rolled)
    listed = answer(source, "list_incidents", limit=200)
    entries = mcp_server._entries(source.open(None))
    briefs = mcp_render.with_notes({"incidents": [mcp_server._brief(entry, 0) for entry in entries[:200]]})["incidents"]
    assert listed["incidents"] == json.loads(json.dumps(briefs))
    assert any("note" in brief.get("batch", {}) for brief in listed["incidents"])


@pytest.mark.parametrize("margin", MARGINS)
def test_the_continuation_carries_the_freshness_block_on_every_page_and_every_id_once(tmp_path, margin):
    source = mcp_server.Source(storm(of_fixed_length(tmp_path)))
    call, seen, pages = {"limit": 200}, [], 0
    while call is not None:
        reply, found = ask(source, "list_incidents", request_id=pages + 1, margin=margin, **call)
        assert found is not None and wire(reply, margin) <= CAP
        assert found["freshness"] == {"stated": False, "current": None, "why": None, "judged_to_step": None,
                                      "records_to_step": None, "unjudged_steps": None}
        seen += [entry["id"] + "/" + entry["on_ranks"] for entry in found["incidents"]]
        pages += 1
        call = (found["pagination"]["next_call"] or {}).get("arguments")
    assert len(seen) == len(set(seen)) == len(AS_WRITTEN) == 6016


def _guidance_cuts(text_reply):
    return [line.split(":")[0] for line in text_reply.get("truncated", ()) if line.startswith("guidance.")]


@pytest.mark.parametrize("margin", MARGINS)
def test_a_long_reply_loses_the_guidance_s_detail_first_and_keeps_the_seven_whole(tmp_path, margin):
    source = mcp_server.Source(rank_evidence(tmp_path))
    ids = [entry["id"] for entry in mcp_server._entries(source.open(None))]
    whole = {wanted: answer(source, "get_incident", id=wanted) for wanted in ids[:6]}
    cut_seen = 0
    for wanted, full in whole.items():
        for request_id in ("x" * 300, "x" * 20_000, "x" * 40_000, "x" * 46_000):
            reply, found = ask(source, "get_incident", request_id=request_id, margin=margin, id=wanted)
            assert wire(reply, margin) <= CAP
            if found is None:
                continue
            assert {key: found["guidance"][key] for key in SEVEN} == {key: full["guidance"][key] for key in SEVEN}
            assert {key: found[key] for key in ("id", "kind", "class", "step", "look_next_target", "look_next")
                    if key in full} == {key: full[key] for key in ("id", "kind", "class", "step", "look_next_target",
                                                                     "look_next") if key in full}
            cuts = _guidance_cuts(found)
            order = ["guidance.supporting_measurements", "guidance.hypotheses.items", "guidance.incomplete_evidence_notes"]
            assert cuts == order[:len(cuts)]
            cut_seen += bool(cuts)
    assert cut_seen


def test_the_cut_changes_nothing_kept_and_the_same_call_gives_the_same_bytes(tmp_path):
    source = mcp_server.Source(rank_evidence(tmp_path))
    kept = copy.deepcopy(source.open(None)["evidence"])
    wanted = mcp_server._entries(source.open(None))[0]["id"]
    first = mcp_server.call_tool(source, "x" * 40_000, {"name": "get_incident", "arguments": {"id": wanted}})
    again = mcp_server.call_tool(source, "x" * 40_000, {"name": "get_incident", "arguments": {"id": wanted}})
    assert first == again and source.open(None)["evidence"] == kept


def test_each_stage_fits_the_reply_as_sent_and_works_on_its_own_copy(tmp_path):
    """Parameter names the sanitizer makes longer when the reply is sent: wherever a stage of the guidance's cut kept
    part of its list, the reply fits as sent, and the answer handed to the cut is left as it was."""
    from tensorquill import mcp_protocol

    names = [f"/home/u{i}" for i in range(400)]
    path = tmp_path / "short.evidence.json"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "short", "rank": 0, "samples": [], "incidents": [
        {"kind": "grad_spike", "step": 7, "grad_norm": 9.0, "baseline": 1.0, "ratio": 9.0, "spike_count": 1,
         "spike_steps": [7], "parameters": [{"name": name, "grad_norm": 8.9, "baseline": 0.4, "ratio": 22.25,
                                             "rising_since": 4} for name in names]}]}), encoding="utf-8")
    source = mcp_server.Source(path)
    whole = mcp_incidents.get_incident(source, {"id": "grad_spike@7"})
    handed = copy.deepcopy(whole)

    def size(payload):
        return len(mcp_protocol._line(mcp_protocol._tool_reply(1, mcp_protocol._text(mcp_protocol._strict(payload)),
                                                               False))) + 1

    full = size(mcp_context._as_sent(source, whole))
    partial = 0
    for cap in range(full - 6_000, full, 97):
        shed = mcp_incidents._shed(source, whole, lambda payload: size(payload) <= cap)
        assert whole == handed
        shown = [note.split(": ")[1].split(" of ") for note in shed.get("truncated", ())]
        if shown and 0 < int(shown[-1][0]):
            partial += 1
            assert size(mcp_context._as_sent(source, shed)) <= cap
    assert partial

def test_the_general_rule_never_cuts_what_the_guidance_holds():
    """A guidance whose held parts alone are longer than the reply may be is one short error, never a cut part."""
    from tensorquill import mcp_protocol
    from tensorquill.mcp_source import ToolError

    guidance = {key: [f"{key} {i} " + "w" * 200 for i in range(30)] for key in SEVEN}
    payload = {"id": "k@1", "kind": "k", "class": "c", "step": 1, "guidance": guidance}
    with pytest.raises(ToolError, match="could not be shortened further"):
        mcp_protocol.fit(payload, lambda answer: len(json.dumps(answer)) <= len(json.dumps(payload)) - 2_000)

CLOCK = "2026-12-25T00:00:00Z"


def _report_of(path: Path) -> dict:
    """The report `tensorquill report` writes for `path` (a store's run or rank folder, a records file, saved
    evidence), as its JSON reads back."""
    if store_report._store_target(path, str(path)) is not None:
        made = store_report._store_document(path, generated_at_utc=CLOCK)[0]
    elif path.name.endswith(".jsonl"):
        made = rep._rank_file_report(path, generated_at_utc=CLOCK)[0]
    else:
        evidence, manifest, _, changed = rep._read_sources(path)
        made = rep._summary(evidence, generated_at_utc=CLOCK, manifest=manifest, changed_sources=tuple(changed),
                            concurrent_modification_detected=bool(changed))
    return json.loads(json.dumps(made))


def _by_place(pairs):
    found: dict = {}
    for place, guidance in pairs:
        found.setdefault(place, []).append(guidance)
    return found


def assert_every_guidance_is_the_report_s(source_path: Path, report_path: Path | None = None, rank=None,
                                          lookup=False):
    """Every incident of the report of `report_path` (`source_path` by default) is answered by `get_incident` on
    `source_path` with that report's guidance: the run's, or one rank's by `rank=`, by that rank's lookup id or by
    the rank's folder as the source."""
    report = _report_of(report_path or source_path)
    source = mcp_server.Source(source_path)
    asked = []
    for entry in mcp_server._entries(source.open(None)):
        group = entry.get("group")
        if rank is not None and (group is None or rank not in (group.get("ranks") or ())):
            continue
        incident = entry["incident"]
        if lookup:
            found = answer(source, "get_incident", id=f"{RUN}/rank{rank}/{incident['kind']}@{incident['step']}")
        else:
            found = answer(source, "get_incident", id=entry["id"], **({} if rank is None else {"rank": rank}))
        asked.append(((incident.get("kind"), incident.get("step")), found.get("guidance")))
    wanted = _by_place(((e["kind"], e["step"]), e["guidance"]) for e in report["incidents"])
    assert report["incidents"] and _by_place(asked) == wanted


def _saved_evidence(capture: Path, folder: Path) -> Path:
    """The records' evidence as the server judges it, saved in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{RUN}.rank0.evidence.json"
    path.write_text(json.dumps(mcp_server.Source(capture).open(None)["evidence"]), encoding="utf-8")
    return path


def test_every_guidance_of_a_records_file_and_of_saved_evidence_is_the_report_s(rolled, tmp_path):
    assert_every_guidance_is_the_report_s(rolled)
    assert_every_guidance_is_the_report_s(_saved_evidence(rolled, rolled.parent))
    assert_every_guidance_is_the_report_s(_saved_evidence(rolled, tmp_path / "alone"))


def _two_ranks() -> tuple[list[dict], list[dict]]:
    """Rank 0 as `_rollback` writes it (attempt FIRST, then SECOND resumed at 12000 from a save of the model alone,
    with a NaN loss at 12480); rank 1 one attempt, FIRST, with batches of its own and a NaN loss at 12480 too."""
    nan = {"name": "objective", "value": "nan", "contributions": 1}
    rank1 = [_row(step, FIRST, rank=1, data={"batches": 1, "train_batches": 1, "batch_hash": f"{step + 7_000_000:016x}"},
                  **({"training_loss": nan} if step == 12480 else {})) for step in range(11995, 12486)]
    return _rollback(), rank1


@pytest.fixture(scope="module")
def judged_store(tmp_path_factory) -> Path:
    """The run of `_two_ranks` as the real server stored it and its judge judged it through step 12485 on both ranks."""
    import time

    from _judge_harness import JudgedServer, judged
    from tensorquill import flight

    base = tmp_path_factory.mktemp("judged")
    rank0, rank1 = _two_ranks()
    paths = [_write(base / "r0", rank0), _write(base / "r1", rank1, name=f"{RUN}.rank1")]
    server = JudgedServer(base / "store", 0, "--flush-steps", "1", "--flush-seconds", "0.2", "--watchdog-seconds", "0.3")
    try:
        for rank, path in enumerate(paths):
            flight.FlightSender(path, server.endpoint, RUN, rank, await_attempt=False).close(timeout=30.0)
        end = time.monotonic() + 90
        while time.monotonic() < end and not judged(base / "store", RUN, {0: 12485, 1: 12485}):
            time.sleep(0.25)
    finally:
        server.terminate()
    assert judged(base / "store", RUN, {0: 12485, 1: 12485})
    return base / "store" / "runs" / RUN


@needs_pyarrow
@needs_binary
@pytest.mark.parametrize("way", ["rank", "lookup", "folder"])
def test_one_rank_s_answer_carries_that_rank_s_guidance_and_its_own_batch(judged_store, way):
    rank_folder_1 = judged_store / "rank=1"
    if way == "folder":
        found = answer(mcp_server.Source(rank_folder_1), "get_incident", id="non_finite@12480")
    elif way == "lookup":
        found = answer(mcp_server.Source(judged_store), "get_incident", id=f"{RUN}/rank1/non_finite@12480")
    else:
        found = answer(mcp_server.Source(judged_store), "get_incident", id="non_finite@12480", rank=1)
    wanted = next(e["guidance"] for e in _report_of(rank_folder_1)["incidents"] if e["id"] == "non_finite@12480")
    assert found["guidance"] == wanted
    place = found["guidance"]["location"]
    assert (place["rank"], place["ranks"], place["attempt"]) == (1, [1], FIRST)
    assert (found["look_next_target"]["rank"], found["look_next_target"]["attempt"]) == (1, FIRST)
    assert f"{12480 + 7_000_000:016x}" in json.dumps(place["microbatch"])
    assert f"{12480:016x}" not in json.dumps(found["guidance"])


@needs_pyarrow
@needs_binary
@pytest.mark.parametrize("rank", [None, 0])
def test_a_kind_with_no_batch_keeps_the_attempt_its_stored_report_gives_it(judged_store, rank):
    found = answer(mcp_server.Source(judged_store), "get_incident", id="resume_incomplete@12000",
                   **({} if rank is None else {"rank": rank}))
    place = found["guidance"]["location"]
    assert (place["attempt"], place["attempt_known"]) == (SECOND, True)
    assert found["look_next_target"]["attempt"] == SECOND


@needs_pyarrow
@needs_binary
def test_every_guidance_of_a_judged_store_is_the_report_s_for_the_run_and_for_each_rank(judged_store):
    assert_every_guidance_is_the_report_s(judged_store)
    for rank in (0, 1):
        rank_folder_n = judged_store / f"rank={rank}"
        assert_every_guidance_is_the_report_s(judged_store, rank_folder_n, rank=rank)
        assert_every_guidance_is_the_report_s(judged_store, rank_folder_n, rank=rank, lookup=True)
        assert_every_guidance_is_the_report_s(rank_folder_n, rank_folder_n, rank=rank)


def _folder_of_two_ranks(folder: Path) -> Path:
    """`_two_ranks` written as a folder of records files, one file a rank."""
    rank0, rank1 = _two_ranks()
    _write(folder, rank0)
    _write(folder, rank1, name=f"{RUN}.rank1")
    return folder


def test_a_records_folder_is_refused_and_its_rank_s_file_gives_that_rank_s_report(tmp_path):
    """The incident tools refuse a folder of records files, so no guidance is given there; the rank's own records file
    gives what `tensorquill report <folder> --rank N` writes, which reports that file."""
    folder = _folder_of_two_ranks(tmp_path / "out")
    reply, found = ask(mcp_server.Source(folder), "get_incident", id="non_finite@12480", rank=1)
    assert found is None and "holds no rank=<n> folder" in reply["result"]["content"][0]["text"]
    path = folder / f"{RUN}.rank1.jsonl"
    found = answer(mcp_server.Source(path), "get_incident", id="non_finite@12480", rank=1)
    report = _report_of(path)
    assert found["guidance"] == next(e["guidance"] for e in report["incidents"] if e["id"] == "non_finite@12480")
    place = found["guidance"]["location"]
    assert (place["rank"], place["ranks"], place["attempt"]) == (1, [1], FIRST)
    assert (found["look_next_target"]["rank"], found["look_next_target"]["attempt"]) == (1, FIRST)
    assert f"{12480 + 7_000_000:016x}" in json.dumps(place["microbatch"])
    assert f"{12480:016x}" not in json.dumps(found["guidance"])


def test_saved_evidence_of_every_rank_read_for_one_rank_gives_no_guidance_and_says_why(tmp_path):
    from tensorquill import mcp_source

    folder = _folder_of_two_ranks(tmp_path / "out")
    path = tmp_path / "every.evidence.json"
    path.write_text(json.dumps(mcp_source.all_ranks_evidence(folder)), encoding="utf-8")
    source = mcp_server.Source(path)
    for asked in ({"rank": 1}, {"rank": 0}):
        found = answer(source, "get_incident", id="non_finite@12480", **asked)
        assert "guidance" not in found
        assert found["guidance_note"] == (
            f"Saved evidence of every rank is reported whole, never for one rank, so no guidance is given for rank"
            f" {asked['rank']} here; get_incident with this id and no `rank` gives the guidance of the ranks that"
            " show it.")
    whole = answer(source, "get_incident", id="non_finite@12480")
    assert "guidance_note" not in whole and whole["guidance"]["location"]["ranks"] == [0, 1]


@pytest.mark.parametrize("first", ["get_run_summary", "get_incident"])
def test_the_report_is_built_once_for_both_tools_whichever_asks_first(rolled, tmp_path, monkeypatch, first):
    built = []
    for name in ("_rank_file_report", "_read_sources"):
        real = getattr(rep, name)
        monkeypatch.setattr(rep, name, lambda *a, _real=real, _name=name, **k: built.append(_name) or _real(*a, **k))
    for path in (rolled, _saved_evidence(rolled, tmp_path / "alone")):
        source = mcp_server.Source(path)
        calls = {"get_run_summary": {}, "get_incident": {"id": "non_finite@12480"}}
        order = [first, *(name for name in calls if name != first)]
        for name in order:
            assert answer(source, name, **calls[name])
        for name in order:
            answer(source, name, **calls[name])
    assert built == ["_rank_file_report", "_read_sources"]


def test_a_step_its_attempt_wrote_twice_is_not_verified_and_says_why(tmp_path):
    source = mcp_server.Source(_write(tmp_path / "out", _rollback(twice=True)))
    found = answer(source, "get_incident", id="non_finite@12480")
    target = found["look_next_target"]
    assert target["verified"] is False and target["occurrences_at_step"] == 2
    assert target["reason"] == (f"attempt {SECOND} of rank 0 wrote step 12480 2 times, and which writing holds the"
                                " incident's row is not known: get_step_context with occurrence= reads each")
    assert [call["tool"] for call in found["look_next"]] == ["get_series"] * len(found["look_next"])
    run_calls(source, found["look_next"])


# --- The failure cases ----------------------------------------------------------------------------------------------


def test_a_signed_source_label_reaches_neither_the_guidance_nor_the_reply(tmp_path):
    path = tmp_path / "signed.evidence.json"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "s", "rank": 0, "samples": [], "incidents": [
        {"kind": "grad_spike", "step": 40, "attempt": 1, "grad_norm": 9.0, "baseline": 1.0, "ratio": 9.0,
         "parameters": [{"name": SIGNED, "grad_norm": 9.0}],
         "batch": {"rank": 0, "attempt": 1, "step": 40, "references": [{"url": SIGNED}], "incomplete": []}}]}),
        encoding="utf-8")
    source = mcp_server.Source(path)
    made = json.dumps(mcp_incidents.get_incident(source, {"id": "grad_spike@40"})["guidance"])
    reply = json.dumps(mcp_server.call_tool(source, 1, {"name": "get_incident", "arguments": {"id": "grad_spike@40"}}))
    for text in (made, reply):
        assert "fefefefefefefefe" not in text and "not-a-key" not in text and "X-Amz" not in text


def test_the_same_incident_from_a_plain_loop_and_from_lightning_is_followed_alike(tmp_path):
    """The records of a plain PyTorch loop and of Lightning's callback over the same training, with the loss of the
    last update made not finite in both, give the same guidance, the same target and the same calls: the follow-up
    reads the typed fields alone. The attempt and the clock, which differ between two processes, are set alike."""
    import os
    import subprocess
    import sys
    from importlib.util import find_spec

    if find_spec("lightning") is None:
        pytest.skip("Lightning is not installed")
    worker = Path(__file__).with_name("_integration_training.py").resolve()
    written = [tmp_path / side / "twins.rank0.jsonl" for side in ("integration", "plain")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(worker.parents[1] / "src"), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, worker, "lightning", *written], cwd=tmp_path, env=env, check=True, timeout=120)
    found = []
    for side, path in zip(("integration", "plain"), written):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for index, row in enumerate(records):
            row["attempt"], row["ts"] = 1, float(index)
        last = [row for row in records if "seq" not in row][-1]
        last["training_loss"]["value"] = "nan"
        capture = tmp_path / "read" / side / "twins.rank0.jsonl"
        capture.parent.mkdir(parents=True)
        capture.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        source = mcp_server.Source(capture)
        wanted = f"non_finite@{last['step']}"
        assert wanted in [entry["id"] for entry in answer(source, "list_incidents")["incidents"]]
        got = answer(source, "get_incident", id=wanted)
        assert got["look_next_target"]["verified"] is True and got["look_next_target"]["attempt"] == 1
        run_calls(source, got["look_next"])
        found.append(json.dumps({key: got[key] for key in ("guidance", "look_next_target", "look_next")},
                                sort_keys=True))
    assert found[0] == found[1]
