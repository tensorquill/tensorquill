"""The two notes an MCP answer carries beside its incidents: `observations_note` when an incident it carries is of
class observation, and `incidents_note` when its `incidents` list is empty. Each is one line, stands once beside the
incidents and never inside one, leaves the answer's own `note` as it was, and is kept by every cut for size. What the
notes say is not held here; that each names a topic the guide has is (`test_mcp_block_notes.py`).
"""
from __future__ import annotations

import copy
import json
from typing import Any

from tensorquill import mcp_incidents, mcp_protocol, mcp_render, mcp_server

from test_mcp_block_notes import topic_of
from test_mcp_evidence_blocks_and_freshness import call, document, expected, served

KEYS = ("observations_note", "incidents_note")


def observation(step: int = 60) -> dict[str, Any]:
    found = expected("score_on_grad_spike_by_the_total")["incident"]
    return {**found, "step": step}


def anomaly() -> dict[str, Any]:
    return expected("score_on_activation_spike")["incident"]


def notes_in(value: Any) -> int:
    """How many times either key stands anywhere in `value`."""
    if isinstance(value, dict):
        return sum(key in KEYS for key in value) + sum(notes_in(item) for item in value.values())
    if isinstance(value, list):
        return sum(notes_in(item) for item in value)
    return 0


def after(answer: dict[str, Any], key: str) -> str:
    """The key that stands right after `key` in the answer."""
    names = list(answer)
    return names[names.index(key) + 1]


def test_the_two_fixtures_are_of_the_classes_these_tests_need():
    assert mcp_render._class_of(observation()) == "observation"
    assert mcp_render._class_of(anomaly()) != "observation"


def test_a_list_with_an_observation_carries_the_note_once_beside_the_incidents_and_never_inside_one(tmp_path):
    path = served(tmp_path, document(incidents=[observation(), anomaly()]))
    listed = call(path, "list_incidents")
    assert {i["class"] for i in listed["incidents"]} >= {"observation"}
    assert after(listed, "incidents") == "observations_note" and "incidents_note" not in listed
    assert notes_in(listed) == 1 and notes_in(listed["incidents"]) == 0
    assert "\n" not in listed["observations_note"]
    assert topic_of(listed["observations_note"]) == mcp_render.OBSERVATIONS_NOTE[1]


def test_a_list_without_an_observation_carries_neither_note(tmp_path):
    listed = call(served(tmp_path, document(incidents=[anomaly()])), "list_incidents")
    assert listed["incidents"] and notes_in(listed) == 0


def test_each_page_carries_the_note_only_when_its_own_incidents_hold_an_observation(tmp_path):
    path = served(tmp_path, document(incidents=[observation(), anomaly()]))
    first = call(path, "list_incidents", {"limit": 1, "order": "priority"})
    second = call(path, "list_incidents", {"limit": 1, "order": "priority", "offset": 1})
    assert [i["class"] for i in first["incidents"]] != ["observation"] and notes_in(first) == 0
    assert [i["class"] for i in second["incidents"]] == ["observation"] and notes_in(second) == 1
    assert "observations_note" in second
    for page in (first, second):  # what was checked and how far it reaches stand on every page
        assert "not_checked" in page and "freshness" in page


def test_an_empty_list_carries_the_empty_note_whatever_the_filter_or_the_page(tmp_path):
    path = served(tmp_path, document(incidents=[observation()]))
    for arguments in ({"incident_class": "invariant"}, {"offset": 5}):
        listed = call(path, "list_incidents", arguments)
        assert listed["incidents"] == [], arguments
        assert after(listed, "incidents") == "incidents_note" and "observations_note" not in listed, arguments
        assert notes_in(listed) == 1 and "\n" not in listed["incidents_note"], arguments
        assert topic_of(listed["incidents_note"]) == mcp_render.INCIDENTS_NOTE[1], arguments
        assert "not_checked" in listed and "freshness" in listed, arguments
    assert "incidents_note" in call(served(tmp_path, document(), "none"), "list_incidents")


def test_get_incident_carries_the_note_beside_an_observation_and_not_beside_another_class(tmp_path):
    path = served(tmp_path, document(incidents=[observation(), anomaly()]))
    seen = call(path, "get_incident", {"id": "grad_spike@60"})
    assert after(seen, "incident") == "observations_note" and notes_in(seen) == 1
    other = call(path, "get_incident", {"id": f"{anomaly()['kind']}@{anomaly()['step']}"})
    assert notes_in(other) == 0


def test_the_answer_s_own_note_is_as_the_tool_made_it(tmp_path):
    path = served(tmp_path, document(incidents=[observation()]))
    for arguments in ({}, {"incident_class": "invariant"}):
        made = mcp_incidents.list_incidents(mcp_server.Source(path), arguments)
        sent = call(path, "list_incidents", arguments)
        assert sent.get("note") == made.get("note"), arguments


def test_a_stall_alone_is_an_observation_and_carries_the_note():
    stall = {"kind": "job_stalled", "step": None, "class": "observation"}
    noted = mcp_render.with_notes({"incidents": [stall]})
    assert mcp_render._class_of(stall) == "observation" and "observations_note" in noted


def test_the_incidents_of_a_rank_s_report_of_a_step_and_of_the_run_apart_count_and_other_shapes_do_not():
    for answer in ({"incidents": [], "rank": {"last_report": {"incidents": [observation()]}}},
                   {"incidents": [anomaly()], "run_incidents_apart": {"incidents": [observation()]}},
                   {"incidents_at_step": [observation()]}):
        assert "observations_note" in mcp_render.with_notes(copy.deepcopy(answer)), answer
    # by kind and run (compare_runs) and a rank's kinds (per_rank): not read, and nothing is added
    by_kind = {"incidents": {"grad_spike": {"runs": {"a": {"count": 1}}}}, "per_rank": [{"incidents": ["grad_spike"]}]}
    assert mcp_render.with_notes(copy.deepcopy(by_kind)) == by_kind


def test_a_note_a_tool_gave_its_incidents_is_kept_and_none_is_added_beside_it():
    """`get_step_context` and `get_run_summary` give their own `incidents_note`; the empty note never replaces it."""
    for answer in ({"incidents_at_step": [], "incidents_note": "the step was not judged"},
                   {"incidents": [], "incidents_note": "0 incident(s) were judged."},
                   {"incidents": [{"kind": "activation_spike", "step": 3}], "incidents_note": "1 incident(s) were judged."}):
        assert mcp_render.with_notes(copy.deepcopy(answer)) == answer


def test_a_cut_keeps_both_notes_and_takes_the_observations_note_out_with_the_last_observation():
    incidents = [anomaly(), *(observation(step) for step in range(60, 90))]
    answer = mcp_render.with_notes({"incidents": incidents, "incidents_omitted": 0, "not_checked": [],
                                    "freshness": {"current": True}, "padding": "x" * 400})
    assert "observations_note" in answer
    whole = len(json.dumps(answer))
    kept = mcp_protocol.fit(copy.deepcopy(answer), lambda payload: len(json.dumps(payload)) <= whole - 2_000)
    assert kept["truncated"] and len(kept["incidents"]) > 1
    assert kept["observations_note"] == answer["observations_note"]
    alone = mcp_protocol.fit(copy.deepcopy(answer), lambda payload: len(json.dumps(payload)) <= 1_400)
    assert [i["kind"] for i in alone["incidents"]] == [anomaly()["kind"]]
    assert "observations_note" not in alone
    empty = mcp_render.with_notes({"incidents": [], "not_checked": [], "freshness": {}, "padding": "x" * 4_000})
    small = mcp_protocol.fit(copy.deepcopy(empty), lambda payload: len(json.dumps(payload)) <= 1_000)
    assert small["truncated"] and small["incidents_note"] == empty["incidents_note"]
    assert "not_checked" in small and "freshness" in small


def test_a_long_list_cut_for_its_reply_keeps_the_note(tmp_path):
    path = served(tmp_path, document(incidents=[observation(step) for step in range(60, 110)]))
    whole = call(path, "list_incidents")
    sent = mcp_server.call_tool(mcp_server.Source(path), 1, {"name": "list_incidents", "arguments": {}})
    reply = mcp_server.call_tool(mcp_server.Source(path), 1, {"name": "list_incidents", "arguments": {}},
                                 margin=mcp_protocol.MAX_ANSWER_BYTES - len(json.dumps(sent)) // 2)
    cut = json.loads(reply["result"]["content"][0]["text"])
    assert cut["truncated"] and json.dumps(cut) != json.dumps(whole)
    assert cut["observations_note"] == whole["observations_note"]
    assert "not_checked" in cut and "freshness" in cut
