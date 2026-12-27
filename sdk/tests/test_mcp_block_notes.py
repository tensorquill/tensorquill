"""The notes of the blocks an MCP answer holds only sometimes: each stands inside its block (beside it, as
`<key>_note`, for a list or a mapping keyed by data), names the guide's topic that explains it, and is there only
when the block is, so it costs bytes only then. Nothing is appended to an answer's own `note`, and nothing of the
evidence the answer was made from is changed: the notes are the MCP answer's alone.
"""
from __future__ import annotations

import copy
import json
import re

import pytest

from tensorquill import evidence as ev
from tensorquill import mcp_guide, mcp_protocol, mcp_render, mcp_server

from test_mcp_evidence_blocks_and_freshness import call, document, expected, served

TOPIC = re.compile(re.escape(mcp_render.topic("@")).replace("@", r"(\w+)") + "$")
MAPPING = {"caller": 1, "scaler": 0}
LISTED = [{"rank": 0, "x": 1}]


def topic_of(note: str) -> str:
    """The topic a note names, which must be its last words and one of the guide's."""
    found = TOPIC.search(note)
    assert found, note
    assert found.group(1) in mcp_guide.TOPICS and mcp_guide.topic_text(found.group(1)), note
    return found.group(1)


def every_note_text() -> list[tuple[str, str]]:
    return [*((key, f"{words} {mcp_render.topic(name)}") for key, (words, name) in mcp_render.BLOCK_NOTES.items()),
            *((key, f"{words} {mcp_render.topic(name)}") for key, (words, name) in mcp_render.LIST_NOTES.items()),
            *((key, f"{words} {mcp_render.topic(name)}") for key, (words, name) in (
                ("batch", mcp_render.BATCH_NOTE), ("kind_checks", mcp_render.KIND_CHECKS_NOTE),
                ("attribution", mcp_render.ATTRIBUTION_NOTE), ("checked", mcp_render.CHECKED_NOTE),
                ("freshness", mcp_render.FRESHNESS_NOTE)))]


@pytest.mark.parametrize("key, note", every_note_text())
def test_each_note_is_one_line_that_ends_with_a_topic_the_guide_has(key, note):
    assert "\n" not in note, (key, note)
    topic_of(note)


@pytest.mark.parametrize("key", sorted(mcp_render.BLOCK_NOTES))
def test_a_mapping_block_carries_its_note_inside_it_only_when_it_is_there(key):
    words, name = mcp_render.BLOCK_NOTES[key]
    noted = mcp_render.with_notes({key: dict(MAPPING), "other": 1})
    assert noted == {key: {**MAPPING, "note": f"{words} {mcp_render.topic(name)}"}, "other": 1}
    assert topic_of(noted[key]["note"]) == name
    assert mcp_render.with_notes({"other": 1}) == {"other": 1}
    assert mcp_render.with_notes({key: {}}) == {key: {}}  # an empty block is no block


@pytest.mark.parametrize("key", sorted({*mcp_render.BLOCK_NOTES, *mcp_render.LIST_NOTES}))
def test_a_list_of_each_ranks_block_carries_its_note_beside_it_only_when_it_is_there(key):
    words, name = {**mcp_render.BLOCK_NOTES, **mcp_render.LIST_NOTES}[key]
    listed = f"{key}_by_rank"
    noted = mcp_render.with_notes({listed: copy.deepcopy(LISTED)})
    assert noted == {listed: LISTED, f"{listed}_note": f"{words} {mcp_render.topic(name)}"}
    assert mcp_render.with_notes({listed: []}) == {listed: []}
    assert f"{listed}_note" not in mcp_render.with_notes({"other": 1})


def test_a_block_keyed_by_data_gets_no_key_inside_it():
    """`moe_source` maps router names to entries and `kind_checks` maps kinds: a reader iterating them must meet only
    their names, so their notes stand beside them."""
    routers = {"router.a": {"form": "scores", "point": "dispatched"}}
    checks = {"replica_drift": {"note": ev.NO_PEER_WORDS}}
    noted = mcp_render.with_notes({"moe_source": copy.deepcopy(routers), "kind_checks": copy.deepcopy(checks)})
    assert noted["moe_source"] == routers and noted["kind_checks"] == checks
    assert topic_of(noted["kind_checks_note"]) == mcp_render.KIND_CHECKS_NOTE[1]
    assert "kind_checks_note" not in mcp_render.with_notes({"kinds": {"checked": []}})


def test_an_incident_s_batch_and_an_inconclusive_attribution_carry_their_notes():
    batch = {"rank": 0, "attempt": 1, "step": 4, "incomplete": []}
    inconclusive = [{"parameter": "w", "verdict": "inconclusive", "why": "no_strict_majority"}]
    attributed = [{"parameter": "w", "verdict": "attributed", "by": 2}]
    answer = mcp_render.with_notes({"incident": {"kind": "replica_drift", "attribution": inconclusive, "batch": batch}})
    assert answer["incident"]["batch"] == {**batch, "note": answer["incident"]["batch"]["note"]}
    assert topic_of(answer["incident"]["batch"]["note"]) == "incident"
    assert "association, not cause" in answer["incident"]["batch"]["note"]
    assert topic_of(answer["incident"]["attribution_note"]) == "ranks"
    assert answer["incident"]["attribution"] == inconclusive
    assert "attribution_note" not in mcp_render.with_notes({"incident": {"attribution": attributed}})["incident"]
    listed = mcp_render.with_notes({"incidents": [{"id": "a", "batch": batch}, {"id": "b"}]})["incidents"]
    assert "note" in listed[0]["batch"] and listed[1] == {"id": "b"}


def test_compare_runs_checked_carries_its_note_only_when_a_run_did_not_look_or_did_not_say():
    for checked in ({"differs": [{"kind": "grad_spike"}], "same": [], "not_said_by": []},
                    {"differs": [], "same": [], "not_said_by": ["B"]}):
        noted = mcp_render.with_notes({"checked": checked})["checked"]
        assert topic_of(noted["note"]) == "compare" and "`absent_from`" in noted["note"]
    alike = {"differs": [], "same": ["grad_spike"], "not_said_by": []}
    assert mcp_render.with_notes({"checked": alike}) == {"checked": alike}


def test_a_listed_run_s_freshness_carries_its_note_and_a_row_without_one_gets_none():
    row = {"run_id": "r", "freshness": {"current": False, "why": "records_newer"}}
    noted = mcp_render.with_notes({"runs": [row, {"run_id": "s"}]})["runs"]
    assert topic_of(noted[0]["freshness"]["note"]) == "records" and noted[1] == {"run_id": "s"}


@pytest.mark.parametrize("key", sorted(mcp_render.NOTED_BLOCKS))
def test_a_note_the_evidence_gives_gains_its_topic_wherever_the_block_stands_and_only_once(key):
    block = {"rows": 2, "note": "rows the server dropped"}
    answer = {key: dict(block), "rank": {key: dict(block)}, "runs": [{key: dict(block)}, {"run_id": "s"}]}
    noted = mcp_render.with_notes(answer)
    said = f"rows the server dropped. {mcp_render.topic(mcp_render.NOTED_BLOCKS[key])}"
    assert noted[key]["note"] == noted["rank"][key]["note"] == noted["runs"][0][key]["note"] == said
    assert mcp_render.with_notes(noted) == noted
    assert mcp_render.with_notes({key: 3}) == {key: 3}  # a count, not a block


def test_the_rank_counts_note_names_its_topic():
    counts = mcp_render._rank_counts({"judged_ranks": [0], "unknown_ranks": [1]})
    assert counts["note"].startswith("an unknown rank's report is not current") and topic_of(counts["note"]) == "ranks"


def test_no_note_is_appended_to_an_answer_s_own_note_and_the_evidence_is_not_changed():
    blocks = {key: dict(MAPPING) for key in mcp_render.BLOCK_NOTES}
    answer = {"note": "an answer's own words", **blocks, "kind_checks": {"k": {}},
              "skipped_updates_by_rank": copy.deepcopy(LISTED), "rows_not_newer": {"rows": 1, "note": "said"},
              "incident": {"batch": {"rank": 0}}, "checked": {"differs": [1]}, "runs": [{"freshness": {"current": False}}]}
    before = copy.deepcopy(answer)
    noted = mcp_render.with_notes(answer)
    assert answer == before
    assert noted["note"] == "an answer's own words"
    assert [key for key in noted if key not in answer] == ["skipped_updates_by_rank_note", "kind_checks_note"]


def test_through_the_server_each_block_carries_its_note_and_an_answer_without_them_has_none(tmp_path):
    """As an agent reads them, through `call_tool`: list_incidents on evidence with the blocks, and on evidence
    without them, whose answer holds no note of any block, no key ending `_note` that the blocks add, and the same
    top-level keys as before but for the blocks."""
    trend = {"first": 1.0, "first_step": 0, "growth": 2.0, "last": 3.0, "last_step": 9, "per_100_steps": 1.0,
             "points": 6, "series": "grad_norm"}
    with_blocks = document(skipped_updates={"caller": 1, "scaler": 0, "both": 0},
                           microbatches={"known": 3, "unknown": 0, "counts": {"2": 3}}, gradient_trend=trend)
    path = served(tmp_path, with_blocks, "with")
    stored = json.loads(path.read_text())
    listed = call(path, "list_incidents")
    for key in ("skipped_updates", "microbatches", "gradient_trend"):
        assert topic_of(listed[key]["note"]) == mcp_render.BLOCK_NOTES[key][1], key
        assert "note" not in stored[key], key  # the evidence file keeps its shape
    plain = {key: value for key, value in document().items() if key not in mcp_render.BLOCK_NOTES}
    bare = call(served(tmp_path, plain, "bare"), "list_incidents")
    blocks_alone = {key: value for key, value in bare.items() if key not in ("incidents_note", "observations_note")}
    assert mcp_render.topic("@").split("@")[0] not in json.dumps(blocks_alone)
    assert not [key for key in bare if key.endswith("_note") and key[:-5] in ("kind_checks", *(
        f"{name}_by_rank" for name in (*mcp_render.BLOCK_NOTES, *mcp_render.LIST_NOTES)))]
    assert set(listed) - set(bare) == {"skipped_updates", "microbatches", "gradient_trend"} - set(bare)


def test_the_guide_answer_and_a_plain_answer_get_no_notes(tmp_path):
    source = mcp_server.Source(tmp_path / "absent.jsonl")
    reply = mcp_server.call_tool(source, 1, {"name": "get_guide", "arguments": {"topic": "core"}})
    assert json.loads(reply["result"]["content"][0]["text"]) == {"topic": "core", "text": mcp_guide.topic_text("core")}


def test_a_tool_that_cuts_its_own_answer_counts_the_notes_and_keeps_its_order(tmp_path, monkeypatch):
    """get_incident cuts its own answer, its guidance first, when the answer would pass the reply cap. The notes are
    counted in that measure: with a request id long enough that the answer fits without its notes and not with them,
    only the guidance is cut, never the incident's `batch` or a measured block."""
    incident = expected("score_on_grad_spike_by_the_total")["incident"]
    assert incident.get("batch")
    source = mcp_server.Source(served(tmp_path, document(incidents=[incident])))
    request = {"name": "get_incident", "arguments": {"id": f"{incident['kind']}@{incident['step']}"}}

    def asked(request_id) -> tuple[int, dict]:
        reply = mcp_server.call_tool(source, request_id, request)
        assert reply["result"]["isError"] is False, reply
        line = json.dumps(reply, separators=(",", ":"), ensure_ascii=True)
        return len(line) + 1, json.loads(reply["result"]["content"][0]["text"])

    whole, answer = asked(1)
    assert "truncated" not in answer and "note" in answer["incident"]["batch"] and "guidance" in answer
    with monkeypatch.context() as bare:
        bare.setattr(mcp_protocol, "with_notes", lambda found: found)
        unnoted, _ = asked(1)
    notes = whole - unnoted
    assert notes > 2
    # The line grows by the id's length plus one: without its notes it fits, with them it would not.
    length = mcp_protocol.MAX_ANSWER_BYTES - whole - 1 + notes // 2
    size, cut = asked("x" * length)
    assert size <= mcp_protocol.MAX_ANSWER_BYTES
    assert cut.get("truncated") and all(part.startswith("guidance.") for part in cut["truncated"]), cut.get("truncated")
    assert cut["incident"] == answer["incident"]

