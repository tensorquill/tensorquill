"""`list_incidents` read to its end by following `pagination.next_call`: every incident once, in one order fixed over
the whole list before a page is cut from it, each reply line inside `MAX_ANSWER_BYTES` with its newline and the bytes
the transport adds (`margin`: 256 and 512 here).

The cases are 47 forms of incident on each of 128 ranks, 6,016 in all, in an all-ranks view written rank by rank:

- the reference fixture, whose forms each name one hostile layer of 44 characters: its walk is 55 pages;
- the forms of `test_mcp_bounded_replies.py` as they are, each naming 12 hostile layers of 220 characters;
- the failure cases: a selection that holds nothing, a last page that is partial, one class alone, one rank alone,
  an incident added between two pages, one replaced by another, a list that shrank under its cursor, a cursor that was
  not given, an incident too long for a line, and 47 incidents beside 128 rank summaries.

The ids expected, and their order, are worked out here from what the test wrote, never from an answer: an incident's
id is `<kind>@<step>`, numbered `#2` onwards in the order the evidence lists the same kind at the same step, so rank
`r` holds `#<r + 1>`; the order `priority` is by class (invariant, anomaly, observation, then any other), then step,
kind, rank and id; the order `default` is the evidence's own.
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Callable

import pytest

from tensorquill import mcp_server
from tensorquill.mcp_protocol import _private

from test_mcp_bounded_replies import CAP, MARGINS, MODERN, all_ranks, ask, expected, hostile, incident, kind_of, named_store, wire
from test_mcp_server import Client, needs_mcp
from test_mcp_wire_fixture import MAKE_WIRE

FORMS, RANKS = 47, 128
INVARIANT = [f for f in range(FORMS) if kind_of(f) != "grad_spike"]
OBSERVATION = [f for f in range(FORMS) if kind_of(f) == "grad_spike"]
CLASS_OF = {"non_finite": "invariant", "stalled_weights": "invariant", "grad_spike": "observation"}
CLASS_RANK = {"invariant": 0, "anomaly": 1, "observation": 2}
PAGINATION = {"order", "offset", "limit_requested", "returned", "total", "remaining", "has_more", "next_offset", "next_cursor", "next_call"}
NOT_A_CURSOR = "`cursor` is not a cursor list_incidents gave"
ENDED = {"remaining": 0, "has_more": False, "next_offset": None, "next_cursor": None, "next_call": None}


def name(form: int, rank: int) -> str:
    """The id of `form` on `rank`: rank 0 lists the kind at the step first, rank 1 second, and so on."""
    return f"{kind_of(form)}@{100 + form}" + ("" if rank == 0 else f"#{rank + 1}")


AS_WRITTEN = [name(f, r) for r in range(RANKS) for f in range(FORMS)]
BY_PRIORITY = [name(f, r) for f in (*INVARIANT, *OBSERVATION) for r in range(RANKS)]


def shaped(form: int, layers: int, length: int) -> dict:
    """An incident of `form`, shaped as `test_mcp_bounded_replies.incident` shapes its 47, naming `layers` hostile
    layers of `length` characters."""
    names, step = [hostile(j, length) for j in range(layers)], 100 + form
    if kind_of(form) == "non_finite":
        return {"kind": "non_finite", "class": "invariant", "step": step, "layers": names, "parameters": [], "scalars": {},
                "modules": [], "gradients": names[:50]}
    if kind_of(form) == "grad_spike":
        return {"kind": "grad_spike", "step": step, "grad_norm": 9.0, "baseline": 1.0, "ratio": 9.0, "spike_count": 1, "spike_steps": [step],
                "parameters": [{"name": n, "grad_norm": 8.9, "baseline": 0.4, "ratio": 22.25, "rising_since": 40} for n in names]}
    return {"kind": "stalled_weights", "step": step, "parameters": names, "stalled": layers, "with_gradients": layers,
            "consecutive": 3, "stalled_steps": 3, "stalled_total": layers, "onsets": [], "onsets_omitted": 0}


def group(form: int, rank: int, found: dict | None = None) -> dict:
    """One rank's incident of `form` as an all-ranks view holds it: by default the reference form, one name of 44
    characters."""
    return {"incident": shaped(form, 1, 44) if found is None else found, "kind": kind_of(form), "step": 100 + form, "ranks": [rank],
            "incident_rank": rank, "on_all_judged_ranks": False, "numbers_differ": False}


def storm(folder: Path, groups: list[dict] | None = None, ranks: int = RANKS) -> Path:
    """An all-ranks view of `ranks` rank summaries over `groups`: by default every rank's 47 reference forms, rank by
    rank."""
    groups = [group(f, r) for r in range(RANKS) for f in range(FORMS)] if groups is None else groups
    summaries = [{"rank": r, "detection": {"judged": True, "state": "current", "reason": hostile(r, 120)},
                  "last_step": 5000 + r, "attempt": 1, "incident_count": FORMS,
                  "not_checked": [{"check": "replica_drift", "reason": hostile(r, 150)}]} for r in range(ranks)]
    path = folder / "storm.evidence.json"
    path.write_text(json.dumps({
        "view": "all_ranks", "run_id": "r", "written_at_ms": 1, "incident_groups": groups, "run_incidents": [],
        "ranks": summaries, "rank_count": ranks, "world_size": ranks, "judged_ranks": list(range(ranks)),
        "unknown_ranks": [], "clean_ranks": [], "ranks_with_incidents": list(range(ranks))}), encoding="utf-8")
    return path


def of_fixed_length(folder: Path, length: int = 250) -> Path:
    """A folder under `folder` in which `storm.evidence.json` has a path of `length` characters. Every answer shows
    the path of the file it read, so the bytes left for the incidents would follow the length of the temporary
    folder's name, and the number of pages with them."""
    made = folder / ("p" * (length - len(str(folder)) - len("/storm.evidence.json") - 1))
    made.mkdir()
    return made


def rewrite(path: Path, document: dict) -> None:
    """Write `document` over `path` and move the file's time of change on by a second: the server keeps what it read
    while a file's size and time of change are the same, and a test must not depend on the clock for that."""
    before = path.stat().st_mtime_ns
    path.write_text(json.dumps(document), encoding="utf-8")
    os.utime(path, ns=(before + 10**9, before + 10**9))


def walk(source, arguments: dict, margin: int = 0, between=None) -> tuple[list[dict], list[dict], list[int]]:
    """Every page from `arguments` on, each next one asked for exactly as `next_call` gives it: the incidents in the
    order received, each page's `pagination`, and the bytes of each page's line with its newline and margin. Each page
    is checked on its own: the whole line fits, the block is whole, its counts agree with the incidents it holds, it
    stands where the pages before it ended (the first at the offset asked for), and it holds an incident while more
    follow."""
    listed, pages, sizes, call, start = [], [], [], {"tool": "list_incidents", "arguments": arguments}, arguments.get("offset", 0)
    while call is not None:
        assert len(pages) <= len(listed) + 1, "a page with more to follow held no incident"
        assert set(call) == {"tool", "arguments"} and call["tool"] == "list_incidents"
        reply, answer = ask(source, call["tool"], call["arguments"], request_id=len(pages) + 1, margin=margin)
        assert answer is not None, reply["result"]["content"][0]["text"][:400]
        sizes.append(wire(reply, margin))
        assert sizes[-1] <= CAP
        block = answer["pagination"]
        assert PAGINATION <= set(block) <= PAGINATION | {"snapshot_changed_since_cursor", "previous_total"}
        assert block["returned"] == len(answer["incidents"]) and block["offset"] == start + len(listed)
        assert block["remaining"] == block["total"] - block["offset"] - block["returned"] >= 0
        assert block["has_more"] is (block["remaining"] > 0)
        assert answer.get("incidents_omitted", 0) == answer["incident_count"] - block["returned"]
        if block["has_more"]:
            assert block["returned"] >= 1 and block["next_offset"] == block["offset"] + block["returned"]
            assert isinstance(block["next_cursor"], str) and block["next_cursor"].isascii() and block["next_cursor"].isalnum()
            assert block["next_call"] == {"tool": "list_incidents", "arguments": {"cursor": block["next_cursor"], "limit": block["limit_requested"]}}
        else:
            assert {key: block[key] for key in ENDED} == ENDED
        listed += answer["incidents"]
        pages.append(block)
        if between is not None:
            between(len(pages))
        call = block["next_call"]
    return listed, pages, sizes


def every_one_once_by_priority(listed: list[dict], pages: list[dict]) -> None:
    """The 6,016 of the storm: none missing, none twice, in the order worked out from the file, each with the kind,
    step, class and rank it was written with, and no page that begins with an earlier class than the one before it
    ended with."""
    ids = [i["id"] for i in listed]
    assert len(ids) == 6016 and len(set(ids)) == 6016 and set(ids) == set(AS_WRITTEN)
    assert ids == BY_PRIORITY
    assert [(i["kind"], i["step"], i["class"], i["on_ranks"]) for i in listed] == [
        (kind_of(f), 100 + f, CLASS_OF[kind_of(f)], str(r)) for f in (*INVARIANT, *OBSERVATION) for r in range(RANKS)]
    for block in pages[1:]:
        before, after = listed[block["offset"] - 1], listed[block["offset"]]
        assert CLASS_RANK.get(before["class"], 3) <= CLASS_RANK.get(after["class"], 3), (block["offset"], before["id"], after["id"])
    assert {block["order"] for block in pages} == {"priority"} and {block["total"] for block in pages} == {6016}
    assert "snapshot_changed_since_cursor" not in pages[0]
    assert all(block["snapshot_changed_since_cursor"] is False and "previous_total" not in block for block in pages[1:])


# --- The walks --------------------------------------------------------------------------------


@pytest.mark.parametrize("margin", MARGINS)
def test_the_reference_walk_of_6016_incidents_is_55_pages_with_every_incident_once_by_priority(tmp_path, margin):
    """No order is asked for and 200 incidents do not fit one line, so the list is by priority from its first page.

    The 55 pages are held like a golden file. The number is what the fitter gives for these forms: it moves when a
    key is added to every entry of the list, when the answer around the list grows, or when the order in which an
    answer is cut changes. It is then changed here on purpose. The file's path, which every answer shows, is given
    250 characters, so that the number does not follow the temporary folder's name; measured on Dec 25, 2026, paths
    of 230 to 270 characters give the same pages, the last of 33 incidents at a margin of 256 and of 75 at 512, far
    from both a page fewer and a page more, where a path of 86 characters left 9 on the last page. That each page is
    as long as the line allows is held apart, by the test below."""
    source = mcp_server.Source(storm(of_fixed_length(tmp_path)))
    _, first = ask(source, "list_incidents", {"limit": 200}, margin=margin)
    assert len(first["source"]["path"]) == 250
    listed, pages, _ = walk(source, {"limit": 200}, margin)
    every_one_once_by_priority(listed, pages)
    assert all(block["returned"] < 200 for block in pages)
    assert len(pages) == 55


@pytest.mark.parametrize("margin", MARGINS)
def test_the_walk_over_the_47_forms_of_12_long_names_on_128_ranks_returns_all_6016_once_by_priority(tmp_path, margin):
    """The forms of test_mcp_bounded_replies.py, each naming 12 layers of 220 characters: far fewer fit a line, and
    how many pages that makes is not held."""
    groups = [group(f, r, incident(f, 12)) for r in range(RANKS) for f in range(FORMS)]
    listed, pages, _ = walk(mcp_server.Source(storm(tmp_path, groups)), {"limit": 200}, margin)
    every_one_once_by_priority(listed, pages)
    for shown in listed:
        counts = {key: shown["where"][f"{key}_count"] for key in ("layers", "parameters", "gradients") if key in shown["where"]}
        assert counts in ({"layers": 12, "gradients": 12}, {"parameters": 12})


@pytest.mark.parametrize("margin", MARGINS)
def test_a_page_with_more_to_follow_holds_as_many_incidents_as_the_line_can(tmp_path, margin):
    """One more would not fit: the bytes of a page's line, with the bytes the next incident takes in a line (as the
    next page shows it, with the comma before it), pass the cap. 16 bytes are allowed for the counts and the cursor,
    which can be a digit or a few characters shorter or longer for a page of one more. Held for each page that is
    followed by a page the fitter cut too, so that both show their incidents cut the same way; and such a page says
    what it shows of what was asked for."""
    source = mcp_server.Source(storm(tmp_path))
    listed, pages, sizes = walk(source, {"limit": 200, "order": "priority"}, margin)
    held = 0
    for at, block in enumerate(pages[:-1]):
        following = pages[at + 1]
        if following["returned"] == min(200, following["total"] - following["offset"]):
            continue
        first = listed[following["offset"]]
        added = len(json.dumps(json.dumps(first, separators=(",", ":"), ensure_ascii=False))) - 2 + 1
        assert sizes[at] <= CAP < sizes[at] + added + 16, (at, sizes[at], added)
        held += 1
    assert held >= 50
    _, answer = ask(source, "list_incidents", {"limit": 200, "order": "priority"}, margin=margin)
    assert f"incidents: {pages[0]['returned']} of 200 items shown" in answer["truncated"]


def test_a_page_cut_to_one_incident_keeps_its_pagination_whole_and_cuts_another_part_of_the_answer(tmp_path):
    """`pagination` is never cut. A margin of 45,700 bytes leaves room for one incident and less: the fitter cuts the
    rank summaries' entries and keeps the block whole, so the walk goes on from its `next_call`. Measured on Dec 26,
    2026 with the file's path of 250 characters: from a margin of 45,525 to 45,850 bytes the page holds one incident
    and the block is whole, and with the block not held its `next_offset`, `next_cursor` and `next_call` are cut."""
    margin = 45_700
    source = mcp_server.Source(storm(of_fixed_length(tmp_path)))
    reply, first = ask(source, "list_incidents", {"limit": 200}, margin=margin)
    assert first is not None and wire(reply, margin) <= CAP
    block = first["pagination"]
    assert PAGINATION <= set(block) <= PAGINATION | {"snapshot_changed_since_cursor", "previous_total"}, first["truncated"]
    assert block["returned"] == len(first["incidents"]) == 1 and block["has_more"] and block["next_offset"] == 1
    assert block["next_call"] == {"tool": "list_incidents", "arguments": {"cursor": block["next_cursor"], "limit": 200}}
    assert any(note.startswith("ranks: ") for note in first["truncated"]), first["truncated"]
    assert not any(note.startswith("pagination") for note in first["truncated"]), first["truncated"]
    _, second = ask(source, "list_incidents", block["next_call"]["arguments"], request_id=2, margin=margin)
    assert second["pagination"]["offset"] == 1
    assert [i["id"] for i in first["incidents"] + second["incidents"]] == BY_PRIORITY[:1 + len(second["incidents"])]


def test_the_default_order_is_kept_when_it_is_asked_for_and_when_the_page_fits(tmp_path):
    """The evidence's own order: for a page that fits with no order given, and for a whole walk when `default` is
    asked for, also where a page does not fit."""
    source = mcp_server.Source(storm(tmp_path))
    _, answer = ask(source, "list_incidents", {}, margin=512)
    assert [i["id"] for i in answer["incidents"]] == AS_WRITTEN[:50] and answer["pagination"]["order"] == "default"
    listed, pages, _ = walk(source, {"limit": 200, "order": "default", "offset": 5000}, 512)
    assert [i["id"] for i in listed] == AS_WRITTEN[5000:] and len(pages) > 5
    assert {block["order"] for block in pages} == {"default"} and all(block["returned"] < 200 for block in pages[:-1])


def test_the_servers_own_lines_carry_the_walk_of_the_6016_to_its_end(tmp_path):
    """Through a server process on the MCP SDK, on a connection with a handshake and on one of the 2026-07-28
    revision, each `next_call` sent as it was received: every line as read, with its newline, inside the cap, and the
    6,016 ids in the order worked out from the file."""
    needs_mcp()
    path = storm(tmp_path)
    for revision in ("handshake", "2026-07-28"):
        meta = {"_meta": MODERN} if revision == "2026-07-28" else {}
        (tmp_path / revision).mkdir()
        client = Client(path, cwd=tmp_path / revision, log=tmp_path / f"{revision}.log")
        try:
            if not meta:
                client.initialize()
            ids, call, pages = [], {"tool": "list_incidents", "arguments": {"limit": 200}}, 0
            while call is not None:
                pages += 1
                assert pages <= 200
                client.send_line(json.dumps({"jsonrpc": "2.0", "id": pages, "method": "tools/call",
                                             "params": {"name": call["tool"], "arguments": call["arguments"], **meta}}).encode())
                reply = client.read()
                assert reply["id"] == pages and reply["result"]["isError"] is False and wire(reply, 0) <= CAP
                answer = json.loads(reply["result"]["content"][0]["text"])
                assert answer["pagination"]["offset"] == len(ids) and answer["pagination"]["returned"] == len(answer["incidents"])
                ids += [i["id"] for i in answer["incidents"]]
                call = answer["pagination"]["next_call"]
            assert client.close() == 0
        finally:
            client.kill()
        assert ids == BY_PRIORITY, revision


def test_a_capture_and_a_run_folder_are_walked_as_an_evidence_file_is(tmp_path):
    """A capture judged at each call: a gradient spike planted at step 40 and a value that is not finite at step 60,
    one a page, in the order found and by priority. A run folder of a store, written by hand: rank 0's 51 incidents
    and rank 1's one, twenty a page, by step."""
    rows = MAKE_WIRE.dense("walked", 80, (40, "blocks.1.weight", 50.0))
    rows[60]["layers"]["blocks.2"]["mean"] = "nan"
    capture = tmp_path / "walked.rank0.jsonl"
    capture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for order, ids in (("default", ["grad_spike@40", "non_finite@60"]), ("priority", ["non_finite@60", "grad_spike@40"])):
        listed, pages, _ = walk(mcp_server.Source(capture), {"limit": 1, "order": order}, 256)
        assert [i["id"] for i in listed] == ids and [block["returned"] for block in pages] == [1, 1]
    listed, pages, _ = walk(mcp_server.Source(named_store(tmp_path)), {"limit": 20, "order": "priority"}, 256)
    assert [i["id"] for i in listed] == [f"non_finite@{step}" for step in (*range(1, 52), 58)]
    assert [block["returned"] for block in pages] == [20, 20, 12] and listed[-1]["on_ranks"] == "1"


# --- The failure cases --------------------------------------------------------------------------


def test_an_empty_selection_is_one_page_with_nothing_to_follow(tmp_path):
    """A class no incident has, a rank's incidents of such a class, an offset at the end and one past it, and a file
    with no incident: no incident, nothing to follow, and the counts of the run or the rank as they are."""
    source = mcp_server.Source(storm(tmp_path))
    for arguments in ({"incident_class": "anomaly"}, {"incident_class": "unclassified", "rank": 3}, {"offset": 6016}, {"offset": 9999, "order": "priority"}):
        _, answer = ask(source, "list_incidents", arguments, margin=512)
        block = answer["pagination"]
        assert answer["incidents"] == [] and block["returned"] == 0 and {key: block[key] for key in ENDED} == ENDED
        assert block["total"] == (0 if "incident_class" in arguments else 6016) and block["offset"] == arguments.get("offset", 0)
        assert answer["incident_count"] == (47 if "rank" in arguments else 6016) == answer["incidents_omitted"]
    path = tmp_path / "none.evidence.json"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "r", "incidents": [], "samples": []}))
    _, answer = ask(mcp_server.Source(path), "list_incidents", {})
    assert answer["pagination"] == {"order": "default", "offset": 0, "limit_requested": 50, "returned": 0, "total": 0, **ENDED}
    assert answer["incident_count"] == 0 and "incidents_omitted" not in answer


def test_the_last_page_is_partial_and_ends_the_walk(tmp_path):
    """141 incidents, 40 a page: three whole pages and one of 21, which has nothing to follow."""
    source = mcp_server.Source(storm(tmp_path, [group(f, r) for r in range(3) for f in range(FORMS)], ranks=3))
    listed, pages, _ = walk(source, {"limit": 40, "order": "priority"})
    assert [block["returned"] for block in pages] == [40, 40, 40, 21]
    assert [block["remaining"] for block in pages] == [101, 61, 21, 0]
    assert [i["id"] for i in listed] == [name(f, r) for f in (*INVARIANT, *OBSERVATION) for r in range(3)]


@pytest.mark.parametrize("margin", MARGINS)
def test_the_observations_alone_are_walked_to_their_end(tmp_path, margin):
    """`incident_class`: the 2,048 gradient spikes and nothing else, with the run's own counts beside them."""
    source = mcp_server.Source(storm(tmp_path))
    listed, pages, _ = walk(source, {"limit": 200, "incident_class": "observation"}, margin)
    assert [i["id"] for i in listed] == [name(f, r) for f in OBSERVATION for r in range(RANKS)] and len(listed) == 2048
    assert {i["class"] for i in listed} == {"observation"} and {block["total"] for block in pages} == {2048}
    _, answer = ask(source, "list_incidents", {"incident_class": "observation"}, margin=margin)
    assert answer["incident_count"] == 6016 and answer["by_class"] == {"invariant": ["non_finite", "stalled_weights"], "observation": ["grad_spike"]}
    assert answer["incidents_omitted"] == 6016 - 50 and answer["pagination"]["remaining"] == 2048 - 50


@pytest.mark.parametrize("margin", MARGINS)
def test_one_ranks_incidents_are_walked_with_the_rank_kept_by_the_cursor(tmp_path, margin):
    """Rank 77 of the 128: its 47 by priority, seven a page. No call after the first names the rank."""
    source = mcp_server.Source(storm(tmp_path))
    listed, pages, _ = walk(source, {"rank": 77, "limit": 7, "order": "priority"}, margin)
    assert [i["id"] for i in listed] == [name(f, 77) for f in (*INVARIANT, *OBSERVATION)]
    assert [block["returned"] for block in pages] == [7] * 6 + [5] and {block["total"] for block in pages} == {47}
    assert all("rank" not in block["next_call"]["arguments"] for block in pages[:-1])
    listed, _, _ = walk(source, {"rank": 77, "limit": 200, "order": "default", "incident_class": "invariant"}, margin)
    assert [i["id"] for i in listed] == [name(f, 77) for f in INVARIANT]


def test_an_incident_added_between_two_pages_is_reported_with_the_length_before(tmp_path):
    """6,016 become 6,017 after the second page: the third says the list changed and that it held 6,016, and gives a
    cursor for the list as it is now; the pages after it say nothing changed."""
    path = storm(tmp_path)
    document = json.loads(path.read_text())

    def grow(page: int) -> None:
        if page == 2:
            rewrite(path, {**document, "incident_groups": [*document["incident_groups"], group(0, 3)]})

    _, pages, _ = walk(mcp_server.Source(path), {"limit": 200, "order": "priority"}, 512, between=grow)
    assert [block.get("snapshot_changed_since_cursor") for block in pages[:4]] == [None, False, True, False]
    assert pages[2]["previous_total"] == 6016 and pages[2]["total"] == 6017 and pages[1]["total"] == 6016
    assert all(block["snapshot_changed_since_cursor"] is False and "previous_total" not in block for block in pages[3:])
    assert all(block["total"] == 6017 for block in pages[2:])


def test_an_incident_replaced_by_another_between_two_pages_is_reported_though_the_length_is_the_same(tmp_path):
    """Still 6,016: the last incident replaced by one of another kind, and by the same id on another rank. Both are
    reported, with 6,016 as the length before; the file put back as it was is not."""
    path = storm(tmp_path)
    source = mcp_server.Source(path)
    document = json.loads(path.read_text())
    _, first = ask(source, "list_incidents", {"limit": 200, "order": "priority"})
    following = first["pagination"]["next_call"]["arguments"]
    groups = document["incident_groups"]
    for change, last in (("another incident", group(0, 127)), ("another rank", {**groups[-1], "ranks": [126], "incident_rank": 126})):
        rewrite(path, {**document, "incident_groups": [*groups[:-1], last]})
        _, second = ask(source, "list_incidents", following)
        block = second["pagination"]
        assert block["total"] == 6016 and block["snapshot_changed_since_cursor"] is True and block["previous_total"] == 6016, change
        assert block["offset"] == first["pagination"]["returned"] and block["returned"] >= 1
    rewrite(path, document)
    _, second = ask(source, "list_incidents", following)
    assert second["pagination"]["snapshot_changed_since_cursor"] is False and "previous_total" not in second["pagination"]


def test_a_cursor_past_the_end_of_a_list_that_shrank_is_an_empty_page_that_says_so(tmp_path):
    """94 incidents, 60 listed, then the file holds 47: the cursor stands past the end. No error: an empty page with
    nothing to follow, which says the list changed and that it held 94."""
    path = storm(tmp_path, [group(f, r) for r in range(2) for f in range(FORMS)], ranks=2)
    source = mcp_server.Source(path)
    document = json.loads(path.read_text())
    _, first = ask(source, "list_incidents", {"limit": 60, "order": "default"})
    assert first["pagination"]["returned"] == 60 and first["pagination"]["remaining"] == 34
    rewrite(path, {**document, "incident_groups": document["incident_groups"][:FORMS]})
    reply, second = ask(source, "list_incidents", first["pagination"]["next_call"]["arguments"])
    assert reply["result"]["isError"] is False and second["incidents"] == [] and second["incident_count"] == 47
    assert second["pagination"] == {"order": "default", "offset": 60, "limit_requested": 60, "returned": 0, "total": 47, **ENDED,
                                    "snapshot_changed_since_cursor": True, "previous_total": 94}


def _attempt_found(rank: int, attempt: int, step: int) -> dict:
    """A value that is not finite at `step`, as a judge's report gives it when `attempt` of `rank` found it: with the
    attempt the judge adds and the batch it was found in."""
    return {"kind": "non_finite", "step": step, "layers": ["blocks.0"], "gradients": [], "attempt": attempt,
            "batch": {"rank": rank, "attempt": attempt, "step": step, "step_skipped": False, "microbatches": 1,
                      "train_batches": 1, "batch_hash": None, "references": [],
                      "incomplete": ["hash_unavailable", "references_unavailable"]}}


@pytest.mark.parametrize("ranks, resumed", [(1, (0,)), (2, (0, 1)), (2, (1,))])
def test_a_later_attempt_that_finds_the_same_incidents_again_is_a_change_of_the_list(tmp_path, ranks, resumed):
    """A run folder of a store: each rank's attempt 1 finds a value that is not finite at steps 10 and 50, and a
    cursor is taken after the first. A second session that resumes after step 59 and finds nothing more leaves the
    list as it was: the cursor goes on with attempt 1's incident at 50. One that resumes from step 40 instead and
    meets the value at 50 again, on every rank or on rank 1 alone, whose incident is not the one the group shows,
    holds the same ids on the same ranks, but the incident at 50 is its own: the cursor says the list changed, with
    the length it had, and hands it over as an incident of the list as it is now."""
    from test_mcp_server import RUN, report

    run = tmp_path / "store" / "runs" / RUN

    def write(rank: int, attempt: int, first: int, last: int, incidents: list[dict]) -> None:
        held = run / f"rank={rank}" / f"attempt={attempt}"
        held.mkdir(parents=True, exist_ok=True)
        for part in held.iterdir():
            part.unlink()
        (held / f"part-{first}-{last}.parquet").write_bytes(b"")
        path = run / f"rank={rank}" / "incidents.json"
        before = path.stat().st_mtime_ns if path.exists() else None
        path.write_text(json.dumps({**report(rank, incidents, last), "run_id": RUN, "attempt": attempt}), encoding="utf-8")
        if before is not None:
            os.utime(path, ns=(before + 10**9, before + 10**9))

    for rank in range(ranks):
        write(rank, 1, 0, 59, [_attempt_found(rank, 1, 10), _attempt_found(rank, 1, 50)])
    (run / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "summary": "finished", "world_size": ranks,
        "ranks": [{"rank": rank, "state": "finished", "last_step": 59} for rank in range(ranks)]}), encoding="utf-8")
    source = mcp_server.Source(run)
    _, first = ask(source, "list_incidents", {"limit": 1})
    assert [i["id"] for i in first["incidents"]] == ["non_finite@10"] and first["pagination"]["total"] == 2
    following = first["pagination"]["next_call"]["arguments"]

    for rank in range(ranks):
        write(rank, 2, 60, 79, [_attempt_found(rank, 1, 10), _attempt_found(rank, 1, 50)])
    _, kept = ask(source, "list_incidents", following)
    assert [(i["id"], i["batch"]["attempt"]) for i in kept["incidents"]] == [("non_finite@50", 1)]
    assert kept["pagination"]["snapshot_changed_since_cursor"] is False and "previous_total" not in kept["pagination"]

    for rank in resumed:
        write(rank, 2, 40, 59, [_attempt_found(rank, 1, 10), _attempt_found(rank, 2, 50)])
    _, second = ask(source, "list_incidents", following)
    assert [(i["id"], i["batch"]["attempt"]) for i in second["incidents"]] == [("non_finite@50", 2 if 0 in resumed else 1)]
    assert second["incident_count"] == 2 and second["ranks"]["judged"]["count"] == ranks
    assert {key: second["pagination"].get(key) for key in ("total", "snapshot_changed_since_cursor", "previous_total")} == {
        "total": 2, "snapshot_changed_since_cursor": True, "previous_total": 2}


def test_a_later_attempt_s_incident_in_one_rank_s_evidence_is_a_change_of_the_list(tmp_path):
    """One rank's evidence file: a value that is not finite at steps 10 and 50, found by attempt 1, and a cursor taken
    after the first. The file written again with the incident at 50 found by attempt 2 holds the same ids: the cursor
    says the list changed, with the length it had."""
    path = tmp_path / "rank0.evidence.json"

    def written(attempt: int) -> None:
        before = path.stat().st_mtime_ns if path.exists() else None
        path.write_text(json.dumps({"schema_version": 1, "run_id": "r", "rank": 0, "samples": [], "not_checked": [],
                                    "incidents": [_attempt_found(0, 1, 10), _attempt_found(0, attempt, 50)]}), encoding="utf-8")
        if before is not None:
            os.utime(path, ns=(before + 10**9, before + 10**9))

    written(1)
    source = mcp_server.Source(path)
    _, first = ask(source, "list_incidents", {"limit": 1})
    following = first["pagination"]["next_call"]["arguments"]
    written(2)
    _, second = ask(source, "list_incidents", following)
    assert [(i["id"], i["batch"]["attempt"]) for i in second["incidents"]] == [("non_finite@50", 2)]
    assert {key: second["pagination"].get(key) for key in ("total", "snapshot_changed_since_cursor", "previous_total")} == {
        "total": 2, "snapshot_changed_since_cursor": True, "previous_total": 2}


def _stalled(attempt: int, step: int) -> dict:
    """Weights that stopped moving at `step`, as a judge's report gives it when `attempt` found it: a kind that names
    no attempt of its own, with the attempt the judge adds, which the reader takes out."""
    return {"kind": "stalled_weights", "step": step, "parameters": ["blocks.0.weight"], "attempt": attempt}


def _not_finite_cut(attempt: int, step: int, rank: int, how: str) -> dict:
    """A value that is not finite at `step` found by `attempt`, with its batch cut from the report (`cut`, as a report
    over the intake's cap) or held with a batch the reader drops because it does not name this incident (`dropped`)."""
    found = _attempt_found(rank, attempt, step)
    if how == "cut":
        return {k: v for k, v in found.items() if k != "batch"}
    return {**found, "batch": {**found["batch"], "step": step + 1}}


def _store_run(tmp_path: Path, ranks: int, found: Callable[[int, int, int], dict]):
    """A run folder of a store whose ranks' attempt 1 each find `found(rank, attempt, step)` at steps 10 and 50, a
    source on it, and how a later session of a rank is written (`write(rank, attempt, first, last, incidents)`)."""
    from test_mcp_server import RUN, report

    run = tmp_path / "store" / "runs" / RUN

    def write(rank: int, attempt: int, first: int, last: int, incidents: list[dict]) -> None:
        held = run / f"rank={rank}" / f"attempt={attempt}"
        held.mkdir(parents=True, exist_ok=True)
        for part in held.iterdir():
            part.unlink()
        (held / f"part-{first}-{last}.parquet").write_bytes(b"")
        path = run / f"rank={rank}" / "incidents.json"
        before = path.stat().st_mtime_ns if path.exists() else None
        path.write_text(json.dumps({**report(rank, incidents, last), "run_id": RUN, "attempt": attempt}), encoding="utf-8")
        if before is not None:
            os.utime(path, ns=(before + 10**9, before + 10**9))

    for rank in range(ranks):
        write(rank, 1, 0, 59, [found(rank, 1, 10), found(rank, 1, 50)])
    (run / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "summary": "finished", "world_size": ranks,
        "ranks": [{"rank": rank, "state": "finished", "last_step": 59} for rank in range(ranks)]}), encoding="utf-8")
    return mcp_server.Source(run), write


CHANGED = {"total": 2, "snapshot_changed_since_cursor": True, "previous_total": 2}


def _after_cursor(source, write, changes) -> tuple[dict, dict]:
    """The first page of one incident and its cursor, then each `write(...)` of `changes`, then the cursor's call:
    the first page and the one the cursor gives."""
    _, first = ask(source, "list_incidents", {"limit": 1})
    assert first["pagination"]["total"] == 2 and first["pagination"]["has_more"]
    for change in changes:
        write(*change)
    _, second = ask(source, "list_incidents", first["pagination"]["next_call"]["arguments"])
    return first, second


def _block(answer: dict) -> dict:
    return {key: answer["pagination"].get(key) for key in ("total", "snapshot_changed_since_cursor", "previous_total")}


@pytest.mark.parametrize("ranks, resumed", [(1, (0,)), (2, (0, 1)), (2, (1,))])
def test_a_later_attempt_that_finds_an_incident_that_names_no_attempt_again_is_a_change_of_the_list(tmp_path, ranks, resumed):
    """Weights that stopped moving, a kind whose incident names no attempt, found at steps 10 and 50 by attempt 1 of
    each rank, and a cursor taken after the first. A second session that resumes from step 40 and finds the stall at
    50 again, on every rank or on rank 1 alone, whose incident is not the one the group shows, holds the same ids on
    the same ranks: the cursor says the list changed, with the length it had, from the attempts the judge wrote."""
    source, write = _store_run(tmp_path, ranks, lambda rank, attempt, step: _stalled(attempt, step))
    first, second = _after_cursor(source, write, [(rank, 2, 40, 59, [_stalled(1, 10), _stalled(2, 50)]) for rank in resumed])
    assert [i["id"] for i in first["incidents"]] == ["stalled_weights@10"]
    assert [i["id"] for i in second["incidents"]] == ["stalled_weights@50"] and "attempt" not in second["incidents"][0]
    assert _block(second) == CHANGED


@pytest.mark.parametrize("how", ["cut", "dropped"])
def test_a_later_attempt_s_incident_whose_batch_is_not_held_is_a_change_of_the_list(tmp_path, how):
    """A value that is not finite, a kind held with its batch, whose batch is not there: cut from the report, or
    dropped by the reader since it names another step. A second session that resumes from step 40 and finds it at 50
    again is a change of the list, read from the attempt the judge wrote."""
    source, write = _store_run(tmp_path, 1, lambda rank, attempt, step: _not_finite_cut(attempt, step, rank, how))
    _, second = _after_cursor(source, write, [(0, 2, 40, 59, [_not_finite_cut(1, 10, 0, how), _not_finite_cut(2, 50, 0, how)])])
    assert [i["id"] for i in second["incidents"]] == ["non_finite@50"] and _block(second) == CHANGED


def test_another_rank_s_batch_of_a_later_attempt_in_a_saved_all_ranks_view_is_a_change_of_the_list(tmp_path):
    """A saved all-ranks view, which keeps none of the attempts a judge wrote: a value that is not finite at steps 10
    and 50 on ranks 0 and 1, each rank's batch of attempt 1, and a cursor after the first. The view written again with
    rank 1's batch at 50 of attempt 2, rank 0's as it was: the cursor says the list changed, from `batches_by_rank`."""
    def groups(later: int) -> list[dict]:
        return [{"incident": {k: v for k, v in _attempt_found(0, 1, step).items() if k != "attempt"}, "kind": "non_finite",
                 "step": step, "ranks": [0, 1], "incident_rank": 0, "on_all_judged_ranks": True, "numbers_differ": False,
                 "batches_by_rank": [_attempt_found(0, 1, step)["batch"], _attempt_found(1, attempt, step)["batch"]]}
                for step, attempt in ((10, 1), (50, later))]

    path = storm(tmp_path, groups(1), ranks=2)
    source = mcp_server.Source(path)
    _, first = ask(source, "list_incidents", {"limit": 1})
    rewrite(path, {**json.loads(path.read_text()), "incident_groups": groups(2)})
    _, second = ask(source, "list_incidents", first["pagination"]["next_call"]["arguments"])
    assert [i["id"] for i in second["incidents"]] == ["non_finite@50"] and _block(second) == CHANGED


@pytest.mark.parametrize("ranks, resumed", [(1, (0,)), (2, (1,)), (2, (0, 1))])
def test_a_later_attempt_that_finds_nothing_listed_again_leaves_the_list_as_it_was(tmp_path, ranks, resumed):
    """The stall at steps 10 and 50 of attempt 1, a cursor after the first, then a second session that resumes after
    step 59 and finds nothing: the judge gives both incidents attempt 1 still, so the cursor goes on with the list as
    it was, though the newest attempt of each rank that resumed is 2."""
    source, write = _store_run(tmp_path, ranks, lambda rank, attempt, step: _stalled(attempt, step))
    _, second = _after_cursor(source, write, [(rank, 2, 60, 79, [_stalled(1, 10), _stalled(1, 50)]) for rank in resumed])
    assert [i["id"] for i in second["incidents"]] == ["stalled_weights@50"]
    assert second["pagination"]["snapshot_changed_since_cursor"] is False and "previous_total" not in second["pagination"]


def test_a_later_attempt_that_does_not_find_a_listed_incident_again_shortens_the_list(tmp_path):
    """The stall at steps 10 and 50 of attempt 1, a cursor after the first, then a second session that resumes from
    step 40 and does not stall: the incident at 50 is gone, the one at 10 is attempt 1's still. The list is one
    incident long: the cursor stands at its end, an empty page that says the list changed and held 2."""
    source, write = _store_run(tmp_path, 1, lambda rank, attempt, step: _stalled(attempt, step))
    _, second = _after_cursor(source, write, [(0, 2, 40, 59, [_stalled(1, 10)])])
    assert second["incidents"] == [] and second["incident_count"] == 1
    assert {**_block(second), "has_more": second["pagination"]["has_more"]} == {
        "total": 1, "snapshot_changed_since_cursor": True, "previous_total": 2, "has_more": False}


@pytest.mark.parametrize("resumed_from, stalls, changed", [(40, True, True), (60, False, False)])
def test_a_capture_s_later_attempt_that_finds_an_incident_that_names_no_attempt_again(tmp_path, resumed_from, stalls, changed):
    """One rank's capture: a value that is not finite at step 10 and weights that stop moving from step 41, found at
    43, by attempt 1 through step 59, listed in the order `priority` with a cursor after the first. Attempt 2 that
    resumes from step 40 and stalls again holds the same ids, and the cursor says the list changed, from the attempt
    of the record at the stall's step; one that resumes after step 59 and does not stall leaves the list as it was."""
    from test_mcp_server import dense, write_capture

    path = tmp_path / "rank0.jsonl"

    def records(attempt: int, first: int, last: int, stall: bool) -> list[dict]:
        made = [record for record in dense(last + 1) if record["step"] >= first]
        for record in made:
            record["attempt"] = attempt
            if record["step"] == 10:
                record["layers"]["blocks.0"]["mean"] = "nan"
            if stall and record["step"] >= 41:
                record["weights_unchanged"] = ["blocks.1.weight"]
        return made

    held = records(1, 0, 59, True)
    write_capture(path, held)
    source = mcp_server.Source(path)
    _, first = ask(source, "list_incidents", {"limit": 1, "order": "priority"})
    assert [i["id"] for i in first["incidents"]] == ["non_finite@10"] and first["pagination"]["total"] == 2
    before = path.stat().st_mtime_ns
    write_capture(path, held + records(2, resumed_from, resumed_from + 19, stalls))
    os.utime(path, ns=(before + 10**9, before + 10**9))
    _, second = ask(source, "list_incidents", first["pagination"]["next_call"]["arguments"])
    assert [i["id"] for i in second["incidents"]] == ["stalled_weights@43"]
    assert _block(second) == (CHANGED if changed else {"total": 2, "snapshot_changed_since_cursor": False, "previous_total": None})


@pytest.mark.parametrize("margin", MARGINS)
def test_forty_seven_incidents_beside_128_rank_summaries_are_one_page_in_the_order_written(tmp_path, margin):
    """The 47 that fit one answer: all of them, in the evidence's order, and a block that says there is no more."""
    _, answer = ask(mcp_server.Source(all_ranks(tmp_path)), "list_incidents", {}, margin=margin)
    assert [(i["id"], i["kind"], i["step"]) for i in answer["incidents"]] == expected(47)
    assert answer["pagination"] == {"order": "default", "offset": 0, "limit_requested": 50, "returned": 47, "total": 47, **ENDED}
    assert "incidents_omitted" not in answer and answer["incident_count"] == 47


# --- The cursor, and what cannot be listed ------------------------------------------------------


def _refused(source, arguments) -> str:
    reply, answer = ask(source, "list_incidents", arguments)
    assert answer is None
    return reply["result"]["content"][0]["text"]


def test_a_cursor_that_was_not_given_is_refused_without_being_repeated(tmp_path):
    """A cursor holds the offset, the order, the selection, and the length and a digest of the list, and no text of
    the run. Any text that is not the one the server gave is refused with one sentence that repeats none of it."""
    source = mcp_server.Source(storm(tmp_path, [group(f, 0) for f in range(FORMS)], ranks=1))
    _, answer = ask(source, "list_incidents", {"limit": 5})
    good = answer["pagination"]["next_cursor"]
    bound = json.loads(base64.urlsafe_b64decode(good + "=" * (-len(good) % 4)))
    assert {key: bound[key] for key in ("v", "offset", "order", "rank", "incident_class", "total")} == {
        "v": 1, "offset": 5, "order": "default", "rank": None, "incident_class": None, "total": 47}
    assert set(bound) == {"v", "offset", "order", "rank", "incident_class", "total", "digest"}
    assert re.fullmatch("[0-9a-f]{64}", bound["digest"]) and "non_finite" not in json.dumps(bound) and "layer" not in json.dumps(bound)

    def made(**change) -> str:
        return base64.urlsafe_b64encode(json.dumps({**bound, **change}, separators=(",", ":"), sort_keys=True).encode()).rstrip(b"=").decode()

    assert made() == good
    bad = ["", "x", good[:-1], good + "A", good + "=", " " + good, good.lower(), "sk-live-0123456789abcdef0123456789", "/Users/alice/secret",
           made(v=2), made(v=True), made(offset=-1), made(offset=1.0), made(offset=True), made(order="newest"), made(rank=-1), made(rank="0"),
           made(incident_class="odd"), made(total="47"), made(total=-1), made(digest=7), made(extra=1),
           base64.urlsafe_b64encode(json.dumps(bound).encode()).rstrip(b"=").decode(), base64.urlsafe_b64encode(b"[1]").decode(),
           "A" * 100_000, 7, ["a"], {"a": 1}, True]
    for cursor in bad:
        words = _refused(source, {"cursor": cursor})
        assert words.startswith(NOT_A_CURSOR) and len(words) < 200, (cursor, words)
        assert "sk-live" not in words and "alice" not in words and "AAAA" not in words
    _, again = ask(source, "list_incidents", {"cursor": made(digest="0" * 64)})
    assert again["pagination"]["snapshot_changed_since_cursor"] is True and again["pagination"]["previous_total"] == 47


def test_an_argument_that_disagrees_with_the_cursor_is_refused_and_one_that_agrees_is_not(tmp_path):
    source = mcp_server.Source(storm(tmp_path, [group(f, 0) for f in range(FORMS)], ranks=1))
    _, answer = ask(source, "list_incidents", {"limit": 5})
    good = answer["pagination"]["next_cursor"]
    for extra in ({"offset": 6}, {"order": "priority"}, {"rank": 1}, {"incident_class": "invariant"}):
        assert _refused(source, {"cursor": good, **extra}).startswith(f"`{next(iter(extra))}` does not agree with `cursor`")
    _, same = ask(source, "list_incidents", {"cursor": good, "offset": 5, "order": "default", "limit": 3})
    assert [i["id"] for i in same["incidents"]] == [name(f, 0) for f in (5, 6, 7)] and same["pagination"]["limit_requested"] == 3
    for arguments, words in (({"order": "newest"}, "`order` must be one of: default, priority."), ({"order": 1}, "`order` must be one of: default, priority."),
                             ({"incident_class": "odd"}, "`incident_class` must be one of: invariant, anomaly, observation, unclassified."),
                             ({"offset": -1}, "`offset` must be 0 or more, not -1."), ({"offset": "3"}, "`offset` must be a whole number, not '3'.")):
        assert _refused(source, arguments) == words


@pytest.mark.parametrize("margin", MARGINS)
def test_an_incident_too_long_for_a_line_is_an_error_that_names_the_offset_to_go_on_from(tmp_path, margin):
    """The third of five incidents has a kind of 60,000 characters, which is never cut. The walk reaches it and gets
    an error that repeats nothing of it and names the offset after it; the call it names goes on, and with the pages
    before it every other incident has come back once."""
    path = tmp_path / "wide.evidence.json"
    kinds = ["non_finite", "grad_spike", "k" * 60_000, "non_finite", "grad_spike"]
    path.write_text(json.dumps({"schema_version": 1, "run_id": "r", "samples": [],
                                "incidents": [{"kind": kind, "step": 3 + i, "layers": ["a"]} for i, kind in enumerate(kinds)]}))
    source = mcp_server.Source(path)
    _, first = ask(source, "list_incidents", {"order": "default"}, margin=margin)
    assert [i["id"] for i in first["incidents"]] == ["non_finite@3", "grad_spike@4"] and first["pagination"]["next_offset"] == 2
    reply, answer = ask(source, "list_incidents", first["pagination"]["next_call"]["arguments"], margin=margin)
    words = reply["result"]["content"][0]["text"]
    assert answer is None and "could not be shortened further" in words and wire(reply, margin) <= 6_000 and "kkkk" not in words
    assert words.endswith("The incident at offset 2 of this list cannot be listed whole: list_incidents with offset 3, order default"
                          " and the same rank and incident_class goes on after it.")
    listed, pages, _ = walk(source, {"offset": 3, "order": "default"}, margin)
    assert [i["id"] for i in [*first["incidents"], *listed]] == ["non_finite@3", "grad_spike@4", "non_finite@6", "grad_spike@7"]
    assert pages[-1]["has_more"] is False and pages[-1]["total"] == 5


def test_each_id_a_page_gives_is_the_incident_get_incident_returns(tmp_path):
    """A page from the middle of the list: its first and its last id, asked of `get_incident`, are the incidents the
    page listed."""
    source = mcp_server.Source(storm(tmp_path))
    _, answer = ask(source, "list_incidents", {"limit": 200, "offset": 3900, "order": "priority"}, margin=512)
    assert answer["pagination"]["offset"] == 3900 and answer["incidents"][0]["id"] == BY_PRIORITY[3900]
    for listed in (answer["incidents"][0], answer["incidents"][-1]):
        _, one = ask(source, "get_incident", {"id": listed["id"]}, margin=512)
        assert (one["id"], one["kind"], one["step"], one["class"], one["ranks"]["on_ranks"]) == (
            listed["id"], listed["kind"], listed["step"], listed["class"], listed["on_ranks"])


def test_what_says_how_to_go_on_passes_the_cleaning_of_replies_unchanged(tmp_path):
    """The block of a cut page, with its cursor and the call to make next, is the same after the cleaning every
    answer passes."""
    _, answer = ask(mcp_server.Source(storm(tmp_path)), "list_incidents", {"limit": 200}, margin=512)
    block = answer["pagination"]
    assert block["has_more"] and block["returned"] < 200 and _private(block, ()) == block
    assert mcp_server._safe(block["next_cursor"], ()) == block["next_cursor"]
