"""Reading `list_incidents` to its end as properties, over generated incident sets (one rank's file and a run of four
ranks with incidents of the run as a whole, kinds of every class and a kind this version does not know, steps that
repeat and steps that are missing, long hostile names), limits, orders, class filters, rank scopes and margins:

- following `next_call` to the end returns every incident of the selection once, in the order the first page names,
  with an incident on every page that has more to follow and every line inside the cap; with no order given, a first
  page the fitter had to cut is in priority order over the whole selection;
- a change of the file between two calls is reported by `snapshot_changed_since_cursor` exactly when the sequence the
  cursor was given for, or who shows one of its incidents, is no longer what is read, with the length it had;
- a text that is not a cursor the server gave is refused.

The sequence expected is worked out here from the document written, by this file's own numbering and ordering.
Hypothesis runs them derandomized, with no example database, so every run draws the same cases; the first property
also counts what its cases reached, so that a change of the strategies cannot leave it holding nothing.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from hypothesis import HealthCheck, given, settings, strategies as st

from tensorquill import mcp_server

CAP = 50_000
CLASSES = {"non_finite": "invariant", "stalled_weights": "invariant", "update_spike": "anomaly", "grad_spike": "observation"}
ORDER = {"invariant": 0, "anomaly": 1, "observation": 2}
PIECES = st.sampled_from(["w" * 300, '"', "\\", "\x00", "\U0001F680" * 40, "\U0001F680" * 40, "layer.", "é" * 50, "é" * 50, "p"])
TEXT = st.lists(PIECES, min_size=2, max_size=4).map(" ".join)
SAME = settings(max_examples=60, deadline=None, derandomize=True, database=None, suppress_health_check=list(HealthCheck))
NOT_A_CURSOR = "`cursor` is not a cursor list_incidents gave"


@st.composite
def incidents(draw):
    names = draw(st.lists(TEXT, min_size=4, max_size=6))
    found = []
    for _ in range(draw(st.sampled_from([1, 3, 47, 120, 120, 120]))):
        kind = draw(st.sampled_from([*CLASSES, "made_up_kind"]))
        one = {"kind": kind, "step": draw(st.one_of(st.integers(0, 6), st.none())), "layers": names, "parameters": [],
               "scalars": {}, "modules": [], "gradients": names[:2]}
        if kind == "made_up_kind" and draw(st.booleans()):
            one["class"] = draw(st.sampled_from(["invariant", "odd"]))
        found.append(one)
    return found


@st.composite
def stored(draw):
    """One rank's evidence file, or an all-ranks view of four ranks whose groups are each on some of them, with
    incidents of the run as a whole after them. With it, who shows each incident: a list of ranks, or None."""
    listed = draw(incidents())
    if draw(st.booleans()):
        return {"schema_version": 1, "run_id": "r", "incidents": listed, "samples": []}, [None] * len(listed)
    who = [draw(st.one_of(st.none(), st.lists(st.integers(0, 3), min_size=1, max_size=4, unique=True))) for _ in listed]
    who = sorted(who, key=lambda ranks: ranks is None)
    groups = [{"incident": i, "kind": i["kind"], "step": i["step"], "ranks": sorted(r), "incident_rank": min(r),
               "on_all_judged_ranks": False, "numbers_differ": False} for i, r in zip(listed, who) if r is not None]
    return {"view": "all_ranks", "run_id": "r", "written_at_ms": 1, "incident_groups": groups,
            "run_incidents": [i for i, r in zip(listed, who) if r is None],
            "ranks": [{"rank": r, "detection": {"judged": True, "state": "current"}} for r in range(4)], "rank_count": 4,
            "judged_ranks": [0, 1, 2, 3], "unknown_ranks": [], "clean_ranks": [], "ranks_with_incidents": []}, who


def one_rank(document: dict) -> bool:
    return "incidents" in document


def sequence(document: dict, who: list, rank, incident_class, order: str) -> list[tuple[str, tuple]]:
    """The selection in `order`, from the document as written: each incident's id, and the ranks that show it."""
    listed = document["incidents"] if one_rank(document) else [g["incident"] for g in document["incident_groups"]] + document["run_incidents"]
    seen, rows = {}, []
    for index, (one, ranks) in enumerate(zip(listed, who)):
        base = str(one["kind"]) if one["step"] is None else f"{one['kind']}@{one['step']}"
        seen[base] = seen.get(base, 0) + 1
        found = CLASSES.get(one["kind"]) or one.get("class") or "unclassified"
        if not one_rank(document) and rank is not None and (ranks is None or rank not in ranks):
            continue
        if incident_class is not None and found != incident_class:
            continue
        first = min(ranks) if ranks else 0 if one_rank(document) else -1
        rows.append(((ORDER.get(found, 3), one["step"] is None, one["step"] or 0, one["kind"], first, index),
                     (base if seen[base] == 1 else f"{base}#{seen[base]}", tuple(sorted(ranks or ())))))
    return [row for _, row in (sorted(rows) if order == "priority" else rows)]


def ask(source, arguments, margin=0):
    reply = mcp_server.call_tool(source, 1, {"name": "list_incidents", "arguments": arguments}, margin)
    line = json.dumps(reply, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    assert len(line) + 1 + margin <= CAP
    return None if reply["result"]["isError"] else json.loads(reply["result"]["content"][0]["text"])


SELECTION = st.builds(
    lambda limit, order, found: {key: value for key, value in (("limit", limit), ("order", order), ("incident_class", found)) if value is not None},
    st.sampled_from([None, 1, 7, 50, 200, 200, 200]), st.sampled_from([None, None, "default", "priority"]),
    st.sampled_from([None, None, None, None, None, "invariant", "anomaly", "observation", "unclassified"]))


def walked(document, who, arguments, rank, margin) -> Counter:
    """The first property on one case, and what the case reached."""
    if rank is not None and not one_rank(document):
        arguments = {**arguments, "rank": rank}
    else:
        rank = None
    reached = Counter()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "g.evidence.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        source = mcp_server.Source(path)
        ids, call, order, calls = [], arguments, None, 0
        while call is not None:
            answer = ask(source, call, margin)
            assert answer is not None
            block = answer["pagination"]
            asked = min(arguments.get("limit", 50), max(0, block["total"] - block["offset"]))
            if order is None:
                order = block["order"]
                assert order == arguments.get("order", order)
                if "order" not in arguments:
                    assert order == ("priority" if block["returned"] < asked else "default")
                    reached["the order chosen"] += order == "priority"
            assert block["order"] == order and block["offset"] == len(ids)
            assert block["returned"] == len(answer["incidents"]) <= asked
            assert block["remaining"] == block["total"] - len(ids) - block["returned"]
            assert block["has_more"] is (block["remaining"] > 0) is (block["next_call"] is not None)
            assert block["returned"] >= 1 or not block["has_more"]
            reached["pages the fitter cut"] += block["returned"] < asked
            ids += [i["id"] for i in answer["incidents"]]
            calls += 1
            assert calls <= len(ids) + 1
            call = None
            if block["has_more"]:
                cursor = block["next_cursor"]
                assert isinstance(cursor, str) and cursor.isascii() and cursor.isalnum() and mcp_server._safe(cursor, ()) == cursor
                assert block["next_offset"] == len(ids) and block["next_call"]["tool"] == "list_incidents"
                call = block["next_call"]["arguments"]
                assert call == {"cursor": cursor, "limit": block["limit_requested"]}
            else:
                assert block["next_offset"] is None and block["next_cursor"] is None
    assert ids == [name for name, _ in sequence(document, who, rank, arguments.get("incident_class"), order)]
    assert len(set(ids)) == len(ids)
    reached["walks of more than one page"] += calls > 1
    reached["selections of nothing"] += not ids
    reached["runs of several ranks"] += not one_rank(document)
    return reached


def test_following_next_call_to_the_end_returns_every_incident_of_the_selection_once():
    """The property, and what its 60 cases reached: enough walks of several pages, pages the fitter had to cut and
    first pages for which the order was chosen that the property holds those paths."""
    reached = Counter()

    @SAME
    @given(written=stored(), arguments=SELECTION, rank=st.sampled_from([None, None, None, 0, 2]), margin=st.sampled_from([0, 256, 512]))
    def every_case(written, arguments, rank, margin):
        reached.update(walked(*written, arguments, rank, margin))

    every_case()
    assert reached["walks of more than one page"] >= 15 and reached["pages the fitter cut"] >= 6, dict(reached)
    assert reached["the order chosen"] >= 3 and reached["runs of several ranks"] >= 15, dict(reached)


@SAME
@given(written=stored(), change=st.sampled_from(["nothing", "one more", "one fewer", "another in its place", "the same again"]),
       arguments=SELECTION, where=st.integers(0, 10_000))
def test_a_change_between_two_calls_is_reported_exactly_when_the_sequence_changed(written, change, arguments, where):
    document, who = written
    arguments = {"order": "default", **arguments, "limit": 1}
    key = "incidents" if one_rank(document) else "incident_groups"
    before = sequence(document, who, None, arguments.get("incident_class"), arguments["order"])
    after_document, after_who = json.loads(json.dumps(document)), list(who)
    listed = after_document[key]
    extra = {"kind": "update_spike", "step": 3, "layers": ["p"], "parameters": [], "scalars": {}, "modules": [], "gradients": []}
    if not one_rank(document):
        extra = {"incident": extra, "kind": "update_spike", "step": 3, "ranks": [1], "incident_rank": 1, "on_all_judged_ranks": False,
                 "numbers_differ": False}
    at = where % len(listed) if listed else 0
    if change == "one more":
        listed.insert(at, extra)
        after_who.insert(at, None if one_rank(document) else [1])
    elif change == "one fewer" and listed:
        del listed[at], after_who[at]
    elif change == "another in its place" and listed:
        listed[at], after_who[at] = extra, None if one_rank(document) else [1]
    after = sequence(after_document, after_who, None, arguments.get("incident_class"), arguments["order"])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "g.evidence.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        source = mcp_server.Source(path)
        first = ask(source, arguments)
        if first["pagination"]["next_call"] is None:
            return
        stamp = path.stat().st_mtime_ns + 10**9
        path.write_text(json.dumps(after_document), encoding="utf-8")
        os.utime(path, ns=(stamp, stamp))
        second = ask(source, first["pagination"]["next_call"]["arguments"])["pagination"]
    assert second["total"] == len(after)
    if after == before:
        assert second["snapshot_changed_since_cursor"] is False and "previous_total" not in second
    else:
        assert second["snapshot_changed_since_cursor"] is True and second["previous_total"] == len(before)


@SAME
@given(text=st.one_of(st.text(max_size=300), st.text("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_=", max_size=300),
                      st.integers(), st.lists(st.integers(), max_size=2)))
def test_a_text_that_is_not_a_cursor_the_server_gave_is_refused(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "g.evidence.json"
        path.write_text(json.dumps({"schema_version": 1, "run_id": "r", "incidents": [], "samples": []}), encoding="utf-8")
        reply = mcp_server.call_tool(mcp_server.Source(path), 1, {"name": "list_incidents", "arguments": {"cursor": text}})
    assert reply["result"]["isError"] is True
    assert reply["result"]["content"][0]["text"].startswith(NOT_A_CURSOR)
