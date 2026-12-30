"""`get_expert_load`: the evidence's `expert_load` block through the MCP server, cut between whole routers with a
cursor that goes on with the next, while no other answer of the server changes.

What these tests hold:

- the tool is listed eighth, the seven before it as they were, its entry within 2,400 bytes as the reply cap measures
  a line; the wire fixture's replies to its earlier requests are those it held before the tool joined, but for the
  tool list and the names an unknown tool's refusal gives, and no other tool's answer carries the block on a run
  with routers;
- the entries are the evidence's own, byte for byte, from a records file, a folder of records files (one rank and
  pooled), saved evidence whole and compact, an all-ranks evidence file and a store the real server wrote; each
  expected count is also worked out from the counts the case plants;
- a page is cut between routers only, measured as the reply is sent at the margins 256 and 512: 24 routers of 32
  experts in one page, 200 of 64 walked by `next_call` once each in order, `limit` 1, one router of 5,000 experts
  given without its per-expert lists with a series call that reaches it, hostile names that grow as they are sent,
  and names the sanitizer replaces;
- the cursor is bound to the selection and to a digest of the block, refused for another selection in the words
  `list_incidents` uses, and flags records that changed since;
- the refusals: an unknown argument, a wrong type, `all_ranks` with `rank`, `all_ranks` on one rank's records, a
  router or rank that is not there; a source with no router and a rank whose report is not current are answers.

Needs neither pyarrow nor the server program, but the store test, which needs both.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

from tensorquill import compact, evidence as ev, mcp_incidents, mcp_protocol, mcp_server
from tensorquill.evidence_all_ranks import all_ranks_evidence

from test_mcp_wire_fixture import WIRE, CAPTURE, differences, without_descriptions

RUN = "el"
TOOL = "get_expert_load"
CAP = mcp_protocol.MAX_ANSWER_BYTES
MARGINS = [256, 512]
DISAGREES = ("`{name}` does not agree with `cursor`: a cursor goes on with the list it was given for."
             " Pass it with `limit` alone, or leave it out to start another list.")


def _router(i: int) -> str:
    return f"layers.{i}.mlp.router"


def _planted(count: int, experts: int, step: int, rank: int = 0, base: int = 1000) -> dict[str, list[int]]:
    return {_router(i): [base + (e * 7 + i + step + rank) % 50 for e in range(experts)] for i in range(count)}


def _row(step: int, routers: dict[str, list[int]], *, rank: int = 0, top_k: int = 2) -> dict:
    return {"schema_version": 1, "run_id": RUN, "rank": rank, "attempt": 1, "step": step, "ts": 1000.0 + step,
            "grad_norm": 1.0, "moe": routers, "moe_top_k": {name: top_k for name in routers},
            "moe_left_out": {name: [0] * len(counts) for name, counts in routers.items()}}


def _rows(count: int, experts: int, steps: int = 3, rank: int = 0, **planted) -> list[dict]:
    return [_row(step, _planted(count, experts, step, rank, **planted), rank=rank) for step in range(steps)]


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _call(source, arguments: dict, margin: int = 512, request_id=7) -> tuple[dict, bytes]:
    reply = mcp_protocol.call_tool(source, request_id, {"name": TOOL, "arguments": arguments}, margin)
    line = mcp_protocol._line(reply)
    assert "result" in reply, reply
    return reply, line


def _answer(source, margin: int = 512, **arguments) -> tuple[dict, bytes]:
    reply, line = _call(source, arguments, margin)
    assert reply["result"]["isError"] is False, reply["result"]["content"][0]["text"][:400]
    assert len(line) + 1 + margin <= CAP
    answer = json.loads(reply["result"]["content"][0]["text"])
    assert "truncated" not in answer
    return answer, line


def _refused(source, **arguments) -> str:
    reply, _ = _call(source, arguments)
    assert reply["result"]["isError"] is True, reply["result"]["content"][0]["text"][:400]
    return reply["result"]["content"][0]["text"]


def _walk(source, margin: int = 512, **arguments) -> list[dict]:
    pages = [_answer(source, margin, **arguments)[0]]
    while pages[-1]["pagination"]["next_call"] is not None:
        call = pages[-1]["pagination"]["next_call"]
        assert call["tool"] == TOOL and call["arguments"]["cursor"] == pages[-1]["pagination"]["next_cursor"]
        pages.append(_answer(source, margin, **call["arguments"])[0])
    return pages


def _same(shown: dict, held: dict) -> None:
    """Each router shown is the evidence's entry byte for byte, and in the evidence's order."""
    assert list(shown) == [name for name in held if name in shown]
    for name, entry in shown.items():
        assert json.dumps(entry) == json.dumps(held[name]), name


# --- the registration and no other answer changed ------------------------------------------------------------------


def test_the_tool_is_listed_after_the_seven_as_they_were_within_2400_bytes():
    """Only the optional rank status cursor changed in the first seven tool schemas."""
    tools = list(mcp_server.TOOLS)
    assert [tool["name"] for tool in tools][7] == TOOL and len(tools) == 14
    first = without_descriptions(tools[:7])
    status, = (tool for tool in first if tool["name"] == "get_all_ranks_status")
    assert status["inputSchema"]["properties"].pop("cursor") == {"type": "string"}
    bare = json.dumps(first, sort_keys=True)
    assert hashlib.sha256(bare.encode()).hexdigest() == "891db7c1d7383fe1a6ffd64bf4b5a791600a4f7cf67d3d4002d2a2a4f453d153"
    entry = tools[7]
    schema = entry["inputSchema"]
    assert list(schema["properties"]) == ["rank", "all_ranks", "router", "limit", "cursor"]
    assert [schema["properties"][k]["type"] for k in schema["properties"]] == [
        "integer", "boolean", "string", "integer", "string"]
    assert "required" not in schema and schema["additionalProperties"] is False
    assert entry["annotations"]["readOnlyHint"] is True and entry["annotations"]["destructiveHint"] is False
    line = json.dumps(entry, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    assert len(line) <= 2400


def test_the_wire_fixture_s_earlier_replies_are_those_it_held_before_the_tool_joined():
    """Check the earlier replies against the first 19 requests. The digest includes the updated `compare_runs`
    summary for request 9, which now reports 40 setup fields that could not be compared across both runs.
    Only this historical comparison leaves out `observations_note` and the two later per-attempt setup facts
    in request 9. Requests 3 and 4 have a separate check for the replies before guidance,
    freshness and follow-up fields and the gradient and batch notes were added. Initialization is checked apart
    from the instructions and the skill's two capabilities. Check the unknown tool's refusal separately and
    replay the earlier tool calls before checking the order of the new requests."""
    replies = {reply["id"]: reply for reply in WIRE["replies"]}

    def earlier_reply(reply: dict) -> dict:
        reply = json.loads(json.dumps(reply))
        for part in (reply.get("result") or {}).get("content") or ():
            answer = json.loads(part["text"]) if part["text"].startswith("{") else None
            if not isinstance(answer, dict):
                continue
            changed = answer.pop("observations_note", None) is not None
            if reply["id"] == 9:
                for label in ("A", "B"):
                    answer["setup"]["provenance"][label].pop("setup_provenance", None)
                changed = True
            if changed:
                part["text"] = json.dumps(answer, separators=(",", ":"))
        return reply

    kept = [earlier_reply(replies[n]) for n in range(1, 20) if n not in (1, 2, 3, 4, 10)]
    held = hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()
    assert held == "382470d6a316a0a0d3afde7bc63c37846caed61a7b0a9098ff7d08ba7a3feb72"
    added = ("freshness", "guidance", "look_next_target", "look_next")

    def without_notes(answer: dict) -> dict:
        """The answer without the notes its rare blocks and its incidents have carried since the tool list was cut
        short."""
        answer = json.loads(json.dumps(answer))
        answer.pop("observations_note", None)
        answer.get("gradient_trend", {}).pop("note", None)
        for incident in [answer.get("incident", {}), *answer.get("incidents", [])]:
            incident.get("batch", {}).pop("note", None)
        return answer

    bare = [{k: v for k, v in without_notes(json.loads(replies[n]["result"]["content"][0]["text"])).items()
             if k not in added} for n in (3, 4)]
    assert hashlib.sha256(json.dumps(bare, sort_keys=True).encode()).hexdigest() == (
        "090a0137eefa64ed62215ff231c8588597a5d6b5304c0d61f91cc7ac76759691")
    hello = json.loads(json.dumps(replies[1]))
    hello["result"].pop("instructions")
    # The capabilities the skill added (mcp 2.4, Dec 27, 2026) are as the SDK's `Skills` declares them; the rest is as it was.
    assert hello["result"]["capabilities"].pop("resources") == {"listChanged": False, "subscribe": False}
    assert hello["result"]["capabilities"].pop("extensions") == {"io.modelcontextprotocol/skills": {"directoryRead": True}}
    assert hashlib.sha256(json.dumps(hello, sort_keys=True).encode()).hexdigest() == (
        "c7c85ee36e765d440a515cc5c6c7d796cc0c8d74a3019c4134e523b1571ae664")
    source = mcp_server.Source(CAPTURE)
    for request in WIRE["requests"][:19]:
        if request["method"] == "tools/call" and request["id"] != 10:
            assert not differences(replies[request["id"]], mcp_server.call_tool(source, request["id"], request["params"]))
    assert replies[10]["error"]["message"] == (
        "Unknown tool: 'pause_run'. The tools are: list_incidents, get_incident, get_series, get_all_ranks_status,"
        " list_runs, compare_runs, get_step_context, get_expert_load, get_run_summary, get_guide,"
        " list_measurements, get_measurement, list_outputs, get_output.")
    added = [request["params"]["name"] for request in WIRE["requests"][19:]]
    assert added[:4] == [TOOL] * 4 and set(added[4:7]) == {"get_run_summary"} and added[7:] == ["get_guide"] * 2


def test_no_other_tool_carries_the_block_on_a_run_with_routers(tmp_path):
    path = _write(tmp_path / f"{RUN}.rank0.jsonl", _rows(4, 8, steps=12))
    source = mcp_server.Source(path)
    assert set(_answer(source)[0]["expert_load"]["routers"]) == {_router(i) for i in range(4)}
    for name, arguments in (("list_incidents", {}), ("get_series", {"name": _router(0), "kind": "router"}),
                            ("get_step_context", {"step": 5}), ("list_runs", {})):
        reply = mcp_protocol.call_tool(source, 1, {"name": name, "arguments": arguments})
        text = reply["result"]["content"][0]["text"]
        assert reply["result"]["isError"] is False, text[:300]
        assert "expert_load" not in text and "max_vio" not in text and "min_over_median" not in text, name


# --- the block is the evidence's own, from every source ------------------------------------------------------------


def test_a_records_file_gives_the_rank_s_block_with_the_planted_sums(tmp_path):
    rows = _rows(3, 4, steps=5)
    source = mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows))
    answer, _ = _answer(source)
    held = ev.build_evidence(rows)["expert_load"]["routers"]
    _same(answer["expert_load"]["routers"], held)
    shown = answer["expert_load"]["routers"][_router(1)]
    # router 1, expert e, step s planted 1000 + (7e + 1 + s) % 50; over steps 0..4 that is 5000 + sum of the five
    assert shown["counts"] == [5000 + sum((7 * e + 1 + s) % 50 for s in range(5)) for e in range(4)]
    assert shown["window"] == {"first_step": 0, "last_step": 4, "steps": 5, "steps_without_counts": 0}
    assert shown["complete"] is True and shown["top_k"] == 2 and shown["left_out"] == [0, 0, 0, 0]
    assert answer["source"]["kind"] == "capture" and answer["source"]["rank"] == 0
    assert answer["pagination"] == {"offset": 0, "returned": 3, "total": 3, "next_cursor": None, "next_call": None}
    assert "note" not in answer


def _folder(tmp_path: Path, count: int = 3, experts: int = 4, steps: int = 4) -> Path:
    folder = tmp_path / "records"
    for rank in (0, 1):
        _write(folder / f"{RUN}.rank{rank}.jsonl", _rows(count, experts, steps=steps, rank=rank))
    return folder


def test_a_folder_of_records_files_gives_each_rank_s_block_and_the_pooled_one(tmp_path):
    folder = _folder(tmp_path)
    view = all_ranks_evidence(folder)
    source = mcp_server.Source(folder)
    for rank in (0, 1):
        answer, _ = _answer(source, rank=rank)
        own = next(e["expert_load"]["routers"] for e in view["expert_load_by_rank"] if e["rank"] == rank)
        _same(answer["expert_load"]["routers"], own)
        assert answer["rank"]["rank"] == rank and answer["rank"]["judged"] is True and "note" not in answer["rank"]
    assert _answer(source)[0]["rank"]["rank"] == 0  # the lowest rank by default
    pooled, _ = _answer(source, all_ranks=True)
    _same(pooled["expert_load"]["routers"], view["expert_load"]["routers"])
    entry = pooled["expert_load"]["routers"][_router(2)]
    # router 2, rank r, expert e, step s planted 1000 + (7e + 2 + s + r) % 50: pooled over both ranks and steps 0..3
    assert entry["counts"] == [8000 + sum((7 * e + 2 + s + r) % 50 for s in range(4) for r in (0, 1)) for e in range(4)]
    assert entry["ranks"] == [0, 1] and "rank" not in pooled and pooled["ranks"]["judged"]["ranks"] == "0-1"


def test_saved_evidence_whole_and_compact_and_an_all_ranks_file_give_the_block_they_hold(tmp_path):
    rows = _rows(3, 4, steps=6)
    whole = ev.build_evidence(rows)
    small = compact.compact_evidence(whole)
    assert small["expert_load"] == whole["expert_load"]
    for name, document in (("w.evidence.json", whole), ("w.evidence.compact.json", small)):
        path = tmp_path / name
        path.write_text(json.dumps(document), encoding="utf-8")
        answer, _ = _answer(mcp_server.Source(path))
        _same(answer["expert_load"]["routers"], document["expert_load"]["routers"])
        assert answer["pagination"]["total"] == 3
    view = all_ranks_evidence(_folder(tmp_path))
    path = tmp_path / "all.evidence.json"
    path.write_text(json.dumps(view), encoding="utf-8")
    source = mcp_server.Source(path)
    _same(_answer(source, all_ranks=True)[0]["expert_load"]["routers"], view["expert_load"]["routers"])
    _same(_answer(source, rank=1)[0]["expert_load"]["routers"], view["expert_load_by_rank"][1]["expert_load"]["routers"])


def test_a_store_the_real_server_wrote_gives_a_rank_s_block_and_the_pooled_one(tmp_path):
    pytest.importorskip("pyarrow.flight")
    from tensorquill.flight import send_file
    from tensorquill.mcp_source import all_ranks_look
    from test_flight_e2e import BINARY
    from _judge_harness import start_server

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    root = tmp_path / "store"
    server = start_server(root, "--flush-steps", "50", "--flush-seconds", "0.2")
    try:
        for rank in (0, 1):
            path = _write(tmp_path / f"{RUN}.rank{rank}.jsonl", _rows(3, 4, steps=30, rank=rank))
            assert send_file(path, server.endpoint, RUN, rank, timeout=30.0)
        deadline = time.monotonic() + 30
        reports = lambda: [ev.read_server_report(root / "runs" / RUN / f"rank={k}") for k in (0, 1)]  # noqa: E731
        while any(look["state"] != "current" for look in reports()):
            assert time.monotonic() < deadline, [look["reason"] for look in reports()]
            time.sleep(0.05)
        assert server.terminate() == 0
    finally:
        if server.process.poll() is None:
            server.kill()
    run = root / "runs" / RUN
    view = all_ranks_look(run)
    source = mcp_server.Source(run)
    one, _ = _answer(source, rank=1)
    _same(one["expert_load"]["routers"], view["expert_load_by_rank"][1]["expert_load"]["routers"])
    assert one["expert_load"]["routers"][_router(0)]["counts"] == [
        30_000 + sum((7 * e + s + 1) % 50 for s in range(30)) for e in range(4)]
    assert one["rank"]["judged"] is True and one["source"]["kind"] == "store"
    pooled, _ = _answer(source, all_ranks=True)
    _same(pooled["expert_load"]["routers"], view["expert_load"]["routers"])
    assert pooled["expert_load"]["routers"][_router(0)]["ranks"] == [0, 1]


def _fake_store(tmp_path: Path, behind: bool) -> Path:
    """A run folder of two ranks with the judge's reports: rank 1's stops at step 5 when `behind`, below its part's
    last step 9, so it is not current."""
    run = tmp_path / "store" / "runs" / RUN
    for rank in (0, 1):
        folder = run / f"rank={rank}" / "attempt=1"
        folder.mkdir(parents=True)
        (folder / "part-00000000-00000009.parquet").write_bytes(b"")
        report = {"schema_version": 1, "source": "tensorquill-server", "run_id": RUN, "rank": rank, "attempt": 1,
                  "last_step": 5 if behind and rank == 1 else 9, "steps": 10, "incidents": [],
                  "checked": list(ev.SERVER_KINDS), "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN},
                  "kind_checks": ev.kind_checks(ev.input_counts([]), []),
                  "expert_load": ev.build_evidence(_rows(2, 4, steps=10, rank=rank))["expert_load"]}
        (folder.parent / "incidents.json").write_text(json.dumps(report))
    status = {"schema_version": 1, "run_id": RUN, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
              "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [],
              "ranks": [{"rank": r, "attempt": 1, "last_step": 9, "phase": "train", "state": "active",
                         "severity": None, "stream": "open"} for r in (0, 1)],
              "pauses": {}, "recommended_silent_seconds": None, "incidents": [], "ranks_compared": [0, 1]}
    (run / "watchdog.json").write_text(json.dumps(status))
    return run


def test_a_rank_whose_report_is_not_current_is_said_so_and_the_pooled_routers_say_why(tmp_path):
    source = mcp_server.Source(_fake_store(tmp_path, behind=True))
    stale, _ = _answer(source, rank=1)
    assert stale["rank"]["judged"] is False and stale["expert_load"] == {"routers": {}}
    assert stale["rank"]["note"] == (
        "this rank's report is not current, so nothing is said about its expert load; an empty block here does not"
        " mean it has none (get_all_ranks_status with rank= gives its last report)")
    assert stale["pagination"]["total"] == 0
    pooled, _ = _answer(source, all_ranks=True)
    for entry in pooled["expert_load"]["routers"].values():
        assert entry["not_computed"] == {"group": "rank_missing"} and entry["missing_ranks"] == [1]
        assert "counts" not in entry
    current, _ = _answer(source, rank=0)
    assert set(current["expert_load"]["routers"]) == {_router(0), _router(1)} and "note" not in current["rank"]
    assert _refused(source, rank=5) == "rank 5 is not in this run. Its ranks are: 0-1."


def test_a_source_with_no_router_is_an_empty_answer_that_says_so(tmp_path):
    rows = [{k: v for k, v in row.items() if not k.startswith("moe")} for row in _rows(1, 2, steps=4)]
    answer, _ = _answer(mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows)))
    assert answer["expert_load"] == {"routers": {}}
    assert answer["pagination"] == {"offset": 0, "returned": 0, "total": 0, "next_cursor": None, "next_call": None}
    assert answer["note"] == ("No router's counts are in what was read, so the block holds no router: that is an"
                              " answer, not an error.")


# --- cut between routers, as sent ----------------------------------------------------------------------------------


@pytest.mark.parametrize("margin", MARGINS)
def test_24_routers_of_32_experts_are_one_page(tmp_path, margin):
    rows = _rows(24, 32, steps=4)
    answer, _ = _answer(mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows)), margin)
    _same(answer["expert_load"]["routers"], ev.build_evidence(rows)["expert_load"]["routers"])
    assert answer["pagination"] == {"offset": 0, "returned": 24, "total": 24, "next_cursor": None, "next_call": None}


@pytest.mark.parametrize("margin", MARGINS)
def test_200_routers_of_64_experts_are_walked_once_each_in_the_block_s_order(tmp_path, margin):
    rows = _rows(200, 64, steps=3)
    held = ev.build_evidence(rows)["expert_load"]["routers"]
    pages = _walk(mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows)), margin)
    assert len(pages) > 2
    seen: list[str] = []
    for page in pages:
        shown = page["expert_load"]["routers"]
        _same(shown, held)
        assert page["pagination"]["offset"] == len(seen) and page["pagination"]["returned"] == len(shown) >= 1
        assert page["pagination"]["total"] == 200
        assert page["pagination"].get("snapshot_changed_since_cursor", False) is False
        seen += list(shown)
    assert seen == list(held)


def test_limit_1_gives_one_router_a_page(tmp_path):
    rows = _rows(3, 4)
    pages = _walk(mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows)), limit=1)
    assert [list(page["expert_load"]["routers"]) for page in pages] == [[_router(i)] for i in range(3)]
    assert all(page["pagination"]["next_call"]["arguments"]["limit"] == 1 for page in pages[:-1])
    assert [page["pagination"]["snapshot_changed_since_cursor"] for page in pages[1:]] == [False, False]


@pytest.mark.parametrize("margin", MARGINS)
def test_one_router_of_5000_experts_is_given_without_its_lists_and_a_call_that_reaches_it(tmp_path, margin):
    big = 123_456_789
    rows = [_row(step, {"moe.router": [big + e for e in range(5000)]}) for step in range(2)]
    source = mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows))
    held = ev.build_evidence(rows)["expert_load"]["routers"]["moe.router"]
    answer, _ = _answer(source, margin)
    shown = answer["expert_load"]["routers"]["moe.router"]
    assert "counts" not in shown and "left_out" not in shown
    assert shown["counts_omitted"] is True and shown["left_out_omitted"] is True and shown["experts"] == 5000
    # two steps of big + e: 2 * (5000 * big + 0 + 1 + ... + 4999) assignments
    assert shown["assignments"] == 2 * (5000 * big + 4999 * 5000 // 2)
    for key in ("router", "window", "complete", "top_k", "max_vio", "min_over_median", "unassigned", "unassigned_steps",
                "left_out_steps", "not_computed"):
        assert json.dumps(shown.get(key)) == json.dumps(held.get(key)), key
    assert shown["series_call"] == {"tool": "get_series", "arguments": {
        "name": "moe.router", "kind": "router", "expert": 1, "rank": 0}}
    assert "per-expert lists" in answer["note"]
    call = shown["series_call"]
    series = mcp_protocol.call_tool(source, 8, {"name": call["tool"], "arguments": {**call["arguments"], "expert": 5000}})
    found = json.loads(series["result"]["content"][0]["text"])
    assert series["result"]["isError"] is False and found["name"] == "moe.router" and found["kind"] == "router"
    # expert 5000 holds big + 4999 of the step's 5000 * big + (0 + ... + 4999) assignments
    assert found["steps"] == [0, 1] and found["values"]["expert_share"] == pytest.approx(
        [(big + 4999) / (5000 * big + 4999 * 5000 // 2)] * 2, rel=1e-5)


def _hostile(i: int) -> str:
    name = "\"\\\x00\U0001F680" * 28 + f"<{i:02d}>"
    assert len(name.encode("utf-8")) == 200
    return name


@pytest.mark.parametrize("margin", MARGINS)
def test_hostile_names_of_200_bytes_that_grow_as_they_are_sent_are_walked_whole(tmp_path, margin):
    names = [_hostile(i) for i in range(60)]
    rows = [_row(step, {name: [1000 + (e + i) % 9 for e in range(32)] for i, name in enumerate(names)})
            for step in range(2)]
    source = mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows))
    held = ev.build_evidence(rows)["expert_load"]["routers"]
    pages = _walk(source, margin)
    assert len(pages) > 1 and [n for page in pages for n in page["expert_load"]["routers"]] == names
    for page in pages:
        _same(page["expert_load"]["routers"], held)
        assert "note" not in page
    one, line = _answer(source, margin, router=names[7])
    assert list(one["expert_load"]["routers"]) == [names[7]]
    assert _answer(source, margin, router=names[7])[1] == line


@pytest.mark.parametrize("margin", MARGINS)
def test_the_cut_is_measured_after_names_grow_in_the_sanitizer(tmp_path, margin):
    """600 routers named by a short private path, each shown as `<redacted:private_path>` and numbered: a page
    measured before the sanitizer would be thousands of bytes too long as sent."""
    names = [f"/tmp/{i}" for i in range(600)]
    rows = [_row(0, {name: [1, 2] for name in names})]
    pages = _walk(mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows)), margin)
    assert sum(page["pagination"]["returned"] for page in pages) == 600 and len(pages) > 1
    for page in pages:
        assert page["pagination"]["returned"] == len(page["expert_load"]["routers"])
        assert all(entry["counts"] == [1, 2] for entry in page["expert_load"]["routers"].values())


def test_a_name_shown_changed_is_said_and_nothing_raw_is_sent(tmp_path):
    names = ["/home/alice/run/router", "password=hunter2", "plain.router"]
    rows = [_row(0, {name: [3, 1] for name in names})]
    source = mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows))
    answer, line = _answer(source)
    assert list(answer["expert_load"]["routers"]) == ["<redacted:private_path>", "<redacted:credential>", "plain.router"]
    assert [e["router"] for e in answer["expert_load"]["routers"].values()] == list(answer["expert_load"]["routers"])
    assert b"alice" not in line and b"hunter2" not in line
    assert answer["note"] == (
        "A router's name held text that is not shown, so it is shown changed in this reply: `router` with the name"
        " shown does not find it, and its `series_call` does not reach it; read its entry by paging without `router`.")
    assert _answer(source)[1] == line
    assert "note" not in _answer(source, router="plain.router")[0]


# --- the cursor ----------------------------------------------------------------------------------------------------


def test_a_cursor_is_bound_to_its_selection_in_list_incidents_words(tmp_path):
    source = mcp_server.Source(_folder(tmp_path))
    cursor = _answer(source, rank=0, limit=1)[0]["pagination"]["next_cursor"]
    assert _refused(source, cursor=cursor, rank=1) == DISAGREES.format(name="rank")
    assert _refused(source, cursor=cursor, all_ranks=True) == DISAGREES.format(name="all_ranks")
    assert _refused(source, cursor=cursor, router=_router(1)) == DISAGREES.format(name="router")
    pooled = _answer(source, all_ranks=True, limit=1)[0]["pagination"]["next_cursor"]
    assert _refused(source, cursor=pooled, rank=0) == DISAGREES.format(name="rank")
    assert list(_answer(source, cursor=pooled, limit=1)[0]["expert_load"]["routers"]) == [_router(1)]
    assert list(_answer(source, cursor=cursor, rank=0)[0]["expert_load"]["routers"]) == [_router(1), _router(2)]
    other = mcp_incidents._cursor(1, "default", None, None, 3, "0" * 64)
    for text in (other, "x", cursor + "A"):
        assert _refused(source, cursor=text) == (
            "`cursor` is not a cursor get_expert_load gave: pass `pagination.next_cursor` exactly as it was returned,"
            " or leave `cursor` out to start the list again.")


def test_records_changed_since_a_cursor_are_flagged_with_the_number_of_routers_before(tmp_path):
    path = _write(tmp_path / f"{RUN}.rank0.jsonl", _rows(3, 4, steps=3))
    source = mcp_server.Source(path)
    first, _ = _answer(source, limit=2)
    unchanged, _ = _answer(source, **first["pagination"]["next_call"]["arguments"])
    assert unchanged["pagination"]["snapshot_changed_since_cursor"] is False
    assert "previous_total" not in unchanged["pagination"]
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(_row(3, {**_planted(3, 4, 3), "late.router": [1, 1, 1, 1]})) + "\n")
    changed, _ = _answer(source, **first["pagination"]["next_call"]["arguments"])
    assert changed["pagination"]["snapshot_changed_since_cursor"] is True
    assert changed["pagination"]["previous_total"] == 3 and changed["pagination"]["total"] == 4
    assert list(changed["expert_load"]["routers"]) == [_router(2), "late.router"]


def test_a_cursor_given_on_another_source_is_refused_and_one_of_the_older_form_is_not_a_cursor(tmp_path):
    rows = _rows(3, 4, steps=3)
    here = mcp_server.Source(_write(tmp_path / "a" / f"{RUN}.rank0.jsonl", rows))
    there = mcp_server.Source(_write(tmp_path / "b" / f"{RUN}.rank0.jsonl", rows))
    linked = tmp_path / "link.rank0.jsonl"
    linked.symlink_to(here.path)
    cursor = _answer(here, limit=1)[0]["pagination"]["next_cursor"]
    assert _refused(there, cursor=cursor) == (
        "`cursor` was given for another source than the one this server reads: a cursor goes on with the list it was"
        " given for. Leave `cursor` out to start the list here.")
    for source in (here, mcp_server.Source(linked)):
        page = _answer(source, cursor=cursor)[0]
        assert list(page["expert_load"]["routers"]) == [_router(1), _router(2)]
        assert page["pagination"]["snapshot_changed_since_cursor"] is False
    digest = hashlib.sha256(json.dumps([[n, e] for n, e in ev.build_evidence(rows)["expert_load"]["routers"].items()],
                                       sort_keys=True, default=str).encode("utf-8")).hexdigest()
    older = {"v": 1, "tool": TOOL, "offset": 1, "rank": None, "all_ranks": False, "total": 3, "digest": digest}
    text = base64.urlsafe_b64encode(json.dumps(older, separators=(",", ":"), sort_keys=True).encode("ascii"))
    assert _refused(here, cursor=text.rstrip(b"=").decode("ascii")) == (
        "`cursor` is not a cursor get_expert_load gave: pass `pagination.next_cursor` exactly as it was returned,"
        " or leave `cursor` out to start the list again.")


def test_the_rank_a_call_without_one_answered_agrees_with_its_cursor(tmp_path):
    for source, other in ((mcp_server.Source(_folder(tmp_path)), 1),
                          (mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", _rows(3, 4))), 1)):
        first = _answer(source, limit=1)[0]
        cursor = first["pagination"]["next_cursor"]
        answered = first["rank"]["rank"] if "rank" in first else first["source"]["rank"]
        assert answered == 0
        alone = _answer(source, cursor=cursor)[0]
        assert _answer(source, cursor=cursor, rank=0)[0] == alone
        assert list(alone["expert_load"]["routers"]) == [_router(1), _router(2)]
        assert _refused(source, cursor=cursor, rank=other) == DISAGREES.format(name="rank")
    pooled = _answer(mcp_server.Source(_folder(tmp_path)), all_ranks=True, limit=1)[0]["pagination"]["next_cursor"]
    assert _refused(mcp_server.Source(_folder(tmp_path)), cursor=pooled, rank=0) == DISAGREES.format(name="rank")


def test_a_router_asked_by_a_name_another_router_s_reads_as_once_cleaned_is_said_to_be_the_one_named_so(tmp_path):
    signed, plain = "https://example.com/r.router?sig=abc123", "https://example.com/r.router"
    source = mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", [_row(0, {signed: [3, 1], plain: [1, 3]})]))
    walked, line = _answer(source)
    assert list(walked["expert_load"]["routers"]) == [plain, f"{plain} #2"] and b"abc123" not in line
    asked, line = _answer(source, router=plain)
    assert asked["expert_load"]["routers"] == {plain: ev.build_evidence(
        [_row(0, {signed: [3, 1], plain: [1, 3]})])["expert_load"]["routers"][plain]} and b"abc123" not in line
    assert asked["note"] == (
        "Another router of this block has a name that held text that is not shown and reads as this one's once"
        " cleaned, so in a reply without `router` either may be shown as this name and the other with a number after"
        " it: the entry here is the router named so in the run.")
    alone = mcp_server.Source(_write(tmp_path / "alone" / f"{RUN}.rank0.jsonl", [_row(0, {plain: [1, 3], "b": [2]})]))
    assert "note" not in _answer(alone, router=plain)[0]


# --- refusals ------------------------------------------------------------------------------------------------------


def test_refusals_in_the_words_the_other_tools_use(tmp_path):
    source = mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", _rows(2, 4)))
    assert _refused(source, path="/etc") == (
        "get_expert_load takes no argument named 'path'. It takes: rank, all_ranks, router, limit, cursor.")
    assert _refused(source, rank="one") == "`rank` must be a whole number, not 'one'."
    assert _refused(source, limit=0) == "`limit` must be 1 or more, not 0."
    assert _refused(source, all_ranks="yes") == "`all_ranks` must be true or false."
    assert _refused(source, router=3) == "`router` must be a string, a router's name as the block gives it, not 3."
    assert _refused(source, all_ranks=True, rank=0).startswith("`all_ranks` and `rank` cannot be given together")
    assert _refused(source, all_ranks=True).endswith(
        "is one rank's capture, so it has no all-ranks view: nothing is known here about the job's other ranks."
        " Leave out `all_ranks` for this rank's routers.")
    assert _refused(source, router="/etc/passwd") == (
        "no router named '/etc/passwd' in this block, which holds 2: get_expert_load without `router` lists them.")


# --- the series call of a router given without its lists, run on every kind of source ----------------------------

BIG = 123_456_789
NO_SERIES = ("get_series does not answer this call on this source, so no series call is given: one expert's share over"
             " the steps is read with get_series from the rank's own records file or from the run's folder in a store.")


def _big(rank: int) -> list[dict]:
    """One router of 5,000 experts with sums of nine digits over two steps: too large for a reply with its lists."""
    return [_row(step, {"moe.router": [BIG + e + rank for e in range(5000)]}, rank=rank) for step in range(2)]


def _kind(tmp_path: Path, kind: str) -> mcp_server.Source:
    """A source of one kind holding `_big`'s router: ranks 0 and 1 where the kind holds several."""
    if kind == "records file":
        return mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", _big(0)))
    if kind in ("evidence beside its records", "compact beside its records", "evidence alone", "compact alone"):
        rows = _big(0)
        document = ev.build_evidence(rows)
        if kind.startswith("compact"):
            document = compact.compact_evidence(document)
        if kind.endswith("its records"):
            _write(tmp_path / f"{RUN}.rank0.jsonl", rows)
        ending = ".evidence.compact.json" if kind.startswith("compact") else ".evidence.json"
        path = tmp_path / f"{RUN}.rank0{ending}"
        path.write_text(json.dumps(document), encoding="utf-8")
        return mcp_server.Source(path)
    folder = tmp_path / "records"
    for rank in (0, 1):
        _write(folder / f"{RUN}.rank{rank}.jsonl", _big(rank))
    if kind == "folder of records files":
        return mcp_server.Source(folder)
    assert kind == "all-ranks file"
    path = tmp_path / "all.evidence.json"
    path.write_text(json.dumps(all_ranks_evidence(folder)), encoding="utf-8")
    return mcp_server.Source(path)


def _series_row(source, arguments: dict, named: bool, rank: int) -> None:
    """The router given without its lists names a call only where get_series answers it and reaches the router's
    expert, and the call is run here; where none is named, the sentence says so, and the call it would have named is
    run and refused. A pooled router's call says whose share it reads."""
    answer, _ = _answer(source, **arguments)
    entry = answer["expert_load"]["routers"]["moe.router"]
    assert entry["counts_omitted"] is True and entry["experts"] == 5000
    would = {"name": "moe.router", "kind": "router", "expert": 5000, "rank": rank}
    if named:
        assert entry["series_call"] == {"tool": "get_series", "arguments": {**would, "expert": 1}}
        if arguments.get("all_ranks"):
            assert entry["series_note"] == (f"`series_call` reads rank {rank}'s share of one expert alone, not the share"
                                            " pooled over the ranks.")
        else:
            assert "series_note" not in entry
        reply = mcp_protocol.call_tool(source, 8, {"name": "get_series", "arguments": would})
        found = json.loads(reply["result"]["content"][0]["text"])
        assert reply["result"]["isError"] is False and (found["name"], found["kind"]) == ("moe.router", "router")
        # expert 5000 of rank r holds BIG + 4999 + r of the step's 5000 * (BIG + r) + (0 + ... + 4999) assignments
        assert found["values"]["expert_share"] == pytest.approx(
            [(BIG + 4999 + rank) / (5000 * (BIG + rank) + 4999 * 5000 // 2)] * 2, rel=1e-5)
    else:
        assert "series_call" not in entry and entry["series_note"] == NO_SERIES
        reply = mcp_protocol.call_tool(source, 8, {"name": "get_series", "arguments": would})
        assert reply["result"]["isError"] is True, reply["result"]["content"][0]["text"][:300]
    assert "`series_note`" in answer["note"]


@pytest.mark.parametrize(("kind", "arguments", "named", "rank"), [
    ("records file", {}, True, 0),
    ("evidence beside its records", {}, True, 0),
    ("compact beside its records", {}, True, 0),
    ("evidence alone", {}, True, 0),
    ("compact alone", {}, False, 0),
    ("all-ranks file", {"rank": 1}, False, 1),
    ("all-ranks file", {"all_ranks": True}, False, 0),
    ("folder of records files", {"rank": 1}, False, 1),
    ("folder of records files", {"all_ranks": True}, False, 0),
])
def test_the_series_call_is_named_only_where_get_series_answers_it(tmp_path, kind, arguments, named, rank):
    _series_row(_kind(tmp_path, kind), arguments, named, rank)


def test_compact_evidence_alone_that_kept_the_router_s_samples_around_an_incident_names_the_call_it_answers(tmp_path):
    """Compact evidence keeps the samples of the steps around an incident. Alone, with a `moe_imbalance` on the router
    of 5,000 experts at step 30 (expert 4 takes 5,000 times the others' load from there, experts 5 to 2000 none), it
    keeps steps 25 to 35: the tool names the call, `get_series` answers it for those steps alone and says so, and the
    older tools answer the same before and after the tool asked it."""
    loads = []
    for step in range(60):
        counts = [BIG + e for e in range(5000)]
        if step >= 30:
            counts[3], counts[4:2000] = BIG * 5000, [0] * 1996
        loads.append(counts)
    document = compact.compact_evidence(ev.build_evidence([_row(step, {"moe.router": loads[step]})
                                                            for step in range(60)]))
    assert [(incident["kind"], incident["step"]) for incident in document["incidents"]] == [("moe_imbalance", 30)]
    path = tmp_path / f"{RUN}.rank0.evidence.compact.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    source = mcp_server.Source(path)
    would = {"name": "moe.router", "kind": "router", "expert": 5000, "rank": 0}
    older = [("list_incidents", {}), ("get_series", would)]

    def asked() -> list[bytes]:
        return [mcp_protocol._line(mcp_protocol.call_tool(source, 1, {"name": name, "arguments": arguments}))
                for name, arguments in older]

    before = asked()
    answer, _ = _answer(source)
    entry = answer["expert_load"]["routers"]["moe.router"]
    assert entry["counts_omitted"] is True and entry["experts"] == 5000 and "series_note" not in entry
    assert entry["series_call"] == {"tool": "get_series", "arguments": {**would, "expert": 1}}
    assert asked() == before
    reply = mcp_protocol.call_tool(source, 8, {"name": "get_series", "arguments": would})
    found = json.loads(reply["result"]["content"][0]["text"])
    assert reply["result"]["isError"] is False and (found["name"], found["kind"]) == ("moe.router", "router")
    assert found["steps"] == list(range(25, 36))
    assert "it keeps the per-step samples of steps 25-35" in found["compact"]
    assert found["values"]["expert_share"] == pytest.approx([loads[step][4999] / sum(loads[step]) for step in range(25, 36)],
                                                            rel=1e-5)


def _real_store(tmp_path: Path, rows: dict[int, list[dict]]) -> Path:
    """`rows` of each rank sent to the real server with its judge beside it, every rank's report current."""
    pytest.importorskip("pyarrow.flight")
    from tensorquill.flight import send_file
    from test_flight_e2e import BINARY
    from _judge_harness import start_server

    if BINARY is None:
        pytest.skip("tensorquill-server is not built")
    root = tmp_path / "store"
    server = start_server(root, "--flush-steps", "50", "--flush-seconds", "0.2")
    try:
        for rank, written in rows.items():
            path = _write(tmp_path / "sent" / f"{RUN}.rank{rank}.jsonl", written)
            assert send_file(path, server.endpoint, RUN, rank, timeout=60.0)
        deadline = time.monotonic() + 60
        reports = lambda: [ev.read_server_report(root / "runs" / RUN / f"rank={k}") for k in rows]  # noqa: E731
        while any(look["state"] != "current" for look in reports()):
            assert time.monotonic() < deadline, [look["reason"] for look in reports()]
            time.sleep(0.05)
        assert server.terminate() == 0
    finally:
        if server.process.poll() is None:
            server.kill()
    return root / "runs" / RUN


def test_a_store_read_without_pyarrow_says_so_where_no_series_call_is_given(tmp_path, monkeypatch):
    run = _fake_store(tmp_path, behind=False)
    for rank in (0, 1):
        path = run / f"rank={rank}" / "incidents.json"
        report = json.loads(path.read_text())
        report["expert_load"] = ev.build_evidence(_big(rank))["expert_load"]
        path.write_text(json.dumps(report))
    without = ("get_series does not answer this call here, so no series call is given: it reads a store's step records"
               " with pyarrow (the SDK's `flight` extra), which is not installed here. One expert's share over the"
               " steps is read with get_series from this store once pyarrow is installed, or from the rank's own"
               " records file.")
    if importlib.util.find_spec("pyarrow") is not None:
        entry = _answer(mcp_server.Source(run), rank=1)[0]["expert_load"]["routers"]["moe.router"]
        assert "series_call" not in entry and entry["series_note"] == NO_SERIES
    for name in ("pyarrow", "pyarrow.parquet", "pyarrow.dataset", "pyarrow.compute"):
        monkeypatch.setitem(sys.modules, name, None)
    for arguments in ({"rank": 1}, {"all_ranks": True}):
        answer = _answer(mcp_server.Source(run), **arguments)[0]
        entry = answer["expert_load"]["routers"]["moe.router"]
        assert "series_call" not in entry and entry["series_note"] == without and "`series_note`" in answer["note"]
    reply = mcp_protocol.call_tool(mcp_server.Source(run), 8, {"name": "get_series", "arguments": {
        "name": "moe.router", "kind": "router", "expert": 1, "rank": 1}})
    assert reply["result"]["isError"] is True
    assert reply["result"]["content"][0]["text"].startswith("reading a store's step records needs pyarrow")


def test_the_series_call_of_a_store_the_real_server_wrote_is_answered_for_a_rank_and_pooled(tmp_path):
    source = mcp_server.Source(_real_store(tmp_path, {0: _big(0), 1: _big(1)}))
    _series_row(source, {"rank": 1}, True, 1)
    _series_row(source, {"all_ranks": True}, True, 0)


# --- an older tool before and after, on one source -----------------------------------------------------------------


def _small(tmp_path: Path, kind: str) -> tuple[mcp_server.Source, list[tuple[str, dict]]]:
    """A source of one kind with three routers of four experts, and the older tools' calls that answer on it."""
    rows = {rank: _rows(3, 4, steps=4, rank=rank) for rank in (0, 1)}
    if kind == "records file":
        return mcp_server.Source(_write(tmp_path / f"{RUN}.rank0.jsonl", rows[0])), [
            ("list_incidents", {}), ("get_series", {"name": _router(0), "kind": "router"})]
    if kind in ("evidence", "compact"):
        document = ev.build_evidence(rows[0])
        document = compact.compact_evidence(document) if kind == "compact" else document
        path = tmp_path / f"w.evidence{'.compact' if kind == 'compact' else ''}.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return mcp_server.Source(path), [("list_incidents", {}), ("get_incident", {"id": "nothing@1"})]
    if kind == "store":
        return mcp_server.Source(_fake_store(tmp_path, behind=False)), [
            ("list_incidents", {}), ("get_all_ranks_status", {"rank": 1})]
    folder = tmp_path / "records"
    for rank in (0, 1):
        _write(folder / f"{RUN}.rank{rank}.jsonl", rows[rank])
    if kind == "folder of records files":
        return mcp_server.Source(folder), [("get_all_ranks_status", {})]
    path = tmp_path / "all.evidence.json"
    path.write_text(json.dumps(all_ranks_evidence(folder)), encoding="utf-8")
    return mcp_server.Source(path), [("list_incidents", {}), ("get_all_ranks_status", {})]


@pytest.mark.parametrize("kind", ["records file", "evidence", "compact", "all-ranks file", "folder of records files",
                                  "store"])
def test_an_older_tool_called_before_and_after_on_one_source_leaves_both_answers_as_they_are(tmp_path, kind):
    """On ONE source: the older tools, the expert load, the older tools again; then on another source of the same
    files the other way round. The older tools' replies are the same bytes in every place and never hold the block;
    the expert load's are the same bytes in every place and hold every router."""
    def asked(source, calls) -> list[bytes]:
        return [mcp_protocol._line(mcp_protocol.call_tool(source, 1, {"name": name, "arguments": arguments}))
                for name, arguments in calls]

    source, older = _small(tmp_path, kind)
    load = [(TOOL, {}), (TOOL, {"all_ranks": True})] if kind not in ("records file", "evidence", "compact") else [
        (TOOL, {})]
    first = [asked(source, older), asked(source, load), asked(source, older)]
    again = mcp_server.Source(source.path)
    second = [asked(again, load), asked(again, older), asked(again, load)]
    assert first[0] == first[2] == second[1]
    assert first[1] == second[0] == second[2]
    for line in first[0]:
        assert b"expert_load" not in line and b"max_vio" not in line and b"min_over_median" not in line
    for line in first[1]:
        answer = json.loads(json.loads(line)["result"]["content"][0]["text"])
        assert set(answer["expert_load"]["routers"]) == {_router(i) for i in range(2 if kind == "store" else 3)}, line[:300]
