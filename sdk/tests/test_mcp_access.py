"""The same access contract serves both discovery and read tool families."""

import json

import pytest

from _mcp_access import check_next, check_replay, check_result, read_call
from tensorquill import mcp_access as access
from tensorquill.mcp_source import ToolError


FAMILIES = [("list_measurements", "get_measurement"), ("list_outputs", "get_output")]
SOURCE = "store-A"
GENERATION = "store-A.g1"
FRESHNESS = {"state": "current", "through": "15"}
PROVENANCE = {"reader": "saved", "run": "one"}


def wire_size(answer, request_id, margin):
    text = json.dumps(answer, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    wire = {"jsonrpc": "2.0", "id": request_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": False}}
    return len(json.dumps(wire, separators=(",", ":")).encode("ascii")) + 1 + margin


def fits(request_id=1, margin=512):
    return lambda answer: wire_size(answer, request_id, margin) <= 50_000


def part(query, coverage, **kwargs):
    return access.part(query, coverage, provenance=PROVENANCE, freshness=FRESHNESS,
                       fits=kwargs.pop("fits", fits()), **kwargs)


@pytest.mark.parametrize(("list_tool", "get_tool"), FAMILIES)
def test_discovery_to_read_preserves_descriptor_scope_and_exact_values(list_tool, get_tool):
    snapshot = access.Snapshot(SOURCE, "g1")
    discovery = access.Query(list_tool, snapshot, {"rank": 0, "attempt": 9})
    measurement = get_tool == "get_measurement"
    kind = "recorded" if measurement else "derived"
    selectors = {"rank": 0, "attempt": 9}
    if measurement:
        selectors.update(mode="point", step=15, seq=0, ordinal=1)
    details = {"name": "tokens", "units": "tokens", "dimensions": []} if measurement else {"name": "total"}
    descriptor = access.Item("tokens", kind, "int", details, selectors=tuple(selectors))
    listed = part(discovery, access.Coverage("complete"), items=[descriptor])
    check_result(listed, source=SOURCE, generation=GENERATION, selectors={"rank": 0, "attempt": 9},
                 items=[{"id": "tokens", "kind": kind, "precision": "int", "payload": details,
                         "selectors": list(selectors), "occurrence": {}}], status="complete")
    call = read_call(listed, get_tool, "tokens", **selectors)
    query = access.Query(snapshot=snapshot, **call)
    occurrence = {"rank": 0, "attempt": "9", "step": "15", "seq": "0", "ordinal": "1"}
    value = {"value": ["1234567890123456789012345", None], "mask": [True, False], "shape": [2]}
    item = access.Item("tokens", kind, "int", value, occurrence=occurrence)
    answer = part(query, access.Coverage("complete"), items=[item])
    check_result(answer, source=SOURCE, generation=GENERATION, selectors=call["arguments"],
                 items=[{"id": "tokens", "kind": kind, "precision": "int", "payload": value,
                         "selectors": [], "occurrence": occurrence}], status="complete")
    assert answer["provenance"] == PROVENANCE and answer["freshness"] == FRESHNESS
    assert answer["pagination"] == {"page": 0, "part": 0, "item": 0, "offset": 0, "next_call": None}
    for stale in (access.Snapshot(SOURCE, "g2"), access.Snapshot("store-B", "g1")):
        with pytest.raises(ToolError, match="stale_selection"):
            access.Query(snapshot=stale, **call)


@pytest.mark.parametrize(("list_tool", "get_tool"), FAMILIES)
def test_partial_and_missing_read_explain_coverage_without_inventing_observations(list_tool, get_tool):
    args = {"id": "load", "generation": GENERATION, "rank": 0}
    if get_tool == "get_measurement":
        args.update(mode="point", step=15)
    query = access.Query(get_tool, access.Snapshot(SOURCE, "g1"), args)
    gap = {"rank": 1, "from_step": "9", "to_step": "16"}
    unchecked = {"rank": 1, "reason": "no_report"}
    omission = {"reason": "withheld", "count": None}
    kind = "recorded" if get_tool == "get_measurement" else "judgment"
    value = {"value": 0.0} if kind == "recorded" else {"verdict": "unavailable"}
    item = access.Item("load", kind, "json", value)
    coverage = access.Coverage("partial", reasons=("unreadable",), missing_ranges=(gap,),
                               not_checked=(unchecked,), omissions=(omission,))
    answer = part(query, coverage, items=[item])
    check_result(answer, source=SOURCE, generation=GENERATION, selectors=args, status="partial",
                 reasons=["unreadable"], missing_ranges=[gap], not_checked=[unchecked], omissions=[omission],
                 items=[{"id": "load", "kind": kind, "precision": "json", "payload": value,
                         "selectors": [], "occurrence": {}}])
    missing = part(query, access.Coverage("missing", reasons=("no_sample",)))
    check_result(missing, source=SOURCE, generation=GENERATION, selectors=args, items=[],
                 status="missing", reasons=["no_sample"])
    assert missing["pagination"]["next_call"] is None


@pytest.mark.parametrize("tool", ["list_measurements", "list_outputs", "get_measurement", "get_output"])
def test_empty_scan_can_continue_and_replay_a_lost_part_without_a_second_read(tool):
    snapshot = access.Snapshot(SOURCE, "g1")
    args = {"rank": 0, "limit": 1}
    if tool.startswith("get_"):
        args.update(id="tokens", generation=GENERATION)
        if tool == "get_measurement":
            args.update(mode="rows")
    call = {"tool": tool, "arguments": args.copy()}
    query = access.Query(tool, snapshot, args)
    args["limit"] = 10
    record = access.Continuation(query, "X+Y/Z==", access.Position(page=1))
    first = part(query, access.Coverage("scanning"), following=record)
    assert first["items"] == []
    next_call = check_next(first, call)
    assert next_call["arguments"]["cursor"] == "X+Y/Z=="
    position = access.resume(snapshot, record, fits(), **next_call)
    assert position == access.Position(page=1)
    following = access.Continuation(query, "again", access.Position(page=2))
    answer = part(query, access.Coverage("scanning"), position=position,
                  items=[access.Item("tokens", "recorded", "float64", {"value": "inf"})], following=following)
    assert check_next(answer, next_call)["arguments"]["cursor"] == "again"
    cached = record.completed(answer)
    expected = json.loads(json.dumps(answer))
    answer["items"].clear()
    for request_id in (2, "retry"):
        retry = access.resume(snapshot, cached, fits(request_id), **next_call, interrupted=True)
        assert retry["items"][0]["payload"] == {"value": "inf"}
        assert retry["pagination"]["page"] == 1
        assert check_next(retry, next_call)["arguments"]["cursor"] == "again"
        check_replay(expected, retry)
        retry["items"].clear()
    assert access.resume(snapshot, record, fits(), **next_call, interrupted=True) == position


@pytest.mark.parametrize(("tool", "other"), [("list_outputs", "list_measurements"),
                                             ("list_measurements", "list_outputs")])
def test_invalid_continuation_is_rejected_before_read_or_replay(tool, other):
    snapshot = access.Snapshot(SOURCE, "g1")
    args = {"limit": 1, "rank": 0, "q": "loss"}
    query = access.Query(tool, snapshot, args)
    position = access.Position(page=1)
    record = access.Continuation(query, "abc", position)
    answer = part(query, access.Coverage("complete"), position=position)
    params = dict(q="loss", rank=0, limit=1, cursor="abc")
    assert access.resume(snapshot, record, fits(), tool, params) == position
    for state in (record, record.completed(answer)):
        for source, held, name, changes in [
            (snapshot, None, tool, {}), (snapshot, state, other, {}), (snapshot, state, tool, {"cursor": "bad"}),
            (access.Snapshot("store-B", "g1"), state, tool, {}), (access.Snapshot(SOURCE, "g2"), state, tool, {}),
            (snapshot, state, tool, {"q": "lr"}), (snapshot, state, tool, {"rank": False}),
            (snapshot, state, tool, {"limit": 2}), (snapshot, state, tool, {"attempt": 2}),
        ]:
            with pytest.raises(ToolError, match="stale_continuation"):
                access.resume(source, held, fits(), name, {**params, **changes})


@pytest.mark.parametrize("mode", ["point", "overview"])
def test_only_a_completed_part_can_replay_an_interrupted_single_use_scan(mode):
    snapshot = access.Snapshot(SOURCE, "g1")
    args = {"id": "loss", "generation": GENERATION, "rank": 1, "mode": mode}
    if mode == "point":
        args["step"] = 1
    query = access.Query("get_measurement", snapshot, args)
    position = access.Position(page=2)
    record = access.Continuation(query, "abc", position)
    call = {"tool": "get_measurement", "arguments": {**args, "cursor": "abc"}}
    with pytest.raises(ToolError, match="restart_required"):
        access.resume(snapshot, record, fits(), **call, interrupted=True)
    answer = part(query, access.Coverage("missing", reasons=("no_sample",)), position=position)
    check_replay(answer, access.resume(snapshot, record.completed(answer), fits(), **call, interrupted=True))


@pytest.mark.parametrize("margin", [256, 512])
def test_escaped_wire_limit_refuses_a_longer_id_without_advancing(margin):
    snapshot = access.Snapshot(SOURCE, "g1")
    query = access.Query("list_outputs", snapshot, {})
    position = access.Position(page=1)
    record = access.Continuation(query, "abc", position)
    item = access.Item("detail", "derived", "json", {"name": '雪"\\' * 3400})
    answer = part(query, access.Coverage("complete"), items=[item], position=position, fits=fits(1, margin))
    boundary = "x" * (50_000 - wire_size(answer, "", margin))
    assert boundary and wire_size(answer, boundary, margin) == 50_000
    short, long = fits(boundary, margin), fits(boundary + "x", margin)
    cached = record.completed(answer)
    params = {"cursor": "abc"}
    with pytest.raises(ToolError, match="reply_too_large"):
        access.resume(snapshot, cached, long, "list_outputs", params)
    with pytest.raises(ToolError, match="reply_too_large"):
        part(query, access.Coverage("complete"), items=[item], position=position, fits=long)
    check_replay(answer, access.resume(snapshot, cached, short, "list_outputs", params))


@pytest.mark.parametrize("target", ["header", "item"])
def test_fragment_positions_count_utf8_bytes_and_page_omissions_once(target):
    snapshot = access.Snapshot(SOURCE, "g1")
    query = access.Query("list_outputs", snapshot, {})
    chunk = '{"name":"雪'
    tail = '"}'
    offset = len(chunk.encode())
    total = offset + len(tail.encode())
    second = access.Position(page=4, part=1, item=0, offset=offset)
    following = access.Continuation(query, "more", second)
    omitted = {"reason": "withheld", "count": 4}
    coverage = access.Coverage("partial", reasons=("withheld",), omissions=(omitted,))
    first = part(query, coverage, position=access.Position(page=4), following=following,
                 fragment=access.Fragment(target, "one", total, chunk))
    assert first["items"] == [] and first["coverage"]["omissions"] == [omitted]
    assert first["fragment"] == {"target": target, "id": "one", "total": total, "chunk": chunk}
    call = check_next(first, {"tool": "list_outputs", "arguments": {}})
    assert access.resume(snapshot, following, fits(), **call) == second
    last = part(query, coverage, position=second, fragment=access.Fragment(target, "one", total, tail))
    assert last["pagination"] == {"page": 4, "part": 1, "item": 0, "offset": offset, "next_call": None}
    assert last["coverage"]["omissions"] == []
    assert json.loads(first["fragment"]["chunk"] + last["fragment"]["chunk"]) == {"name": "雪"}
    for bad in (offset - 1, offset + 1):
        wrong = access.Continuation(query, "wrong", access.Position(page=4, part=1, offset=bad))
        with pytest.raises(ValueError):
            part(query, coverage, position=access.Position(page=4), following=wrong,
                 fragment=access.Fragment(target, "one", total, chunk))
    with pytest.raises(ToolError, match="reply_too_large"):
        part(query, coverage, fragment=access.Fragment(target, "one", total, ""))


def test_same_step_positions_advance_by_item_and_preserve_order():
    snapshot = access.Snapshot(SOURCE, "g1")
    args = {"id": "loss", "generation": GENERATION, "rank": 1, "mode": "rows"}
    query = access.Query("get_measurement", snapshot, args)
    items = [access.Item("loss", "recorded", "float64", {"value": value}, occurrence={"step": "15"})
             for value in (2.5, 2.0)]
    following = access.Continuation(query, "next", access.Position(part=1, item=2))
    answer = part(query, access.Coverage("scanning"), items=items, following=following)
    assert [item["payload"]["value"] for item in answer["items"]] == [2.5, 2.0]
    call = check_next(answer, {"tool": query.tool, "arguments": args})
    assert access.resume(snapshot, following, fits(), **call) == access.Position(part=1, item=2)
    for index in (1, 3):
        bad = access.Continuation(query, "next", access.Position(part=1, item=index))
        with pytest.raises(ValueError):
            part(query, access.Coverage("scanning"), items=items, following=bad)


def test_a_degraded_answer_requires_evidence_and_cannot_claim_completion():
    query = access.Query("list_outputs", access.Snapshot(SOURCE, "g1"), {})
    for status in ("partial", "missing", "scanning"):
        with pytest.raises(ValueError):
            part(query, access.Coverage(status))
    with pytest.raises(ValueError):
        part(query, access.Coverage("complete", not_checked=({"reason": "no_report"},)))
    with pytest.raises(ValueError):
        part(query, access.Coverage("missing", reasons=("no_report",)),
             items=[access.Item("tokens", "recorded", "int", {"value": 0})])


def test_selectors_and_source_cannot_inject_private_text_or_reader_tokens():
    snapshot = access.Snapshot(SOURCE, "g1")
    for source, generation in (("a.b", "c"), ("a", "b.c"), ("/private/run", "g1"), ("a" * 129, "g1")):
        with pytest.raises(ToolError, match="invalid_selection"):
            access.Snapshot(source, generation)
    for args in ({"q": "token=private"}, {"q": "/private/run"}, {"q": "a" * 161}, {"page_token": "secret"},
                 {"rank": False}, {"rank": 100000}, {"q": ["a"]}, {"cursor": "unbound"}):
        with pytest.raises(ToolError) as caught:
            access.Query("list_outputs", snapshot, args)
        assert "private" not in str(caught.value) and "secret" not in str(caught.value)


def test_cache_insert_requires_the_bound_tool_query_snapshot_and_position():
    snapshot = access.Snapshot(SOURCE, "g1")
    query = access.Query("list_outputs", snapshot, {"rank": 0})
    record = access.Continuation(query, "abc", access.Position(page=2))
    answer = part(query, access.Coverage("complete"), position=record.position)
    assert answer["tool"] == "list_outputs"
    for key, value in (("source", "store-B"), ("generation", "store-A.g2"), ("tool", "list_measurements"),
                       ("selectors", {"rank": 1}), ("selectors", {"rank": False}),
                       ("pagination", {**answer["pagination"], "page": 1})):
        with pytest.raises(ValueError):
            record.completed({**answer, key: value})


def test_an_item_must_belong_to_the_requested_descriptor():
    snapshot = access.Snapshot(SOURCE, "g1")
    query = access.Query("get_output", snapshot, {"id": "total", "generation": GENERATION})
    with pytest.raises(ValueError):
        part(query, access.Coverage("complete"), items=[access.Item("other", "derived", "int", {"value": 3})])
    with pytest.raises(ValueError):
        part(access.Query("list_outputs", snapshot, {}), access.Coverage("complete"),
             items=[access.Item("total", "derived", "int", {}, selectors=("page_token",))])


def test_invalid_read_selectors_cannot_be_bound_to_a_continuation():
    snapshot = access.Snapshot(SOURCE, "g1")
    args = {"id": "loss", "generation": GENERATION, "rank": 0, "mode": "rows"}
    for changes in ({"mode": "future"}, {"seq": -1}, {"limit": 257}, {"limit": 0},
                    {"resolution": "automatic"}, {"from_step": 2**63}, {"field": "a" * 65}):
        with pytest.raises(ToolError, match="invalid_selection"):
            access.Query("get_measurement", snapshot, {**args, **changes})


def test_an_empty_scan_must_advance_and_stay_bound_to_the_same_query():
    snapshot = access.Snapshot(SOURCE, "g1")
    query = access.Query("list_outputs", snapshot, {})
    other = access.Query("list_measurements", snapshot, {})
    for following in (access.Continuation(query, "abc", access.Position(part=1)),
                      access.Continuation(other, "abc", access.Position(page=1))):
        with pytest.raises(ValueError):
            part(query, access.Coverage("scanning"), following=following)
