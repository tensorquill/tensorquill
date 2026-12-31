"""Exact paging of both tool families, including interrupted and concurrent reads."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from _mcp_access import check_next, check_replay, check_result
from tensorquill import mcp_paging as paging
from tensorquill.mcp_access import Coverage, Item, Snapshot, STALE_SELECTION
from tensorquill.mcp_source import ToolError


SNAPSHOT = Snapshot("run", "g1")
FRESH = {"generation": "run.g1"}
ORIGIN = {"reader": "saved"}
ROWS = {"tool": "get_measurement", "arguments": {"rank": 0, "mode": "rows", "id": "weights",
                                                 "generation": "run.g1", "limit": 256}}
OUTPUT = {"tool": "get_output", "arguments": {"rank": 0, "id": "weights", "generation": "run.g1"}}


def _wire_size(answer, request_id, margin):
    text = json.dumps(answer, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    wire = {"jsonrpc": "2.0", "id": request_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": False}}
    return len(json.dumps(wire, separators=(",", ":")).encode("ascii")) + 1 + margin


def _fits(answer, request_id=1, margin=512):
    return _wire_size(answer, request_id, margin) <= 50_000


def _page(items=(), token=None, *, snapshot=SNAPSHOT, coverage=None, provenance=ORIGIN, cumulative=()):
    return paging.Page(snapshot, coverage or Coverage("scanning" if token else "complete"),
                       provenance, FRESH, items, token, cumulative_omissions=cumulative)


def _read(session, call, fetch, fits=_fits, snapshot=SNAPSHOT):
    return session.read(snapshot, **call, fits=fits, fetch=fetch)


@pytest.mark.parametrize("margin", [256, 512])
@pytest.mark.parametrize("initial", [ROWS, OUTPUT])
def test_prefix_is_maximal_and_no_token_advances_until_the_page_is_drained(initial, margin):
    session = paging.Pager()
    expected = []
    kind = "recorded" if initial == ROWS else "judgment"
    for i in range(257):
        coords = {"rank": 0, "attempt": "4", "step": "19", "seq": "7", "ordinal": str(i)}
        expected.append({"id": "weights", "kind": kind, "precision": "uint64", "selectors": [],
                         "payload": {"value": "18446744073709551615", "label": '雪\n"\\' * (i % 17)},
                         "occurrence": coords})
    reads = []
    gap = {"rank": 1, "from_step": "5", "to_step": "9"}
    unchecked = {"rank": 1, "reason": "unreadable"}
    omitted = {"reason": "missing_omitted", "count": "5"}

    def fetch(query, token):
        reads.append(token)
        if token is None:
            return _page(token="empty-private", coverage=Coverage("partial", ("unreadable",), (unchecked,),
                                                                  (gap,), (omitted,)),
                         cumulative=("missing_omitted",))
        if token == "empty-private":
            return _page([Item(**row) for row in expected[:256]], "next-private",
                         coverage=Coverage("partial", ("unreadable",), missing_ranges=(gap,), omissions=(omitted,)),
                         cumulative=("missing_omitted",))
        return _page([Item(**expected[-1])], coverage=Coverage("partial", ("unreadable",),
                     omissions=({**omitted, "count": "7"},)), cumulative=("missing_omitted",))

    request_id = 'retry雪"\\' * 211

    def fits(answer):
        return _fits(answer, request_id, margin)

    first = _read(session, initial, fetch, fits)
    check_result(first, source="run", generation="run.g1", selectors=initial["arguments"], items=[],
                 status="partial", reasons=["unreadable"], not_checked=[unchecked],
                 missing_ranges=[gap], omissions=[omitted])
    position = 0
    call = check_next(first, initial)
    for part in range(256):
        answer = _read(session, call, fetch, fits)
        assert fits(answer) and "private" not in json.dumps(answer)
        assert reads == [None, "empty-private"]
        pag = answer["pagination"]
        assert (pag["page"], pag["part"], pag["item"], pag["offset"]) == (1, part, position, 0)
        count = len(answer["items"])
        assert count > 0
        check_result(answer, source="run", generation="run.g1", selectors=initial["arguments"],
                     items=expected[position:position + count], status="partial",
                     reasons=["unreadable"], not_checked=[unchecked], missing_ranges=[gap])
        position += count
        call = check_next(answer, initial)
        if position == 256:
            break
        assert not fits({**answer, "items": answer["items"] + [expected[position]]})
    assert part > 0 and position == 256
    last = _read(session, call, fetch, fits)
    assert last["pagination"] == {"page": 2, "part": 0, "item": 0, "offset": 0, "next_call": None}
    check_result(last, source="run", generation="run.g1", selectors=initial["arguments"], items=expected[-1:],
                 status="partial", reasons=["unreadable"], not_checked=[unchecked], missing_ranges=[gap],
                 omissions=[{**omitted, "count": "2"}])
    assert reads == [None, "empty-private", "next-private"]


def _compact(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()


@pytest.mark.parametrize("margin", [256, 512])
@pytest.mark.parametrize("status", ["partial", "complete", "missing"])
def test_large_headers_then_large_items_reassemble_exactly_once(status, margin):
    session = paging.Pager()
    text = '🎐雪"\\\n' * 5000
    origin = {"summary": text, "reader": "offline"}
    omitted = [] if status == "complete" else [{"reason": "unreadable", "count": 7}]
    reasons = [] if status == "complete" else ["unreadable"]
    expected = {"header": _compact({"provenance": origin, "freshness": FRESH, "coverage": {
        "status": status, "reasons": reasons, "not_checked": [], "missing_ranges": [], "omissions": omitted}})}
    rows = []
    if status != "missing":
        item = {"id": "weights", "kind": "derived", "precision": "uint64",
                "payload": {"value": ["18446744073709551615", None], "shape": [2],
                            "mask": [True, False], "name": text}, "selectors": [], "occurrence": {}}
        rows = [Item(**item), Item("weights", "judgment", None, {"value": "unknown"})]
        expected["item"] = _compact(item)

    def fetch(query, token):
        assert token is None
        return _page(rows, coverage=Coverage(status, tuple(reasons), omissions=tuple(omitted)), provenance=origin)

    received = {target: b"" for target in expected}
    call = OUTPUT
    for index in range(100):
        answer = _read(session, call, fetch, lambda x: _fits(x, index, margin))
        assert _fits(answer, index, margin)
        assert answer["provenance"] == answer["freshness"] == {"header_page": 0}
        pag = answer["pagination"]
        assert (pag["page"], pag["part"]) == (0, index)
        fragment = answer["fragment"]
        if fragment:
            target = fragment["target"]
            assert fragment["id"] == ("header" if target == "header" else "weights")
            assert not answer["items"] and pag["item"] == 0
            assert fragment["total"] == len(expected[target])
            assert pag["offset"] == len(received[target])
            if target == "item":
                assert received["header"] == expected["header"]
            chunk = fragment["chunk"]
            assert chunk
            received[target] += chunk.encode()
            tail = expected[target][len(received[target]):].decode()
            if tail:
                longer = {**answer, "fragment": {**fragment, "chunk": chunk + tail[0]}}
                assert not _fits(longer, index, margin)
        else:
            assert pag["item"] == 1 and pag["offset"] == 0
            assert answer["items"] == [{"id": "weights", "kind": "judgment", "precision": None,
                                        "payload": {"value": "unknown"}, "selectors": [], "occurrence": {}}]
            assert pag["next_call"] is None
        if not pag["next_call"]:
            assert answer["coverage"]["status"] == status
            assert bool(fragment) == (status == "missing")
            break
        assert answer["coverage"]["status"] == ("partial" if status == "partial" else "scanning")
        call = check_next(answer, OUTPUT)
    else:
        pytest.fail("fragment stream did not terminate")
    assert received == expected


def test_unexpected_descriptor_is_rejected_even_for_a_fragment():
    with pytest.raises(ValueError, match="descriptor"):
        _read(paging.Pager(), OUTPUT,
              lambda *_: _page([Item("other", "recorded", None, {"value": "雪" * 50_000})]))


@pytest.mark.parametrize("mode", ["point", "overview", "tile", "rows"])
def test_interruption_consumes_a_scan_once_but_repeatable_reads_retry_the_same_token(mode):
    session = paging.Pager()
    args = {"mode": mode, "rank": 0, "id": "weights", "generation": "run.g1"}
    initial = {"tool": "get_measurement", "arguments": args}
    calls = []

    def fetch(query, token):
        calls.append(token)
        if token is None:
            return _page(token="private")
        if len(calls) == 2:
            raise TimeoutError
        return _page([Item("weights", "recorded", None, {"value": 3})])

    call = check_next(_read(session, initial, fetch), initial)
    if mode in ("point", "overview"):
        with pytest.raises(ToolError, match="restart_required"):
            _read(session, call, fetch)
        with pytest.raises(ToolError, match="stale_continuation"):
            _read(session, call, fetch)
        assert calls == [None, "private"]
    else:
        with pytest.raises(TimeoutError):
            _read(session, call, fetch)
        answer = _read(session, call, fetch)
        assert answer["items"][0]["payload"]["value"] == 3
        check_replay(answer, _read(session, call, fetch))
        assert calls == [None, "private", "private"]


def test_overlapping_calls_and_lost_replies_keep_one_page_and_one_next_handle():
    session = paging.Pager()
    start, release = threading.Event(), threading.Event()
    reads = []

    def fetch(query, token):
        reads.append(token)
        if token is None:
            return _page(token="private")
        start.set()
        assert release.wait(5)
        return _page([Item("weights", "recorded", None, {"value": "雪" * 100_000})], "next")

    call = check_next(_read(session, ROWS, fetch), ROWS)
    with ThreadPoolExecutor(2) as executor:
        try:
            first = executor.submit(_read, session, call, fetch)
            assert start.wait(5)
            second = executor.submit(_read, session, call, fetch)
        finally:
            release.set()
        original = first.result()
        check_replay(original, second.result())
    expected = json.loads(json.dumps(original))
    original["fragment"]["chunk"] = "mutated"
    for rpc in (2, 3):
        retry = _read(session, call, fetch, lambda x: _fits(x, rpc))
        check_replay(expected, retry)
        retry["pagination"].clear()
    with pytest.raises(ToolError, match="reply_too_large"):
        _read(session, call, fetch, lambda x: _fits(x, "longer" * 100))
    more = check_next(_read(session, call, fetch), ROWS)
    second = _read(session, more, fetch)
    assert second["pagination"]["offset"] == len(expected["fragment"]["chunk"].encode())
    assert reads == [None, "private"]


def test_even_an_unfittable_id_cannot_spend_a_point_token_twice():
    session = paging.Pager()
    initial = {"tool": "get_measurement", "arguments": {"rank": 0, "mode": "point", "step": 1,
                                                        "id": "weights", "generation": "run.g1"}}
    reads = []

    def fetch(query, token):
        reads.append(token)
        return _page(token="private") if token is None else _page([Item("weights", "recorded", None, {"value": 1})])

    call = check_next(_read(session, initial, fetch), initial)
    with pytest.raises(ToolError, match="reply_too_large"):
        _read(session, call, fetch, lambda x: _fits(x, "x" * 50_000))
    assert _read(session, call, fetch)["items"][0]["payload"]["value"] == 1
    assert reads == [None, "private"]


@pytest.mark.parametrize("stale", ["selection", "generation", "token"])
def test_a_rejected_token_or_snapshot_invalidates_the_whole_chain(stale):
    session = paging.Pager()
    reads = []

    def fetch(query, token):
        reads.append(token)
        if token is None:
            return _page(token="first")
        if token == "first":
            return _page(token="second")
        if stale == "generation":
            return _page(snapshot=Snapshot("run", "g2"))
        if stale == "selection":
            raise ToolError(STALE_SELECTION)
        raise ToolError("invalid_selection: Use the selectors returned by discovery.")

    first = check_next(_read(session, ROWS, fetch), ROWS)
    second = check_next(_read(session, first, fetch), ROWS)
    for call in (second, second, first):
        with pytest.raises(ToolError, match="stale_continuation"):
            _read(session, call, fetch)
    assert reads == [None, "first", "second"]


def test_a_cursor_binds_tool_source_generation_and_typed_selectors_even_on_replay():
    session = paging.Pager()
    reads = []

    def fetch(query, token):
        reads.append(token)
        return _page(token="private") if token is None else _page()

    call = check_next(_read(session, ROWS, fetch), ROWS)
    for cached in (False, True):
        if cached:
            assert _read(session, call, fetch)["pagination"]["next_call"] is None
        for tool, args, snapshot in [
            ("get_output", {}, SNAPSHOT), ("get_measurement", {"rank": False}, SNAPSHOT),
            ("get_measurement", {"limit": 255}, SNAPSHOT), ("get_measurement", {"index": 1}, SNAPSHOT),
            ("get_measurement", {}, Snapshot("other", "g1")),
        ]:
            with pytest.raises(ToolError, match="stale_continuation"):
                _read(session, {"tool": tool, "arguments": {**call["arguments"], **args}}, fetch, snapshot=snapshot)
    for snapshot in (Snapshot("run", "g2"), SNAPSHOT):
        with pytest.raises(ToolError, match="stale_continuation"):
            _read(session, call, fetch, snapshot=snapshot)
    assert reads == [None, "private"]


def test_idle_expiry_extends_on_use_and_restart_does_not_read_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    now = 0
    monkeypatch.setattr(paging, "monotonic", lambda: now)
    session = paging.Pager()
    reads = []

    def fetch(query, token):
        reads.append(token)
        return _page(token="private") if token is None else _page()

    call = check_next(_read(session, OUTPUT, fetch), OUTPUT)
    now = 299
    answer = _read(session, call, fetch)
    now = 598
    check_replay(answer, _read(session, call, fetch))
    with pytest.raises(ToolError, match="stale_continuation"):
        _read(paging.Pager(), call, fetch)
    now += 300
    with pytest.raises(ToolError, match="stale_continuation"):
        _read(session, call, fetch)
    assert reads == [None, "private"]
    assert not list(tmp_path.iterdir())


def test_one_lru_charges_metadata_and_only_one_page_copy_across_both_families():
    session = paging.Pager()
    reads = []

    def fetch(query, token):
        reads.append(query.tool)
        # Three strings alone fit, three strings plus selector and reply state cannot.
        data = "x" * (16 * 1024 * 1024 // 3 - 5000)
        return _page([Item("weights", "recorded", None, {"value": data})])

    keep = check_next(_read(session, ROWS, fetch), ROWS)
    oldest = check_next(_read(session, OUTPUT, fetch), OUTPUT)
    answer = _read(session, keep, fetch)
    more = check_next(answer, ROWS)
    newest = check_next(_read(session, OUTPUT, fetch), OUTPUT)
    with pytest.raises(ToolError, match="stale_continuation"):
        _read(session, oldest, fetch)
    check_replay(answer, _read(session, keep, fetch))
    assert _read(session, more, fetch)["pagination"]["part"] == 2
    assert _read(session, newest, fetch)["pagination"]["part"] == 1
    assert reads == ["get_measurement", "get_output", "get_output"]


def test_pending_cursors_charge_their_selectors_and_page_metadata():
    session = paging.Pager()
    data = "x" * (16 * 1024 * 1024 // 3 - 400)

    def fetch(query, token):
        return _page([Item("weights", "recorded", None, {"value": data})])

    first, middle, last = [check_next(_read(session, ROWS, fetch), ROWS) for _ in range(3)]
    with pytest.raises(ToolError, match="stale_continuation"):
        _read(session, first, fetch)
    assert middle != last
    for call in (middle, last):
        assert _read(session, call, fetch)["pagination"]["part"] == 1


@pytest.mark.parametrize("tool", ["list_measurements", "list_outputs"])
def test_the_first_observed_listing_pins_its_generation_and_source_clear_only_drops_its_cursors(tool):
    from types import SimpleNamespace

    source = SimpleNamespace(pager=None)
    call = {"tool": tool, "arguments": {"limit": 1}}
    seen = []

    def fetch(query, token):
        seen.append((query.snapshot, token))
        observed = Snapshot(query.snapshot.source, "g1")
        return _page([Item("tokens", "recorded", None, {"name": "tokens"})],
                     "private" if token is None else None, snapshot=observed)

    calls = []
    for name in ("run", "other"):
        answer = _read(paging.for_source(source), call, fetch, snapshot=Snapshot(name, "pending"))
        assert answer["generation"] == name + ".g1"
        calls.append(check_next(answer, call))
    paging.for_source(source).clear(source="run")
    with pytest.raises(ToolError, match="stale_continuation"):
        _read(paging.for_source(source), calls[0], fetch)
    assert _read(paging.for_source(source), calls[1], fetch,
                 snapshot=Snapshot("other", "g1"))["pagination"]["next_call"] is None
    assert seen == [(Snapshot("run", "pending"), None), (Snapshot("other", "pending"), None),
                    (Snapshot("other", "g1"), "private")]


def test_cancelling_a_point_scan_discards_the_consumed_token():
    from asyncio import CancelledError

    session = paging.Pager()
    call = {"tool": "get_measurement", "arguments": {"id": "weights", "generation": "run.g1",
                                                     "rank": 0, "mode": "point", "step": 7}}
    seen = []

    def fetch(query, token):
        seen.append(token)
        if token is None:
            return _page(token="single")
        raise CancelledError

    next_call = check_next(_read(session, call, fetch), call)
    with pytest.raises(CancelledError):
        _read(session, next_call, fetch)
    with pytest.raises(ToolError, match="stale_continuation"):
        _read(session, next_call, fetch)
    assert seen == [None, "single"]


def test_later_complete_page_preserves_prior_gaps_without_recounting_page_omissions():
    session = paging.Pager()
    gap = {"rank": 0, "from_step": "15", "to_step": "19"}
    unchecked = {"reason": "no_report", "rank": 1}
    omitted = {"kind": "redaction", "count": 4}

    def fetch(query, token):
        if token is None:
            return _page(token="private", coverage=Coverage("partial", ("unreadable",), (unchecked,),
                                                            (gap,), (omitted,)))
        return _page()

    first = _read(session, OUTPUT, fetch)
    assert first["coverage"]["omissions"] == [omitted]
    final = _read(session, check_next(first, OUTPUT), fetch)
    check_result(final, source="run", generation="run.g1", selectors=OUTPUT["arguments"], items=[],
                 status="partial", reasons=["unreadable"], not_checked=[unchecked], missing_ranges=[gap])
    assert final["pagination"]["next_call"] is None


def test_a_terminal_page_can_fit_when_a_shorter_prefix_with_a_next_call_cannot():
    session = paging.Pager()

    def fetch(query, token):
        return _page([Item("weights", "recorded", "int", {"value": number}) for number in (1, 2)])

    whole = _read(session, ROWS, fetch)
    assert [row["payload"]["value"] for row in whole["items"]] == [1, 2]
    assert whole["pagination"]["next_call"] is None
    request_id = "x" * (50_000 - _wire_size(whole, "", 512))
    cursor = {"tool": ROWS["tool"], "arguments": {**ROWS["arguments"], "cursor": "x" * 32}}
    prefix = {**whole, "items": whole["items"][:1], "coverage": {**whole["coverage"], "status": "scanning"},
              "pagination": {**whole["pagination"], "next_call": cursor}}
    assert not _fits(prefix, request_id) and _wire_size(whole, request_id, 512) == 50_000
    assert _read(session, ROWS, fetch, lambda x: _fits(x, request_id)) == whole


@pytest.mark.parametrize(("value", "status"), [(None, "missing"), (0, "partial"), ("雪" * 10_000, "partial")],
                         ids=["empty", "whole", "fragmented"])
def test_terminal_missing_is_query_wide_across_an_empty_scan(value, status):
    session = paging.Pager()
    reads = []
    gap = {"rank": 0, "from_step": "8", "to_step": "10"}
    unchecked = {"rank": 0, "reason": "unavailable"}

    def fetch(query, token):
        reads.append(token)
        if token is None:
            rows = [] if value is None else [Item("weights", "recorded", None, {"value": value})]
            return _page(rows, "empty")
        if token == "empty":
            return _page(token="last", coverage=Coverage("partial", ("gap",), missing_ranges=(gap,)))
        return _page(coverage=Coverage("missing", ("unavailable",), not_checked=(unchecked,)),
                     provenance={**ORIGIN, "status": "unavailable"})

    first = _read(session, ROWS, fetch)
    if isinstance(value, str):
        assert first["fragment"]["target"] == "item"
        tail = _read(session, check_next(first, ROWS), fetch)
        assert json.loads(first["fragment"]["chunk"] + tail["fragment"]["chunk"])["payload"]["value"] == value
        first = tail
    else:
        assert [item["payload"]["value"] for item in first["items"]] == ([] if value is None else [value])
    middle = _read(session, check_next(first, ROWS), fetch)
    assert middle["items"] == [] and middle["pagination"]["page"] == 1
    call = check_next(middle, ROWS)
    final = _read(session, call, fetch)
    assert final["provenance"]["status"] == "unavailable"
    assert final["pagination"]["next_call"] is None
    check_result(final, source="run", generation="run.g1", selectors=ROWS["arguments"], items=[],
                 status=status, reasons=["gap", "unavailable"], not_checked=[unchecked], missing_ranges=[gap])
    check_replay(final, _read(session, call, fetch))
    assert reads == [None, "empty", "last"]


def test_cursor_preflight_neither_consumes_nor_extends_the_idle_deadline(monkeypatch):
    now = 10.0
    monkeypatch.setattr(paging, "monotonic", lambda: now)
    session = paging.Pager()
    initial = _read(session, OUTPUT, lambda q, token: _page(token="private"))
    call = initial["pagination"]["next_call"]
    now += 299
    session.check_call(**call)
    with pytest.raises(ToolError, match="stale_continuation"):
        session.check_call("get_output", {**call["arguments"], "rank": False})
    with pytest.raises(ToolError, match="stale_continuation"):
        session.check_call("get_measurement", call["arguments"])
    now += 1
    with pytest.raises(ToolError, match="stale_continuation"):
        session.check_call(**call)
