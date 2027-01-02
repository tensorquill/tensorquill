"""Rust pages and application continuations through the measurement adapters."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from _mcp_access import check_next, check_replay, read_call
from tensorquill.mcp_source import ToolError
from test_mcp_access import fits
from test_mcp_measurements import DESCRIPTOR, GAP, GEN, ID, SAMPLE, TOKEN, catalog, point, session


SCALAR = DESCRIPTOR | dict(kind="scalar", family="scalar", attachment="scalar")
ROW = SAMPLE | dict(value=0, precision="int", seq="0", ordinal=None)
RANGE = {"from_step": 10, "to_step": 11}


def rows(*items, **changes):
    return point(*items, mode="rows", descriptor=SCALAR, **changes)


def test_all_same_step_rows_in_source_order_across_two_rust_pages_and_wire_parts():
    expected = [ROW | {"value": n, "seq": str(n)} for n in reversed(range(257))]
    call, sent = session(catalog(SCALAR), rows(*expected[:256], next_page_token=TOKEN, complete=False),
                         rows(*expected[256:]))
    request = read_call(call(), "get_measurement", ID, mode="rows", rank=0, limit=256, **RANGE)
    selectors = request["arguments"] | {"fragments": True, "generation": GEN}
    observed = []
    seen = []
    for _ in range(32):
        answer = call(**request, fits=fits(margin=512))
        assert TOKEN not in json.dumps(answer)
        position = answer["pagination"]
        seen.append((position["page"], position["part"]))
        assert len(sent) == position["page"] + 2
        assert position["item"] == len(observed) % 256
        assert answer["fragment"] is None and answer["items"]
        for item in answer["items"]:
            assert item["occurrence"] == dict(rank=0, attempt="9", step="10",
                                              seq=expected[len(observed)]["seq"], ordinal=None)
            observed.append(item["payload"])
        if position["next_call"] is None:
            assert answer["coverage"]["status"] == "complete"
            break
        assert answer["coverage"]["status"] == "scanning"
        request = check_next(answer, request)
    assert observed == expected and seen[1] == (0, 1) and seen[-1] == (1, 0)
    assert sent[1:] == [("get_measurement", selectors), ("get_measurement", selectors | {"page_token": TOKEN})]


def test_row_selection_types_open_bounds_empty_ranges_and_projections():
    selected = SAMPLE | {"value": 0, "mask": True}
    call, sent = session(catalog(DESCRIPTOR), point(selected, mode="rows"),
                         point(mode="rows", status="no_sample", actual=None),
                         point(mode="rows", status="no_sample", actual=None))
    listed = call()
    for args in ({"step": 10}, {"limit": 257}, {"limit": True}, {"from_step": 1, "to_step": 0},
                 {"resolution": "latest_scalar"}, {"field": "name", "index": 0}, {"buckets": 2}):
        with pytest.raises(ToolError, match="invalid_selection"):
            call("get_measurement", dict(mode="rows", rank=0, id=ID, generation=listed["generation"], **args))
    assert len(sent) == 1
    for args in ({"from_step": -(2**63), "ordinal": 1, "index": 0},
                 {"from_step": 11, "to_step": 11}, {"to_step": 2**63 - 1}):
        request = read_call(listed, "get_measurement", ID, mode="rows", rank=0, **args)
        answer = call(**request)
        assert sent[-1] == ("get_measurement", request["arguments"] | {"generation": GEN, "fragments": True})
        if "index" in args:
            item, = answer["items"]
            assert item["payload"]["mask"] is True and item["payload"]["value"] == 0
        else:
            assert answer["items"] == [] and answer["provenance"]["status"] == "no_sample"


def test_mixed_rows_keep_ordered_refusals_and_count_repeated_catalog_gaps_once():
    missing = dict(attempt="9", step="10", seq="4", ordinal=None, status="unreadable", reason="unavailable")
    call, sent = session(catalog(SCALAR), rows(ROW, missing, complete=False, next_page_token=TOKEN,
                                             missing_ranges=[GAP], missing_omitted=4, projection_omitted=1),
                         rows(ROW | {"seq": "8"}, complete=False, missing_ranges=[GAP], missing_omitted=4))
    request = read_call(call(), "get_measurement", ID, mode="rows", rank=0, **RANGE)
    first = call(**request)
    assert [item["payload"] for item in first["items"]] == [ROW, missing]
    assert first["coverage"]["status"] == "partial"
    assert first["coverage"]["omissions"] == [
        {"reason": "missing_omitted", "count": 4}, {"reason": "projection_omitted", "count": 1}]
    last = call(**check_next(first, request))
    assert last["coverage"]["missing_ranges"] == [GAP]
    assert last["coverage"]["status"] == "partial" and last["coverage"]["omissions"] == []
    assert last["items"][0]["occurrence"]["seq"] == "8" and len(sent) == 3


def scan():
    return point(status="scanning", complete=False, next_page_token=TOKEN, actual=None, omitted=None)


def test_a_single_use_point_scan_replays_the_same_response_after_concurrent_retries():
    call, sent = session(catalog(DESCRIPTOR), scan(), point(SAMPLE))
    get = read_call(call(), "get_measurement", ID, mode="point", rank=0, step=10)
    first = call(**get)
    assert first["coverage"]["status"] == "scanning" and first["items"] == []
    resume = check_next(first, get)
    with ThreadPoolExecutor(max_workers=3) as pool:
        good, retry, again = pool.map(lambda _: call(**resume), range(3))
    assert good["items"][0]["payload"] == SAMPLE and good["coverage"]["status"] == "complete"
    assert good["pagination"]["next_call"] is None
    check_replay(good, retry)
    check_replay(good, again)
    with pytest.raises(ToolError, match="reply_too_large"):
        call(**resume, fits=lambda answer: False)
    check_replay(good, call(**resume))
    assert len(sent) == 3 and sent[-1][1]["page_token"] == TOKEN


def test_lost_point_read_requires_restart_but_a_row_retry_reuses_its_input():
    call, sent = session(catalog(DESCRIPTOR), scan(), ToolError("unavailable: disconnected"),
                         point(SAMPLE, mode="rows", complete=False, next_page_token=TOKEN),
                         ToolError("unavailable: disconnected"), point(SAMPLE, mode="rows"))
    listed = call()
    get = read_call(listed, "get_measurement", ID, mode="point", rank=0, step=10)
    resume = check_next(call(**get), get)
    with pytest.raises(ToolError, match="restart_required"):
        call(**resume)
    with pytest.raises(ToolError, match="stale_continuation"):
        call(**resume)
    assert len(sent) == 3
    get = read_call(listed, "get_measurement", ID, mode="rows", rank=0)
    resume = check_next(call(**get), get)
    with pytest.raises(ToolError, match="unavailable"):
        call(**resume)
    assert call(**resume)["items"][0]["payload"] == SAMPLE
    assert sent[-2] == sent[-1] and sent[-1][1]["page_token"] == TOKEN


def slices():
    sample = SAMPLE | {"value": ["9223372036854775807", "μ\"\\." * 7000, "nan"],
                       "metadata": {"label": "/private/kept-out"}}
    data = json.dumps(sample, ensure_ascii=False, separators=(",", ":"))
    split = data.index("kept-out")
    first, last = data[:split], data[split:]
    original = dict(identity="e" * 64, total=len(data.encode()))
    start = point(mode="rows", fragment=original | dict(offset=0, text=first, next_token="9" * 96))
    end = dict(generation=GEN, fragment=original | dict(offset=len(first.encode()), text=last, next_token=None))
    return start, end, sample


def test_private_item_is_assembled_before_redaction_and_escaped_mcp_fragmentation():
    start, end, sample = slices()
    call, sent = session(catalog(DESCRIPTOR), point(mode="rows", status="scanning", complete=False,
                                                  next_page_token=TOKEN, actual=None), start, end)
    listing = call()
    get = read_call(listing, "get_measurement", ID, mode="rows", rank=0, **RANGE)
    request = check_next(call(**get), get)
    raw = bytearray()
    for _ in range(16):
        part = call(**request, fits=fits(margin=256))
        fragment = part["fragment"]
        assert fragment["target"] == "item" and not part["items"]
        assert part["pagination"]["offset"] == len(raw)
        raw.extend(fragment["chunk"].encode())
        assert "9" * 96 not in json.dumps(part) and "e" * 64 not in json.dumps(part)
        if part["pagination"]["next_call"] is None:
            break
        request = check_next(part, request)
    assert len(raw) == fragment["total"] and part["pagination"]["next_call"] is None
    item = json.loads(raw)
    assert item["payload"]["value"] == sample["value"] and item["payload"]["mask"] == sample["mask"]
    assert b"kept-out" not in raw and b"/private/" not in raw
    assert item["occurrence"] == dict(rank=0, attempt="9", step="10", seq=None, ordinal="1")
    selectors = get["arguments"] | {"generation": GEN, "fragments": True}
    assert [args for _, args in sent[1:]] == [
        selectors, selectors | {"page_token": TOKEN}, selectors | {"fragment_token": "9" * 96}]


@pytest.mark.parametrize("fault", ["identity", "gap", "repeat", "total", "truncated", "oversize", "generation"])
def test_corrupt_or_stale_private_fragments_never_supply_an_item(fault):
    start, end, _ = slices()
    tail = end["fragment"]
    if fault == "identity":
        tail["identity"] = "d" * 64
    elif fault in ("gap", "repeat"):
        tail["offset"] += 1 if fault == "gap" else -1
    elif fault == "total":
        tail["total"] += 1
    elif fault == "truncated":
        start["fragment"]["next_token"] = None
    elif fault == "oversize":
        start["fragment"]["total"] = 8 * 1024 * 1024 + 1
    else:
        end["generation"] = "b" * 32
    call, sent = session(catalog(DESCRIPTOR), start, end)
    get = read_call(call(), "get_measurement", ID, mode="rows", rank=0, **RANGE)
    error = {"generation": "stale_selection", "oversize": "reply_too_large"}.get(fault, "unavailable")
    with pytest.raises(ToolError, match=error):
        call(**get)
    assert len(sent) == (2 if fault in ("truncated", "oversize") else 3)


def test_a_field_omitted_at_the_source_stays_distinct_from_a_transport_limit():
    descriptor = DESCRIPTOR | dict(kind="summary", status="unavailable", reason="byte_limit", complete=False)
    omitted = dict(attempt="9", step="10", seq=None, ordinal="1", status="omitted", reason="byte_limit")
    call, sent = session(catalog(descriptor), point(mode="rows", descriptor=descriptor, status="scanning",
                                                  complete=False, next_page_token=TOKEN, actual=None),
                         point(omitted, mode="rows", descriptor=descriptor, status="omitted", complete=False,
                               projection_omitted=1))
    request = read_call(call(), "get_measurement", ID, rank=0, mode="rows", field="mean", **RANGE)
    scanning = call(**request)
    assert scanning["coverage"]["status"] == "partial"
    assert "byte_limit" in scanning["coverage"]["reasons"]
    final = call(**check_next(scanning, request))
    assert sent[-1][1]["field"] == "mean" and sent[-1][1]["page_token"] == TOKEN
    assert final["items"][0]["payload"] == omitted
    assert final["coverage"]["status"] == "partial" and "byte_limit" in final["coverage"]["reasons"]
    assert final["coverage"]["omissions"] == [{"reason": "projection_omitted", "count": 1}]


@pytest.mark.parametrize(("has_rows", "empty_pages"), [(True, 0), (True, 2), (False, 2)])
def test_an_empty_unavailable_tail_preserves_earlier_rows_and_gaps(has_rows, empty_pages):
    first = rows(ROW) if has_rows else rows(status="scanning", actual=None)
    first.update(complete=False, next_page_token=TOKEN, missing_ranges=[GAP])
    scans = [rows(status="scanning", actual=None, complete=False, next_page_token=str(i) * 72)
             for i in range(empty_pages)]
    final = rows(status="unavailable", actual=None, complete=False)
    call, sent = session(catalog(SCALAR), first, *scans, final)
    request = read_call(call(), "get_measurement", ID, mode="rows", rank=0, **RANGE)
    answer = call(**request)
    assert [item["payload"] for item in answer["items"]] == ([ROW] if has_rows else [])
    for _ in range(empty_pages + 1):
        assert answer["coverage"]["status"] == "partial"
        assert answer["coverage"]["missing_ranges"] == [GAP]
        request = check_next(answer, request)
        answer = call(**request)
        assert answer["items"] == []
    assert answer["pagination"]["next_call"] is None
    assert answer["coverage"]["status"] == ("partial" if has_rows else "missing")
    assert answer["coverage"]["missing_ranges"] == [GAP]
    assert set(answer["coverage"]["reasons"]) == {"unreadable", "unavailable"}
    check_replay(answer, call(**request))
    assert len(sent) == empty_pages + 3


def test_a_damaged_diagnostic_in_a_saved_page_does_not_hide_verified_neighbors():
    descriptor = DESCRIPTOR | dict(name="integrity", kind="summary", family="diagnostic", attachment="training")
    raw = dict(sequence=[], padding=[dict(microbatch=0, convention="binary", padded=1, visible=0)],
               mode=dict(eligible=1, unexpected=0, first=None), schedule=[], adam=[],
               not_checked=dict(sequence="missing", schedule="missing", adam="unsupported"))
    good = SAMPLE | dict(value=raw, seq=None, ordinal=None)
    bad = good | dict(value=dict(raw, padding=[dict(raw["padding"][0], visible=2)]))
    call, _ = session(catalog(descriptor), point(good, bad, good, mode="rows", descriptor=descriptor))
    result = call(**read_call(call(), "get_measurement", ID, mode="rows", rank=0, **RANGE))
    first, rejected, last = [item["payload"] for item in result["items"]]
    assert first == good == last
    assert rejected["status"] == "unreadable" and "value" not in rejected
    assert result["coverage"]["status"] == "partial"
