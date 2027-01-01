"""Project dashboard aggregates and expert bands through a generation-bound reader."""

import json

import pytest

from _mcp_access import check_next, check_replay, read_call
from tensorquill.mcp_source import ToolError
from test_mcp_measurements import DESCRIPTOR, GAP, ID, SAMPLE, TOKEN, catalog, point, session


VECTOR = DESCRIPTOR | dict(kind="vector", axes=["expert"], shape=[129])
MATRIX = DESCRIPTOR | dict(axes=["expert", "field"], source="routing", population="assignments", shape=[129, 2])
MAX = 2**63 - 1


def extent(start, end):
    return {"from_step": str(start), "to_step": str(end)}


def bucket(step=10):
    low = dict(step=str(step), seq=None, ordinal="1", displaced=False, value=0, precision="int64")
    return dict(range=extent(step, step + 1), actual=extent(step, step + 1), count=3, nan=1, posinf=0, neginf=0,
                masked=0, min=low, max=low | {"value": "9007199254740993"})


def overview(*bins, **changes):
    page = point(*bins, mode="overview", requested_buckets=1, effective_buckets=1, thinned=True, support_gap=None)
    return page | changes


def tile(start=128, **changes):
    sample = SAMPLE | dict(value=[None, 7], mask=[False, True], metadata={"call": 1})
    return point(sample, descriptor=MATRIX, mode="tile", total_experts=129, expert_from=start, expert_to=129) | changes


def test_only_eligible_expert_shapes_advertise_tiles():
    allowed = [VECTOR, VECTOR | {"family": "router"}, MATRIX]
    other = [DESCRIPTOR, MATRIX | {"source": "plain"}, MATRIX | {"population": "tokens"},
             MATRIX | {"axes": ["field", "expert"]}, VECTOR | {"status": "unavailable"},
             VECTOR | {"family": "replica"}, VECTOR | {"axes": ["head"]}]
    call, _ = session(catalog(*allowed, *other))
    descriptors = call()["items"]
    assert [d["payload"]["modes"] for d in descriptors] == (
        [["point", "rows", "overview", "tile"]] * len(allowed) + [["point", "rows", "overview"]] * len(other))
    assert all("buckets" in d["selectors"] for d in descriptors)
    exact = [("training", "boundary"), ("training", "weights_unchanged"), ("system", "device_snapshot")]
    call, _ = session(catalog(*(DESCRIPTOR | dict(family=f, name=n, kind="summary") for f, n in exact)))
    for d in call()["items"]:
        assert d["payload"]["modes"] == ["point", "rows"] and "buckets" not in d["selectors"]


def test_invalid_projection_selectors_never_consume_a_page():
    call, sent = session(catalog(MATRIX), tile())
    base = dict(id=ID, rank=0, generation=call()["generation"])
    for mode, cases in (
        ("overview", [{"limit": 1}, {"buckets": 0}, {"buckets": 1025}, {"buckets": True}, {"index": 1, "field": "a"}]),
        ("tile", [{"field": "a"}, {"index": 0}, {"buckets": 1}, {"limit": 257}]),
    ):
        for changes in cases + [{"step": 1}, {"from_step": 1, "to_step": 0}, {"resolution": "latest_scalar"}]:
            with pytest.raises(ToolError, match="^invalid_selection:"):
                call("get_measurement", base | {"mode": mode} | changes)
    assert len(sent) == 1


def test_derived_bucket_preserves_extrema_and_drills_to_the_original_historical_rows_at_max_step():
    limits = extent(MAX, MAX + 1)
    raw = bucket(MAX)
    call, sent = session(catalog(DESCRIPTOR), overview(raw, history="historical", requested=limits, actual=limits))
    listing = call()
    request = read_call(listing, "get_measurement", ID, mode="overview", rank=0, attempt=9, index=0,
                        from_step=MAX, buckets=1)
    result = call(**request)
    assert sent[-1][1]["buckets"] == 1 and sent[-1][1]["fragments"] is True
    assert result["coverage"]["status"] == "complete" and result["provenance"]["thinned"]
    item, = result["items"]
    assert item["kind"] == "derived" and item["precision"] is None
    assert item["occurrence"] == {"rank": 0, "attempt": "9"}
    drill = read_call(listing, "get_measurement", ID, rank=0, mode="rows", attempt=9, index=0, from_step=MAX)
    assert item["payload"] == raw | {"drill_down": drill}


def test_overview_distinguishes_masked_values_gaps_and_empty_ranges():
    masked = bucket() | dict(masked=2, min=None, max=None)
    gap = dict(step="10", attempt="9", ordinal="1", seq=None, status="unsupported", reason="invalid")
    call, _ = session(catalog(DESCRIPTOR), overview(masked),
                      overview(bucket(), complete=False, support_gap=gap, missing_ranges=[GAP], projection_omitted=1),
                      overview(status="unsupported", actual=None, complete=False, support_gap=gap, thinned=False),
                      overview(status="no_sample", actual=None, thinned=False))
    q = read_call(call(), "get_measurement", ID, mode="overview", rank=0, index=0, buckets=1)
    payload = call(**q)["items"][0]["payload"]
    assert payload["masked"] == 2 and payload["nan"] == 1 and payload["min"] is payload["max"] is None
    partial = call(**q)
    coverage = partial["coverage"]
    assert coverage["status"] == "partial" and coverage["missing_ranges"] == [GAP]
    assert "unsupported" in coverage["reasons"] and partial["provenance"]["support_gap"] == gap
    assert coverage["omissions"] == [{"reason": "projection_omitted", "count": 1}]
    missing = call(**q)
    assert missing["coverage"]["status"] == "missing" and missing["items"] == []
    empty = call(**q)
    assert empty["coverage"]["status"] == "complete" and empty["items"] == []


def test_consumed_overview_restarts_after_loss_but_replays_a_cached_final_result():
    scan = overview(status="scanning", actual=None, thinned=False, complete=False, omitted=None, next_page_token=TOKEN)
    del scan["effective_buckets"]
    call, sent = session(catalog(DESCRIPTOR), scan, ToolError("unavailable: lost"), scan, overview(bucket()))
    q = read_call(call(), "get_measurement", ID, mode="overview", rank=0, buckets=1, index=0)
    first = call(**q)
    assert first["coverage"]["status"] == "scanning" and TOKEN not in json.dumps(first)
    lost = check_next(first, q)
    with pytest.raises(ToolError, match="^restart_required:"):
        call(**lost)
    with pytest.raises(ToolError, match="^stale_continuation:"):
        call(**lost)
    final = check_next(call(**q), q)
    answer = call(**final)
    check_replay(answer, call(**final))
    assert len(sent) == 5 and sent[-1][1]["page_token"] == TOKEN


def test_a_lost_tile_repeats_the_same_band_and_drills_to_the_whole_occurrence():
    first = SAMPLE | dict(value=list(range(256)), mask=[True] * 256)
    start = tile(0, expert_to=128, items=[first], next_page_token=TOKEN, complete=False)
    call, sent = session(catalog(MATRIX), start, ToolError("unavailable: lost"), tile())
    listing = call()
    q = read_call(listing, "get_measurement", ID, mode="tile", rank=0)
    resume = check_next(call(**q), q)
    with pytest.raises(ToolError, match="^unavailable:"):
        call(**resume)
    answer = call(**resume)
    check_replay(answer, call(**resume))
    assert sent[-1] == sent[-2] and sent[-1][1]["page_token"] == TOKEN
    assert answer["provenance"]["expert_from"] == 128 and answer["provenance"]["expert_to"] == 129
    item, = answer["items"]
    assert item["kind"] == "recorded"
    assert item["payload"] == tile()["items"][0] | {"drill_down": read_call(
        listing, "get_measurement", ID, rank=0, mode="rows", from_step=10, to_step=11, ordinal=1)}


def test_invalid_projection_identity_bounds_and_cells_cannot_be_presented():
    bad = [overview(bucket(), effective_buckets=2), overview(bucket(), requested_buckets=True),
           overview(bucket() | {"actual": extent(10, 12)}), overview(bucket() | {"count": 0}),
           overview(bucket() | {"max": bucket()["max"] | {"step": "11"}}),
           overview(bucket(), descriptor=DESCRIPTOR | {"attempt": "7"}, history="historical"),
           tile(total_experts=130), tile(expert_to=128), tile(descriptor=DESCRIPTOR),
           tile(0, items=[SAMPLE | {"value": [0] * 258, "mask": [True] * 258}]),
           tile(items=[SAMPLE]), tile(items=[SAMPLE | {"value": [None, 1], "mask": [True, False]}])]
    for page in bad:
        call, _ = session(catalog(MATRIX), page)
        selectors = dict(mode=page["mode"], rank=0)
        if page["mode"] == "overview":
            selectors.update(index=0, buckets=1)
        if page["history"] == "historical":
            selectors.update(attempt=9)
        with pytest.raises(ToolError, match="^unavailable:"):
            call("get_measurement", dict(id=ID, generation=call()["generation"], **selectors))


def test_a_reader_cannot_publish_partial_aggregates_or_nonintegral_drill_coordinates():
    for page in (overview(bucket(), next_page_token=TOKEN, complete=False),
                 overview(bucket() | {"range": extent(10, 11) | {"from_step": 10.5}}),
                 overview(bucket() | {"masked": -1, "nan": 2}),
                 tile(items=[tile()["items"][0] | {"step": 10.5}]),
                 tile(items=[tile()["items"][0] | {"ordinal": "-1"}])):
        call, _ = session(catalog(page["descriptor"]), page)
        selectors = dict(mode=page["mode"], rank=0)
        if page["mode"] == "overview":
            selectors.update(index=0, buckets=1)
        query = read_call(call(), "get_measurement", ID, **selectors)
        with pytest.raises(ToolError, match="^unavailable:"):
            call(**query)


def test_a_wide_overview_pages_all_effective_buckets_without_reusing_the_reader():
    from test_mcp_access import fits

    bins = [bucket(n) for n in range(512)]
    bins[0]["count"] = "9007199254740993"
    page = overview(*bins, requested_buckets=1024, effective_buckets=512, requested=extent(0, 512), actual=extent(0, 512))
    call, sent = session(catalog(DESCRIPTOR), page)
    request = read_call(call(), "get_measurement", ID, mode="overview", rank=0, index=0, buckets=1024)
    observed = []
    for i in range(32):
        answer = call(**request, fits=fits(request_id=i))
        assert answer["provenance"]["effective_buckets"] == 512
        assert answer["pagination"]["part"] == i and answer["items"]
        observed.extend({k: v for k, v in item["payload"].items() if k != "drill_down"} for item in answer["items"])
        if not answer["pagination"]["next_call"]:
            break
        request = check_next(answer, request)
    assert observed == bins and i > 0 and len(sent) == 2
