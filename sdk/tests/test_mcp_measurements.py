"""The dashboard's saved measurement pages through the two exact handlers."""

import copy
import json

import pytest

from _mcp_access import check_next, check_result, read_call
from tensorquill import mcp_measurements as measurements
from tensorquill import mcp_protocol
from tensorquill.mcp_reader import Reader
from tensorquill.mcp_source import Source, ToolError


ID = "f" * 64
GEN = "a" * 32
TOKEN = "8" * 72
DESCRIPTOR = dict(id=ID, family="measurement", reader="record", rank=0, attempt="9", name="values",
                  source="plain", kind="matrix", status="available", units="tokens", shape=[2, 2],
                  axes=["layer", "expert"], dtype="float32", attachment="training", complete=True)
SAMPLE = dict(attempt="9", step="10", seq=None, ordinal="1", status="available", precision="float32",
              value=[0, "nan", "inf", None], mask=[True, True, True, False], displaced=False)
GAP = {"domain": "step", "rank": 0, "attempt": "9", "first": "5", "last": "7", "reason": "unreadable"}


def catalog(*items, **changes):
    return dict(generation=GEN, next_page_token=None, items=list(items), missing_ranges=[], missing_omitted=0,
                scan_in_progress=False, scan_complete=True, membership="ledger", scanned_documents=1,
                scanned_parts=2, total_parts=2) | changes


def point(*items, **changes):
    return dict(generation=GEN, next_page_token=None, items=list(items), missing_ranges=[], missing_omitted=0,
                complete=True, mode="point", status="available", resolution="exact", history="resolved",
                rank=0, descriptor=DESCRIPTOR, id=ID, omitted=0, projection_omitted=0, thinned=False,
                requested={"from_step": "10", "to_step": "11"}, actual={"from_step": "10", "to_step": "11"}) | changes


def clean(value):
    return mcp_protocol._private(mcp_protocol._strict(value), ())


def session(*pages, rank=None):
    source = Source("saved")
    reader = source.reader = Reader(None, rank)
    pending = iter(pages)
    sent = []

    def request(op, selectors):
        sent.append((op, selectors))
        page = next(pending)
        if isinstance(page, Exception):
            raise page
        return copy.deepcopy(page)

    reader.request = request

    def call(tool="list_measurements", arguments=None, fits=lambda answer: True):
        return getattr(measurements, tool)(source, arguments or {}, fits, clean)

    return call, sent


def test_catalog_to_exact_point_binds_original_arguments_and_reports_all_coordinates():
    call, sent = session(catalog(DESCRIPTOR), point(SAMPLE, history="historical"))
    args = dict(rank=0, attempt=9, training=True, recovery=False, q="values")
    listed = call(arguments=args)
    origin = listed["source"]
    version = origin + "." + GEN
    check_result(listed, source=origin, generation=version, selectors=args, status="complete", items=[
        dict(id=ID, kind="recorded", precision="float32", payload=DESCRIPTOR | {"modes": ["point", "rows", "overview"]},
             selectors=["rank", "mode", "step", "from_step", "to_step", "limit", "attempt", "ordinal", "resolution", "index", "buckets"], occurrence={})])
    assert listed["provenance"]["scanned_parts"] == 2
    assert listed["pagination"]["next_call"] is None
    assert sent == [("list_measurements", dict(rank=0, attempt=9, training=True, q="values", limit=10, fragments=True))]
    get = read_call(listed, "get_measurement", ID, mode="point", step=10, rank=0, attempt=9, ordinal=1)
    answer = call(**get)
    assert sent[-1] == ("get_measurement", get["arguments"] | {"generation": GEN, "fragments": True})
    assert answer["provenance"]["history"] == "historical"
    assert answer["provenance"]["descriptor"] == DESCRIPTOR
    check_result(answer, source=origin, generation=version, selectors=get["arguments"], status="complete", items=[
        dict(id=ID, kind="recorded", precision="float32", payload=SAMPLE, selectors=[],
             occurrence=dict(rank=0, attempt="9", step="10", seq=None, ordinal="1"))])


def test_latest_scalar_retains_the_actual_winning_descriptor_and_occurrence():
    train = DESCRIPTOR | dict(family="scalar", kind="scalar")
    winner = train | dict(id="b" * 64, attempt="2", attachment="scalar")
    hit = SAMPLE | dict(attempt="2", seq="7", ordinal=None, value="9223372036854775807", precision="int64")
    call, _ = session(catalog(train), point(hit, descriptor=winner, resolution="latest_scalar"))
    get = read_call(call(), "get_measurement", ID, rank=0, mode="point", step=10, resolution="latest_scalar")
    answer = call(**get)
    assert answer["provenance"]["descriptor"] == winner
    assert answer["provenance"]["resolution"] == "latest_scalar"
    assert answer["provenance"]["history"] == "resolved"
    item, = answer["items"]
    assert item["occurrence"] == dict(rank=0, attempt="2", seq="7", step="10", ordinal=None)
    assert item["precision"] == "int64" and item["payload"]["value"] == "9223372036854775807"


@pytest.mark.parametrize("status", ["ambiguous", "no_sample", "unavailable"])
def test_missing_point_keeps_dashboard_reason(status):
    call, _ = session(catalog(DESCRIPTOR), point(status=status, complete=status == "no_sample", actual=None))
    get = read_call(call(), "get_measurement", ID, rank=0, mode="point", step=10)
    answer = call(**get)
    assert answer["coverage"]["status"] == "missing" and answer["coverage"]["reasons"] == [status]
    assert answer["items"] == [] and answer["provenance"]["status"] == status


def test_unreadable_partial_and_omitted_are_not_zero_or_complete():
    bad = dict(attempt="9", step="10", seq=None, ordinal="1", status="unreadable", reason="bad_value")
    call, _ = session(catalog(DESCRIPTOR, missing_ranges=[GAP], scan_complete=False),
                      point(bad, status="unreadable", complete=False, projection_omitted=1),
                      point(SAMPLE, complete=False, missing_ranges=[GAP], missing_omitted=3, omitted=None))
    listing = call()
    assert listing["coverage"]["status"] == "partial" and listing["coverage"]["missing_ranges"] == [GAP]
    get = read_call(listing, "get_measurement", ID, rank=0, mode="point", step=10)
    answer = call(**get)
    assert answer["items"][0]["payload"] == bad
    assert answer["coverage"]["status"] == "partial" and "unreadable" in answer["coverage"]["reasons"]
    assert answer["coverage"]["omissions"] == [{"reason": "projection_omitted", "count": 1}]
    other = call(**get)
    assert other["items"][0]["payload"] == SAMPLE
    assert other["coverage"]["status"] == "partial" and other["coverage"]["missing_ranges"] == [GAP]
    assert other["coverage"]["omissions"] == [
        {"reason": "missing_omitted", "count": 3}, {"reason": "omitted", "count": None}]


def test_discovery_keeps_rust_tokens_private_and_rejects_changed_or_foreign_cursors_before_read():
    call, sent = session(catalog(scan_in_progress=True, scan_complete=False, next_page_token=TOKEN),
                         catalog(DESCRIPTOR), catalog(generation="d" * 32))
    query = {"tool": "list_measurements", "arguments": {"limit": 1, "rank": 0}}
    page = call(**query)
    assert page["items"] == [] and page["coverage"]["status"] == "scanning"
    assert TOKEN not in json.dumps(page)
    next_call = check_next(page, query)
    for changed in ({"rank": False}, {"limit": 2}, {"cursor": "outputs-handle"}, {"q": ""}):
        with pytest.raises(ToolError, match="stale_continuation"):
            call(arguments=next_call["arguments"] | changed)
    with pytest.raises(ToolError, match="stale_continuation"):
        call("get_measurement", next_call["arguments"])
    assert len(sent) == 1
    final = call(**next_call)
    assert final["items"][0]["id"] == ID and final["pagination"]["page"] == 1
    assert final["pagination"]["next_call"] is None and final["generation"] == page["generation"]
    assert sent[-1] == ("list_measurements", dict(limit=1, rank=0, page_token=TOKEN, fragments=True))
    assert call()["generation"] != page["generation"]
    with pytest.raises(ToolError, match="stale_continuation"):
        call(**next_call)
    assert len(sent) == 3


@pytest.mark.parametrize("changed", [catalog(generation="d" * 32), ToolError("stale_selection: rediscover")])
def test_changed_upstream_catalog_requires_rediscovery(changed):
    call, _ = session(catalog(next_page_token=TOKEN), changed)
    next_call = call()["pagination"]["next_call"]
    with pytest.raises(ToolError, match="stale_continuation"):
        call(**next_call)


def test_rank_scope_and_typed_refusals_do_not_touch_the_pipe():
    call, sent = session(catalog(DESCRIPTOR), rank=0)
    listing = call()
    assert sent == [("list_measurements", {"rank": 0, "limit": 10, "fragments": True})]
    for args in ({"rank": 1}, {"recovery": True}, {"rank": False}, {"q": "/private/key"}, {"path": "run"}):
        with pytest.raises(ToolError, match="invalid_selection"):
            call(arguments=args)
    get = read_call(listing, "get_measurement", ID, mode="point", rank=0, step=10)
    for args in ({"rank": 1}, {"mode": "rows"}, {"step": False}, {"step": 2**63}, {"limit": 1},
                 {"resolution": "latest_scalar", "seq": 0}, {"field": "x", "index": 0}):
        with pytest.raises(ToolError, match="invalid_selection"):
            call("get_measurement", get["arguments"] | args)
    other, other_sent = session(catalog(DESCRIPTOR))
    assert other()["generation"] != listing["generation"]
    with pytest.raises(ToolError, match="stale_selection"):
        other(**get)
    assert len(sent) == len(other_sent) == 1


def test_recovery_and_response_bounds_after_privacy_filtering():
    sensitive = "/private/hidden/credentials"
    call, sent = session(catalog(run_id="saved", setup={"path": sensitive}, setup_state="available",
                                 spans=[], spans_omitted=2), catalog(DESCRIPTOR),
                         point(SAMPLE | {"status": "omitted", "reason": "byte_limit", "projection_omitted": True}),
                         point(status="scanning", next_page_token=TOKEN, actual=None, complete=False))
    first = call(arguments={"recovery": True})
    assert sent == [("list_measurements", {"recovery": True, "limit": 10, "fragments": True})]
    assert first["coverage"]["omissions"] == [{"reason": "spans_omitted", "count": 2}]
    assert sensitive not in json.dumps(first) and first["provenance"]["setup"]["path"] != sensitive
    get = read_call(call(), "get_measurement", ID, rank=0, mode="point", step=10)
    with pytest.raises(ToolError, match="reply_too_large"):
        call(**get)
    assert check_next(call(**get), get)["arguments"]["cursor"] != TOKEN
    inspected = []
    call, _ = session(catalog(DESCRIPTOR | {"entity": sensitive}))
    with pytest.raises(ToolError, match="reply_too_large"):
        call(fits=lambda answer: inspected.append(answer))
    assert inspected and sensitive not in json.dumps(inspected)


@pytest.mark.parametrize("damaged", [
    point(SAMPLE | {"step": "11"}), point(SAMPLE | {"attempt": "8"}),
    point({key: value for key, value in SAMPLE.items() if key != "value"}),
    point(SAMPLE, descriptor=DESCRIPTOR | {"rank": 1}), point(SAMPLE, history="historical"),
    point(SAMPLE, page_token=TOKEN),
])
def test_point_without_the_requested_identity_or_recorded_value_is_never_complete(damaged):
    call, _ = session(catalog(DESCRIPTOR), damaged)
    get = read_call(call(), "get_measurement", ID, mode="point", rank=0, step=10)
    with pytest.raises(ToolError, match="^unavailable:"):
        call(**get)


def test_private_reader_failure_leaves_only_measurements_unavailable():
    source = Source("absent.jsonl")
    for handler in (measurements.list_measurements, measurements.get_measurement):
        with pytest.raises(ToolError, match="^unavailable:"):
            handler(source, {}, lambda answer: True, clean)
        with pytest.raises(ToolError, match="^stale_continuation:"):
            handler(source, {"cursor": "from-outputs"}, lambda answer: True, clean)


def test_discovery_preserves_each_omission_and_carries_only_reasons_to_the_next_page():
    refused = DESCRIPTOR | dict(kind="scalar", status="unavailable", reason="omitted", complete=False)
    first = refused | dict(id="measurement", family="measurement", omitted=17)
    second = refused | dict(id="clipping", family="clipping", omitted=6)
    unknown = DESCRIPTOR | dict(id="unknown", omitted=None)
    call, _ = session(catalog(first, second, unknown, next_page_token=TOKEN), catalog(DESCRIPTOR))
    answer = call()
    coverage = answer["coverage"]
    assert coverage["status"] == "partial"
    assert set(coverage["reasons"]) == {"unavailable", "omitted"}
    assert coverage["omissions"] == [
        {"id": "measurement", "family": "measurement", "reason": "omitted", "count": 17},
        {"id": "clipping", "family": "clipping", "reason": "omitted", "count": 6},
        {"id": "unknown", "family": "measurement", "reason": "omitted", "count": None},
    ]
    final = call(**check_next(answer, {"tool": "list_measurements", "arguments": {}}))
    assert final["items"][0]["id"] == ID and final["pagination"]["next_call"] is None
    assert final["coverage"] == coverage | {"omissions": []}


def test_discovery_reports_degraded_descriptors_even_without_any_missing_range():
    cases = [
        (dict(status="unreadable", reason="invalid", complete=False), {"unreadable", "invalid"}),
        (dict(status="disabled", reason="disabled", complete=False), {"disabled"}),
        (dict(status="awaiting_sample", reason="pending", complete=False), {"awaiting_sample", "pending"}),
        (dict(status="inapplicable", reason="inapplicable", complete=False), {"inapplicable"}),
        (dict(complete=False), {"incomplete"}),
        (dict(label_omitted=True), {"label_omitted"}),
        (dict(omitted="9007199254740993"), {"omitted"}),
    ]
    for fields, expected in cases:
        call, _ = session(catalog(DESCRIPTOR | fields))
        answer = call()
        assert answer["coverage"]["status"] == "partial"
        assert set(answer["coverage"]["reasons"]) == expected
        assert answer["coverage"]["missing_ranges"] == []
        if "omitted" in fields:
            assert answer["coverage"]["omissions"][0]["count"] == "9007199254740993"
    call, _ = session(catalog(DESCRIPTOR | {"omitted": 0}, DESCRIPTOR | {"id": "also", "omitted": "0"}))
    assert call()["coverage"]["status"] == "complete"


def test_recovery_chronology_needs_recorded_order_even_without_missing_ranges():
    args = {"recovery": True}
    span = dict(rank=0, attempt="9", order=None, order_state="not_checked", cutoff=None,
                first_step="5", last_step="5", scalar=False)
    for state in ("not_checked", "unlisted", "read_error"):
        spans = [span | {"order_state": state}]
        call, _ = session(catalog(setup_state="available", spans=spans, next_page_token=TOKEN),
                          catalog(DESCRIPTOR))
        page = call(arguments=args)
        assert page["provenance"]["spans"] == spans
        assert page["coverage"]["status"] == "partial"
        assert page["coverage"]["reasons"] == ["order_" + state]
        assert page["coverage"]["missing_ranges"] == []
        final = call(**check_next(page, {"tool": "list_measurements", "arguments": args}))
        assert final["coverage"] == page["coverage"] and final["pagination"]["next_call"] is None
    call, _ = session(catalog(setup_state="available", spans=[span | {"order_state": "recorded"}]))
    assert call(arguments=args)["coverage"]["reasons"] == ["order_not_checked"]
    recorded = span | {"order_state": "recorded", "order": 0}
    call, _ = session(catalog(setup_state="available", spans=[recorded]))
    assert call(arguments=args)["coverage"]["status"] == "complete"


def test_a_record_of_an_omission_includes_its_count_and_why():
    refused = DESCRIPTOR | dict(kind="omission", status="unavailable", reason="unsafe_name",
                                count=2, omitted=0, complete=False)
    call, _ = session(catalog(refused))
    coverage = call()["coverage"]
    assert coverage["status"] == "partial" and "unsafe_name" in coverage["reasons"]
    assert coverage["omissions"] == [{"id": ID, "family": "measurement", "reason": "unsafe_name", "count": 2}]


def test_descriptor_selectors_distinguish_record_shapes_and_manifest_requests():
    descriptions = [
        dict(id="scalar", family="scalar", kind="scalar", attachment="scalar"),
        dict(id="vector", family="router", kind="vector"),
        dict(id="event", family="measurement", kind="event"),
        dict(id="clip", family="clipping", kind="calls"),
        dict(id="boundary", family="training", kind="summary", name="boundary"),
        dict(id="device", family="system", kind="summary", name="device_snapshot"),
        dict(id="manifest", family="request", kind="request", reader="manifest", rank=None, attempt=None),
    ]
    call, _ = session(catalog(*(DESCRIPTOR | fields for fields in descriptions)))
    items = call()["items"]
    base = ["rank", "mode", "step", "from_step", "to_step", "limit", "attempt", "ordinal", "resolution"]
    assert {item["id"]: item["selectors"] for item in items} == {
        "scalar": [*base, "seq", "buckets"], "vector": [*base, "index", "buckets"],
        "event": [*base, "field", "buckets"],
        "clip": [*base, "field", "buckets"], "boundary": base, "device": base, "manifest": [],
    }
    assert items[-1]["payload"]["modes"] == []
