"""Read configured exports only against independent occurrences and origins."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from tensorquill import offline, offline_devices, offline_operations, offline_research, offline_traces
from tensorquill.mcp_source import Source, ToolError
from test_mcp_outputs import listed, read, selection
from test_mcp_access_dispatch import ask
from test_offline import _export, _occurrence, _report
from test_offline_findings import _file_input, _origin, _with_origins
import test_offline_devices as devices
import test_offline_research as research
import test_offline_traces as traces
import test_operations_history as operations


def _occ(value):
    return {**value._asdict(), "ranks": [row._asdict() for row in value.ranks]}


def configured(tmp_path, family, data, selected, **extra):
    from tensorquill.mcp_outputs_exports import load_selection

    export = tmp_path / "private-export"
    export.write_bytes(data)
    config = tmp_path / "private-selection"
    config.write_text(json.dumps({"family": family, "selected": _occ(selected), **extra}))
    source = Source(export)
    source.export_selection = load_selection(config)
    return source


def _fixture(tmp_path, family):
    if family == "summary":
        report = _report(tmp_path)
        return _export(report), _occurrence(report), offline.read_summary
    if family == "operations":
        report, selected = operations._report(tmp_path)
        selected = selected._replace(ranks=(selected.ranks[0]._replace(training_history="private-operations-history"),))
        return (offline_operations.export_operations(json.dumps(report).encode(), occurrence=selected),
                selected, offline_operations.read_operations)
    if family == "research":
        data, selected = research.sample(tmp_path, [research.row("save", research.save("one", 1))])
        return data, selected, offline_research.read_research
    if family == "traces":
        return traces.export(traces.source()), traces.HERE, offline_traces.read_traces
    data = offline_devices.export_devices(devices.encode(devices.source(devices.dcgm())), occurrence=devices.RUN)
    return data, devices.RUN, offline_devices.read_devices


@pytest.mark.parametrize("family,name", [("summary", "summary_export"), ("operations", "operations_export"),
                                          ("research", "research_export"), ("traces", "trace_export"),
                                          ("devices", "device_export")])
def test_named_readers_match_exact_and_historical_only_with_independent_identity(tmp_path, family, name):
    data, original, reader = _fixture(tmp_path, family)
    later = original._replace(revision="5" * 64)
    for selected, prior, expected in ((original, (), "exact"), (later, (original,), "historical")):
        source = configured(tmp_path, family, data, selected, earlier=[_occ(value) for value in prior])
        listing = ask(source, "list_outputs", {})
        args = selection(listing, name)
        answer = ask(source, "get_output", args)
        item, = answer["items"]
        assert item["payload"]["export"] == reader(data, selected=selected, earlier=prior)
        assert item["payload"]["export"]["match"] == expected
        assert answer["freshness"]["match"] == expected
        assert answer["provenance"]["provenance"] == "user_supplied"
        assert not answer["freshness"]["claims_verified"]
        rendered = json.dumps([listing, answer])
        for word in (str(tmp_path), "private-export", "private-selection", original.ranks[0].launch,
                     original.ranks[0].training_history):
            assert word not in rendered
        with pytest.raises(ToolError, match="invalid_selection"):
            read(source, dict(args, id="other"))
        with pytest.raises(ToolError, match="invalid_selection"):
            read(source, dict(args, from_step=1))
    with pytest.raises(ToolError, match="invalid_selection"):
        listed(configured(tmp_path, family, data, later))
    with pytest.raises(ToolError):
        listed(Source(source.path))


def test_external_checks_require_independent_file_origin_and_training(tmp_path):
    report, selected = _file_input(tmp_path, {"distinct_invariants_violated": 1, "first_violation_step": 3,
        "violations": [{"display_name": "private-rule", "occurrences": 9, "first_step": 3, "last_step": 6}]})
    origin = _origin("traincheck", selected)
    data = _with_origins(report, selected, origin)
    for origins, training, expected in (
            ([], selected, "unknown"), ([origin], selected, "checked"),
            ([origin._replace(version="2")], selected, "incompatible"),
            ([origin], selected._replace(revision="3" * 64), "incompatible")):
        known = [{**o._asdict(), "occurrence": _occ(o.occurrence)} for o in origins]
        source = configured(tmp_path, "summary", data, selected, origins=known, training=_occ(training))
        answer = read(source, selection(listed(source), "summary_export"))
        doc = answer["items"][0]["payload"]["export"]
        assert doc == offline.read_summary(data, selected=selected, origins=tuple(origins), training=training)
        check = doc["offline"]["traincheck_violation"]
        assert check["state"] == expected
        if expected != "checked":
            assert answer["coverage"]["status"] == "partial"
            assert {"check": "traincheck_violation", **check} in answer["coverage"]["not_checked"]
            assert check["reason"] in answer["coverage"]["reasons"]
        assert check["current_findings"] == ([1] if expected == "checked" else [])
        assert "private-rule" not in json.dumps(answer)


def test_selection_rejects_extra_paths_duplicate_keys_and_invalid_windows(tmp_path):
    from tensorquill.mcp_outputs_exports import load_selection

    path = tmp_path / "selection"
    report = _report(tmp_path)
    selected = _occ(_occurrence(report))
    good = {"family": "summary", "selected": selected}
    for bad in (dict(good, path="other"), dict(good, family="other"), dict(good, selected={}),
                dict(good, selected={**selected, "ranks": []}), dict(good, earlier=[selected]),
                dict(good, origins=[{"path": "other"}]), {"family": "summary"}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="^invalid_selection$"):
            load_selection(path)
    path.write_text('{"family":"summary",' + json.dumps(good)[1:])
    with pytest.raises(ValueError, match="^invalid_selection$"):
        load_selection(path)


@pytest.mark.parametrize("margin", [256, 512])
def test_large_export_is_one_exact_replayable_item_bound_to_the_original_file(tmp_path, margin):
    rows = [research.row("save", research.save(str(n), n), key=n) for n in range(1, 290)]
    data, selected = research.sample(tmp_path, rows)
    source = configured(tmp_path, "research", data, selected)
    listing = ask(source, "list_outputs", {}, margin=margin)
    args = selection(listing, "research_export")
    answer = ask(source, "get_output", args, margin=margin)
    chunks = bytearray()
    saved = None
    for part in range(20):
        fragment = answer["fragment"]
        assert fragment["target"] == "item"
        assert answer["pagination"]["offset"] == len(chunks) and answer["pagination"]["part"] == part
        chunks.extend(fragment["chunk"].encode())
        follow = answer["pagination"]["next_call"]
        if follow is None:
            break
        assert follow["tool"] == "get_output"
        args = follow["arguments"]
        if saved is None:
            saved = args
            with ThreadPoolExecutor(max_workers=2) as pool:
                first, retry = pool.map(lambda n: ask(source, "get_output", saved, request_id=n, margin=margin), [1, 2])
            assert first == retry
        answer = ask(source, "get_output", args, margin=margin)
        if args == saved:
            assert answer == first
    assert saved and follow is None and len(chunks) == fragment["total"]
    item = json.loads(chunks)
    assert item["payload"]["export"] == offline_research.read_research(data, selected=selected)
    assert len(item["payload"]["export"]["payload"]) == 289
    with pytest.raises(ToolError, match="stale_continuation"):
        read(source, dict(saved, limit=1))
    source.path.write_bytes(data + b" ")
    with pytest.raises(ToolError, match="stale_continuation"):
        read(source, saved)


def test_rank_narrowing_keeps_original_coverage_and_charges_the_exact_omission(tmp_path):
    data = traces.export(traces.source(traces.window("host", [traces.span("host", 0, 5)])))
    source = configured(tmp_path, "traces", data, traces.HERE)
    listing = listed(source, rank=3)
    args = selection(listing, "trace_export", rank=3)
    result = read(source, args)
    expected = traces.read(offline_traces.scope_traces(data, ranks=(3,)))
    assert result["items"][0]["payload"]["export"] == expected
    assert expected["scope"] == [3] and expected["payload"] == []
    assert result["coverage"]["omissions"] == [{"reason": "windows", "count": 1}]
    assert result["coverage"]["not_checked"] == [{"rank": 3, "state": "read_error", "windows": 0}]
    with pytest.raises(ToolError, match="stale_selection"):
        read(source, dict(args, rank=0))
    with pytest.raises(ToolError, match="invalid_selection"):
        listed(source, rank=1)


def test_research_omissions_are_accounted_separately_from_basis_facts(tmp_path):
    report = _report(tmp_path, bad=False)
    selected = _occurrence(report)
    supplied = research.source(report, selected, [])
    supplied["coverage"][0]["omitted"] = 7
    data = research.export(report, selected, supplied)
    source = configured(tmp_path, "research", data, selected)
    answer = read(source, selection(listed(source), "research_export"))
    assert answer["items"][0]["payload"]["export"] == offline_research.read_research(data, selected=selected)
    assert answer["coverage"]["omissions"] == [{"reason": "records", "rank": 0, "count": 7}]
    assert answer["coverage"]["status"] == "partial"
    assert "omissions" in answer["coverage"]["reasons"]


def _both(source, name):
    listing = ask(source, "list_outputs", {})
    answer = ask(source, "get_output", selection(listing, name))
    assert listing["coverage"] == answer["coverage"]
    return answer["coverage"], answer["items"][0]["payload"]["export"]


def test_device_window_reasons_override_observed_rank_but_observed_zero_is_complete(tmp_path):
    good = devices.dcgm()
    good["data"]["fields"][0]["value"] = 0
    for window, reason in ((devices.dcgm(permission="denied"), "denied"), (devices.dcgm(state="paused"), "paused"),
                           (good, None)):
        data = offline_devices.export_devices(devices.encode(devices.source(window)), occurrence=devices.RUN)
        coverage, doc = _both(configured(tmp_path, "devices", data, devices.RUN), "device_export")
        assert doc == offline_devices.read_devices(data, selected=devices.RUN)
        assert doc["payload"][0]["result"]["sm_active"]["value"] == (None if reason else 0)
        assert coverage["status"] == ("partial" if reason else "complete")
        if reason:
            assert {"rank": 0, "window": 0, "check": "dcgm", "metric": "sm_active", "reason": reason} in coverage[
                "not_checked"]
            assert reason in coverage["reasons"]


def test_trace_window_gaps_and_omitted_events_are_charged_once_and_only_in_scope(tmp_path):
    window = traces.window("host", [traces.span("host", None, 1)], omitted=7)
    doc = traces.source(window)
    doc["coverage"][1]["state"] = "observed"
    data = traces.export(doc)
    source = configured(tmp_path, "traces", data, traces.HERE)
    coverage, exact = _both(source, "trace_export")
    assert exact == traces.read(data)
    assert coverage["status"] == "partial"
    assert "missing_endpoint" in coverage["reasons"]
    assert {"rank": 0, "window": 0, "check": "trace", "reason": "missing_endpoint"} in coverage["not_checked"]
    assert coverage["omissions"] == [{"reason": "events", "rank": 0, "window": 0, "count": 7}]
    narrowed = listed(source, rank=3)
    assert narrowed["coverage"]["omissions"] == [{"reason": "windows", "count": 1}]
    assert not narrowed["coverage"]["not_checked"]


def test_research_record_refusal_is_distinct_from_observed_rank_coverage(tmp_path):
    data, selected = research.sample(tmp_path, [research.row("save", None, status="refused")])
    coverage, doc = _both(configured(tmp_path, "research", data, selected), "research_export")
    assert doc == offline_research.read_research(data, selected=selected)
    assert "refused" in coverage["reasons"]
    assert {"check": "save", "rank": 0, "record": 0, "reason": "refused"} in coverage["not_checked"]

    work = dict(**research.refs("model target phase window partition convention"), start_ns="0",
                end_ns="1000000000", precision="float32", units="2", unit="valid_token",
                active_experts=1, passes="forward", recomputation=False, flops_per_unit=3)
    data, selected = research.sample(tmp_path, [research.row("work", work)])
    gaps, result = _both(configured(tmp_path, "research", data, selected), "research_export")
    rate, = result["resource_rates"]
    assert rate["achieved_flops"] == 6 and rate["device_hours"] is rate["mfu"] is None
    assert gaps["status"] == "partial" and "no_matching_allocation" in gaps["reasons"]


def test_operation_history_incomplete_even_with_no_failed_deliveries(tmp_path, monkeypatch):
    report, selected = operations._report(tmp_path)
    owner = operations._owner(tmp_path, monkeypatch, [])
    owner.look({"run_id": "trial"}, tmp_path / "run.json")
    journal = dict(json.loads(owner.history_bytes()), incomplete=True)
    data = offline_operations.export_operations(json.dumps(report).encode(), occurrence=selected,
                                                history=json.dumps(journal).encode())
    coverage, doc = _both(configured(tmp_path, "operations", data, selected), "operations_export")
    assert doc["payload"]["history"]["incomplete"] and not doc["payload"]["history"]["deliveries"]
    assert "incomplete_history" in coverage["reasons"]
    assert {"check": "history", "reason": "incomplete_history"} in coverage["not_checked"]


def test_scoped_export_replays_its_gaps_once_when_a_peer_rank_is_read_between_fragments(tmp_path):
    events = [traces.span("host", 0, 2)] * 170
    windows = [traces.window("host", events, omitted=4, cycle=i) for i in range(5)]
    data = traces.export(traces.source(*windows))
    source = configured(tmp_path, "traces", data, traces.HERE)
    arguments = selection(listed(source, rank=0), "trace_export", rank=0)
    first = ask(source, "get_output", arguments)
    assert first["fragment"]["target"] == "item"
    charges = first["coverage"]["omissions"]
    assert [(c["window"], c["count"]) for c in charges] == [(i, 4) for i in range(5)]
    following = first["pagination"]["next_call"]["arguments"]
    second = ask(source, "get_output", following)
    assert not second["coverage"]["omissions"]
    peer = listed(source, rank=3)
    assert peer["coverage"]["omissions"] == [{"reason": "windows", "count": 5}]
    assert ask(source, "get_output", following) == second
    assert second["pagination"]["next_call"]
    source.path.write_bytes(data + b" ")
    listed(source, rank=3)
    with pytest.raises(ToolError, match="stale_continuation"):
        read(source, second["pagination"]["next_call"]["arguments"])


def test_disappearing_export_during_fetch_expires_other_rank_views_without_rewriting_the_file(tmp_path, monkeypatch):
    from tensorquill import mcp_outputs_exports as outputs

    events = [traces.span("host", 0, 2)] * 170
    data = traces.export(traces.source(*(traces.window("host", events, cycle=i) for i in range(5))))
    source = configured(tmp_path, "traces", data, traces.HERE)
    original = source.path
    source.path = tmp_path / "current-export"
    source.path.symlink_to(original)
    args = selection(listed(source, rank=0), "trace_export", rank=0)
    cached = read(source, args)["pagination"]["next_call"]["arguments"]
    pending = read(source, cached)["pagination"]["next_call"]["arguments"]
    name, reader, narrow = outputs._READERS["traces"]

    def changed(*args, **kwargs):
        doc = reader(*args, **kwargs)
        source.path.unlink()
        return doc

    monkeypatch.setitem(outputs._READERS, "traces", (name, changed, narrow))
    with pytest.raises(ToolError, match="stale_selection"):
        listed(source, rank=3)
    source.path.symlink_to(original)
    monkeypatch.setitem(outputs._READERS, "traces", (name, reader, narrow))
    for handle in (cached, pending):
        with pytest.raises(ToolError, match="stale_continuation"):
            read(source, handle)
