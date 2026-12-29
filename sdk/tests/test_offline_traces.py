"""The explicitly supplied profile and replay summaries never establish a training judgment."""

import json

import pytest

from tensorquill import offline, offline_traces as traces


HERE = offline.Occurrence("trial", "a" * 64, (
    offline.RankWindow(0, "original-launch", 2**55, 0, 8, "history-a"),
    offline.RankWindow(3, "another-launch", 77, 2, 8, "history-b"),
))


def source(*windows):
    return dict(source_version=1, generated_at_utc="2026-09-30T12:00:00Z",
                scope=dict(run_id=HERE.run_id, revision=HERE.revision,
                           ranks=[r._asdict() for r in HERE.ranks]),
                coverage=[dict(rank=0, state="observed"), dict(rank=3, state="read_error")],
                windows=list(windows))


def export(doc):
    return traces.export_traces(json.dumps(doc).encode(), occurrence=HERE)


def read(data):
    return traces.read_traces(data, selected=HERE)


def test_rank_read_failure_is_distinct_from_absence_and_an_observed_empty_window():
    for state in ("read_error", "missing", "not_configured", "observed"):
        doc = source()
        doc["coverage"][1]["state"] = state
        data = export(doc)
        assert b"original-launch" not in data and b"history-b" not in data
        result = read(data)
        assert result["provenance"] == "user_supplied" and result["match"] == "exact"
        assert result["coverage"] == [{"rank": 0, "state": "observed", "windows": 0},
                                      {"rank": 3, "state": state, "windows": 0}]
        assert result["identity"]["ranks"][0]["attempt"] == "36028797018963968"
        assert result["payload"] == []


def test_crossed_sources_and_foreign_or_ambiguous_selections_are_rejected_before_join():
    data = export(source())
    for field, wrong in (("rank", True), ("launch", "other"), ("attempt", 77),
                         ("training_history", "history-b"), ("last_step", 7), ("first_step", False)):
        doc = source()
        doc["scope"]["ranks"][0][field] = wrong
        with pytest.raises(ValueError):
            export(doc)
    older = HERE._replace(revision="b" * 64)
    foreign = HERE._replace(run_id="foreign")
    assert traces.read_traces(data, selected=older, earlier=(HERE,))["match"] == "historical"
    for target, previous in ((older, ()), (foreign, (HERE,)), (HERE, (HERE,)), (older, (HERE, HERE)),
                             (HERE, (foreign,)), (HERE, [older])):
        with pytest.raises(ValueError):
            traces.read_traces(data, selected=target, earlier=previous)


def test_untrusted_files_fail_closed_on_both_sides_and_recovery_has_no_shared_state():
    doc = source()
    data = export(doc)
    for raw, invoke in ((json.dumps(doc).encode(), lambda b: traces.export_traces(b, occurrence=HERE)),
                        (data, read)):
        for bad in (raw[:-1], raw + b" " * (8 * 1024 * 1024), raw.replace(b'"rank"', b'"r\\u0061nk":0,"rank"', 1),
                    b'{"scope":' + b"[" * 16 + b"]" * 16 + b"}", b'{"scope":[' + b'0,' * 10000 + b'0]}',
                    b'/private/labels', b'{"scope":"\\ud800"}', b'{"scope":NaN}', b'{"scope":1e500}'):
            with pytest.raises(ValueError, match="^invalid_"):
                invoke(bad)
        for key, value in (("source_version", True), ("source_version", 2), ("generated_at_utc", "2026-02-30T00:00:00Z"),
                           ("private", "/private/labels"), ("coverage", [])):
            with pytest.raises(ValueError, match="^invalid_"):
                invoke(json.dumps({**json.loads(raw), key: value}).encode())
        with pytest.raises(ValueError, match="^invalid_"):
            invoke(raw.replace(b"read_error", b"unsafe"))
    for key, value in (("provenance", "live"), ("schema_version", 2), ("source_kind", "rank_file"),
                       ("scope", [0, 0]), ("scope", [False]), ("omissions", {"windows": False})):
        with pytest.raises(ValueError):
            read(json.dumps({**json.loads(data), key: value}).encode())
    assert read(export(doc))["match"] == "exact"


def window(kind, data, **changes):
    fields = dict(kind=kind, rank=0, attempt="36028797018963968", step="2", cycle=0,
                  backend="native", version="2.6.0", device="cpu", device_index=0,
                  unit="ms", clock=1, start="0", end="8", state="observed", omitted=0, data=data)
    return {**fields, **changes}


def span(activity, start, end, stream=0, clock=1):
    return dict(activity=activity, stream=stream, clock=clock, shape=[8, 4],
                start=None if start is None else str(start), end=None if end is None else str(end))


def results(*windows):
    return [w["result"] for w in read(export(source(*windows)))["payload"]]


def test_scheduled_cpu_cycles_and_rank_selection_never_create_device_time():
    a = window("host", [span("host", 0, 5), span("wait", 2, 6)])
    b = dict(a, step="6", cycle=1, data=[span("host", 0, 5)])
    first, second = results(a, b)
    assert first == dict(events=2, work_ms=9, elapsed_ms=6, wait_ms=4, gaps=[])
    assert second == dict(events=1, work_ms=5, elapsed_ms=5, wait_ms=0, gaps=[])
    data = export(source(a, b))
    assert [w["cycle"] for w in read(data)["payload"]] == [0, 1]
    narrow = traces.scope_traces(data, ranks=(3,))
    assert read(narrow)["payload"] == [] and read(narrow)["omissions"]["windows"] == 2
    assert read(narrow)["coverage"] == read(data)["coverage"]
    assert traces.scope_traces(narrow, ranks=(3,)) == narrow
    for ranks in ((0,), (), (True,), (3, 3), (3, 4)):
        with pytest.raises(ValueError):
            traces.scope_traces(narrow, ranks=ranks)
    first_only = traces.scope_traces(data, ranks=(0,))
    with pytest.raises(ValueError):
        traces.scope_traces(first_only, ranks=(3,))


def device(*events, **changes):
    return window("device", list(events), device="cuda", **changes)


def test_stream_union_clips_in_exact_ticks_before_converting_to_ms():
    events = [span("communication", 0, 4), span("communication", 2, 6, 1), span("compute", 3, 7, 2)]
    full, clipped = results(device(*events), device(*events, start="2", end="5", cycle=1))
    assert full == dict(events=3, work_ms=12, elapsed_ms=7, communication_work_ms=8,
                        communication_ms=6, compute_ms=4, overlap_ms=3, overlap_percent=50, gaps=[])
    assert clipped == dict(events=3, work_ms=7, elapsed_ms=3, communication_work_ms=5,
                           communication_ms=3, compute_ms=2, overlap_ms=2, overlap_percent=pytest.approx(200/3), gaps=[])
    assert results(device(*reversed(events))) == [full]
    assert results(device(*events, events[0])) == [dict(full, events=4, work_ms=16, communication_work_ms=12)]
    base = 2**58
    exact = device(span("communication", base, base + 1001), span("compute", base + 1000, base + 1010),
                   start=str(base), end=str(base + 1010), unit="ns")
    assert results(exact)[0]["overlap_ms"] == 0.000001
    assert results(device(span("communication", 0, 2), span("compute", 2, 3)))[0]["overlap_percent"] == 0


def test_lost_unclassified_or_unaligned_activity_cannot_support_overlap():
    valid = [span("compute", 1, 7), span("communication", 2, 5)]
    host = window("host", [span("wait", 0, 4)])
    for item, reason in ((span("unknown", 2, 3), "unclassified"),
                         (span("communication", 0, None), "missing_endpoint"),
                         (span("compute", None, 4), "missing_endpoint"),
                         (span("compute", 1, 4, clock=2), "clock_mismatch")):
        wait, gpu = results(host, device(*valid, item))
        assert wait["wait_ms"] == 4
        assert gpu["gaps"] == [reason] and gpu["overlap_percent"] is gpu["overlap_ms"] is None
    empty, no_comm, lost, no_device = results(device(), device(valid[0], cycle=1),
                                             device(*valid, cycle=2, omitted=1),
                                             device(cycle=3, state="unavailable"))
    assert empty["events"] == 0 and no_comm["communication_ms"] == 0
    assert empty["overlap_percent"] is no_comm["overlap_percent"] is None
    assert lost["overlap_percent"] is None and lost["gaps"] == ["omitted"]
    assert no_device == {"gaps": ["unavailable"]}


def test_window_and_event_contract_rejects_inconsistent_bounds_owners_and_derived_values():
    event = span("compute", 0, 1)
    valid = device(event)
    for key, wrong in (("rank", 3), ("rank", False), ("attempt", "77"), ("step", "9"), ("cycle", True),
                       ("start", "8"), ("start", "01"), ("end", "-1"), ("clock", None), ("state", "unknown"),
                       ("backend", "/private/path"), ("device", "cpu"), ("device_index", -1), ("unit", "ticks"),
                       ("version", "latest"), ("omitted", False), ("stack", "hidden")):
        with pytest.raises(ValueError):
            export(source({**valid, key: wrong}))
    for key, wrong in (("activity", "wait"), ("stream", False), ("shape", [True]), ("shape", [2**53]),
                       ("clock", True), ("start", "3"), ("end", []), ("name", "private")):
        with pytest.raises(ValueError):
            results(device({**event, key: wrong}))
    with pytest.raises(ValueError):
        results(valid, valid)
    assert results(device(*([event] * 256)))[0]["work_ms"] == 256
    with pytest.raises(ValueError):
        results(device(*([event] * 257)))
    for key, wrong in (("events", True), ("elapsed_ms", 4), ("gaps", ["lost"])):
        decoded = json.loads(export(source(valid)))
        decoded["payload"][0]["result"][key] = wrong
        with pytest.raises(ValueError):
            read(json.dumps(decoded).encode())
    with pytest.raises(ValueError):
        results(device(span("communication", 0, 2, clock=2) | {"start": "private"}))


def compiler(**changes):
    return window("compiler", dict(spans=[span("compile", 0, 4)],
                                   recompile=[dict(at="3", reason="shape", shape=[4, 8])],
                                   graph_break=[], fallback=None), **changes)


def test_diagnostic_channels_and_observed_spans_are_independent_across_versions_and_ranks():
    from concurrent.futures import ThreadPoolExecutor

    a = compiler(backend="inductor", unit="s")
    b = compiler(backend="inductor", version="2.16.0", unit="us")
    c = compiler(backend="aot_eager", unit="us")
    c["data"].update(spans=None, graph_break=[dict(at="1", reason="unsupported", shape=None)],
                     fallback=[dict(at="4", reason="backend_decision", shape=None)],
                     recompile=[dict(at="8", reason="guard", shape=[])])
    peer = dict(b, rank=3, attempt="77", unit="ns")
    controls = [a, b, c, peer]

    def run(i):
        doc = source(*controls[i:], *controls[:i])
        doc["coverage"][1]["state"] = "observed"
        data = export(doc)
        windows = read(data)["payload"]
        assert len(windows) == 4
        pick = read(traces.scope_traces(data, ranks=(3,)))
        assert pick["payload"] == [next(w for w in windows if w["rank"] == 3)]
        return {(w["rank"], w["version"], w["backend"]): w["result"] for w in windows}

    with ThreadPoolExecutor(4) as workers:
        for split in workers.map(run, range(4)):
            first = split[0, "2.6.0", "inductor"]
            assert first["compile_ms"] == 4000 and first["recompile"] == 1
            assert first["graph_break"] == 0 and first["fallback"] is None
            assert split[0, "2.16.0", "inductor"]["compile_ms"] == 0.004
            assert split[3, "2.16.0", "inductor"]["compile_ms"] == 0.000004
            last = split[0, "2.6.0", "aot_eager"]
            assert last["compile_ms"] is None and last["fallback"] == last["graph_break"] == 1
            assert last["recompile"] == 0
    c["data"]["fallback"][0]["reason"] = "kernel_name"
    with pytest.raises(ValueError):
        results(c)


def test_logical_bytes_keep_direction_width_and_exact_element_count_without_link_estimates():
    def payload(n, width):
        return {"elements": str(n), "width": width}

    def traffic(src, dst):
        return window("collective", {"input": src, "output": dst}, backend="nccl")

    rank, = results(traffic(payload(8, 2), payload(4, 4)))
    assert rank == {"logical_input_bytes": "16", "logical_output_bytes": "16", "gaps": []}
    one, = results(traffic(payload(10, 4), None))
    assert one["logical_input_bytes"] == "40" and one["logical_output_bytes"] is None
    exact, = results(traffic(payload(2**54 + 1, 4), payload(0, 8)))
    assert exact["logical_input_bytes"] == "72057594037927940" and exact["logical_output_bytes"] == "0"
    for bad in (payload(1, 0), payload(1, True), payload(2**62, 8), {"link_bytes": "40"}):
        with pytest.raises(ValueError):
            results(traffic(bad, None))


def context(**changes):
    return {**dict(inputs=1, rng=2, weights=3, mode="train", modes=9, version="2.6.0", positions=4,
                   mask=5, shape=[2, 4], sampled=8, dtype="float32", stage="activation", layer=7),
            **changes}


def op(order, before, after, fused=False):
    return dict(order=order, operation=10 + order, at=str(order), input=before, output=after,
                fused=fused, shape=[8], dtype="float32")


def test_first_observed_transition_requires_an_ordered_complete_trace():
    clean = op(0, "finite", "finite")
    fail = op(1, "finite", "nonfinite")
    later = op(2, "nonfinite", "nonfinite")

    def trace(*operations, omitted=0):
        return results(window("operations", dict(context=context(), operations=list(operations)),
                              omitted=omitted))[0]

    first = {"operation": 11, "order": 1, "at": "1"}
    assert trace(later, fail, clean) == dict(first_nonfinite=first, transition=first, gaps=[])
    for partial in (trace(dict(clean, fused=True), fail), trace(clean, dict(fail, fused=True)),
                    trace(clean, dict(fail, input="unknown")), trace(clean, fail, omitted=2),
                    trace(fail, omitted=1)):
        assert partial["first_nonfinite"] == first and partial["transition"] is None and partial["gaps"]
    assert trace(op(0, "nonfinite", "nonfinite"), fail)["transition"] is None
    assert trace(clean)["first_nonfinite"] is None
    for broken in ((clean, clean), (clean, later), (dict(clean, at="2"), fail),
                   (clean, dict(fail, at="8")), (dict(clean, fused=0),)):
        with pytest.raises(ValueError):
            trace(*broken)


def cast(reference, rows, **changes):
    return window("cast", dict(context=context(dtype="float16", **changes), reference=reference,
                               edges=[-15, 0, 2], counts=rows))


def category(before, after, count=1, clipped=False):
    return dict(before=before, after=after, count=count, clipped=clipped)


def test_paired_cast_counts_measured_zeros_infinities_clipping_and_exponent_mass_separately():
    rows = [category("normal", "zero"), category("zero", "zero"), category("normal", "-inf"),
            category("normal", 15, clipped=True), category("normal", -24), category("normal", -15),
            category("normal", 0), category("normal", 2)]
    answer, = results(cast(context(), rows))
    assert answer == dict(zero=2, nan=0, positive_inf=0, negative_inf=1, subnormal=2, bins=[1, 2],
                          under=1, over=1, zeroed=1, overflow=1, clipped=1, paired=8, gaps=[])
    unpaired = [category(None, "nan"), category(None, "+inf"), category(None, "zero", 6)]
    gap, = results(cast(None, unpaired))
    assert gap["zeroed"] is gap["overflow"] is gap["clipped"] is gap["paired"] is None
    assert gap["gaps"] == ["unpaired"] and gap["nan"] == gap["positive_inf"] == 1
    assert results(cast(context(sampled=0), [], sampled=0))[0]["paired"] == 0
    for wrong in (context(inputs=10), context(positions=0), context(mask=1), context(shape=[8]),
                  context(sampled=7), None):
        with pytest.raises(ValueError):
            results(cast(wrong, rows))
    for bad in (rows[:-1], [category("normal", -25, 8)], [category("zero", 1, 8, True)],
                [category("normal", 2, True)], [category("normal", -1, 4097)]):
        with pytest.raises(ValueError):
            results(cast(context(), bad))
    for edges in ([1, 1], [1, 0], [False, 1], list(range(130))):
        item = cast(context(), rows)
        item["data"]["edges"] = edges
        with pytest.raises(ValueError):
            results(item)


def peaks(inside, same, outside, different):
    return dict(inside=dict(count=inside, pairs=same), outside=dict(count=outside, pairs=different))


def comparison(reference, rows):
    return window("comparison", dict(context=context(), reference=reference, atol=0.01, rtol=0.01,
                                     comparisons=rows), backend="aot_eager")


def test_compiled_differences_keep_tolerances_support_and_first_observed_block():
    first = dict(order=0, kind="block", layer=10, shape=[2, 4], elements=8,
                 max_abs=0, max_rel=0, outside=0, reason=None)
    second = dict(first, order=1, layer=11, max_abs=0.25, max_rel=0.125, outside=8)
    missing = dict(first, order=2, layer=12, reason="unavailable",
                   elements=None, max_abs=None, max_rel=None, outside=None)
    first["peaks"] = peaks(8, [[0, 0]], 0, [])
    second["peaks"] = peaks(0, [], 8, [[0.25, 0.125]])
    item = comparison(context(), [second, first, missing])
    row, = read(export(source(item)))["payload"]
    assert row["result"] == dict(first_difference=11, first_different_row=1, compared=2, gaps=["unavailable"])
    assert row["data"]["comparisons"][0] == second
    assert row["data"]["atol"] == row["data"]["rtol"] == 0.01
    unavailable = dict(missing, order=0)
    assert results(comparison(None, [unavailable]))[0] == dict(
        first_difference=None, first_different_row=None, compared=0, gaps=["unavailable", "unpaired"])
    for wrong in (None, context(rng=0), context(weights=1), context(mode="eval"), context(version="2.15"),
                  context(dtype="float16"), context(layer=0), context(stage="logits"), context(inputs=2)):
        with pytest.raises(ValueError):
            results(comparison(wrong, [first]))
    for bad in (dict(first, elements=9), dict(first, outside=1), dict(first, max_abs=-1),
                dict(first, reason="unavailable"), dict(first, max_rel=True)):
        with pytest.raises(ValueError):
            results(comparison(context(), [bad]))


def test_rounding_summary_follows_the_measured_fixed_positions_and_distinct_denominators():
    import torch
    import tensorquill as tq

    p = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    sampler = tq.UpdateRounding("private.parameter", p, master=None)
    for delta in (torch.tensor([1/128, 0, 0, 0]), torch.tensor([0, 1/256, 1/512, 1/128])):
        sampler.before(delta, lr=1, rounding="nearest_even", attempt=HERE.ranks[0].attempt)
        p.detach().copy_(p.float() + delta)
        sampler.after(p, master=None, applied=True, attempt=HERE.ranks[0].attempt)
    report = sampler.report()
    ctx = context(dtype=report["dtype"], stage="parameter", shape=report["shape"], sampled=report["sampled"])
    values = {key: report[key] for key in ("counts", "master_policy", "rounding")}
    for key in ("direct_nonzero", "previous", "start"):
        values[key] = {k: v for k, v in report[key].items() if k != "percent"}
    gaps = [item["spacing"] for item in report["samples"] if item["spacing"] is not None]
    data = dict(values, context=ctx, reference=ctx, applied=report["applied"], zero_lr=report["lr"] == 0,
                reason=report["reason"], spacing=[min(gaps), max(gaps)])
    item = window("rounding", data)
    encoded = export(source(item))
    assert b"private.parameter" not in encoded
    result = read(encoded)["payload"][0]["result"]
    assert result["previous_changed"] == 1 and result["start_changed"] == 2
    assert result["rounded_away_percent"] == report["direct_nonzero"]["percent"] == 200/3
    assert result["gaps"] == []
    for bad in (dict(reference=context()), dict(previous=dict(unchanged=4, denominator=4)),
                dict(spacing=[0, 1]), dict(master_policy="fp32_master"),
                dict(direct_nonzero=dict(values["direct_nonzero"], ties=3)),
                dict(counts=dict(values["counts"], unavailable=1))):
        with pytest.raises(ValueError):
            results(dict(item, data={**data, **bad}))


def test_partial_trace_without_an_aligned_interval_never_becomes_a_measured_zero():
    lost = span("communication", 0, None, clock=2)
    answer, = results(device(lost))
    assert answer["gaps"] == ["clock_mismatch", "missing_endpoint"]
    assert answer["events"] is answer["work_ms"] is answer["communication_ms"] is None
    missing = compiler()
    missing["data"]["spans"] = [span("compile", 0, None)]
    evidence, = results(missing)
    assert evidence["compile_ms"] is None and evidence["recompile"] == 1
    mixed, = results(device(lost, span("compute", 1, 3)))
    assert mixed["compute_ms"] == 2 and mixed["communication_ms"] is None
    assert mixed["overlap_percent"] is None
    assert results(window("host", [span("wait", 1, None)]))[0]["wait_ms"] is None


def test_distinct_replay_layers_keep_their_own_support_and_empty_samples_have_no_delta():
    def sample(layer, n):
        return cast(context(layer=layer, sampled=n), [category("normal", "zero", n)], layer=layer, sampled=n)

    assert [r["paired"] for r in results(sample(2, 3), sample(3, 2))] == [3, 2]
    with pytest.raises(ValueError):
        results(sample(2, 3), sample(2, 2))
    delta = dict(order=0, kind="output", layer=1, shape=[2], elements=2,
                 max_abs=1, max_rel=1, outside=1, reason=None)
    delta["peaks"] = peaks(1, [[0, 0]], 1, [[1, 1]])
    no_sample = comparison(context(sampled=0), [delta])
    no_sample["data"]["context"]["sampled"] = 0
    with pytest.raises(ValueError):
        results(no_sample)
    for wrong in (dict(max_abs=0, outside=0), dict(max_rel=0), dict(outside=0, max_abs=1, max_rel=1)):
        row = comparison(context(), [dict(delta, **wrong)])
        row["data"]["rtol"] = 0
        with pytest.raises(ValueError):
            results(row)


def test_rounding_history_retains_partial_support_and_refuses_impossible_spacing():
    ctx = context(dtype="float16", shape=[2], sampled=2, stage="parameter")
    data = dict(context=ctx, reference=ctx, master_policy="direct", rounding="nearest_even",
                applied=True, zero_lr=False, reason="nonfinite",
                counts=dict(skipped=0, untouched=0, zero_lr=0, zero_intent=0, changed=0,
                            rounded_away=1, master_only=0, unavailable=1),
                direct_nonzero=dict(denominator=1, below_spacing=1, below_half=0, ties=1, rounded_away=1),
                previous=dict(unchanged=1, denominator=1), start=dict(unchanged=0, denominator=0),
                spacing=[2**-24, 2**-24])
    assert results(window("rounding", data)) == [
        dict(previous_changed=0, start_changed=None, rounded_away_percent=100, gaps=["nonfinite"])]
    for spacing in ([2**-25, 2**-25], [0.3, 0.3], [64, 64], [2**-24, 1]):
        with pytest.raises(ValueError):
            results(window("rounding", dict(data, spacing=spacing)))
    master = dict(data, master_policy="fp32_master", spacing=None,
                  counts=dict(data["counts"], rounded_away=0, master_only=1),
                  direct_nonzero=dict(denominator=0, below_spacing=0, below_half=0, ties=0, rounded_away=0))
    assert results(window("rounding", master))[0]["rounded_away_percent"] is None


def test_join_budget_covers_normalized_results_as_well_as_source_and_history():
    doc = source()
    data = export(doc)
    for original, invoke in ((json.dumps(doc).encode(), lambda raw: traces.export_traces(raw, occurrence=HERE)),
                             (data, read)):
        limit = original.ljust(8 * 1024 * 1024)
        assert invoke(limit)
        with pytest.raises(ValueError):
            invoke(limit + b" ")
    item = device(span("compute", 1, 3))
    many = source(*(dict(item, cycle=i) for i in range(300)))
    with pytest.raises(ValueError):
        export(many)
    with pytest.raises(ValueError):
        traces.read_traces(data, selected=HERE, earlier=(HERE,) * 10001)


def test_exact_buffer_comparison_cannot_disagree_on_a_zero_delta():
    exact = dict(order=0, kind="integer_buffer", layer=1, shape=[], elements=1,
                 max_abs=0, max_rel=0, outside=1, reason=None)
    with pytest.raises(ValueError):
        results(comparison(context(), [exact]))
    case = comparison(context(), [dict(exact, max_abs=1, max_rel=0.1)])
    case["data"]["atol"] = 2
    assert results(case)[0]["first_difference"] is None
    assert results(case)[0]["first_different_row"] == 0
    case["data"]["comparisons"][0]["kind"] = "buffer"
    with pytest.raises(ValueError):
        results(case)


def test_build_identity_is_preserved_across_same_release_cycles_and_compiler_windows():
    versions = ("2.6.0+cpu", "2.6.0+cu124", "2.6.0+rocm6.2.4", "2.6.0+xpu", "2.6.0")
    windows = [window("host", [span("wait", 0, 1)], version=v) for v in versions]
    windows += [compiler(version=v) for v in versions]
    report = read(export(source(*windows)))
    assert [row["version"] for row in report["payload"]] == list(versions) * 2
    for bad in ("2.6.0+/private", "2.6.0+custom", "2.6.0+cpu\n", "2.6.0+cu12345678"):
        with pytest.raises(ValueError):
            results(compiler(version=bad))


def reject_source_and_import(valid, change):
    wire = json.loads(export(source(valid)))
    change(wire["payload"][0])
    with pytest.raises(ValueError):
        read(json.dumps(wire).encode())
    changed = json.loads(json.dumps(valid))
    change(changed)
    with pytest.raises(ValueError):
        results(changed)


def test_every_module_mode_build_and_comparison_backend_must_match():
    point = dict(order=0, layer=1, shape=[], elements=1, kind="block",
                 reason=None, max_abs=1, max_rel=1, outside=1)
    item = comparison(context(), [point])
    for change in (lambda row: row["data"]["context"].pop("modes"),
                   lambda row: row["data"]["reference"].update(modes=10),
                   lambda row: row["data"]["reference"].update(version="2.6.0+cpu"),
                   lambda row: row.update(device="mps"),
                   lambda row: row["data"]["reference"].update(modes=False)):
        reject_source_and_import(item, change)
    for bad in ("native", "eager", "gloo", "nccl"):
        reject_source_and_import(item, lambda row: row.update(backend=bad))
    for ctx in ("context", "reference"):
        item["data"][ctx]["version"] = "2.6.0+cpu"
    item.update(version="2.6.0+cpu", backend="inductor")
    assert results(item)[0]["compared"] == 1
    reject_source_and_import(item, lambda row: row.update(device="cuda"))

    def half_precision(row):
        for key in ("context", "reference"):
            row["data"][key]["dtype"] = "float16"
    reject_source_and_import(item, half_precision)
    reject_source_and_import(compiler(), lambda row: row.update(backend="nccl"))
    reject_source_and_import(window("operations", dict(context=context(), operations=[])),
                             lambda row: row.update(backend="gloo"))


def test_first_differing_block_and_first_different_row_have_independent_identities():
    row = dict(order=0, kind="output", layer=5, shape=[], elements=1, max_abs=1, max_rel=1, outside=1, reason=None)
    block = dict(row, order=1, kind="block", layer=9)
    later = dict(row, order=2, kind="block", layer=1)
    result, = results(comparison(context(), [later, block, row]))
    assert result["first_difference"] == 9 and result["first_different_row"] == 0
    for reason in ("repeated_block", "block_order", "missing_output", "unsupported_output",
                   "limit_exceeded", "missing_gradient", "unsupported_device", "unsupported_precision"):
        missing = dict(row, shape=None, elements=None, max_abs=None, max_rel=None, outside=None, reason=reason)
        item = comparison(context(), [missing, block])
        result, = results(item)
        assert result == dict(first_difference=9, first_different_row=1, compared=1, gaps=[reason])
    reject_source_and_import(item, lambda w: w["data"]["comparisons"][0].update(reason="/private"))


def test_empty_operation_output_cannot_have_a_nonfinite_transition_but_a_scalar_can():
    def operations(shape, state):
        return window("operations", dict(context=context(), operations=[dict(op(0, "finite", state), shape=shape)]))

    assert results(operations([], "nonfinite"))[0]["transition"]["order"] == 0
    assert results(operations([2, 0], "finite"))[0]["transition"] is None
    assert results(operations([0], "unknown"))[0]["gaps"] == ["unknown_operand"]
    reject_source_and_import(operations([1], "nonfinite"),
                             lambda w: w["data"]["operations"][0].update(shape=[0]))


def test_cast_categories_respect_source_range_destination_precision_and_special_values():
    def converted(src, dst, before, after, clipped=False):
        item = cast(context(dtype=src), [category(before, after, 8, clipped)])
        item["data"]["context"]["dtype"] = dst
        return item

    for src, dst, before, after in (
        ("float32", "float16", "zero", "+inf"), ("float16", "float32", "normal", "-inf"),
        ("float16", "bfloat16", "normal", "+inf"), ("bfloat16", "float32", "normal", "+inf"),
        ("float32", "float16", "nan", "-inf"), ("float32", "bfloat16", "+inf", "-inf"),
        ("float32", "float16", "-inf", 2), ("float32", "float16", "normal", "nan"),
        ("float32", "float16", "subnormal", 0), ("float32", "bfloat16", "normal", "zero"),
        ("float16", "float32", "normal", -15), ("float32", "float32", "subnormal", -126),
    ):
        with pytest.raises(ValueError):
            results(converted(src, dst, before, after))
    for src, dst in (("float32", "bfloat16"), ("bfloat16", "float16"), ("float64", "float32")):
        item = converted(src, dst, "normal", "+inf")
        assert results(item)[0]["overflow"] == 8
        reject_source_and_import(item, lambda w: w["data"]["counts"][0].update(before="zero"))
    for src, dst, before, after in (
        ("float32", "bfloat16", "subnormal", -126), ("float16", "bfloat16", "normal", 16),
        ("float16", "float32", "subnormal", -24), ("float64", "float16", "zero", "zero"),
        ("bfloat16", "float32", "nan", "nan"), ("float32", "float16", "-inf", "-inf"),
    ):
        result, = results(converted(src, dst, before, after))
        assert result["overflow"] == result["zeroed"] == 0
    assert results(converted("float32", "float16", "normal", 15, True))[0]["clipped"] == 8
    with pytest.raises(ValueError):
        results(converted("float32", "float16", "normal", "+inf", True))


def test_rounding_gaps_preserve_known_history_for_one_application_and_learning_rate():
    ctx = context(dtype="float16", shape=[2], sampled=2, stage="parameter")
    empty = dict(skipped=0, untouched=0, zero_lr=0, zero_intent=0, changed=0,
                 rounded_away=0, master_only=0, unavailable=0)
    direct = dict(denominator=0, below_spacing=0, below_half=0, ties=0, rounded_away=0)
    history = dict(unchanged=2, denominator=2)

    def item(**changes):
        data = dict(context=ctx, reference=ctx, master_policy="direct", rounding=None,
                    applied=True, zero_lr=False, reason="unknown_rounding", counts=dict(empty, unavailable=2),
                    direct_nonzero=direct, previous=history, start=history, spacing=None)
        return window("rounding", {**data, **changes})

    for reason, mode, applied in (("unknown_rounding", None, True), ("unsupported_arithmetic", "unsupported", True),
                                  ("missing_delta", "nearest_even", True), ("unknown_application", None, None)):
        result, = results(item(rounding=mode, reason=reason, applied=applied))
        assert result == dict(previous_changed=0, start_changed=0, rounded_away_percent=None, gaps=[reason])
    skip = item(reason=None, applied=False, counts=dict(empty, skipped=2))
    assert results(skip)[0]["gaps"] == []
    for mode in (None, "nearest_even"):
        skip["data"]["rounding"] = mode
        reject_source_and_import(skip, lambda w: w["data"].update(applied=True))
    no_pairs = dict(denominator=0, unchanged=0)
    reject_source_and_import(item(), lambda w: w["data"].update(previous=no_pairs))
    reject_source_and_import(item(), lambda w: w["data"].update(reason="nonfinite"))
    with pytest.raises(ValueError):
        results(item(reason="fp32_absorbed", zero_lr=True, rounding="nearest_even"))
    nonfinite = item(previous=no_pairs, reason="nonfinite")
    assert results(nonfinite)[0]["previous_changed"] is None
    unconfirmed = item(previous=no_pairs, reason="unknown_application", applied=None)
    assert results(unconfirmed)[0]["previous_changed"] is None
    bad_skip = item(reason="inconsistent_application", applied=False, previous=dict(denominator=1, unchanged=0))
    reject_source_and_import(bad_skip, lambda w: w["data"].update(previous=history))
    inactive = item(reason=None, zero_lr=True, rounding="nearest_even", counts=dict(empty, untouched=1, zero_lr=1))
    assert results(inactive)[0]["previous_changed"] == 0
    reject_source_and_import(inactive, lambda w: w["data"].update(zero_lr=False))
    for updates in (dict(rounding="nearest_even"), dict(reason="missing_delta"), dict(reason=None),
                    dict(reason="secret"), dict(applied=False), dict(applied=None), dict(zero_lr=0)):
        with pytest.raises(ValueError):
            results(item(**updates))
    for rate in (False, True):
        mixed = item(reason=None, zero_lr=rate, rounding="nearest_even", counts=dict(empty, changed=1, zero_lr=1),
                     direct_nonzero=dict(direct, denominator=1), previous=dict(unchanged=1, denominator=2),
                     spacing=[2**-24, 2**-24])
        with pytest.raises(ValueError):
            results(mixed)


def test_tolerance_support_uses_the_reference_floor_and_separate_tensor_extrema():
    def case(error, relative, outside, n=1, atol=0.01, rtol=0.01):
        row = dict(order=0, kind="output", layer=2, shape=[n], elements=n, reason=None,
                   max_abs=error, max_rel=relative, outside=outside)
        if n > 1:
            same = [[0, 0]] if outside else [[error, relative]]
            row["peaks"] = peaks(n - outside, same if outside < n else [], outside, [[error, relative]] if outside else [])
        item = comparison(context(), [row])
        item["data"].update(atol=atol, rtol=rtol)
        return item

    measured = case(1, 1, 1)
    reject_source_and_import(measured, lambda w: w["data"].update(rtol=2))
    reject_source_and_import(measured, lambda w: w["data"]["comparisons"][0].update(max_rel=0.001))
    for bad in (case(1, 1, 0), case(1, 1, 1, atol=0.5, rtol=0.5), case(1, 1, 2, n=2, rtol=2),
                case(1, 1, 0, n=2, atol=0, rtol=0.5), case(1, 0.001, 1, n=2),
                case(1, 2e12, 1, n=2), case(1, 1, 1, n=2, atol=0.75, rtol=0.5),
                case(1, 1, 2, n=2, atol=0.5, rtol=0.5), case(1, 1, 1, n=2, atol=0.5, rtol=0.5),
                case(1, 1e12, 0, atol=0, rtol=1e12), case(1, 1e12, 0, n=2, atol=0, rtol=2e12),
                case(3 * 2**-150, 3 * 2**-150, 0, n=3)):
        with pytest.raises(ValueError):
            results(bad)
    # Reference 256 and 1/1024, errors 1 and 1/1024. Both are in tolerance.
    distinct = case(1, 1, 0, n=2)
    distinct["data"]["comparisons"][0]["peaks"] = peaks(2, [[1, 1/256], [1/1024, 1]], 0, [])
    assert results(distinct)[0]["first_different_row"] is None
    assert results(case(1, 1, 0, atol=0.5, rtol=0.5))[0]["first_different_row"] is None
    assert results(case(2**-20, 2**-20 / 1e-12, 1, atol=0, rtol=1e12))[0]["first_different_row"] == 0
    with pytest.raises(ValueError):
        results(case(1, 1e12, 0, atol=0, rtol=2e12))
    error = abs(1.0 - 3 * 2**-17)
    ratio = error / (3 * 2**-17)
    assert results(case(error, ratio, 0, atol=0, rtol=ratio))[0]["first_different_row"] is None


def test_scalar_peaks_require_two_representable_operands_inside_the_rounding_interval():
    def item(error, ratio, outside, rtol=0):
        row = dict(order=0, kind="output", layer=2, shape=[], elements=1, reason=None,
                   max_abs=error, max_rel=ratio, outside=outside)
        case = comparison(context(), [row])
        case["data"].update(atol=0, rtol=rtol)
        return case

    # Both sides of the reference floor, opposite signs, varying spacing
    # and a midpoint rounded to its even neighbor in double precision.
    for ref, actual, rtol in ((0, 1, 2e12), (2**-40, 1, 2e12), (2**-39, -1, 2e12),
                              (2**-19, 3 * 2**33, 0), (-1, 2**-53, 0), (1, 1 - 2**-24, 0),
                              (2**-149, -2**-149, 2), (2**-126, 2**-126 - 2**-149, 0),
                              (2**127, -2**127, 2), (2**-149, 1, 2.0**149)):
        error = abs(float(actual) - ref)
        relative = error / max(abs(ref), 1e-12)
        outside = int(error > rtol * abs(ref))
        result, = results(item(error, relative, outside, rtol))
        assert result["first_different_row"] == (0 if outside else None)
    odd = 3 * 2**33 - 2**-18
    with pytest.raises(ValueError):
        results(item(odd, odd * 2**19, 1))
    reject_source_and_import(item(1, 1e12, 0, 3e16), lambda w: w["data"].update(rtol=2e12))
    for error, relative in ((2**-25, 2**-25), (1 + 2**-25 + 2**-52, 1 + 2**-25 + 2**-52),
                            (1 - 2**-30, (1 - 2**-30) / 1e-12)):
        with pytest.raises(ValueError):
            results(item(error, relative, 1))


def test_integer_peaks_use_exact_magnitude_and_the_same_reachable_reference():
    def item(error, ratio, n=1):
        row = dict(order=0, kind="integer_buffer", layer=2, shape=[n], elements=n, reason=None,
                   max_abs=error, max_rel=ratio, outside=1)
        if n > 1:
            row["peaks"] = peaks(n - 1, [[0, 0]], 1, [[error, ratio]])
        return comparison(context(), [row])

    for error, ratio in ((1, 2), (1, 0.3), (2, 1.5), (1, 2**-65), (2.0**65, 2)):
        with pytest.raises(ValueError):
            results(item(error, ratio))
    for x, y in ((0, 7), (1, 2), (2**53, 2**53 + 1), (2**63 - 1, 2**63),
                 (2**64 - 1, 0), (2**64 - 1, 2**64 - 2), (2**63 - 1, -(2**63))):
        error = float(abs(x - y))
        ratio = error / max(float(abs(x)), 1e-12)
        assert results(item(error, ratio))[0]["first_different_row"] == 0
    reject_source_and_import(item(1, 1, 4), lambda w: w["data"]["comparisons"][0].update(max_rel=2))


def test_first_unavailable_position_needs_support_beyond_the_measured_pairs():
    ctx = context(dtype="bfloat16", shape=[3], sampled=3, stage="parameter")
    counts = dict(skipped=0, untouched=0, zero_lr=0, zero_intent=1, changed=0,
                  rounded_away=0, master_only=0, unavailable=2)
    direct = dict(denominator=0, below_half=0, below_spacing=0, rounded_away=0, ties=0)

    def item(reason, *, master=False, zero=False, skipped=False):
        observed = dict(counts, zero_intent=0, skipped=int(skipped), zero_lr=int(zero)) if skipped or zero else counts
        data = dict(context=ctx, reference=ctx, master_policy="fp32_master" if master else "direct",
                    rounding="nearest_even", applied=not skipped, zero_lr=zero, reason=reason,
                    counts=observed, direct_nonzero=direct, spacing=None,
                    previous=dict(denominator=3, unchanged=2), start=dict(denominator=3, unchanged=0))
        return window("rounding", data)

    for master in (False, True):
        absorbed = item("fp32_absorbed", master=master)
        assert results(absorbed)[0]["previous_changed"] == 1
        reject_source_and_import(absorbed, lambda w: w["data"]["previous"].update(unchanged=1))
        mismatch = item("cast_mismatch", master=master, zero=True)
        assert results(mismatch)[0]["previous_changed"] == 1
        reject_source_and_import(mismatch, lambda w: w["data"]["previous"].update(unchanged=3))
        for reason in ("inconsistent_intent", "no_finite_spacing", "cast_mismatch"):
            mixed = item(reason, master=master)
            for unchanged in (1, 2, 3):
                mixed["data"]["previous"]["unchanged"] = unchanged
                assert results(mixed)[0]["previous_changed"] == 3 - unchanged
            reject_source_and_import(mixed, lambda w: w["data"]["previous"].update(denominator=1, unchanged=1))
    changed = item("fp32_absorbed", master=True)
    changed["data"]["counts"] = dict(counts, changed=1, zero_intent=0)
    reject_source_and_import(changed, lambda w: w["data"]["previous"].update(unchanged=3))
    # A master write can disagree without changing any stored parameter.
    master_skip = item("inconsistent_application", master=True, skipped=True)
    master_skip["data"]["previous"]["unchanged"] = 3
    assert results(master_skip)[0]["previous_changed"] == 0
    direct_skip = item("inconsistent_application", skipped=True)
    direct_skip["data"]["previous"]["unchanged"] = 1
    assert results(direct_skip)[0]["previous_changed"] == 2
    reject_source_and_import(direct_skip, lambda w: w["data"]["previous"].update(unchanged=2))


def test_paired_extrema_cover_the_exact_classes_in_any_order_or_are_refused():
    import math

    below_one = math.nextafter(1, 0)

    def case(support, absolute, relative, outside, atol=0, rtol=0, kind="output"):
        row = dict(order=0, kind=kind, layer=2, shape=[2], elements=2, reason=None,
                   max_abs=absolute, max_rel=relative, outside=outside, peaks=support)
        item = comparison(context(), [row])
        item["data"].update(atol=atol, rtol=rtol)
        return item

    def change(item, **fields):
        reject_source_and_import(item, lambda w: w["data"]["comparisons"][0].update(fields))

    one = case(peaks(1, [[0, 0]], 1, [[1, 1]]), 1, 1, 1, rtol=below_one)
    change(one, outside=0)
    change(one, outside=0, peaks=peaks(2, [[1, 1]], 0, []))
    other = case(peaks(1, [[0.75, 1.5]], 1, [[1, 1]]), 1, 1.5, 1, atol=below_one)
    change(other, outside=2)
    change(other, outside=2, peaks=peaks(0, [], 2, [[1, 1.5]]))
    change(other, outside=2, peaks=peaks(0, [], 2, [[1, 1], [0.75, 1.5]]))
    integer = case(peaks(0, [], 2, [[2, 1]]), 2, 1, 2, kind="integer_buffer")
    change(integer, max_rel=1.5)
    change(integer, max_rel=1.5, peaks=peaks(0, [], 2, [[2, 1.5]]))
    for pairs in ([[1, 1], [0.75, 1.5]], [[0.75, 1.5], [1, 1]]):
        assert results(case(peaks(0, [], 2, pairs), 1, 1.5, 2))[0]["first_different_row"] == 0
    distinct = case(peaks(0, [], 2, [[1, 1], [0.75, 1.5]]), 1, 1.5, 2)
    change(distinct, outside=1, peaks=peaks(1, [[0, 0]], 1, [[1, 1], [0.75, 1.5]]))
    change(distinct, max_abs=2)
    change(distinct, peaks=peaks(0, [], 2, [[1, 1], [0.75, 1.5, 7]]))
    reject_source_and_import(one, lambda w: w["data"]["comparisons"][0].pop("peaks"))
    for bad in (peaks(2, [[0, 0]], 1, [[1, 1]]), peaks(True, [[0, 0]], 1, [[1, 1]]),
                peaks(1, [], 1, [[1, 1]]), peaks(1, [[0, 0]], 1, [[1, 1], [0.75, 1.5]]),
                peaks(1, [[0, 0]], 1, [[True, 1]]), peaks(1, [[0, 0]], 1, [[1, 1, 1]])):
        change(one, peaks=bad)
    for pairs in ([[2, 1], [2, 1]], [[2, 1], [1, 1]], [[2, 1], [1, 0.5]], [[2, 1], [1, 0.5], [2, 1]]):
        change(integer, peaks=peaks(0, [], 2, pairs))
    change(integer, peaks=peaks(0, [[0, 0]], 2, [[2, 1]]))


def test_one_buffer_needs_a_common_integer_range_for_both_error_peaks():
    high = 2.0**63
    signed = [2 * high, 2]  # Opposite signs at the signed endpoints.
    unsigned = [1.5 * high, 4]  # From 3/8 to 15/8 of high.
    common = [high / 2, 8]

    def item(first, second):
        row = dict(order=0, kind="integer_buffer", layer=1, shape=[2], elements=2, reason=None,
                   max_abs=first[0], max_rel=second[1], outside=2, peaks=peaks(0, [], 2, [first, second]))
        return comparison(context(), [row])

    assert results(item(signed, common))[0]["compared"] == 1
    assert results(item(unsigned, common))[0]["compared"] == 1
    invalid = item(signed, unsigned)
    reject_source_and_import(item(signed, common), lambda w: w.update(data=invalid["data"]))
