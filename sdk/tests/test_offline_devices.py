"""Explicit local observations from separate device profiling sessions."""

import json

import pytest

from tensorquill import offline_devices as devices
from tensorquill.offline import Occurrence, RankWindow

RUN = Occurrence("run-A", "1" * 64, (RankWindow(0, "launch-A", 3, 1, 12, "ordered-A"),))
GPU = "abcdef1234567890abcdef12"


def encode(doc):
    return json.dumps(doc).encode()


def source(*windows, run=RUN):
    ranks = [w._asdict() for w in run.ranks]
    coverage = []
    for row in ranks:
        tools = {w["tool"] for w in windows if w["rank"] == row["rank"]}
        coverage.append({"rank": row["rank"], "dcgm": "observed" if "dcgm" in tools else "not_configured",
                         "ncu": "observed" if "ncu" in tools else "not_configured"})
    return {"source_version": 1, "generated_at_utc": "2026-12-20T12:00:00Z",
            "scope": {"run_id": run.run_id, "revision": run.revision, "ranks": ranks},
            "coverage": coverage, "windows": list(windows)}


def sample(field, unit, value, state="observed"):
    return {"id": field, "unit": unit, "value": value, "state": state}


def dcgm(**changes):
    return {"rank": 0, "attempt": "3", "step": "10", "device": GPU, "shared": True,
            "tool": "dcgm", "version": "4.8.0", "session": 1, "clock": 0,
            "start_ns": "0", "end_ns": "2000000000", "permission": "granted",
            "state": "observed", "link": None,
            "data": {"supported": [1002, 1004, 1005, 1009, 1010, 1011, 1012],
                     "accounting": "headers_and_payload",
                     "fields": [sample(1002, "ratio", .625), sample(1004, "ratio", .125),
                                sample(1005, "ratio", .75), sample(1009, "B/s", 120),
                                sample(1010, "B/s", 80), sample(1011, "B/s", 90),
                                sample(1012, "B/s", 30)]}, **changes}


def inspect(*windows):
    exported = devices.export_devices(encode(source(*windows)), occurrence=RUN)
    return devices.read_devices(exported, selected=RUN)["payload"]


def test_activity_is_percent_and_directional_rates_already_include_elapsed_time():
    for duration in ("2000000000", "1000000000"):
        window = dcgm(end_ns=duration)
        actual, = inspect(window)
        assert all(actual[key] == value for key, value in window.items())
        assert actual["result"] == {
            "sm_active": {"unit": "%", "value": 62.5, "reason": None},
            "tensor_active": {"unit": "%", "value": 12.5, "reason": None},
            "dram_active": {"unit": "%", "value": 75, "reason": None},
            "pcie_tx": {"unit": "B/s", "value": 120, "reason": None},
            "pcie_rx": {"unit": "B/s", "value": 80, "reason": None},
            "nvlink_tx": {"unit": "B/s", "value": 90, "reason": None},
            "nvlink_rx": {"unit": "B/s", "value": 30, "reason": None},
        }


def test_capabilities_apply_on_each_card_and_neither_missing_direction_nor_blank_means_zero():
    partial = dcgm()
    partial["data"]["supported"].remove(1004)
    partial["data"]["fields"] = [sample(1002, "ratio", 0), sample(1004, "ratio", .9),
                                 sample(1005, "ratio", None, "blank"), sample(1009, "B/s", 180),
                                 sample(1011, "B/s", None, "read_error"), sample(1012, "B/s", 0)]
    other = dcgm(device="0" * 24)
    a, b = inspect(partial, other)
    assert {name: (r["value"], r["reason"]) for name, r in a["result"].items()} == {
        "sm_active": (0, None), "tensor_active": (None, "unsupported"), "dram_active": (None, "blank"),
        "pcie_tx": (180, None), "pcie_rx": (None, "missing"),
        "nvlink_tx": (None, "read_error"), "nvlink_rx": (0, None)}
    assert b["result"]["tensor_active"]["value"] == 12.5


def test_one_link_and_the_gpu_have_different_support_and_accounting():
    link = dcgm(link=0, data={"supported": [1011, 1012], "accounting": "headers_and_payload",
                             "fields": [sample(1011, "B/s", 40)]})
    aggregate, one = inspect(dcgm(), link)
    assert aggregate["link"] is None and aggregate["result"]["nvlink_tx"]["value"] == 90
    assert one["device"] == GPU and one["link"] == 0
    assert one["result"] == {"nvlink_tx": {"unit": "B/s", "value": 40, "reason": None},
                             "nvlink_rx": {"unit": "B/s", "value": None, "reason": "missing"}}
    link["data"]["fields"].append(sample(1002, "ratio", 1))
    with pytest.raises(ValueError):
        inspect(link)


@pytest.mark.parametrize("wrong", [
    sample(1003, "ratio", .4), sample(1091, "B", 540), sample(1092, "B/s", 99),
    sample(1002, "%", .9), sample(1005, "B/s", 1), sample(1011, "ratio", 1),
    sample(1002, "ratio", True), sample(1005, "ratio", 1.01), sample(1004, "ratio", -.01),
    sample(1011, "B/s", -1), sample(1009, "B/s", .1), sample(1010, "B/s", 0x7ffffffffffffff0),
    sample(1011, "B/s", 0, "blank"), sample(1009, "B/s", None), sample(1009, "B/s", float("inf")),
])
def test_occupancy_totals_wrong_units_and_invalid_samples_cannot_become_measurements(wrong):
    item = dcgm()
    item["data"]["fields"] = [wrong]
    with pytest.raises(ValueError):
        inspect(item)


def test_the_counter_basis_is_explicit_and_unambiguous():
    for changes in ({"accounting": "payload"}, {"supported": [1002, 1002]}, {"supported": [1012.0]},
                    {"fields": [sample(1009, "B/s", 3), sample(1009, "B/s", 4)]}):
        item = dcgm()
        item["data"].update(changes)
        with pytest.raises(ValueError):
            inspect(item)


def kernel(action=1, *, size="6000000", duration="2000000", supported=True, **changes):
    window = dcgm(tool="ncu", version="2026.2.1.0", session=2, action=action,
                  data={"supported": supported, "dram_bytes": size, "duration_ns": duration})
    del window["link"]
    return window | changes


def test_bandwidth_needs_bytes_and_elapsed_time_on_the_same_action():
    windows = inspect(kernel(), kernel(2, duration="4000000"), kernel(3, size=None),
                      kernel(4, duration=None), kernel(5, duration="0"), kernel(6, size="0"),
                      kernel(7, supported=False), kernel(8, size="1000000000", duration="100000000"))
    assert [w["action"] for w in windows] == list(range(1, 9))
    assert [w["result"] for w in windows] == [
        {"dram_bandwidth": {"unit": "B/s", "value": value, "reason": reason}}
        for value, reason in ((3_000_000_000, None), (1_500_000_000, None), (None, "missing_bytes"),
                              (None, "missing_duration"), (None, "invalid_duration"), (0, None),
                              (None, "unsupported"), (10_000_000_000, None))]
    for item in (kernel(size="-1"), kernel(duration="-1"), kernel(duration="inf"),
                 kernel(duration=True), kernel(size=5.5), kernel(supported=0)):
        with pytest.raises(ValueError):
            inspect(item)


@pytest.mark.parametrize("changes, expected", [
    ({"permission": "denied"}, "denied"), ({"state": "paused"}, "paused"),
    ({"state": "unreliable"}, "unreliable"), ({"state": "read_error"}, "read_error"),
    ({"state": "conflict"}, "conflict"),
])
def test_failed_windows_do_not_supply_values_and_later_windows_recover(changes, expected):
    for factory in (dcgm, kernel):
        later = factory(start_ns="2000000000", end_ns="4000000000", session=7)
        refused, ok = inspect(factory(**changes), later)
        assert all(metric["value"] is None and metric["reason"] == expected
                   for metric in refused["result"].values())
        assert all(metric["value"] is not None and metric["reason"] is None
                   for metric in ok["result"].values())


def test_two_tool_sessions_on_one_card_are_incompatible_only_while_active():
    during = kernel(start_ns="1000000000", end_ns="3000000000")
    after = dcgm(start_ns="3000000000", end_ns="4000000000")
    other = dcgm(device="0" * 24)
    for pair in ((dcgm(), during), (during, dcgm()), (dcgm(), dcgm(session=5))):
        a, b, later, independent = inspect(*pair, after, other)
        for row in (a, b):
            assert all(m["reason"] == "conflict" and m["value"] is None for m in row["result"].values())
        for row in (later, independent):
            assert row["result"]["sm_active"]["value"] == 62.5
    for changes in ({"permission": "denied"}, {"state": "paused"}):
        assert inspect(dcgm(**changes), during)[1]["result"]["dram_bandwidth"]["value"] == 3_000_000_000
    a, b = inspect(dcgm(clock=1), kernel(start_ns="5000000000", end_ns="5100000000"))
    assert a["result"]["sm_active"]["reason"] == b["result"]["dram_bandwidth"]["reason"] == "unknown_clock"


@pytest.mark.parametrize("wrong", [
    {"rank": 1}, {"rank": False}, {"attempt": "2"}, {"step": "0"}, {"step": "13"},
    {"start_ns": "2000000000"}, {"start_ns": "-1"}, {"end_ns": 1000}, {"end_ns": "00"},
    {"session": True}, {"clock": -1}, {"device": "GPU-123"}, {"shared": 0}, {"tool": "nvml"},
    {"version": "3.0.0"}, {"permission": "maybe"}, {"state": "unknown"}, {"extra": "/private"},
    {"link": False},
])
def test_a_window_requires_exact_scope_and_typed_provenance(wrong):
    with pytest.raises(ValueError):
        inspect(dcgm(**wrong))


def test_duplicate_reports_conflicting_device_identity_and_repeated_action_ids_are_ambiguous():
    for pair in ((dcgm(), dcgm()), (dcgm(), dcgm(step="11")), (kernel(), kernel(step="11")),
                 (dcgm(), kernel(shared=False)), (kernel(version="bad"), kernel(2))):
        with pytest.raises(ValueError):
            inspect(*pair)


def test_coverage_is_declared_per_rank_and_source_even_when_a_file_could_not_be_read():
    doc = source()
    doc["coverage"][0].update(dcgm="read_error", ncu="denied")
    out = devices.read_devices(devices.export_devices(encode(doc), occurrence=RUN), selected=RUN)
    assert out["coverage"] == [{"rank": 0, "dcgm": "read_error", "ncu": "denied"}]
    assert out["payload"] == [] and out["match"] == "exact"
    for bad in ([], doc["coverage"] * 2, [{"rank": 0, "ncu": "observed", "dcgm": "missing"}],
                [{"rank": False, "ncu": "missing", "dcgm": "not_configured"}]):
        with pytest.raises(ValueError):
            devices.export_devices(encode(doc | {"coverage": bad}), occurrence=RUN)
    with pytest.raises(ValueError):
        devices.export_devices(encode(doc | {"windows": [dcgm()]}), occurrence=RUN)


def test_original_scope_and_generation_must_be_valid_before_projecting_private_tokens():
    doc = source(dcgm())
    scope = doc["scope"]
    rank, = scope["ranks"]
    secret = "private/host"
    wrong_scope = [scope | {"run_id": secret}, scope | {"revision": "2" * 64},
                   scope | {"ranks": []}, scope | {"ranks": [rank, rank]}]
    wrong_scope.extend(scope | {"ranks": [rank | {key: value}]}
                       for key, value in (("launch", secret), ("attempt", 3.0), ("rank", False),
                                          ("first_step", 2), ("last_step", 10), ("training_history", secret)))
    for patch in ([{"scope": value} for value in wrong_scope] +
                  [{"generated_at_utc": "2026-02-29T12:00:00Z"}, {"generated_at_utc": secret},
                   {"source_version": True}, {"source_version": 2}, {"label": secret}, {"windows": {}}]):
        with pytest.raises(ValueError) as caught:
            devices.export_devices(encode(doc | patch), occurrence=RUN)
        assert secret not in str(caught.value)


def test_bounded_json_rejects_oversize_input_and_output_and_duplicate_keys():
    raw = encode(source(dcgm()))
    same = raw.replace(b'"id": 1002', b'"id": 1002, "id": 1002')
    for bad in (same, raw + b" " * (8 << 20), b"\x80", raw[:-1] + b',"label":"' + b"a" * 4097 + b'"}'):
        with pytest.raises(ValueError):
            devices.export_devices(bad, occurrence=RUN)
    large = source(*(dcgm(device=f"{i:024x}") for i in range(130)))
    with pytest.raises(ValueError):
        devices.export_devices(encode(large), occurrence=RUN)


def test_same_step_different_history_is_only_historical_with_independent_identity():
    data = devices.export_devices(encode(source(dcgm())), occurrence=RUN)
    assert all(text.encode() not in data for text in ("run-A", "launch-A", "ordered-A"))
    now = RUN._replace(ranks=(RUN.ranks[0]._replace(training_history="late-part"),))
    with pytest.raises(ValueError, match="no_match"):
        devices.read_devices(data, selected=now)
    historical = devices.read_devices(data, selected=now, earlier=(RUN,))
    assert historical["match"] == "historical" and historical["provenance"] == "user_supplied"
    assert historical["generated_at_utc"] == "2026-12-20T12:00:00Z"
    for earlier in ((now,), (RUN, RUN), (RUN._replace(run_id="other"),)):
        with pytest.raises(ValueError):
            devices.read_devices(data, selected=now, earlier=earlier)


def test_the_reader_rechecks_each_claim_against_the_selected_observation():
    data = devices.export_devices(encode(source(dcgm())), occurrence=RUN)
    doc = json.loads(data)
    row, = doc["payload"]
    for patch in ({"schema_version": 2}, {"provenance": "live"}, {"source_kind": "reports"},
                  {"generated_at_utc": "bad"}, {"scope": []}, {"coverage": []}, {"secret": "/private"}):
        with pytest.raises(ValueError):
            devices.read_devices(encode(doc | patch), selected=RUN)
    for patch in ({"permission": "denied"}, {"rank": False}, {"tool": "nvml"}, {"version": "3.0.0"},
                  {"device": "/private"}, {"state": "paused"}, {"action": 7},
                  {"data": row["data"] | {"supported": []}}, {"result": {}},
                  {"result": row["result"] | {"nvlink_tx": row["result"]["nvlink_rx"]}}):
        with pytest.raises(ValueError):
            devices.read_devices(encode(doc | {"payload": [row | patch]}), selected=RUN)
    zero = dcgm()
    zero["data"]["fields"][0]["value"] = 0
    doc = json.loads(devices.export_devices(encode(source(zero)), occurrence=RUN))
    doc["payload"][0]["result"]["sm_active"]["value"] = False
    with pytest.raises(ValueError):
        devices.read_devices(encode(doc), selected=RUN)


def test_narrowing_preserves_the_conflicting_session_but_omits_its_measurements():
    run = RUN._replace(ranks=RUN.ranks + (RankWindow(4, "launch-B", 6, 8, 10, "ordered-B"),))
    foreign = kernel(rank=4, attempt="6")
    doc = source(dcgm(), foreign, run=run)
    data = devices.export_devices(encode(doc), occurrence=run)
    narrow = devices.scope_devices(data, ranks=(0,))
    read = devices.read_devices(narrow, selected=run)
    assert read["scope"] == [0] and read["coverage"] == doc["coverage"]
    omitted, = read["omissions"]
    assert omitted == {k: v for k, v in foreign.items() if k != "data"} | {"reasons": {"dram_bandwidth": "conflict"}}
    retained, = read["payload"]
    assert retained["result"]["dram_active"] == {"value": None, "unit": "%", "reason": "conflict"}
    assert devices.scope_devices(narrow, ranks=(0,)) == narrow
    for ranks in ((), (0, 0), (True,), (4,), (0, 4), (1,)):
        with pytest.raises(ValueError):
            devices.scope_devices(narrow, ranks=ranks)
    with pytest.raises(ValueError, match="no_match"):
        devices.read_devices(narrow, selected=RUN)
    for omissions in ([], [foreign], [omitted, omitted], [omitted | {"rank": 0}], [omitted | {"clock": 1}]):
        with pytest.raises(ValueError):
            devices.scope_devices(encode(json.loads(narrow) | {"omissions": omissions}), ranks=(0,))


def test_conflicting_profiling_evidence_within_one_session_is_not_a_valid_measurement():
    with pytest.raises(ValueError):
        inspect(kernel(), kernel(2, version="2025.1.0"))
    pause = dcgm(state="paused", start_ns="500000000", end_ns="700000000")
    observed, paused = inspect(dcgm(), pause)
    assert observed["result"]["pcie_tx"]["reason"] == "conflict"
    assert paused["result"]["pcie_tx"]["reason"] == "paused"
    short, = inspect(kernel(end_ns="1999999"))
    assert short["result"]["dram_bandwidth"] == {"unit": "B/s", "reason": "invalid_duration", "value": None}


def test_narrowing_preserves_support_and_failure_reasons_for_every_omitted_direction():
    run = RUN._replace(ranks=RUN.ranks + (RankWindow(4, "launch-B", 6, 8, 10, "ordered-B"),))
    link = dcgm(link=1, data={"supported": [1011, 1012], "accounting": "headers_and_payload",
                             "fields": [sample(1011, "B/s", None, "read_error")]})
    doc = source(link, dcgm(), run=run)
    doc["coverage"][1]["dcgm"] = "missing"
    data = devices.export_devices(encode(doc), occurrence=run)
    narrowed = devices.scope_devices(data, ranks=(4,))
    read = devices.read_devices(narrowed, selected=run)
    assert read["payload"] == [] and read["coverage"] == doc["coverage"]
    link, gpu = read["omissions"]
    assert link["reasons"] == {"nvlink_tx": "read_error", "nvlink_rx": "missing"}
    assert gpu["reasons"]["sm_active"] is None and "data" not in gpu and "result" not in gpu
    for wrong in ({"nvlink_tx": None}, {"nvlink_tx": "private", "nvlink_rx": "missing"}):
        doc = json.loads(narrowed)
        doc["omissions"][0]["reasons"] = wrong
        with pytest.raises(ValueError):
            devices.read_devices(encode(doc), selected=run)


def test_maximum_exact_directional_integer_and_one_nanosecond_intersection():
    start = 2**60
    aggregate = dcgm(start_ns=str(start), end_ns=str(start + 100))
    aggregate["data"]["fields"] = [sample(1011, "B/s", 2**53 - 1)]
    touching = kernel(start_ns=str(start + 100), end_ns=str(start + 200), duration="100")
    result = inspect(aggregate, touching)[0]["result"]
    assert result["nvlink_tx"] == {"unit": "B/s", "value": 2**53 - 1, "reason": None}
    assert result["nvlink_rx"]["reason"] == "missing"
    touching["start_ns"] = str(start + 99)
    assert inspect(aggregate, touching)[0]["result"]["nvlink_tx"]["reason"] == "conflict"
    aggregate["data"]["fields"][0]["value"] = 2**53
    with pytest.raises(ValueError, match="invalid_summary"):
        inspect(aggregate)


def test_unavailable_privileged_measurements_do_not_change_independent_nvml_intervals():
    from tensorquill.device_counters import counter_intervals

    def row(i):
        activity = {"version": 1, "source": "nvml", "device": GPU, "scope": "shared",
                    "sample_id": i, "observed_at": i, "clock": "unix_seconds", "window": None,
                    "gpu_busy_pct": 72, "memory_activity_pct": 30,
                    "counters": {"version": 1, "poll_id": i, "lifetime": 1, "observed_at": i,
                                 "energy_mj": 1500 * i}}
        return {"run_id": RUN.run_id, "rank": 0, "attempt": 3, "step": i + 8,
                "system": {"nvml": {"activity": activity}}}

    records = [row(1), row(2), row(3)]
    for item in (dcgm(permission="denied"), dcgm(state="paused"), kernel(state="read_error")):
        assert all(metric["value"] is None for metric in inspect(item)[0]["result"].values())
        assert [(p.start, p.end, p.energy_j) for p in counter_intervals(records)] == [(1, 2, 1.5), (2, 3, 1.5)]


def test_field_level_counter_failures_leave_the_other_directions_independent():
    window = dcgm()
    window["data"]["fields"] = [sample(1002, "ratio", .4), sample(1004, "ratio", .25),
                                 sample(1005, "ratio", None, "unreliable"), sample(1009, "B/s", 25),
                                 sample(1010, "B/s", None, "denied"), sample(1011, "B/s", None, "paused"),
                                 sample(1012, "B/s", None, "conflict")]
    result = inspect(window)[0]["result"]
    assert [result[name]["value"] for name in ("sm_active", "tensor_active", "pcie_tx")] == [40, 25, 25]
    for name, reason in (("dram_active", "unreliable"), ("pcie_rx", "denied"),
                         ("nvlink_tx", "paused"), ("nvlink_rx", "conflict")):
        assert (result[name]["value"], result[name]["reason"]) == (None, reason)


def link_window(link, **changes):
    return dcgm(link=link, data={"supported": [1011, 1012], "accounting": "headers_and_payload",
                                "fields": [sample(1011, "B/s", 40), sample(1012, "B/s", 10)]}, **changes)


def test_only_mapped_link_indices_can_supply_either_direction_including_after_narrowing():
    unsupported = link_window(35, device="a" * 24)
    unsupported["data"]["supported"] = [1011]
    aggregate, *links, other = inspect(dcgm(), *(link_window(i) for i in (0, 17, 18, 35)), unsupported)
    assert aggregate["link"] is None and aggregate["result"]["nvlink_tx"]["value"] == 90
    assert [(row["link"], row["result"]["nvlink_tx"]["value"], row["result"]["nvlink_rx"]["value"])
            for row in links] == [(0, 40, 10), (17, 40, 10), (18, 40, 10), (35, 40, 10)]
    assert other["result"]["nvlink_rx"]["reason"] == "unsupported"
    for bad in (-1, 36):
        with pytest.raises(ValueError):
            inspect(link_window(bad))

    run = RUN._replace(ranks=RUN.ranks + (RankWindow(1, "peer", 3, 1, 12, "peer-history"),))
    data = devices.export_devices(encode(source(link_window(35), run=run)), occurrence=run)
    for blob, section in ((data, "payload"), (devices.scope_devices(data, ranks=(1,)), "omissions")):
        doc = json.loads(blob)
        doc[section][0]["link"] = 36
        with pytest.raises(ValueError):
            devices.read_devices(encode(doc), selected=run)
        with pytest.raises(ValueError):
            devices.scope_devices(encode(doc), ranks=(1,))


def test_independent_action_clocks_do_not_require_a_session_wide_time_base():
    run = RUN._replace(ranks=RUN.ranks + (RankWindow(1, "peer", 3, 1, 12, "peer-history"),))
    one = kernel(clock=0)
    two = kernel(2, clock=1, rank=1, duration="4000000")
    for order in ((one, two), (two, one)):
        data = devices.export_devices(encode(source(*order, run=run)), occurrence=run)
        for ranks in ((0,), (1,), (0, 1)):
            narrow = devices.scope_devices(data, ranks=ranks)
            doc = devices.read_devices(narrow, selected=run)
            for row in doc["payload"]:
                metric = row["result"]["dram_bandwidth"]
                assert metric["reason"] is None
                assert metric["value"] == (3_000_000_000 if row["action"] == 1 else 1_500_000_000)
            assert all(row["reasons"] == {"dram_bandwidth": None} for row in doc["omissions"])
    for blocked in ("paused", "unreliable", "conflict"):
        a, b = inspect(one, kernel(2, clock=1, state=blocked))
        assert a["result"]["dram_bandwidth"]["reason"] == "unknown_clock"
        assert b["result"]["dram_bandwidth"]["reason"] == blocked
    assert inspect(one, kernel(2, clock=1, state="read_error"))[0]["result"]["dram_bandwidth"]["value"] == 3e9


@pytest.mark.parametrize("state", ["paused", "conflict", "unreliable", "missing", "blank", "read_error"])
def test_only_a_positive_interruption_can_invalidate_an_overlapping_counter(state):
    gap = dcgm(start_ns="500000000", end_ns="700000000")
    gap["data"]["fields"] = [sample(1009, "B/s", None, state)]
    interrupted = state in ("paused", "conflict", "unreliable")
    for order in ((gap, dcgm()), (dcgm(), gap)):
        actual = inspect(*order)
        paused, measured = sorted(actual, key=lambda row: -int(row["start_ns"]))
        assert paused["result"]["pcie_tx"]["reason"] == state
        assert measured["result"]["pcie_tx"] == {
            "unit": "B/s", "value": None if interrupted else 120, "reason": "conflict" if interrupted else None}
        assert measured["result"]["pcie_rx"]["value"] == 80
        assert measured["result"]["sm_active"]["value"] == 62.5
    for window in (dcgm(end_ns="500000000"), dcgm(start_ns="700000000"), dcgm(device="0" * 24)):
        assert inspect(window, gap)[0]["result"]["pcie_tx"]["value"] == 120
    unknown = inspect(dcgm(clock=1), gap)[0]["result"]
    assert unknown["pcie_tx"]["reason"] == ("unknown_clock" if interrupted else None)
    assert unknown["pcie_rx"]["value"] == 80


def test_a_derived_conflict_cannot_spread_after_removing_the_original_observers():
    run = RUN._replace(ranks=RUN.ranks + tuple(RankWindow(i, f"launch-{i}", 3, 1, 12, f"history-{i}")
                                               for i in (1, 2)))
    gap = link_window(18, rank=1, start_ns="1", end_ns="3")
    gap["data"]["fields"] = [sample(1011, "B/s", None, "paused")]
    interrupted = link_window(18, rank=2, start_ns="2", end_ns="5")
    unaffected = link_window(18, start_ns="4", end_ns="6")
    for order in ((gap, interrupted, unaffected), (unaffected, interrupted, gap)):
        data = devices.export_devices(encode(source(*order, link_window(17), dcgm(), run=run)), occurrence=run)
        initial = devices.read_devices(data, selected=run)
        reads = {w["rank"]: w for w in initial["payload"] if w["link"] == 18}
        assert reads[2]["result"]["nvlink_tx"]["reason"] == "conflict"
        assert reads[2]["result"]["nvlink_rx"]["value"] == 10
        assert reads[0]["result"]["nvlink_tx"]["value"] == 40
        for w in initial["payload"]:
            if w["link"] != 18:
                assert w["result"]["nvlink_tx"]["reason"] is None
        for pair in ((0, 1), (0, 2), (1, 2)):
            narrowed = devices.scope_devices(data, ranks=pair)
            for rank in pair:
                blob = devices.scope_devices(narrowed, ranks=(rank,))
                actual = devices.read_devices(blob, selected=run)
                assert actual["payload"] == [r for r in initial["payload"] if r["rank"] == rank]
                for row in actual["omissions"]:
                    if row["link"] == 18:
                        assert row["field_states"]["nvlink_tx"] == ("paused" if row["rank"] == 1 else None)
                        assert row["reasons"] == {k: m["reason"] for k, m in reads[row["rank"]]["result"].items()}
        altered = json.loads(devices.scope_devices(data, ranks=(0, 2)))
        omitted, = altered["omissions"]
        for bad in (None, "missing", 40, "/private"):
            omitted["field_states"]["nvlink_tx"] = bad
            with pytest.raises(ValueError):
                devices.scope_devices(encode(altered), ranks=(2,))


def test_confirmed_field_conflicts_take_precedence_over_incomparable_clocks_in_both_orders():
    tx = dcgm(start_ns="1", end_ns="4")
    tx["data"]["fields"] = [sample(1009, "B/s", None, "conflict")]
    other_clock = dcgm(clock=2)
    other_clock["data"]["fields"] = [sample(1009, "B/s", None, "paused"),
                                     sample(1004, "ratio", None, "unreliable")]
    for order in ((tx, other_clock), (other_clock, tx)):
        data = devices.export_devices(encode(source(dcgm(), *order)), occurrence=RUN)
        measured = json.loads(data)["payload"][0]["result"]
        assert measured["pcie_tx"]["reason"] == "conflict"
        assert measured["tensor_active"]["reason"] == "unknown_clock"
        assert measured["pcie_rx"]["value"] == 80
        assert measured["sm_active"]["value"] == 62.5
        for field in ("pcie_tx", "tensor_active"):
            forged = json.loads(data)
            forged["payload"][0]["result"][field].update(value=1, reason=None)
            with pytest.raises(ValueError):
                devices.read_devices(encode(forged), selected=RUN)
