"""Energy and throttle duration come from matching counter lifetimes, never from flags."""

import pytest

from tensorquill import device_counters as counters


def row(number, *, rank=0, device="a" * 24, attempt=1, at=None, energy=None):
    at = 100 + number if at is None else at
    return {
        "run_id": "train", "rank": rank, "attempt": attempt, "step": number * 15,
        "system": {"nvml": {"throttle": ["hw_power_brake"], "activity": {
            "version": 1, "source": "nvml", "device": device, "scope": "shared",
            "sample_id": number * 3, "observed_at": at, "clock": "unix_seconds", "window": None,
            "counters": {
                "version": 1, "poll_id": number, "lifetime": 1, "observed_at": at,
                "energy_mj": 2**55 + 1_500 * number if energy is None else energy,
                "throttle_ns": {"sw_power_cap": 2**55 + 2_000_000 * number, "hw_thermal": 0},
                "throttle_at_us": {"sw_power_cap": at * 1_000_000, "hw_thermal": at * 1_000_000},
            },
        }}},
    }


def details(record):
    return record["system"]["nvml"]["activity"]["counters"]


def test_delta_uses_integer_counters_per_reason_and_observation_time():
    first, second = row(1), row(2)
    assert not list(counters.counter_intervals([first]))
    interval, = counters.counter_intervals([first, second])
    assert (interval.start, interval.end, interval.rank, interval.attempt, interval.device) == (
        101, 102, 0, 1, "a" * 24)
    assert interval.energy_j == 1.5
    assert interval.throttle_ms == {"sw_power_cap": 2.0, "hw_thermal": 0.0}
    assert counters.throttle_milliseconds(7, 2007, unit="us") == 2.0
    assert counters.throttle_milliseconds(7, 2007, unit="ms") is None


@pytest.mark.parametrize("change", [
    "driver", "attempt", "device", "run", "observer", "time", "gap", "stale", "missing",
    "unknown_version", "unknown_counters", "missing_lifetime", "repeated_id", "unsupported_source",
])
def test_a_new_segment_cannot_borrow_its_predecessors_totals(change):
    first, second = row(1), row(2)
    sample = second["system"]["nvml"]["activity"]
    if change == "driver":
        details(second)["lifetime"] = 2
    elif change == "attempt":
        second["attempt"] = 2
    elif change == "device":
        sample["device"] = "b" * 24
    elif change == "run":
        second["run_id"] = "other"
    elif change == "observer":
        second["rank"] = 1
    elif change == "time":
        details(second)["observed_at"] = 100
    elif change == "gap":
        details(second)["poll_id"] = 3
    elif change == "stale":
        details(second)["observed_at"] = 103.001
    elif change == "missing":
        del sample["counters"]
    elif change == "unknown_version":
        sample["version"] = 2
    elif change == "unknown_counters":
        details(second)["version"] = 2
    elif change == "missing_lifetime":
        del details(second)["lifetime"]
    elif change == "repeated_id":
        sample["sample_id"] = 3
    elif change == "unsupported_source":
        sample["source"] = "unknown"
    assert not list(counters.counter_intervals([first, second]))


def test_shared_device_sticks_to_one_rank_through_overlap_and_rebaselines_after_handover():
    first, second = row(1), row(2)
    records = [
        first, row(1, rank=1), row(90) | {"seq": 0}, {"step": 23},
        row(2, rank=1, at=101.5), first, second, second,
        row(3, rank=1, at=104), row(4, rank=1, at=105), row(5, rank=1, at=106),
    ]
    result = list(counters.counter_intervals(records))
    assert [(v.rank, v.start, v.end, v.energy_j) for v in result] == [
        (0, 101, 102, 1.5), (1, 105, 106, 1.5),
    ]


def test_replaying_a_segment_or_conflicting_with_a_sample_never_adds_energy():
    a, b, c = row(1), row(2), row(3)
    assert [v.energy_j for v in counters.counter_intervals([a, b, c, a, b, c])] == [1.5, 1.5]
    conflict, = counters.counter_intervals([a, row(1, energy=1), b])
    assert conflict.energy_j is None and conflict.throttle_ms["sw_power_cap"] == 2
    assert not list(counters.counter_intervals([a, row(2, at=100), b]))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("metric", ["energy", "reason", "stamp", "lifetime"])
def test_an_endpoint_conflict_withholds_only_ambiguous_deltas_on_both_edges(metric, reverse):
    first, second, conflict, last = row(1), row(2), row(2), row(3)
    d = details(conflict)
    if metric == "energy":
        d["energy_mj"] += 75
    if metric == "reason":
        d["throttle_ns"]["sw_power_cap"] += 100
    if metric == "stamp":
        d["throttle_at_us"]["sw_power_cap"] -= 1
    if metric == "lifetime":
        d["lifetime"] += 1
    pair = (conflict, second) if reverse else (second, conflict)
    intervals = list(counters.counter_intervals(iter([first, pair[0], row(2, rank=1), pair[1], last])))
    if metric == "lifetime":
        assert intervals == []
    else:
        assert len(intervals) == 2
        for interval in intervals:
            assert interval.energy_j == (None if metric == "energy" else 1.5)
            assert interval.throttle_ms == ({"sw_power_cap": 2, "hw_thermal": 0} if metric == "energy"
                                            else {"hw_thermal": 0})


def test_restarted_rank_can_establish_a_new_baseline():
    first = row(1)
    restart = row(1, at=102, attempt=2) | {"step": 30}
    following = row(2, at=104, attempt=2) | {"step": 45}
    interval, = counters.counter_intervals([first, restart, following])
    assert interval.attempt == 2 and interval.energy_j == 1.5


@pytest.mark.parametrize(("attempt", "time"), [(2, 102), (2, 90), (5, 101)])
def test_a_resolved_attempt_can_start_with_an_earlier_id_or_time(attempt, time):
    first = row(1, attempt=4)
    restart = row(1, at=time, attempt=attempt) | {"step": 30}
    following = row(2, at=time + 2, attempt=attempt) | {"step": 45}
    interval, = counters.counter_intervals([first, restart, following])
    assert interval.attempt == attempt and interval.energy_j == 1.5


@pytest.mark.parametrize("missing", ["absent", "decrease", "noninteger", "unsupported"])
def test_bad_energy_breaks_only_that_delta_and_supported_zero_survives(missing):
    first, second, third = row(1, energy=1500), row(2, energy=1499), row(3, energy=1499)
    broken = details(second)
    if missing == "absent":
        del broken["energy_mj"]
    elif missing == "noninteger":
        broken["energy_mj"] = True
    elif missing == "unsupported":
        broken["energy_mj"] = 1500
        broken["unavailable"] = {"energy_mj": "denied"}
    results = list(counters.counter_intervals([first, second, third]))
    assert [result.energy_j for result in results] == [None, 0 if missing == "decrease" else None]
    assert all(result.throttle_ms["sw_power_cap"] == 2 for result in results)


@pytest.mark.parametrize("change", ["missing", "reset", "stale", "backward", "unavailable", "bad", "unknown"])
def test_a_bad_reason_does_not_cancel_energy_or_an_independent_reason(change):
    first, second = row(1), row(2)
    d = details(second)
    if change == "missing":
        del d["throttle_ns"]["sw_power_cap"]
    elif change == "reset":
        d["throttle_ns"]["sw_power_cap"] = 0
    elif change == "stale":
        d["throttle_at_us"]["sw_power_cap"] = 1
    elif change == "backward":
        d["throttle_at_us"]["sw_power_cap"] = 101_000_000
    elif change == "unavailable":
        d["unavailable"] = {"throttle_ns.sw_power_cap": "denied"}
    elif change == "bad":
        d["throttle_at_us"]["sw_power_cap"] = None
    elif change == "unknown":
        for sample in first, second:
            detail = details(sample)
            for key in ("throttle_ns", "throttle_at_us"):
                detail[key]["private"] = detail[key].pop("sw_power_cap")
    interval, = counters.counter_intervals([first, second])
    assert interval.energy_j == 1.5
    assert interval.throttle_ms == {"hw_thermal": 0.0}


def test_snapshots_and_missing_fields_do_not_create_zero_durations():
    first, second = row(1), row(2)
    del details(second)["throttle_ns"]
    del details(second)["energy_mj"]
    assert not list(counters.counter_intervals([first, second]))


def test_secondary_refusal_does_not_erase_the_active_observers_baseline():
    refused = row(1, rank=1, at=101.5)
    del refused["system"]["nvml"]["activity"]["counters"]
    interval, = counters.counter_intervals([row(1), refused, row(2)])
    assert interval.rank == 0 and interval.energy_j == 1.5


def test_unverified_device_and_inconsistent_sample_order_cannot_form_an_interval():
    assert not list(counters.counter_intervals([row(1, device="GPU-private"), row(2, device="GPU-private")]))
    bad = row(2)
    details(bad)["poll_id"] = 1
    later = row(3)
    details(later)["poll_id"] = 2
    assert not list(counters.counter_intervals([row(1), bad, later]))


@pytest.mark.parametrize(("key", "invalid"), [
    pytest.param("observed_at", 10**400, id="unrepresentable"), ("observed_at", float("inf")),
    ("rank", 100_000), ("attempt", 2**63), ("sample_id", 2**63),
    ("poll_id", 2**63), ("lifetime", 2**63),
])
def test_unusable_clocks_and_identities_are_rejected_before_subtraction(key, invalid):
    first, second = row(1), row(2)
    details(first)["observed_at"] = 101.0
    for record in first, second:
        if key in ("rank", "attempt"):
            record[key] = invalid
        elif key == "sample_id":
            record["system"]["nvml"]["activity"][key] = invalid + record["step"]
        elif key == "observed_at":
            details(second)[key] = invalid
        elif key == "poll_id":
            details(record)[key] += invalid
        else:
            details(record)[key] = invalid
    assert not list(counters.counter_intervals([first, second]))
    assert len(list(counters.counter_intervals([row(1, rank=99_999), row(2, rank=99_999)]))) == 1


def test_oversized_field_timestamps_leave_energy_intact():
    first, second = row(1), row(2)
    for sample in first, second:
        details(sample)["throttle_at_us"]["sw_power_cap"] += 10**400
    interval, = counters.counter_intervals([first, second])
    assert interval.energy_j == 1.5 and interval.throttle_ms == {"hw_thermal": 0.0}


def test_exact_replay_keeps_the_next_edge_but_changed_times_cannot_reuse_poll_ids():
    a, b, c = row(1), row(2), row(3)
    expected = list(counters.counter_intervals([a, b, c]))
    assert list(counters.counter_intervals([a, b, row(1), row(2), c])) == expected
    assert list(counters.counter_intervals([a, b, row(1, at=106), row(2, at=107)])) == expected[:1]
    first_new = row(1, at=106)
    second_new = row(2, at=107)
    first_new["system"]["nvml"]["activity"]["sample_id"] = 15
    second_new["system"]["nvml"]["activity"]["sample_id"] = 18
    assert list(counters.counter_intervals([a, b, first_new, second_new])) == expected[:1]


def test_returning_rank_cannot_replay_older_ids_or_an_earlier_attempt():
    values = [row(1, attempt=3), row(1, attempt=2, at=102) | {"step": 30},
              row(2, attempt=2, at=103) | {"step": 45}, row(1, rank=1, at=106), row(2, rank=1, at=107)]
    replays = [row(1, attempt=2, at=110), row(2, attempt=2, at=111),
               row(1, attempt=3, at=115), row(2, attempt=3, at=116)]
    intervals = list(counters.counter_intervals(values + replays))
    assert [(item.rank, item.energy_j) for item in intervals] == [(0, 1.5), (1, 1.5)]


def test_an_active_observer_keeps_priority_when_a_counter_poll_is_missing():
    missing = row(2)
    del missing["system"]["nvml"]["activity"]["counters"]
    peers = [row(2, rank=1), row(3, rank=1)]
    assert not list(counters.counter_intervals([row(1), missing, peers[0], row(3), peers[1]]))
    records = [row(1), missing, *peers, row(4, rank=1), row(5, rank=1), row(6, rank=1)]
    interval, = counters.counter_intervals(records)
    assert (interval.rank, interval.start, interval.end) == (1, 105, 106)


def test_an_invalid_peer_cannot_clear_observer_identity_or_poison_later_readings():
    first, second, third = row(1), row(2), row(3)
    invalid = row(1, rank=1, device="b" * 24, at=102.5)
    del invalid["system"]["nvml"]["activity"]["counters"]
    assert list(counters.counter_intervals([first, second, invalid, first, second, third])) == list(
        counters.counter_intervals([first, second, third]))
    assert list(counters.counter_intervals([first, second, invalid, row(1, at=106), row(2, at=107)])) == list(
        counters.counter_intervals([first, second]))


def test_an_exact_segment_before_a_device_swap_cannot_be_counted_again():
    a, b = row(1), row(2)
    c, d = row(3, device="b" * 24, at=105), row(4, device="b" * 24, at=106)
    intervals = list(counters.counter_intervals([a, b, c, d, a, b]))
    assert [(item.device, item.energy_j) for item in intervals] == [("a" * 24, 1.5), ("b" * 24, 1.5)]


@pytest.mark.parametrize("run", ["r" * 172, "é" * 90, "a/b"], ids=["length", "bytes", "invalid"])
def test_invalid_run_names_cannot_establish_counter_scope(run):
    assert not list(counters.counter_intervals([row(1) | {"run_id": run}, row(2) | {"run_id": run}]))


@pytest.mark.parametrize("missing", ["lifetime", "poll_id", "observed_at", "unavailable", "unknown_version"])
def test_incomplete_counters_hold_priority_through_the_second_missed_poll(missing):
    incomplete = row(2)
    if missing == "unavailable":
        incomplete["system"]["nvml"]["activity"]["counters"] = {
            "version": 1, "unavailable": {"energy_mj": "timeout"},
        }
    elif missing == "unknown_version":
        details(incomplete)["version"] = 2
    else:
        del details(incomplete)[missing]
    history = [row(1), incomplete, row(4, rank=1), row(5, rank=1), row(6, rank=1)]
    interval, = counters.counter_intervals(history)
    assert (interval.rank, interval.start, interval.end) == (1, 105, 106)
    first, = counters.counter_intervals([row(1), incomplete, row(3), row(4)])
    assert (first.start, first.end) == (103, 104)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("missing", ["lifetime", "poll_id", "timeout"])
def test_incomplete_copy_disputes_both_adjacent_intervals_in_either_order(missing, reverse):
    valid, partial = row(2), row(2, energy=1)
    if missing == "timeout":
        partial["system"]["nvml"]["activity"]["counters"] = {"version": 1, "unavailable": {"energy_mj": "timeout"}}
    else:
        del details(partial)[missing]
    pair = [partial, valid] if reverse else [valid, partial]
    interval, = counters.counter_intervals([row(1), *pair, row(3), row(4)])
    assert (interval.start, interval.end, interval.energy_j) == (103, 104, 1.5)


@pytest.mark.parametrize("missing_first", [True, False])
def test_an_incomplete_first_endpoint_cannot_supply_a_baseline(missing_first):
    valid, partial = row(1), row(1)
    del details(partial)["lifetime"]
    pair = [partial, valid] if missing_first else [valid, partial]
    result, = counters.counter_intervals([*pair, row(2), row(3)])
    assert (result.start, result.end) == (102, 103)


@pytest.mark.parametrize("advance_sample", [False, True])
def test_ignored_peer_ids_cannot_replay_after_the_lease_expires(advance_sample):
    records = [row(1), row(1, rank=1), row(2), row(2, rank=1)]
    peer_replays = [row(1, rank=1, at=105), row(2, rank=1, at=106)]
    if advance_sample:
        for peer in peer_replays:
            peer["system"]["nvml"]["activity"]["sample_id"] += 2
    fresh = [row(3, rank=1, at=107), row(4, rank=1, at=108)]
    result = counters.counter_intervals([*records, *peer_replays, *fresh])
    assert [(v.rank, v.start, v.end, v.energy_j) for v in result] == [
        (0, 101, 102, 1.5), (1, 107, 108, 1.5)]


def test_a_device_swap_preserves_order_and_allows_a_fresh_return():
    observations = [row(1), row(2), row(3, device="b" * 24),
                    row(1, at=105), row(2, at=106), row(4, at=107), row(5, at=108)]
    result = counters.counter_intervals(observations)
    assert [(v.start, v.end, v.energy_j) for v in result] == [(101, 102, 1.5), (107, 108, 1.5)]


@pytest.mark.parametrize("reverse", [False, True])
def test_conflicting_device_identity_at_an_endpoint_has_no_valid_delta(reverse):
    valid, other = row(2), row(2, device="b" * 24)
    pair = [other, valid] if reverse else [valid, other]
    assert not list(counters.counter_intervals([row(1), *pair, row(3)]))


def test_attachment_steps_do_not_sort_observations_within_an_attempt():
    first, second = row(1) | {"step": 30}, row(2) | {"step": 15}
    result, = counters.counter_intervals([first, second])
    assert (result.start, result.end, result.energy_j) == (101, 102, 1.5)


def test_missing_and_valid_copies_disagree_even_when_the_pair_finished_earlier():
    valid, missing = row(2), row(2)
    details(valid)["observed_at"] += 0.125
    missing["system"]["nvml"]["activity"]["counters"] = {"version": 1, "unavailable": {"energy_mj": "timeout"}}
    for pair in ((valid, missing), (missing, valid)):
        assert not list(counters.counter_intervals([row(1), *pair, row(3)]))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fresh", [False, True])
def test_an_ignored_observers_complete_copy_establishes_its_poll_id(reverse, fresh):
    partial, full = row(1, rank=1), row(1, rank=1)
    del details(partial)["poll_id"]
    copies = (full, partial) if reverse else (partial, full)
    first = row(2 if fresh else 1, rank=1, at=105)
    first["system"]["nvml"]["activity"]["sample_id"] = 4
    following = row(3 if fresh else 2, rank=1, at=106)
    history = [row(1), *copies, row(2), first, following]
    intervals = [(item.rank, item.energy_j) for item in counters.counter_intervals(history)]
    assert intervals == ([(0, 1.5), (1, 1.5)] if fresh else [(0, 1.5)])


def test_an_ignored_repeated_poll_still_establishes_the_higher_sample_id():
    repeated = row(2, rank=1)
    details(repeated)["poll_id"] = 1
    history = [row(1), row(1, rank=1), row(2), repeated, row(2, rank=1, at=105),
               row(3, rank=1, at=106), row(4, rank=1, at=107)]
    assert [(item.rank, item.start) for item in counters.counter_intervals(history)] == [(0, 101), (1, 106)]


def test_a_stale_attempts_ids_cannot_suppress_the_next_fresh_pair():
    history = [row(8, attempt=3, at=101), row(1, attempt=2, at=102) | {"step": 135},
               row(8, attempt=3, at=103), row(2, attempt=2, at=104) | {"step": 150},
               row(3, attempt=2, at=105) | {"step": 165}]
    interval, = counters.counter_intervals(history)
    assert (interval.attempt, interval.start, interval.energy_j) == (2, 104, 1.5)


@pytest.mark.parametrize("reused", ["sample_id", "poll_id"])
def test_an_older_peer_copy_never_lowers_either_seen_id(reused):
    later = row(3, rank=1, at=105)
    if reused == "sample_id":
        later["system"]["nvml"]["activity"]["sample_id"] = 6
    else:
        details(later)["poll_id"] = 2
    following = row(4, rank=1, at=106)
    details(following)["poll_id"] = details(later)["poll_id"] + 1
    history = [row(1), row(2, rank=1), row(1, rank=1), row(2), later, following]
    assert [(v.rank, v.energy_j) for v in counters.counter_intervals(history)] == [(0, 1.5)]
