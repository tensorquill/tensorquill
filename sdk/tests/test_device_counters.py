"""Device-wide counters at the worker boundary and process-specific allocator readings."""

import pytest
import torch
from test_system import CUDA0, GIB, _next_nvml, _settle, _stats
from test_system import activity as activity, cuda as cuda, nvml as nvml

from tensorquill.system import CudaMemory


@pytest.mark.parametrize("backend, split, expected", [
    ("native", GIB, {"allocator_backend": "native", "inactive_split_bytes": GIB}),
    ("native", 0, {"allocator_backend": "native", "inactive_split_bytes": 0}),
    ("native", None, {"allocator_backend": "native"}),
    ("native", True, {"allocator_backend": "native"}),
    ("native", -1, {"allocator_backend": "native"}),
    ("cudaMallocAsync", 0, {"allocator_backend": "cudaMallocAsync"}),
    ("private", 0, {}),
    (RuntimeError("private"), 0, {}),
])
def test_only_native_split_bytes_join_the_allocator_snapshot(cuda, monkeypatch, backend, split, expected):
    def allocator():
        if isinstance(backend, Exception):
            raise backend
        return backend

    monkeypatch.setattr(torch.cuda, "get_allocator_backend", allocator)
    memory = CudaMemory(CUDA0)
    cuda["stats"] = _stats(reserved=4 * GIB, retries=6, ooms=1)
    if split is not None:
        cuda["stats"]["inactive_split_bytes"] = {"all": {"current": split}}
    assert memory.read() == {
        "device": 0, "allocated": 2 * GIB, "reserved": 4 * GIB, "peak_allocated": 4 * GIB,
        "total": 16 * GIB, "alloc_retries": 1, "ooms": 0, **expected,
    }
    assert len(cuda["calls"]) == 2


@pytest.mark.parametrize("backend, split, reserved, expected", [
    ("native", GIB, 4 * GIB, 0.25),
    ("native", 0, GIB, 0.0),
    ("native", None, GIB, None),
    ("native", False, GIB, None),
    ("native", GIB + 1, GIB, None),
    ("native", 0, 0, None),
    ("native", 1, True, None),
    ("cudaMallocAsync", 0, GIB, None),
    (None, 0, GIB, None),
])
def test_inactive_share_requires_supported_split_bytes_and_positive_reserved(backend, split, reserved, expected):
    from tensorquill.device_counters import inactive_split_share

    cuda = {"reserved": reserved, "allocated": GIB}
    if backend is not None:
        cuda["allocator_backend"] = backend
    if split is not None:
        cuda["inactive_split_bytes"] = split
    assert inactive_split_share(cuda) == expected


def test_denied_utilization_leaves_energy_and_other_fields_live(activity, nvml, caplog):
    import warnings

    start, clock = activity
    nvml.fail["activity"] = nvml.NVMLError(4)
    nvml.fail["memory_clock"] = nvml.NVMLError(3)
    nvml.fields[269].nvmlReturn = 4
    nvml.fields[270].valueType = 0
    nvml.fields[271].fieldId = 251
    nvml.fields[74].value.ullVal = 0
    nvml.xid = [79]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reader = start()
        _settle(reader)
        clock[0] += 1
        first = _next_nvml(reader)
        assert first["xid"] == [79] and first["throttle"] == ["sw_power_cap"]
        assert first["power_w"] == 250 and first["power_limit_w"] == 400 and first["sm_clock_mhz"] == 1410
        assert first["activity"]["unavailable"] == {"gpu_busy_pct": "denied", "memory_activity_pct": "denied"}
        detail = first["activity"]["counters"]
        assert detail["energy_mj"] == nvml.energy and "memory_clock_mhz" not in detail
        assert detail["throttle_ns"] == {"sw_power_cap": 0, "sync_boost": 0}
        assert detail["unavailable"] == {
            "memory_clock_mhz": "unsupported", "throttle_ns.sw_thermal": "denied",
            "throttle_ns.hw_thermal": "driver_error", "throttle_ns.hw_power_brake": "driver_error",
        }
        _settle(reader)
        clock[0] += 1
        second = _next_nvml(reader)
        assert second["xid"] == [] and second["ecc_corrected"] == 7
        assert "gpu_busy_pct" not in second["activity"] and "unavailable" not in second["activity"]
        assert second["activity"]["counters"]["poll_id"] == 2
        assert second["activity"]["counters"]["energy_mj"] == nvml.energy
        assert _next_nvml(reader)["activity"]["counters"]["throttle_ns"] == {"sw_power_cap": 0, "sync_boost": 0}
        _settle(reader)
    assert nvml.calls.count("activity") == nvml.calls.count("memory_clock") == 1
    assert nvml.calls.count("energy") == nvml.calls.count("fields") == 3
    for reason in ("unsupported", "denied", "driver_error"):
        assert sum(reason in message for message in caplog.messages) == 1


@pytest.mark.parametrize("where, code", [("temperature", 15), ("activity", 16), ("energy", 9), ("fields", 1)])
def test_a_lost_device_or_reset_invalidates_the_handle_segment(activity, nvml, where, code):
    start, clock = activity
    reader = start()
    _settle(reader)
    nvml.fail[where] = nvml.NVMLError(code)
    clock[0] += 1
    first = _next_nvml(reader)["activity"]["counters"]
    _settle(reader)
    del nvml.fail[where]
    clock[0] += 1
    if where == "temperature":
        changed = _next_nvml(reader)
        assert changed["unavailable"] == {"temperature_c": "driver_error"}
    else:
        with pytest.warns(RuntimeWarning, match="driver_error"):
            changed = _next_nvml(reader)
    transition = changed["activity"]["counters"]
    after = _next_nvml(reader)["activity"]["counters"]
    assert after["lifetime"] > first["lifetime"]
    if where in ("energy", "fields"):
        assert "lifetime" not in transition  # The counters straddle a reset.
    else:
        assert transition["lifetime"] == after["lifetime"]


def test_older_throttle_ids_and_bad_counter_values_are_never_observations(activity, nvml):
    start, clock = activity
    nvml.NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN = 251
    nvml.fields[251] = type(nvml.fields[74])(**vars(nvml.fields[74]))
    nvml.fields[251].fieldId = 251
    nvml.fields[76].timestamp = 0
    nvml.fields[270].value.ullVal = 2**64 - 1
    nvml.energy = True
    reader = start()
    _settle(reader)
    nvml.energy = 0
    clock[0] += 1
    with pytest.warns(RuntimeWarning) as seen:
        first = _next_nvml(reader)["activity"]["counters"]
    assert len(seen) == 2
    assert first["throttle_ns"] == {"sw_power_cap": 111, "hw_power_brake": 555}
    assert "energy_mj" not in first
    assert first["unavailable"] == {
        "energy_mj": "driver_error", "throttle_ns.sw_thermal": "unsupported",
        "throttle_ns.hw_thermal": "driver_error", "throttle_ns.sync_boost": "driver_error",
    }
    second = _next_nvml(reader)["activity"]["counters"]
    assert second["energy_mj"] == 0 and second["poll_id"] == 2


@pytest.mark.parametrize("close_first", [True, False])
def test_stalled_detail_neither_repeats_faults_nor_loses_completed_utilization(
        activity, nvml, monkeypatch, close_first):
    import threading
    from test_system import _closes_within, _exits_within
    from tensorquill import system

    start, clock = activity
    entered = threading.Event()

    def energy(handle):
        entered.set()
        nvml.release.wait()
        return 0

    monkeypatch.setattr(nvml, "nvmlDeviceGetTotalEnergyConsumption", energy)
    nvml.xid = [79]
    reader = start()
    assert entered.wait(5)
    first = reader.write({})["nvml"]
    assert first["xid"] == [79] and first["ecc_uncorrected"] == 0
    assert reader.write({}) is None
    clock[0] += 1
    peer = start()
    assert "activity" not in _next_nvml(peer)
    _settle(peer)
    assert nvml.calls.count("activity") == 1
    if not close_first:
        clock[0] += system.NVML_OPEN_SECONDS
        with pytest.warns(RuntimeWarning, match="timeout"):
            note = reader.write({})["nvml"]
        assert "xid" not in note and "ecc_uncorrected" not in note
        sample = note["activity"]
        assert sample["gpu_busy_pct"] == 52 and sample["observed_at"] == 1100
        assert sample["counters"]["unavailable"]["energy_mj"] == "timeout"
    assert _closes_within(reader, 1)
    nvml.release.set()
    assert _exits_within(reader._thread, 5)
    assert reader.write({}) is None
    assert "fields" not in nvml.calls and "memory_clock" not in nvml.calls
    if not close_first:
        assert "energy_mj" not in sample["counters"]


def test_successive_real_polls_survive_skipped_asks_and_keep_distinct_times(activity, nvml, monkeypatch):
    from tensorquill.device_counters import counter_intervals
    from tensorquill.flight import record_to_row, row_to_record

    start, clock = activity
    get_values = nvml.nvmlDeviceGetFieldValues

    def fields(handle, ids):
        clock[0] += 0.125
        return get_values(handle, ids)

    monkeypatch.setattr(nvml, "nvmlDeviceGetFieldValues", fields)
    reader = start()
    first = _next_nvml(reader)
    _settle(reader)
    nvml.energy += 1500
    nvml.fields[74].value.ullVal += 2_000_000
    nvml.fields[74].timestamp += 1_125_000
    clock[0] += 1
    skipped = _next_nvml(reader)
    second = _next_nvml(reader)
    _settle(reader)
    assert "activity" not in skipped
    assert first["activity"]["observed_at"] == 1100
    assert first["activity"]["counters"]["observed_at"] == 1100.125
    assert second["activity"]["sample_id"] == 3 and second["activity"]["counters"]["poll_id"] == 2
    records = []
    for step, reading in enumerate((first, skipped, second)):
        record = {"run_id": "train", "rank": 0, "attempt": 1, "step": step, "system": {"nvml": reading}}
        records.append(row_to_record(record_to_row(record)))
    interval, = counter_intervals(records)
    assert (interval.start, interval.end) == (1100.125, 1101.25)
    assert interval.energy_j == 1.5 and interval.throttle_ms == {"sw_power_cap": 2.0}


def test_unavailable_optional_binding_does_not_repeat_or_stop_the_pair(activity, nvml, monkeypatch):
    start, clock = activity
    monkeypatch.delattr(type(nvml), "nvmlDeviceGetFieldValues")
    monkeypatch.delattr(type(nvml), "nvmlDeviceGetTotalEnergyConsumption")
    monkeypatch.delattr(type(nvml), "NVML_CLOCK_MEM")
    reader = start()
    _settle(reader)
    clock[0] += 1
    with pytest.warns(RuntimeWarning, match="unsupported") as seen:
        first = _next_nvml(reader)["activity"]
    assert len(seen) == 1 and first["gpu_busy_pct"] == 52
    assert first["counters"]["unavailable"] == dict.fromkeys((
        "energy_mj", "memory_clock_mhz", "throttle_ns.sw_power_cap", "throttle_ns.sync_boost",
        "throttle_ns.sw_thermal", "throttle_ns.hw_thermal", "throttle_ns.hw_power_brake"), "unsupported")
    second = _next_nvml(reader)["activity"]
    assert "counters" not in second and second["gpu_busy_pct"] == 52


def test_invalid_clock_or_field_status_does_not_create_a_measurement(activity, nvml, monkeypatch):
    start, _ = activity
    get_clock = nvml.nvmlDeviceGetClockInfo

    def invalid(handle, clock):
        return 2**32 - 1 if clock == nvml.NVML_CLOCK_MEM else get_clock(handle, clock)

    monkeypatch.setattr(nvml, "nvmlDeviceGetClockInfo", invalid)
    nvml.fields[74].nvmlReturn = False
    nvml.fields[76].timestamp = 2**63
    with pytest.warns(RuntimeWarning, match="driver_error"):
        sample = _next_nvml(start())
    assert sample["sm_clock_mhz"] == 1410
    details = sample["activity"]["counters"]
    assert details["unavailable"] == {
        "memory_clock_mhz": "driver_error", "throttle_ns.sw_power_cap": "driver_error",
        "throttle_ns.sync_boost": "driver_error",
    }
    assert "memory_clock_mhz" not in details
    assert details["throttle_ns"] == {"sw_thermal": 333, "hw_thermal": 444, "hw_power_brake": 555}


def test_driver_retries_each_detail_independently_and_quits_after_two_failures(activity, nvml, caplog):
    import warnings

    start, clock = activity
    observed = []
    get = nvml.nvmlDeviceGetFieldValues

    def requested(handle, ids):
        observed.append(tuple(ids))
        return get(handle, ids)

    nvml.nvmlDeviceGetFieldValues = requested
    nvml.fields[76].nvmlReturn = 999
    nvml.fields[270].nvmlReturn = 4
    nvml.fail["energy"] = nvml.NVMLError(999)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reader = start()
        results = []
        for index in range(5):
            _settle(reader)
            if index == 0:
                nvml.fail.clear()
            if index == 1:
                nvml.fail["energy"] = nvml.NVMLError(999)
            if index < 4:
                clock[0] += 1
            results.append(_next_nvml(reader)["activity"]["counters"])
        _settle(reader)
    assert [item.get("energy_mj") for item in results] == [None, nvml.energy, None, None, None]
    assert nvml.calls.count("energy") == 4
    assert all(item["memory_clock_mhz"] == 1215 for item in results)
    assert all(item["throttle_ns"] == {"sw_power_cap": 111, "sw_thermal": 333, "hw_power_brake": 555}
               for item in results)
    assert observed == [(74, 76, 269, 270, 271), (74, 76, 269, 271)] + [(74, 269, 271)] * 3
    assert sum("driver_error" in message for message in caplog.messages) == 1


def test_completion_during_the_timeout_check_does_not_change_its_snapshot(activity, nvml, monkeypatch):
    import threading
    from tensorquill import system

    start, clock = activity
    entered = threading.Event()
    writer = threading.current_thread()

    def energy(handle):
        entered.set()
        nvml.release.wait()
        return 42

    def monotonic():
        if threading.current_thread() is writer and clock[0] > 110 and not nvml.release.is_set():
            nvml.release.set()
            _settle(reader)
        return clock[0]

    monkeypatch.setattr(nvml, "nvmlDeviceGetTotalEnergyConsumption", energy)
    monkeypatch.setattr(system.time, "monotonic", monotonic)
    reader = start()
    assert entered.wait(5)
    assert reader.write({})["nvml"]["xid"] == []
    clock[0] += system.NVML_OPEN_SECONDS + 1
    with pytest.warns(RuntimeWarning, match="timeout"):
        note = reader.write({})["nvml"]
    assert note["activity"]["gpu_busy_pct"] == 52
    assert note["activity"]["counters"]["unavailable"] == {"energy_mj": "timeout"}
    assert "energy_mj" not in note["activity"]["counters"]
    assert reader.write({}) is None


def test_stalled_unlock_preserves_completed_values_and_warns_for_timeout(activity, nvml, monkeypatch):
    import fcntl
    import threading
    from tensorquill import system

    start, clock = activity
    entered = threading.Event()
    flock = fcntl.flock

    def delayed(fd, operation):
        if operation == fcntl.LOCK_UN:
            entered.set()
            nvml.release.wait()
        return flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", delayed)
    reader = start()
    assert entered.wait(5)
    clock[0] += system.NVML_OPEN_SECONDS + 1
    try:
        with pytest.warns(RuntimeWarning, match="timeout") as seen:
            note = reader.write({})["nvml"]
        assert len(seen) == 1
        assert "NVML is off" in note["unavailable"]
        assert note["activity"]["counters"]["energy_mj"] == nvml.energy
        assert note["activity"]["counters"]["observed_at"] == 1100
    finally:
        nvml.release.set()


def test_disabled_rates_do_not_resume_on_a_later_worker_timeout(activity, nvml):
    from tensorquill import system

    start, clock = activity
    nvml.fail["activity"] = nvml.NVMLError(4)
    reader = start()
    _settle(reader)
    nvml.hang.add("temperature")
    with pytest.warns(RuntimeWarning, match="denied"):
        denied = reader.write({})["nvml"]["activity"]
    assert denied["unavailable"] == {"gpu_busy_pct": "denied", "memory_activity_pct": "denied"}
    assert denied["counters"]["energy_mj"] == nvml.energy
    clock[0] += system.NVML_SLOW_SECONDS + 1
    with pytest.warns(RuntimeWarning, match="timeout"):
        stopped = reader.write({})["nvml"]
    assert "NVML is off" in stopped["unavailable"]
    assert stopped["activity"]["device"] == denied["device"]
    assert "1234-abcd" not in str(stopped)
    assert "unavailable" not in stopped["activity"]
    assert stopped["activity"]["counters"] == {"version": 1, "unavailable": dict.fromkeys((
        "energy_mj", "memory_clock_mhz", "throttle_ns.sw_power_cap", "throttle_ns.sync_boost",
        "throttle_ns.sw_thermal", "throttle_ns.hw_thermal", "throttle_ns.hw_power_brake"), "timeout")}
    assert nvml.calls.count("activity") == 1 and reader.write({}) is None


@pytest.mark.parametrize("blocked", ["activity", "temperature"])
def test_a_late_refusal_cannot_change_the_outstanding_fields_at_timeout(activity, nvml, monkeypatch, blocked):
    import threading
    from tensorquill import system

    start, clock = activity
    writer = threading.current_thread()
    nvml.hang.add(blocked)
    nvml.fail["activity"] = nvml.NVMLError(4)
    entered = threading.Event()
    temperature = nvml.nvmlDeviceGetTemperature

    def read_temperature(handle, sensor):
        entered.set()
        return temperature(handle, sensor)

    def monotonic():
        if threading.current_thread() is writer and clock[0] > 110 and not nvml.release.is_set():
            nvml.release.set()
            _settle(reader)
        return clock[0]

    monkeypatch.setattr(nvml, "nvmlDeviceGetTemperature", read_temperature)
    monkeypatch.setattr(system.time, "monotonic", monotonic)
    reader = start()
    assert (entered if blocked == "temperature" else nvml.entered).wait(5)
    if blocked == "activity":
        assert reader.write({})["nvml"]["temperature_c"] == 71
    clock[0] += system.NVML_OPEN_SECONDS + 1
    with pytest.warns(RuntimeWarning, match="timeout") as seen:
        note = reader.write({})["nvml"]
    assert len(seen) == 1 and "temperature_c" not in note
    if blocked == "temperature":
        assert "device" not in note["activity"]
    assert note["activity"]["unavailable"] == {"gpu_busy_pct": "timeout", "memory_activity_pct": "timeout"}
    assert "counters" not in note["activity"]
    assert reader.write({}) is None
