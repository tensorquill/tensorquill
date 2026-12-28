"""GPU memory and NVML readings (`system.py`) with CUDA and NVML mocked: available,
unavailable and failing, and never a synchronize or an error raised into training."""

from __future__ import annotations

import sys
import threading
import time
import types

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill import system as system_module
from tensorquill.system import CudaMemory, Nvml, SystemReadings

GIB = 1 << 30
CUDA0 = torch.device("cuda", 0)


def _stats(allocated=2 * GIB, reserved=3 * GIB, peak=4 * GIB, retries=0, ooms=0):
    return {
        "allocated_bytes": {"all": {"current": allocated, "peak": peak}},
        "reserved_bytes": {"all": {"current": reserved}},
        "num_alloc_retries": retries,
        "num_ooms": ooms,
    }


@pytest.fixture
def cuda(monkeypatch):
    """A CUDA device 0 of 16 GiB whose allocator counters the test sets, and a synchronize
    that fails the test if anything calls it."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    state = {"stats": _stats(retries=5, ooms=1), "calls": []}

    def stats(index):
        state["calls"].append(threading.get_ident())
        if isinstance(state["stats"], BaseException):
            raise state["stats"]
        return state["stats"]

    def no_sync(*args, **kwargs):
        raise AssertionError("torch.cuda.synchronize was called")

    monkeypatch.setattr(torch.cuda, "memory_stats_as_nested_dict", stats)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda index: types.SimpleNamespace(total_memory=16 * GIB, uuid="1234-abcd"),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", no_sync)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return state


class FakeNvml(types.ModuleType):
    """The parts of `pynvml` that `system.py` calls."""

    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2
    NVML_VALUE_TYPE_UNSIGNED_LONG_LONG = 3
    NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP = 74
    NVML_FI_DEV_CLOCKS_EVENT_REASON_SYNC_BOOST = 76
    NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN = 269
    NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN = 270
    NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN = 271
    NVML_MEMORY_ERROR_TYPE_CORRECTED = 0
    NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 1
    NVML_VOLATILE_ECC = 0
    nvmlEventTypeXidCriticalError = 8

    class NVMLError(Exception):
        def __init__(self, value):
            super().__init__(f"NVML error {value}")
            self.value = value

    def __init__(self):
        super().__init__("pynvml")
        self.ecc = [0, 7]  # uncorrected, corrected
        self.reasons = 0x4 | 0x1  # power cap and idle
        self.energy = 2**55 + 17
        self.fields = {
            key: types.SimpleNamespace(fieldId=key, nvmlReturn=0, valueType=3, timestamp=1_100_000_000,
                                       value=types.SimpleNamespace(ullVal=value))
            for key, value in zip((74, 76, 269, 270, 271), (111, 0, 333, 444, 555))
        }
        self.xid: list[int] = []
        self.fail: dict[str, BaseException] = {}
        self.uuids: list[str] = []
        self.shutdowns = 0
        self.threads: set[int] = set()
        self.delay = 0.0
        self.hang: set[str] = set()  # calls that block, as on a hung driver, until `release` is set
        self.release = threading.Event()
        self.calls: list[str] = []

    def _call(self, name):
        self.threads.add(threading.get_ident())
        self.calls.append(name)
        if name in self.hang:
            self.release.wait()
        if name in self.fail:
            raise self.fail[name]

    def nvmlInit(self):
        self._call("init")

    def nvmlShutdown(self):
        self._call("shutdown")
        self.shutdowns += 1

    def nvmlDeviceGetHandleByUUID(self, uuid):
        self._call("uuid")
        self.uuids.append(uuid)
        return "handle"

    def nvmlDeviceGetHandleByIndex(self, index):
        return "handle"

    def nvmlDeviceGetTemperature(self, handle, sensor):
        self._call("temperature")
        time.sleep(self.delay)
        return 71

    def nvmlDeviceGetClockInfo(self, handle, clock):
        if clock == self.NVML_CLOCK_MEM:
            self._call("memory_clock")
            return 1215
        self._call("clock")
        return 1410

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        self._call("energy")
        return self.energy

    def nvmlDeviceGetFieldValues(self, handle, ids):
        self._call("fields")
        return [self.fields[key] for key in ids]

    def nvmlDeviceGetPowerUsage(self, handle):
        self._call("power")
        return 250_000

    def nvmlDeviceGetEnforcedPowerLimit(self, handle):
        return 400_000

    def nvmlDeviceGetTotalEccErrors(self, handle, kind, counter):
        self._call("ecc")
        return self.ecc[0] if kind == self.NVML_MEMORY_ERROR_TYPE_UNCORRECTED else self.ecc[1]

    def nvmlDeviceGetCurrentClocksEventReasons(self, handle):
        self._call("throttle")
        return self.reasons

    def nvmlEventSetCreate(self):
        self._call("events")
        return "events"

    def nvmlDeviceRegisterEvents(self, handle, kinds, events):
        self._call("register")

    def nvmlEventSetFree(self, events):
        pass

    def nvmlEventSetWait_v2(self, events, timeout):
        self._call("wait")
        if not self.xid:
            raise self.NVMLError(10)  # NVML_ERROR_TIMEOUT
        return types.SimpleNamespace(eventData=self.xid.pop(0))


@pytest.fixture
def nvml(monkeypatch):
    fake = FakeNvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    yield fake
    fake.release.set()  # no call stays hung past its test


# --- CUDA memory ---------------------------------------------------------------------------


def test_memory_reads_the_allocator_counters_since_the_session_started(cuda):
    memory = CudaMemory(CUDA0)  # 5 retries and 1 OOM before the session: not counted
    cuda["stats"] = _stats(allocated=2 * GIB, reserved=3 * GIB, peak=4 * GIB, retries=6, ooms=1)
    assert memory.read() == {
        "device": 0, "allocated": 2 * GIB, "reserved": 3 * GIB, "peak_allocated": 4 * GIB, "total": 16 * GIB,
        "alloc_retries": 1, "ooms": 0,
    }


def test_memory_before_cuda_is_initialised_is_no_reading(cuda):
    memory = CudaMemory(CUDA0)
    cuda["stats"] = {}  # what memory_stats_as_nested_dict returns before CUDA starts
    assert memory.read() is None


def test_memory_on_cpu_is_unavailable_once(cuda):
    memory = CudaMemory(torch.device("cpu"))
    assert memory.read() == {"unavailable": "the model is on cpu, not a CUDA device"}
    assert memory.read() is None and memory.read() is None
    assert cuda["calls"] == []


def test_a_failing_memory_read_is_unavailable_once_and_never_raises(cuda):
    memory = CudaMemory(CUDA0)
    cuda["stats"] = RuntimeError("allocator backend has no stats")
    assert memory.read() == {"unavailable": "RuntimeError: allocator backend has no stats"}
    cuda["stats"] = _stats()
    assert memory.read() is None  # it stays off: one note, not a reading that comes and goes


def test_memory_with_a_failing_device_query_at_init_is_unavailable(cuda, monkeypatch):
    def broken(index):
        raise RuntimeError("no CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "get_device_properties", broken)
    assert CudaMemory(CUDA0).read() == {"unavailable": "RuntimeError: no CUDA GPUs are available"}


# --- NVML ----------------------------------------------------------------------------------


def test_nvml_reads_every_metric_and_finds_the_device_by_uuid(cuda, nvml):
    reader = Nvml(CUDA0)
    nvml.xid = [79, 48]
    reading = reader.read()
    assert reading == {
        "temperature_c": 71, "sm_clock_mhz": 1410, "power_w": 250.0, "power_limit_w": 400.0,
        "ecc_uncorrected": 0, "ecc_corrected": 7, "throttle": ["sw_power_cap"], "xid": [79, 48],
    }
    assert nvml.uuids == ["GPU-1234-abcd"]
    nvml.reasons = 0x40 | 0x8 | 0x400
    assert reader.read()["throttle"] == ["hw_slowdown", "hw_thermal", "0x400"]
    assert reader.read()["xid"] == []
    reader.close()
    assert nvml.shutdowns == 1


def test_nvml_without_the_library_is_unavailable_once(cuda, monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)  # import pynvml raises ImportError
    reader = Nvml(CUDA0)
    first = reader.read()
    assert set(first) == {"unavailable"} and first["unavailable"].startswith("pynvml is not installed")
    assert reader.read() is None


def test_nvml_without_a_gpu_is_unavailable_once(cuda, nvml):
    nvml.fail["init"] = FakeNvml.NVMLError(9)  # NVML_ERROR_DRIVER_NOT_LOADED
    reader = Nvml(CUDA0)
    assert reader.read() == {"unavailable": "nvmlInit failed: NVMLError: NVML error 9"}
    assert reader.read() is None


def test_nvml_on_cpu_never_imports_the_library(nvml):
    reader = Nvml(torch.device("cpu"))
    assert reader.read() == {"unavailable": "the model is on cpu, not a CUDA device"}
    assert nvml.threads == set()


def test_one_failing_metric_is_listed_once_and_not_asked_again(cuda, nvml):
    nvml.fail["ecc"] = FakeNvml.NVMLError(3)  # NVML_ERROR_NOT_SUPPORTED, as on consumer boards
    nvml.fail["register"] = FakeNvml.NVMLError(3)
    reader = Nvml(CUDA0)
    first = reader.read()
    assert first["unavailable"] == {
        "xid": "NVMLError: NVML error 3", "ecc_uncorrected": "NVMLError: NVML error 3",
        "ecc_corrected": "NVMLError: NVML error 3",
    }
    assert "ecc_uncorrected" not in first and first["temperature_c"] == 71
    second = reader.read()
    assert "unavailable" not in second and "ecc_uncorrected" not in second and "xid" not in second


def test_a_slow_nvml_turns_nvml_off(cuda, nvml, monkeypatch):
    monkeypatch.setattr(system_module, "NVML_SLOW_SECONDS", 0.01)
    nvml.delay = 0.05
    reader = Nvml(CUDA0)
    assert reader.read()["temperature_c"] == 71  # the slow reading is kept
    assert reader.read() == {"unavailable": "an NVML reading took over 0.01 s; NVML is off for this session"}
    assert reader.read() is None and nvml.shutdowns == 1


def test_an_unexpected_error_inside_a_reading_turns_nvml_off_and_never_raises(cuda, nvml, monkeypatch):
    readings = SystemReadings(CUDA0)
    assert readings.write({}) is None  # the first flush asks; no reading has finished yet
    _settle(readings)
    assert "nvml" in readings.write({})
    _settle(readings)  # the reading asked by that flush finishes before the failure is set
    monkeypatch.setattr(Nvml, "_drain_xid", lambda self: (_ for _ in ()).throw(KeyError("odd")))
    monkeypatch.setattr(Nvml, "_metric", lambda self, out, metric, read: (_ for _ in ()).throw(ValueError("bad")))
    assert readings.write({})["nvml"]["temperature_c"] == 71  # read before the failure
    _settle(readings)
    assert readings.write({"cuda": {"allocated": 1}}) == {"cuda": {"allocated": 1}, "nvml": {"unavailable": "ValueError: bad"}}
    assert readings.write({}) is None


def _settle(readings):
    """Wait, on its own event, for the NVML reading the last flush asked for to finish. The writer never
    waits for it (the author's decision on L2): a reading rides on the flush after the one that asked."""
    pending = readings._pending
    if pending is not None:
        assert pending.done.wait(10), "the NVML reading did not finish"


def _until(sink, found, train):
    """Train one step at a time until a written record satisfies `found` (a deadline, not a delay):
    a hung reading is noted at the first flush after its bound, never waited for."""
    deadline = time.monotonic() + 10
    while not any(found(r) for r in sink.records):
        assert time.monotonic() < deadline, "no record showed it"
        train()
        time.sleep(0.01)


# --- through a session ---------------------------------------------------------------------


def _train(session, model, steps):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        model(torch.randn(2, 4)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()


def _written(sink, count):
    """Wait for the writer thread, which asks the NVML thread for its readings, to have written
    `count` records."""
    deadline = time.monotonic() + 10
    while len(sink.records) < count:
        assert time.monotonic() < deadline, "the writer thread did not write the records"
        time.sleep(0.005)


def _session(every=5, **kwargs):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=every, run_id="sys", **kwargs)
    return session, model, sink


def test_off_by_default_and_on_a_cpu_model_unavailable_once():
    session, model, sink = _session()
    _train(session, model, 10)
    session.close()
    assert not any("system" in r for r in sink.records)
    session, model, sink = _session(system=True)
    _train(session, model, 15)
    session.close()
    systems = [(r["step"], r["system"]) for r in sink.records if "system" in r]
    assert systems == [(4, {
        "activity_version": 1,
        "cuda": {"unavailable": "the model is on cpu, not a CUDA device"},
        "nvml": {"unavailable": "the model is on cpu, not a CUDA device"},
    })]


def test_each_flush_adds_one_reading_memory_on_the_training_thread_nvml_on_the_writer(cuda, nvml):
    """Memory is read at each flush on the training thread. NVML is asked for by each flush and attached
    to the next one (L2): the first flush has none, each later one the reading the one before asked for."""
    session, model, sink = _session(system=True)
    session._system = SystemReadings(CUDA0)  # as on a CUDA model
    trainer_thread = threading.get_ident()
    cuda["calls"].clear()
    _train(session, model, 6)  # a full ring's newest step is written when the next step ends
    _written(sink, 5)
    _settle(session._system)  # asked at step 4's flush, read before the counters change
    nvml.ecc[0] = 2
    nvml.xid = [79]
    _train(session, model, 5)
    _written(sink, 10)
    _settle(session._system)  # asked at step 9's flush: it sees the new counters
    session.close()
    systems = [(r["step"], r["system"]) for r in sink.records if "system" in r]
    assert [step for step, _ in systems] == [4, 9, 10]  # each flush's last step, and the close
    assert systems[0][1]["cuda"]["allocated"] == 2 * GIB and "nvml" not in systems[0][1]
    assert systems[1][1]["nvml"]["ecc_uncorrected"] == 0 and systems[1][1]["nvml"]["xid"] == []
    assert systems[2][1]["nvml"]["ecc_uncorrected"] == 2 and systems[2][1]["nvml"]["xid"] == [79]
    assert all(isinstance(s["nvml"]["read_at"], float) for _, s in systems[1:])
    assert set(cuda["calls"]) == {trainer_thread}
    assert trainer_thread not in nvml.threads and len(nvml.threads) == 1
    assert nvml.shutdowns == 1


def test_readings_that_fail_mid_run_never_stop_training(cuda, nvml, monkeypatch):
    session, model, sink = _session(system=True)
    session._system = SystemReadings(CUDA0)
    # One optimizer throughout: the allocator error below is one exception object raised at every flush,
    # whose traceback would keep a finished `_train` call's optimizer alive as the session's lead.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def train(steps):
        for _ in range(steps):
            model(torch.randn(2, 4)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()

    train(6)  # a full ring's newest step is written when the next step ends
    _written(sink, 5)
    _settle(session._system)  # the reading asked at step 4 is taken before the failures
    cuda["stats"] = RuntimeError("allocator gone")
    monkeypatch.setattr(Nvml, "read", lambda self: (_ for _ in ()).throw(Exception("driver fell off the bus")))
    train(5)
    _written(sink, 10)
    _settle(session._system)  # the failing reading, asked at step 9
    train(4)
    session.close()
    assert session.writer_error is None  # a failed reading is a note, never a stop
    assert [r["step"] for r in sink.records] == list(range(15))
    notes = [r["system"] for r in sink.records if "system" in r]
    assert notes[1]["cuda"] == {"unavailable": "RuntimeError: allocator gone"}
    assert notes[1]["nvml"]["temperature_c"] == 71  # taken before the failure, attached a flush later
    assert notes[2] == {"nvml": {"unavailable": "Exception: driver fell off the bus"}}
    assert len(notes) == 3  # each note once, then nothing


def _train_on_a_thread(session, model, steps):
    """Train on a thread of its own, so a test can see training stall instead of hanging."""
    done = threading.Event()

    def run():
        _train(session, model, steps)
        done.set()

    threading.Thread(target=run, name="trainer", daemon=True).start()
    return done


def _closes_within(session, seconds):
    """Close the session on a thread of its own; True when it closed within `seconds`, so a
    close that waits for a hung call fails the test instead of hanging the run."""
    errors: list[BaseException] = []

    def run():
        try:
            session.close()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    closer = threading.Thread(target=run, name="closer", daemon=True)
    closer.start()
    closer.join(seconds)
    assert not errors, errors
    return not closer.is_alive()


def _exits_within(thread, seconds):
    thread.join(seconds)
    return not thread.is_alive()


SLOW = 0.5  # the bounds in these tests: short, but far above a fake reading on a busy machine
OPEN = 1.0


@pytest.fixture
def bounds(monkeypatch):
    monkeypatch.setattr(system_module, "NVML_SLOW_SECONDS", SLOW)
    monkeypatch.setattr(system_module, "NVML_OPEN_SECONDS", OPEN)


def test_a_hung_nvml_call_never_holds_training(cuda, nvml, bounds):
    session, model, sink = _session(every=1, system=True)  # one flush, and one reading asked, per step
    session._system = SystemReadings(CUDA0)
    _train(session, model, 3)
    _written(sink, 2)  # each step is written when the next one ends
    _settle(session._system)
    asked = len(nvml.calls)
    nvml.hang.add("temperature")  # the driver stops answering, and never does again in this run
    done = _train_on_a_thread(session, model, 40)
    finished = done.wait(10)
    if not finished:  # on a writer that waits for NVML: let it go, so the session can close
        nvml.release.set()
        done.wait(10)
    assert finished, "training waited for a hung NVML call"
    note = {"unavailable": f"an NVML reading took over {SLOW:g} s; NVML is off for this session"}
    _until(sink, lambda r: r.get("system", {}).get("nvml") == note, lambda: _train(session, model, 1))
    closed = _closes_within(session, 5)
    assert closed, "closing the session waited for a hung NVML call"
    stuck = session._system._thread
    assert stuck.is_alive()  # still in the hung call: never joined
    assert nvml.calls[asked:] == ["temperature"]  # nothing asked of NVML after it hung, not even a shutdown

    # The writer never waits for NVML (L2), so nothing stops and every step is written.
    steps = [r["step"] for r in sink.records]
    assert session.writer_error is None and steps == list(range(len(steps))) and len(steps) >= 43
    systems = [r["system"] for r in sink.records if "system" in r]
    assert len(systems) == len(steps) and all("cuda" in s for s in systems)  # memory goes on at every flush
    nvml_parts = [s["nvml"] for s in systems if "nvml" in s]
    assert nvml_parts[:-1] and all(p["temperature_c"] == 71 for p in nvml_parts[:-1])
    assert nvml_parts[-1] == note  # once, and nothing after it

    nvml.release.set()  # the driver answers after all: the late reading is dropped, NVML shut down
    assert _exits_within(stuck, 5)
    assert nvml.shutdowns == 1
    assert [r["step"] for r in sink.records] == steps


def test_a_hung_nvml_open_never_holds_training(cuda, nvml, bounds):
    nvml.hang.add("init")
    session, model, sink = _session(every=1, system=True)
    session._system = SystemReadings(CUDA0)
    done = _train_on_a_thread(session, model, 30)
    finished = done.wait(10)
    if not finished:
        nvml.release.set()
        done.wait(10)
    assert finished
    note = {"unavailable": f"the first NVML reading, which opens NVML, took over {OPEN:g} s; "
                           "NVML is off for this session"}
    _until(sink, lambda r: r.get("system", {}).get("nvml") == note, lambda: _train(session, model, 1))
    closed = _closes_within(session, 5)
    assert closed
    # The writer never waits for NVML (L2): nothing stops and every step is written.
    steps = [r["step"] for r in sink.records]
    assert session.writer_error is None and steps == list(range(len(steps))) and len(steps) >= 30
    assert nvml.calls == ["init"]
    nvml_parts = [r["system"]["nvml"] for r in sink.records if "nvml" in r.get("system", {})]
    assert nvml_parts == [note]
    assert "nvml" not in sink.records[0]["system"]  # the first flush asked and went on: nothing waited
    stuck = session._system._thread
    nvml.release.set()
    assert _exits_within(stuck, 5) and nvml.shutdowns == 1  # it opened late, and was shut down


def test_a_hung_nvml_shutdown_never_holds_the_close(cuda, nvml, bounds):
    session, model, sink = _session(every=5, system=True)
    session._system = SystemReadings(CUDA0)
    _train(session, model, 6)
    _written(sink, 5)
    _settle(session._system)
    _train(session, model, 4)
    nvml.hang.add("shutdown")
    started = time.monotonic()
    assert _closes_within(session, 5)
    assert time.monotonic() - started < SLOW + 2  # one bounded wait for the shutdown
    assert [r["step"] for r in sink.records] == list(range(10))
    # The first flush asks; the close's flush carries that reading (L2).
    assert [r["system"].get("nvml", {}).get("temperature_c") for r in sink.records if "system" in r] == [None, 71]
    assert session._system._thread.is_alive() and nvml.calls[-1] == "shutdown"


def test_a_reading_that_comes_back_too_late_is_noted_once_and_dropped(cuda, nvml, bounds):
    readings = SystemReadings(CUDA0)
    assert readings.write({}) is None  # the first reading, which opens NVML, is asked for
    _settle(readings)
    nvml.delay = SLOW + 2  # slower than the bound, but it does come back
    assert readings.write({})["nvml"]["temperature_c"] == 71  # the first reading; the slow one is asked
    note = {"unavailable": f"an NVML reading took over {SLOW:g} s; NVML is off for this session"}
    started = time.monotonic()
    written = None
    while written is None or "nvml" not in written:
        assert time.monotonic() - started < 10
        written = readings.write({"cuda": {"allocated": 1}})  # never waits: nothing new until the bound
        time.sleep(0.01)
    assert written == {"cuda": {"allocated": 1}, "nvml": note}
    assert time.monotonic() - started < SLOW + 1  # noted at the bound, not when the reading came back
    assert _exits_within(readings._thread, 5)  # it came back: NVML shut down, the thread gone
    assert nvml.shutdowns == 1 and nvml.calls[-1] == "shutdown"
    asked = len(nvml.calls)
    assert readings.write({}) is None and readings.write({"cuda": {}}) == {"cuda": {}}  # never asked again
    readings.close()
    assert len(nvml.calls) == asked


def test_nvml_is_read_on_its_own_thread_and_the_thread_ends_with_nvml(cuda, nvml):
    readings = SystemReadings(CUDA0)
    assert readings.write({}) is None
    _settle(readings)
    assert readings.write({})["nvml"]["temperature_c"] == 71
    _settle(readings)
    assert readings.write({})["nvml"]["temperature_c"] == 71
    thread = readings._thread
    assert thread.daemon and thread.name == "tensorquill-nvml"
    assert nvml.threads == {thread.ident} and threading.get_ident() not in nvml.threads
    readings.close()
    assert not thread.is_alive() and nvml.shutdowns == 1
    readings.close()  # once only
    assert nvml.shutdowns == 1


def test_unavailable_nvml_ends_its_thread_after_the_note(cuda, monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    readings = SystemReadings(CUDA0)
    assert readings.write({}) is None  # asked; the NVML thread finds no library
    _settle(readings)
    assert readings.write({})["nvml"]["unavailable"].startswith("pynvml is not installed")
    assert _exits_within(readings._thread, 5)
    assert readings.write({}) is None
    readings.close()


def test_a_session_that_never_flushes_never_starts_the_nvml_thread(cuda, nvml):
    readings = SystemReadings(CUDA0)
    readings.close()
    assert readings._thread is None and nvml.calls == []


def test_readings_survive_the_flight_columns():
    pytest.importorskip("pyarrow")
    from tensorquill.flight import record_to_row, row_to_record

    record = {
        "schema_version": 1, "run_id": "r", "rank": 0, "attempt": 5, "step": 9, "ts": 1.0, "grad_norm": None,
        "data_wait": 0.25, "step_time": 0.5,
        "system": {"cuda": {"allocated": 2 * GIB, "total": 16 * GIB}, "nvml": {"xid": [79], "unavailable": {"ecc": "x"}}},
    }
    row = record_to_row(record)
    assert row["data_wait"] == 0.25 and row["step_time"] == 0.5 and row["system_json"] and row["extra_json"] is None
    assert row_to_record(row) == record


def test_device_activity_reaches_the_writer_once_with_the_observer_and_run_alias(cuda, nvml, monkeypatch, tmp_path):
    import json
    import tempfile

    from tensorquill import capture
    from tensorquill.flight import record_to_row, row_to_record

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(capture, "SystemReadings", lambda device, *, run_id: SystemReadings(CUDA0, run_id=run_id))
    clock = [100.0]
    monkeypatch.setattr(system_module, "time", types.SimpleNamespace(
        monotonic=lambda: clock[0], time=lambda: clock[0] + 1000))
    calls = []

    def utilization(handle):
        calls.append(threading.get_ident())
        return types.SimpleNamespace(gpu=0, memory=87)

    monkeypatch.setattr(nvml, "nvmlDeviceGetUtilizationRates", utilization, raising=False)
    aliases = []
    for run_id in ("one", "one", "two"):
        nvml.xid = [79]
        model = nn.Linear(4, 1)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, sink=sink, every=1, system=True, run_id=run_id)
        try:
            _train(session, model, 2)
            _written(sink, 1)
            _settle(session._system)
            clock[0] += 0.25
            _train(session, model, 1)
            _written(sink, 2)
            _settle(session._system)
        finally:
            session.close()
            if session._system._thread is not None:
                assert _exits_within(session._system._thread, 5)
        first, attached, last = sink.records
        assert first["system"]["activity_version"] == 1 and "nvml" not in first["system"]
        assert attached["system"]["activity_version"] == 1
        assert attached["system"]["cuda"]["total"] == 16 * GIB
        assert (attached["run_id"], attached["rank"], attached["attempt"], attached["step"]) == (
            run_id, session.run.rank, session.attempt, 1)
        assert attached["system"]["nvml"]["xid"] == [79]
        sample = attached["system"]["nvml"]["activity"]
        aliases.append(sample["device"])
        assert len(sample["device"]) == 24 and "1234-abcd" not in str(sample)
        assert sample == {
            "version": 1, "device": aliases[-1], "source": "nvml", "scope": "shared",
            "sample_id": 1, "observed_at": clock[0] + 999.75, "clock": "unix_seconds", "window": None,
            "gpu_busy_pct": 0, "memory_activity_pct": 87,
            "counters": {
                "version": 1, "poll_id": 1, "lifetime": 1, "observed_at": clock[0] + 999.75,
                "memory_clock_mhz": 1215, "energy_mj": 2**55 + 17,
                "throttle_ns": {"sw_power_cap": 111, "sync_boost": 0, "sw_thermal": 333,
                                "hw_thermal": 444, "hw_power_brake": 555},
                "throttle_at_us": dict.fromkeys(
                    ("sw_power_cap", "sync_boost", "sw_thermal", "hw_thermal", "hw_power_brake"), 1_100_000_000),
            },
        }
        path = tmp_path / f"part-{len(aliases)}.jsonl"
        file_sink = tensorquill.JsonlSink(path)
        try:
            file_sink.write(sink.records)
        finally:
            file_sink.close()
        saved = [json.loads(line) for line in path.read_text().splitlines()]
        assert saved[1]["system"] == attached["system"]
        first_system = row_to_record(record_to_row(saved[0]))["system"]
        assert first_system["activity_version"] == 1 and "nvml" not in first_system
        row = record_to_row(saved[1])
        assert row["system_json"] and row_to_record(row)["system"] == attached["system"]
        assert "activity" not in last["system"]["nvml"] and last["system"]["nvml"]["xid"] == []
        clock[0] += 1
    assert aliases[0] == aliases[1] != aliases[2]
    assert len(calls) == 3 and threading.get_ident() not in calls
    assert threading.get_ident() not in nvml.threads
    assert all(nvml.calls.count(name) == 3 for name in ("fields", "energy", "memory_clock"))


@pytest.fixture
def activity(cuda, nvml, monkeypatch, tmp_path):
    """Real worker, controllable clocks, private coordination directory and simulated driver."""
    import tempfile

    clock = [100.0]
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(system_module, "time", types.SimpleNamespace(
        monotonic=lambda: clock[0], time=lambda: clock[0] + 1000))
    nvml.rates = types.SimpleNamespace(gpu=52, memory=0)
    nvml.entered = threading.Event()

    def utilization(handle):
        nvml.entered.set()
        nvml._call("activity")
        return nvml.rates

    monkeypatch.setattr(nvml, "nvmlDeviceGetUtilizationRates", utilization, raising=False)
    readers = []

    def start(device=CUDA0, run="run"):
        reader = SystemReadings(device, run_id=run)
        readers.append(reader)
        assert reader.write({}) is None
        return reader

    yield start, clock
    nvml.release.set()
    for reader in readers:
        reader.close()
        assert _exits_within(reader._thread, 5)


def _next_nvml(reader):
    _settle(reader)
    return reader.write({})["nvml"]


def test_device_activity_limits_duplicate_sessions_and_visible_indices_but_not_other_devices(
        activity, nvml, monkeypatch):
    start, clock = activity
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(
        total_memory=GIB, uuid="GPU-1234-abcd" if index == 1 else "1234-abcd" if index == 0 else "9999"))
    first = start()
    original = _next_nvml(first)["activity"]
    assert original["gpu_busy_pct"] == 52 and original["memory_activity_pct"] == 0
    _settle(first)
    clock[0] += 0.999
    same = start(torch.device("cuda:1"), run="another")
    assert "activity" not in _next_nvml(same)
    _settle(same)
    other = start(torch.device("cuda:2"))
    assert _next_nvml(other)["activity"]["device"] != original["device"]
    _settle(other)
    assert nvml.calls.count("activity") == 2
    clock[0] = 101.0
    assert "activity" not in _next_nvml(first)
    second = _next_nvml(first)["activity"]
    _settle(first)
    assert second["sample_id"] > original["sample_id"] and second["device"] == original["device"]
    clock[0] += 15
    assert "activity" not in _next_nvml(first)
    assert _next_nvml(first)["activity"]["observed_at"] == 1116
    _settle(first)
    assert nvml.calls.count("activity") == 4


@pytest.mark.parametrize(("code", "cause", "limit"), [(3, "unsupported", 1), (4, "denied", 1),
                                                      (10, "timeout", 2), (999, "driver_error", 2)])
def test_device_activity_failure_is_bounded_and_other_metrics_continue(activity, nvml, code, cause, limit, caplog):
    import warnings

    start, clock = activity
    error = FakeNvml.NVMLError(code)
    error.args = ("private driver text",)
    nvml.fail.update(dict.fromkeys(("activity", "energy", "fields", "memory_clock"), error))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reader = start()
        for number in range(3):
            _settle(reader)
            clock[0] += 1
            reading = _next_nvml(reader)
            assert reading["temperature_c"] == 71 and "private" not in str(reading)
            if number < limit:
                sample = reading["activity"]
                assert sample["unavailable"] == {"gpu_busy_pct": cause, "memory_activity_pct": cause}
                assert "gpu_busy_pct" not in sample and "memory_activity_pct" not in sample
            else:
                assert "activity" not in reading
        _settle(reader)
    assert nvml.calls.count("activity") == limit
    assert sum(cause in message for message in caplog.messages) == 1 and "private" not in caplog.text


def test_device_activity_partial_values_and_recovery(activity, nvml):
    start, clock = activity
    with pytest.warns(RuntimeWarning, match="driver_error") as caught:
        nvml.rates = types.SimpleNamespace(gpu=0, memory=101)
        reader = start()
        _settle(reader)
        nvml.rates = types.SimpleNamespace(gpu=100, memory=0)
        clock[0] += 1
        first = _next_nvml(reader)["activity"]
        assert first["gpu_busy_pct"] == 0 and "memory_activity_pct" not in first
        assert first["unavailable"] == {"memory_activity_pct": "driver_error"}
        _settle(reader)
        nvml.rates = types.SimpleNamespace(gpu=False, memory=17)
        clock[0] += 1
        assert "unavailable" not in _next_nvml(reader)["activity"]
        _settle(reader)
        nvml.rates = types.SimpleNamespace(gpu=1, memory=5)
        clock[0] += 1
        third = _next_nvml(reader)["activity"]
        assert third["memory_activity_pct"] == 17 and "gpu_busy_pct" not in third
        assert third["unavailable"] == {"gpu_busy_pct": "driver_error"}
        assert _next_nvml(reader)["activity"]["gpu_busy_pct"] == 1
        _settle(reader)
    assert len(caught) == 1


@pytest.mark.parametrize("lookup_fails", [True, False])
def test_device_activity_never_uses_a_mig_parent(activity, nvml, monkeypatch, lookup_fails):
    start, _ = activity
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda index: types.SimpleNamespace(total_memory=GIB, uuid="MIG-1234"))
    monkeypatch.setattr(torch.cuda, "_get_nvml_device_index", lambda index: 0)
    monkeypatch.setattr(nvml, "nvmlDeviceGetHandleByIndex", lambda index: nvml._call("parent"))
    if lookup_fails:
        nvml.fail["uuid"] = RuntimeError("MIG-1234")
    reason = "driver_error" if lookup_fails else "unsupported"
    with pytest.warns(RuntimeWarning, match=reason):
        reading = _next_nvml(start())
    assert reading["activity"]["unavailable"]["gpu_busy_pct"] == reason
    assert "MIG-1234" not in str(reading)
    assert "activity" not in nvml.calls and "parent" not in nvml.calls
    if lookup_fails:
        assert "device" not in reading["activity"]
    else:
        assert reading["temperature_c"] == 71


def test_device_activity_coordination_failure_refuses_unsafe_poll(activity, nvml, tmp_path, monkeypatch):
    import tempfile

    start, _ = activity
    bad = tmp_path / "file"
    bad.write_bytes(b"keep")
    monkeypatch.setattr(tempfile, "tempdir", str(bad))
    with pytest.warns(RuntimeWarning, match="driver_error"):
        reading = _next_nvml(start())
    assert "activity" not in nvml.calls and reading["temperature_c"] == 71
    assert reading["activity"]["unavailable"]["gpu_busy_pct"] == "driver_error"
    assert bad.read_bytes() == b"keep"


def test_device_activity_late_completion_is_attached_once_or_discarded_at_timeout(activity, nvml):
    start, clock = activity
    nvml.xid = [79]
    nvml.hang.add("activity")
    reader = start()
    assert nvml.entered.wait(5)
    partial = reader.write({})["nvml"]
    assert partial["temperature_c"] == 71 and partial["xid"] == [79] and "activity" not in partial
    assert reader.write({}) is None
    clock[0] += 1.1
    observer = start()
    peer = _next_nvml(observer)
    assert "activity" not in peer and peer["temperature_c"] == 71
    _settle(observer)
    assert nvml.calls.count("activity") == 1
    clock[0] += system_module.NVML_OPEN_SECONDS
    with pytest.warns(RuntimeWarning, match="timeout"):
        note = reader.write(reader.flush())
    assert note["cuda"]["total"] == 16 * GIB
    assert "temperature_c" not in note["nvml"] and "xid" not in note["nvml"]
    assert note["nvml"]["activity"]["unavailable"]["gpu_busy_pct"] == "timeout"
    assert "gpu_busy_pct" not in note["nvml"]["activity"]
    assert reader.write({}) is None
    reader.close()
    nvml.release.set()
    assert _exits_within(reader._thread, 5)
    assert reader.write({}) is None and "gpu_busy_pct" not in note["nvml"]["activity"]


@pytest.mark.parametrize("close_first", [True, False])
def test_device_activity_delayed_return_never_replays_across_close(activity, nvml, close_first):
    start, clock = activity
    nvml.xid = [79]
    nvml.hang.add("activity")
    reader = start()
    assert nvml.entered.wait(5)
    partial = reader.write({})["nvml"]
    assert partial["xid"] == [79] and "activity" not in partial
    assert reader.write({}) is None
    if close_first:
        assert _closes_within(reader, 1)
    clock[0] += 0.25
    nvml.release.set()
    if close_first:
        assert _exits_within(reader._thread, 5)
        assert reader.write({}) is None
    else:
        completed = _next_nvml(reader)
        assert set(completed) == {"activity"} and completed["activity"]["observed_at"] == 1100.25
        assert "activity" not in _next_nvml(reader)
        reader.close()
    replacement = start()
    assert "activity" not in _next_nvml(replacement)


def test_device_activity_inactive_sessions_make_no_import_or_poll(monkeypatch):
    attempts = []
    monkeypatch.setattr(system_module, "_import_pynvml", lambda: attempts.append(1))
    for options in ({"system": False}, {"system": True}, {"system": True, "enabled": False}):
        session, model, sink = _session(every=1, **options)
        try:
            _train(session, model, 2)
        finally:
            session.close()
        if not options["system"] or options.get("enabled") is False:
            assert all("system" not in row for row in sink.records)
    assert attempts == []


@pytest.mark.parametrize("case", ["missing", "bare_mig", "mismatch"])
def test_device_activity_requires_a_physical_identity(activity, nvml, monkeypatch, case):
    start, _ = activity
    if case == "missing":
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(total_memory=GIB))
    elif case == "bare_mig":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-1234-abcd")
    else:
        monkeypatch.setattr(nvml, "nvmlDeviceGetUUID", lambda handle: b"GPU-9999", raising=False)
    with pytest.warns(RuntimeWarning, match="unsupported"):
        reading = _next_nvml(start())
    assert reading["activity"]["unavailable"]["gpu_busy_pct"] == "unsupported"
    assert "activity" not in nvml.calls and "1234-abcd" not in str(reading)
    if case == "bare_mig":
        assert nvml.uuids == ["MIG-1234-abcd"] and reading["temperature_c"] == 71
    else:
        assert "temperature_c" not in reading and "device" not in reading["activity"]


@pytest.mark.parametrize("secondary", ["missing", "denied", "empty", "confirmed"])
def test_device_activity_exact_gpu_lookup_with_other_visible_mig(activity, nvml, monkeypatch, secondary):
    start, _ = activity
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234-abcd,MIG-9999")

    def check(handle):
        if secondary == "denied":
            raise nvml.NVMLError(4)
        return b"GPU-1234-abcd" if secondary == "confirmed" else None

    if secondary != "missing":
        monkeypatch.setattr(nvml, "nvmlDeviceGetUUID", check, raising=False)
    reading = _next_nvml(start())
    assert nvml.uuids == ["GPU-1234-abcd"]
    assert reading["temperature_c"] == 71 and reading["activity"]["gpu_busy_pct"] == 52


def test_device_activity_open_failure_has_only_a_category(activity, nvml):
    start, _ = activity
    error = FakeNvml.NVMLError(4)
    error.args = ("private GPU-UUID",)
    nvml.fail["init"] = error
    with pytest.warns(RuntimeWarning, match="denied"):
        reader = start()
        note = _next_nvml(reader)
    assert note["activity"]["unavailable"]["gpu_busy_pct"] == "denied"
    assert "device" not in note["activity"] and "private" not in str(note)
    assert reader.write({}) is None


def test_device_activity_slow_but_finished_query_is_kept_once_then_stops(activity, nvml):
    start, clock = activity
    nvml.hang.add("activity")
    reader = start()
    assert nvml.entered.wait(5)
    clock[0] += system_module.NVML_SLOW_SECONDS + 1
    nvml.release.set()
    assert _next_nvml(reader)["activity"]["gpu_busy_pct"] == 52
    with pytest.warns(RuntimeWarning, match="timeout"):
        stopped = _next_nvml(reader)
    assert stopped["activity"]["unavailable"]["gpu_busy_pct"] == "timeout"
    assert _next_nvml(reader)["temperature_c"] == 71
    assert nvml.calls.count("activity") == 1


def test_device_activity_cadence_is_shared_between_processes_and_recovers_after_clock_reset(
        activity, nvml, tmp_path):
    import subprocess

    start, clock = activity
    reader = start()
    _settle(reader)
    reader.close()
    script = """
import sys, tempfile, types
from tensorquill import system

tempfile.tempdir = sys.argv[1]
system.time = types.SimpleNamespace(monotonic=lambda: 100.5)
calls = []
assert system._poll_activity(lambda: calls.append(1), "GPU-1234-abcd") is None
assert not calls
"""
    subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)], check=True, timeout=30)
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert len(files) == 1 and files[0].stat().st_size == 8
    assert "1234-abcd" not in files[0].name and not files[0].stat().st_mode & 0o077
    clock[0] = 1
    assert _next_nvml(start())["activity"]["gpu_busy_pct"] == 52
    assert nvml.calls.count("activity") == 2


def test_device_activity_thread_cannot_start(cuda, monkeypatch):
    def fail(thread):
        raise RuntimeError("private details")

    monkeypatch.setattr(threading.Thread, "start", fail)
    reader = SystemReadings(CUDA0, run_id="run")
    try:
        with pytest.warns(RuntimeWarning, match="driver_error"):
            system = reader.write(reader.flush())
        assert system["nvml"]["activity"]["unavailable"]["gpu_busy_pct"] == "driver_error"
        assert "private" not in str(system)
        assert "nvml" not in reader.write(reader.flush())
    finally:
        reader.close()


def test_device_activity_timeout_with_metric_error_marks_all_lost_checks(activity, nvml):
    from tensorquill.evidence_system import SystemIncidents

    start, clock = activity
    nvml.fail["power"] = nvml.NVMLError(3)
    nvml.fail["power"].args = ("private device details",)
    nvml.xid = [79]
    nvml.hang.add("activity")
    reader = start()
    assert nvml.entered.wait(5)
    clock[0] += system_module.NVML_OPEN_SECONDS + 1
    with pytest.warns(RuntimeWarning, match="timeout"):
        system = reader.write({})
    notes = []
    incidents = SystemIncidents().feed([{"step": 7, "system": system}]).result(notes)
    assert len(notes) == 1 and notes[0]["check"] == "nvml" and notes[0]["step"] == 7
    assert set(notes[0]["kinds"]) == {"hardware_errors", "gpu_throttled"}
    assert incidents[0]["kind"] == "hardware_errors" and system["nvml"]["xid"] == [79]
    assert system["nvml"]["temperature_c"] == 71 and "power_w" not in system["nvml"]
    assert "private" not in str(system)
    assert system["nvml"]["metric_unavailable"] == {"power_w": "unsupported"}
    assert system["nvml"]["activity"]["unavailable"]["memory_activity_pct"] == "timeout"
    assert reader.write({}) is None


@pytest.mark.parametrize("failed", [False, True])
def test_device_activity_delayed_dispatch_keeps_a_second_between_observers(activity, nvml, monkeypatch, failed):
    start, clock = activity
    calls = []

    def rates(handle):
        if not calls:
            clock[0] += 0.8
        calls.append(clock[0])
        if failed:
            raise nvml.NVMLError(999)
        return nvml.rates

    monkeypatch.setattr(nvml, "nvmlDeviceGetUtilizationRates", rates)
    for at in (100.0, 101.0, 101.8):
        clock[0] = at
        reader = start()
        _settle(reader)
        reader.close()
    assert calls == [100.8, 101.8]


def test_device_activity_denied_then_another_counter_times_out(activity, nvml):
    start, clock = activity
    nvml.fail.update(dict.fromkeys(("activity", "energy", "fields", "memory_clock"), nvml.NVMLError(4)))
    reader = start()
    _settle(reader)
    nvml.hang.add("temperature")
    with pytest.warns(RuntimeWarning, match="denied"):
        denied = reader.write({})["nvml"]
    assert denied["activity"]["unavailable"]["gpu_busy_pct"] == "denied"
    clock[0] += system_module.NVML_SLOW_SECONDS + 1
    note = reader.write({})["nvml"]
    assert "NVML is off" in note["unavailable"]
    assert "activity" not in note and nvml.calls.count("activity") == 1


def test_device_activity_request_is_recorded_even_without_a_first_allocator_read(cuda, nvml):
    cuda["stats"] = {}
    reader = SystemReadings(CUDA0, run_id="run")
    nvml.hang.add("init")
    try:
        assert reader.write(reader.flush()) == {"activity_version": 1}
        assert reader.write(reader.flush()) is None
    finally:
        reader.close()
        nvml.release.set()
        assert _exits_within(reader._thread, 5)


@pytest.mark.parametrize("failed", [False, True])
def test_device_activity_lock_released_while_child_still_holds_inherited_descriptor(
        activity, nvml, monkeypatch, failed):
    import fcntl
    import subprocess

    start, clock = activity
    children = []
    flock = fcntl.flock

    def inherit(fd, operation):
        flock(fd, operation)
        if operation & fcntl.LOCK_EX and not children:
            descriptor = fd if isinstance(fd, int) else fd.fileno()
            children.append(subprocess.Popen(
                [sys.executable, "-B", "-c", "import sys; sys.stdin.read()"],
                pass_fds=(descriptor,), stdin=subprocess.PIPE))

    monkeypatch.setattr(fcntl, "flock", inherit)
    if failed:
        nvml.fail["activity"] = nvml.NVMLError(999)
    try:
        first = start()
        _settle(first)
        first.close()
        assert children and children[0].poll() is None
        nvml.fail.clear()
        clock[0] += 1
        second = _next_nvml(start())
        assert children[0].poll() is None
        assert second["activity"]["gpu_busy_pct"] == 52 and nvml.calls.count("activity") == 2
    finally:
        for child in children:
            child.communicate(timeout=10)


@pytest.mark.parametrize("visibility", [None, "2"])
@pytest.mark.parametrize("code", [6, 4])
def test_device_activity_bare_uuid_tries_only_the_matching_mig_when_gpu_not_found(
        activity, nvml, monkeypatch, visibility, code):
    start, _ = activity
    if visibility is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visibility)

    def lookup(name):
        nvml.uuids.append(name)
        if name.startswith("GPU-"):
            raise nvml.NVMLError(code)
        return "instance"

    monkeypatch.setattr(nvml, "nvmlDeviceGetHandleByUUID", lookup)
    monkeypatch.setattr(nvml, "nvmlDeviceGetHandleByIndex", lambda index: nvml._call("ordinal"))
    reason = "unsupported" if code == 6 else "denied"
    with pytest.warns(RuntimeWarning, match=reason):
        reading = _next_nvml(start())
    assert reading["activity"]["unavailable"]["gpu_busy_pct"] == reason
    assert "ordinal" not in nvml.calls and "activity" not in nvml.calls
    if code == 6:
        assert nvml.uuids == ["GPU-1234-abcd", "MIG-1234-abcd"]
        assert reading["temperature_c"] == 71
    else:
        assert nvml.uuids == ["GPU-1234-abcd"] and "temperature_c" not in reading
        assert "device" not in reading["activity"]


@pytest.mark.parametrize(("code", "cause"), [(4, "denied"), (999, "driver_error"), (3, "unsupported")])
def test_device_activity_unresolved_gpu_and_mig_keep_the_last_lookup_error_without_an_alias(
        activity, nvml, monkeypatch, code, cause):
    start, _ = activity

    def lookup(name):
        nvml.uuids.append(name)
        raise nvml.NVMLError(6 if name.startswith("GPU-") else code)

    monkeypatch.setattr(nvml, "nvmlDeviceGetHandleByUUID", lookup)
    with pytest.warns(RuntimeWarning, match=cause):
        reader = start()
        reading = _next_nvml(reader)
    assert nvml.uuids == ["GPU-1234-abcd", "MIG-1234-abcd"]
    assert reading["activity"]["unavailable"] == {"gpu_busy_pct": cause, "memory_activity_pct": cause}
    assert "device" not in reading["activity"] and cause in reading["unavailable"]
    assert "activity" not in nvml.calls and reader.write({}) is None


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("short", [False, True])
def test_device_activity_incomplete_stamp_requires_a_fresh_cooldown(activity, nvml, monkeypatch, failed, short):
    start, clock = activity
    calls = []
    stamp = system_module._stamp

    def fail_completion(file, when):
        if len(calls) == 1 and not failed_once.is_set():
            failed_once.set()
            if short:
                file.seek(0)
                file.write(b"abc")
            raise OSError("completion stamp unavailable")
        stamp(file, when)

    def rates(handle):
        if not calls:
            clock[0] += 0.8
        calls.append(clock[0])
        if failed:
            raise nvml.NVMLError(999)
        return nvml.rates

    failed_once = threading.Event()
    monkeypatch.setattr(system_module, "_stamp", fail_completion)
    monkeypatch.setattr(nvml, "nvmlDeviceGetUtilizationRates", rates)
    for at in (100.0, 101.0, 101.9, 102.0):
        clock[0] = at
        reader = start()
        _settle(reader)
        reader.close()
    assert failed_once.is_set() and calls == [100.8, 102.0]


@pytest.mark.parametrize("failed", [False, True])
def test_device_activity_observation_and_slow_limit_exclude_stamp_io(activity, nvml, monkeypatch, failed):
    start, clock = activity
    stamp = system_module._stamp
    calls = []

    def delayed(file, when):
        clock[0] += 5
        stamp(file, when)

    def rates(handle):
        clock[0] += 0.8
        calls.append(clock[0])
        if failed and len(calls) == 1:
            raise nvml.NVMLError(999)
        return nvml.rates

    monkeypatch.setattr(system_module, "_stamp", delayed)
    monkeypatch.setattr(nvml, "nvmlDeviceGetUtilizationRates", rates)
    reader = start()
    if failed:
        with pytest.warns(RuntimeWarning, match="driver_error"):
            first = _next_nvml(reader)["activity"]
    else:
        first = _next_nvml(reader)["activity"]
    assert first["observed_at"] == 1105.8
    second = _next_nvml(reader)["activity"]
    assert second["gpu_busy_pct"] == 52 and second["observed_at"] == pytest.approx(1116.6)
    assert calls[:2] == pytest.approx([105.8, 116.6])


@pytest.mark.parametrize(("code", "cause"), [(4, "denied"), (3, "unsupported")])
@pytest.mark.parametrize("cleanup", ["stamp", "unlock", "both"])
def test_device_activity_permanent_refusal_survives_cleanup_failure(
        activity, nvml, monkeypatch, code, cause, cleanup):
    import fcntl

    start, clock = activity
    nvml.fail.update(dict.fromkeys(("activity", "energy", "fields", "memory_clock"), nvml.NVMLError(code)))
    stamp = system_module._stamp
    flock = fcntl.flock
    attempts = []

    def complete(file, when):
        if when is not None:
            attempts.append("stamp")
            if cleanup in ("stamp", "both") and attempts.count("stamp") == 1:
                raise OSError("cannot record completion")
        stamp(file, when)

    def unlock(fd, operation):
        flock(fd, operation)
        if operation == fcntl.LOCK_UN:
            attempts.append("unlock")
            if cleanup in ("unlock", "both") and attempts.count("unlock") == 1:
                raise OSError("cannot release reservation")

    monkeypatch.setattr(system_module, "_stamp", complete)
    monkeypatch.setattr(fcntl, "flock", unlock)
    with pytest.warns(RuntimeWarning, match=cause) as warned:
        reader = start()
        first = _next_nvml(reader)
        for _ in range(4):
            _settle(reader)
            clock[0] += 2
            later = reader.write({})["nvml"]
            assert later["temperature_c"] == 71 and "activity" not in later
        _settle(reader)
    assert first["activity"]["unavailable"] == {"gpu_busy_pct": cause, "memory_activity_pct": cause}
    assert len(warned) == 1
    assert nvml.calls.count("activity") == 1 and attempts == ["stamp", "unlock"]


@pytest.mark.parametrize("cleanup", ["stamp", "unlock"])
@pytest.mark.parametrize("denied", [True, False])
def test_device_activity_completed_reading_reports_lost_coordination(
        activity, nvml, monkeypatch, cleanup, denied):
    import fcntl

    start, clock = activity
    stamp, flock = system_module._stamp, fcntl.flock
    cause, count = ("denied", 1) if denied else ("driver_error", 2)
    failures = []

    def fail():
        if len(failures) < count and nvml.calls.count("activity") > len(failures):
            failures.append(clock[0])
            raise (PermissionError if denied else OSError)("private details")

    def complete(file, when):
        if when is not None and cleanup == "stamp":
            fail()
        stamp(file, when)

    def unlock(fd, operation):
        flock(fd, operation)
        if operation == fcntl.LOCK_UN and cleanup == "unlock":
            fail()

    monkeypatch.setattr(system_module, "_stamp", complete)
    monkeypatch.setattr(fcntl, "flock", unlock)
    samples = []
    with pytest.warns(RuntimeWarning, match=cause) as warned:
        reader = start()
        for _ in range(6):
            _settle(reader)
            clock[0] += 2
            reading = reader.write({})["nvml"]
            assert reading["temperature_c"] == 71 and "private" not in str(reading)
            if "activity" in reading:
                samples.append(reading["activity"])
        _settle(reader)
    assert len(warned) == 1 and "private" not in str(warned[0].message)
    assert len(samples) == nvml.calls.count("activity") == count
    for sample in samples:
        assert sample["gpu_busy_pct"] == 52 and sample["counters"]["energy_mj"] == nvml.energy
        assert sample["unavailable"] == {"coordination": cause}
    clock[0] += 2
    peer = start()
    _settle(peer)
    clock[0] += 2
    result = _next_nvml(peer)
    if "activity" not in result:
        result = _next_nvml(peer)
    assert "unavailable" not in result["activity"]
    assert result["activity"]["counters"]["energy_mj"] == nvml.energy
