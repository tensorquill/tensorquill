"""GPU memory and NVML readings, taken once per flush and never on the training path's GPU.

`init(..., system=True)` turns them on. Each flush (every `every` steps) adds one `system`
object to the last record of the block:

- **CUDA memory** (`"cuda"`), read on the training thread when the block is flushed: the
  caching allocator's own counters (`torch.cuda.memory_stats_as_nested_dict`), which are
  host-side numbers kept by PyTorch, so reading them neither launches work on the GPU nor
  waits for it. `allocated`, `reserved` and `peak_allocated` are bytes; `peak_allocated` is
  what `torch.cuda.max_memory_allocated` returns, and is never reset here, since the peak
  belongs to the user. `alloc_retries` and `ooms` count since the session started (the
  allocator's counters are per process, and a batch-size finder may cause OOMs on purpose
  before training). `total` is the device's memory from its properties, read once.
  Only the native `allocator_backend` supplies meaningful `inactive_split_bytes`
  (non-releasable inactive blocks), from the same snapshot as `reserved`.
- **NVML** (`"nvml"`), asked for by the writer thread and read through `pynvml` (the
  `nvidia-ml-py` package, the `nvml` extra) on a daemon thread of its own: temperature, SM
  clock, power and its limit, the volatile ECC counters, the current clock-event (throttle)
  reasons and the Xid events since the last reading. The device is found by its UUID.
- **Shared GPU activity** (`nvml.activity`, version 1), from a single utilization query.
  `system.activity_version` marks the request even before the first result. Completed
  counters, including Xid events, can arrive on a flush before the activity reading.
  `gpu_busy_pct` and `memory_activity_pct` are percentages of a preceding driver window
  of unknown duration. Neither is a per-job share, a byte rate or a capacity reading.
  `observed_at` is query completion in Unix seconds. The step, run, observing rank and
  attempt come from the enclosing record. The device alias is local to the run and
  `sample_id` orders samples in this observer's attempt. Failed values have reasons in
  `unavailable`. A missing sample says nothing about activity during that step.
- **Shared counters** (`nvml.activity.counters`, version 1), on the same one-second
  reservation. `energy_mj` and each `throttle_ns` are integer totals. Memory clock
  is in MHz. `throttle_at_us` gives the driver's Unix timestamps in microseconds,
  `observed_at` the poll completion in Unix seconds. `poll_id` counts actual polls,
  excluding skipped asks. `lifetime` identifies an observed segment of one handle
  within this attempt. It cannot prove there was no unobserved driver reset.
  `activity.unavailable.coordination` flags failure to finish a poll reservation
  after a measurement. It does not invalidate the returned readings.

An unavailable reader or individual legacy NVML counter is reported once and then left out.
Each activity query or optional counter stops on unsupported or denied access or two
consecutive failures. Other counters keep their own coverage.

A hung or slow driver call never holds the writer, and so never training: the writer never waits
for NVML (the author's decision on L2). Every NVML call is made on the NVML thread
(`SystemReadings`). Each flush attaches the newest reading that has finished and asks for the next,
so the first CUDA flush carries no NVML part. A result can span several flushes. `read_at`
is the wall-clock time the counters finished. A reading still in the driver longer than `NVML_SLOW_SECONDS`
(`NVML_OPEN_SECONDS` for the first, which opens NVML) is found at a later flush and written as the
note, and NVML is off for the session. The stuck thread is never joined and never asked again; if
its call ever returns, it shuts NVML down and exits. A reading that comes back in time but took over
`NVML_SLOW_SECONDS` inside NVML is kept, and NVML goes off after it.
"""

from __future__ import annotations

import hashlib
import math
import os
import queue
import stat
import struct
import tempfile
import threading
import time
from typing import Any, Callable

import torch

from .sink import _try_lock
from .tracker import warn_safely

THROTTLE_REASONS = {
    0x2: "applications_clocks",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal",
    0x40: "hw_thermal",
    0x80: "hw_power_brake",
    0x100: "display_clocks",
}
_IDLE = 0x1
NVML_SLOW_SECONDS = 2.0
NVML_OPEN_SECONDS = 10.0
XID_PER_READING = 64
_NVML_ERROR_TIMEOUT = 10
_ACTIVITY_FIELDS = ("gpu_busy_pct", "memory_activity_pct")
# NVML clock-event counters, in ns. Older bindings assign 251–253 to the
# last three symbols. Current drivers use those IDs for power smoothing.
_THROTTLE_FIELDS = {
    "sw_power_cap": ("NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP", 74),
    "sync_boost": ("NVML_FI_DEV_CLOCKS_EVENT_REASON_SYNC_BOOST", 76),
    "sw_thermal": ("NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN", 269),
    "hw_thermal": ("NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN", 270),
    "hw_power_brake": ("NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN", 271),
}


def _activity_error(error: BaseException) -> str:
    code = getattr(error, "value", None)
    if code == 3 or isinstance(error, (AttributeError, ImportError)):
        return "unsupported"
    if code == 4 or isinstance(error, PermissionError):
        return "denied"
    if code == _NVML_ERROR_TIMEOUT or isinstance(error, TimeoutError):
        return "timeout"
    return "driver_error"


def _reason(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _cuda_device_type(device: torch.device) -> bool:
    """Whether `device` is a CUDA device, from its type alone: no CUDA call."""
    return device.type == "cuda"


def _cuda_device(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return device.index if device.index is not None else torch.cuda.current_device()


class CudaMemory:
    """The caching allocator's counters for one device. Read on the training thread."""

    def __init__(self, device: torch.device) -> None:
        self.unavailable: str | None = None
        self._reported = False
        self.index: int | None = None
        self.total: int | None = None
        self._base_retries = 0
        self._base_ooms = 0
        try:
            index = _cuda_device(device)
            if index is None:
                self.unavailable = f"the model is on {device.type}, not a CUDA device"
                return
            self.index = index
            self.total = int(torch.cuda.get_device_properties(index).total_memory)
            stats = self._stats()
            if stats:
                self._base_retries = int(stats.get("num_alloc_retries", 0))
                self._base_ooms = int(stats.get("num_ooms", 0))
        except Exception as error:  # noqa: BLE001
            self.unavailable = _reason(error)

    def _stats(self) -> dict[str, Any]:
        return torch.cuda.memory_stats_as_nested_dict(self.index)

    def read(self) -> dict[str, Any] | None:
        """The reading, `{"unavailable": reason}` the first time it cannot be taken, then None."""
        if self.unavailable is None:
            try:
                stats = self._stats()
                if not stats:
                    return None
                out = {
                    "device": self.index,
                    "allocated": int(stats["allocated_bytes"]["all"]["current"]),
                    "reserved": int(stats["reserved_bytes"]["all"]["current"]),
                    "peak_allocated": int(stats["allocated_bytes"]["all"]["peak"]),
                    "total": self.total,
                    "alloc_retries": int(stats.get("num_alloc_retries", 0)) - self._base_retries,
                    "ooms": int(stats.get("num_ooms", 0)) - self._base_ooms,
                }
                try:
                    backend = torch.cuda.get_allocator_backend()
                    if backend in ("native", "cudaMallocAsync"):
                        out["allocator_backend"] = backend
                    if backend == "native":
                        split = stats["inactive_split_bytes"]["all"]["current"]
                        if type(split) is int and 0 <= split <= out["reserved"]:
                            out["inactive_split_bytes"] = split
                except Exception:  # noqa: BLE001  optional statistics must not disable the allocator
                    pass
                return out
            except Exception as error:  # noqa: BLE001
                self.unavailable = _reason(error)
        if self._reported:
            return None
        self._reported = True
        return {"unavailable": self.unavailable}


def _import_pynvml() -> Any:
    import pynvml

    return pynvml


class Nvml:
    """NVML readings for one CUDA device. Opened, read and closed on the NVML thread only
    (`SystemReadings`)."""

    def __init__(self, device: torch.device, *, activity: bool = False) -> None:
        self._device = device
        self._activity = activity
        self.uuid: str | None = None
        self._reset = False
        self.failure = "driver_error"
        self._nvml: Any = None
        self._handle: Any = None
        self._events: Any = None
        self._opened = False
        self.unavailable: str | None = None
        self._reported = False
        self._off: set[str] = set()
        self._failed: dict[str, str] = {}

    def _opening_error(self, error: Exception) -> str:
        self.failure = _activity_error(error)
        return self.failure if self._activity else _reason(error)

    def _open(self) -> None:
        self._opened = True
        index = _cuda_device(self._device)
        if index is None:
            self.unavailable = f"the model is on {self._device.type}, not a CUDA device"
            return
        try:
            nvml = _import_pynvml()
        except Exception as error:  # noqa: BLE001
            self.unavailable = f"pynvml is not installed (pip install nvidia-ml-py): {self._opening_error(error)}"
            return
        try:
            nvml.nvmlInit()
        except Exception as error:  # noqa: BLE001
            self.unavailable = f"nvmlInit failed: {self._opening_error(error)}"
            return
        self._nvml = nvml
        failure = "unsupported"
        try:
            resolved = self._find_handle(nvml, index)
        except Exception as error:  # noqa: BLE001
            resolved = None
            failure = _activity_error(error)
        if resolved is None:
            self.failure = failure
            self.unavailable = f"no NVML device for cuda:{index}: {self.failure}"
            self.close()
            return
        self._handle, self.uuid = resolved
        try:
            events = nvml.nvmlEventSetCreate()
            try:
                nvml.nvmlDeviceRegisterEvents(self._handle, nvml.nvmlEventTypeXidCriticalError, events)
            except Exception:
                nvml.nvmlEventSetFree(events)
                raise
            self._events = events
        except Exception as error:  # noqa: BLE001
            self._fail("xid", error)

    @staticmethod
    def _find_handle(nvml: Any, index: int) -> tuple[Any, str] | None:
        """Return only a matched handle and UUID. An ordinal can resolve an instance to its parent."""
        uuid = getattr(torch.cuda.get_device_properties(index), "uuid", None)
        if not uuid:
            return None
        text = str(uuid)
        alternate = None
        if not text.startswith(("GPU-", "MIG-")):
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").lower().split(",")
            if f"mig-{text.lower()}" in visible:
                text = f"MIG-{text}"
            elif index < len(visible) and visible[index].startswith("mig-"):
                return None
            else:
                alternate = f"MIG-{text}"
                text = f"GPU-{text}"
        try:
            handle = nvml.nvmlDeviceGetHandleByUUID(text)
        except nvml.NVMLError as error:
            if alternate is None or error.value != 6:  # NVML_ERROR_NOT_FOUND
                raise
            text = alternate
            handle = nvml.nvmlDeviceGetHandleByUUID(text)
        if handle is None:
            return None
        get_uuid = getattr(nvml, "nvmlDeviceGetUUID", None)
        if get_uuid is not None:
            try:
                found = get_uuid(handle)
            except Exception:  # noqa: BLE001  the direct UUID lookup already identified the device
                found = None
            if isinstance(found, bytes):
                found = found.decode("ascii")
            if found and found.lower() != text.lower():
                return None
        return handle, text[:4] + text[4:].lower()

    def _driver_error(self, error: BaseException) -> str:
        # Uninitialized, driver not loaded, GPU lost, reset required.
        if getattr(error, "value", None) in (1, 9, 15, 16):
            self._reset = True
        return _activity_error(error)

    def _fail(self, metric: str, error: BaseException) -> None:
        self._off.add(metric)
        self._failed[metric] = self._driver_error(error) if self._activity else _reason(error)

    def _metric(self, out: dict[str, Any], metric: str, read: Any) -> None:
        if metric in self._off:
            return
        try:
            out[metric] = read()
        except Exception as error:  # noqa: BLE001
            self._fail(metric, error)

    def read(self) -> dict[str, Any] | None:
        """The reading, `{"unavailable": reason}` the first time NVML cannot be used, then None.
        None too once every metric has failed: the reading that saw them fail listed them."""
        self._failed: dict[str, str] = {}
        if not self._opened:
            self._open()
        if self.unavailable is not None:
            if self._reported:
                return None
            self._reported = True
            return {"unavailable": self.unavailable}
        nvml, handle = self._nvml, self._handle
        started = time.monotonic()
        out: dict[str, Any] = {}
        self._metric(out, "temperature_c", lambda: int(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)))
        self._metric(out, "sm_clock_mhz", lambda: int(nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM)))
        self._metric(out, "power_w", lambda: nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
        self._metric(out, "power_limit_w", lambda: nvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0)
        self._metric(out, "ecc_uncorrected", lambda: int(nvml.nvmlDeviceGetTotalEccErrors(
            handle, nvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, nvml.NVML_VOLATILE_ECC)))
        self._metric(out, "ecc_corrected", lambda: int(nvml.nvmlDeviceGetTotalEccErrors(
            handle, nvml.NVML_MEMORY_ERROR_TYPE_CORRECTED, nvml.NVML_VOLATILE_ECC)))
        self._metric(out, "throttle", lambda: _throttle_names(self._reasons(nvml, handle)))
        if self._events is not None and "xid" not in self._off:
            self._metric(out, "xid", self._drain_xid)
        if self._failed:
            out["unavailable"] = self._failed
        if time.monotonic() - started > NVML_SLOW_SECONDS:
            self.failure = "timeout"
            self.unavailable = f"an NVML reading took over {NVML_SLOW_SECONDS:g} s; NVML is off for this session"
            self.close()
        return out or None

    @staticmethod
    def _reasons(nvml: Any, handle: Any) -> int:
        reasons = getattr(nvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
        if reasons is None:
            reasons = nvml.nvmlDeviceGetCurrentClocksThrottleReasons
        return int(reasons(handle))

    def _drain_xid(self) -> list[int]:
        nvml, found = self._nvml, []
        for _ in range(XID_PER_READING):
            try:
                event = nvml.nvmlEventSetWait_v2(self._events, 0)
            except nvml.NVMLError as error:
                if getattr(error, "value", None) == _NVML_ERROR_TIMEOUT:
                    break
                raise
            found.append(int(event.eventData))
        return found

    def close(self) -> None:
        nvml, self._nvml = self._nvml, None
        if nvml is None:
            return
        try:
            if self._events is not None:
                nvml.nvmlEventSetFree(self._events)
        except Exception:  # noqa: BLE001
            pass
        self._events = None
        try:
            nvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def _throttle_names(mask: int) -> list[str]:
    mask &= ~_IDLE
    names = [name for bit, name in THROTTLE_REASONS.items() if mask & bit]
    rest = mask & ~sum(THROTTLE_REASONS)
    if rest:
        names.append(hex(rest))
    return names


def _stamp(file: Any, when: float | None) -> None:
    """The ninth byte marks an outstanding query until its whole timestamp is committed."""
    if when is None:
        file.truncate(9)
        return
    file.seek(0)
    if file.write(struct.pack("d", when)) != 8:
        raise OSError
    file.truncate(8)


def _poll_activity(query: Callable[[], dict[str, Any]], uuid: str) -> dict[str, Any] | None:
    """At most one outstanding pair per device across local observers sharing a user
    and temporary directory. Keep only a monotonic timestamp. A busy lock or a recent
    query skips this poll. Never query without coordination."""
    import fcntl

    directory = os.path.join(tempfile.gettempdir(), f"tensorquill-nvml-{os.getuid()}")
    os.makedirs(directory, mode=0o700, exist_ok=True)
    info = os.lstat(directory)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError
    path = os.path.join(directory, hashlib.sha256(uuid.encode()).hexdigest())
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b", buffering=0) as stamp:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError
        lock, error = _try_lock(stamp)
        if lock == "busy":
            return None
        if lock != "held":
            raise OSError from error
        try:
            saved = stamp.read(9)
            now = time.monotonic()
            if len(saved) == 9:
                # The previous owner left no usable completion time. Wait a full interval.
                _stamp(stamp, now)
                return None
            if saved:
                previous, = struct.unpack("d", saved)
                if not math.isfinite(previous):
                    raise ValueError
                if 0 <= now - previous < 1:
                    return None
            _stamp(stamp, None)
            try:
                return query()
            finally:
                _stamp(stamp, time.monotonic())
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)


class _DeviceCounters:
    """One additional set of counters per coordinated device poll."""

    def __init__(self) -> None:
        self.poll_id = 0
        self.lifetime = 1
        self.off: set[str] = set()
        self.failed: set[str] = set()

    @property
    def stopped(self) -> bool:
        return len(self.off) == 2 + len(_THROTTLE_FIELDS)

    def _fail(self, reader: Nvml, out: dict[str, Any], name: str, error: Exception) -> None:
        cause = reader._driver_error(error)
        out.setdefault("unavailable", {})[name] = cause
        if name in self.failed or cause in ("denied", "unsupported"):
            self.off.add(name)
        self.failed.add(name)

    def read(self, reader: Nvml, ask: _Ask, sample: dict[str, Any]) -> dict[str, Any]:
        nvml, handle = reader._nvml, reader._handle
        self.poll_id += 1
        if reader._reset:
            self.lifetime += 1
            reader._reset = False
        out: dict[str, Any] = {"version": 1, "poll_id": self.poll_id}

        def before(name: str) -> bool:
            """Publish immutable progress for a writer that times out during the next call."""
            if ask.cancelled:
                return False
            partial = {**out, "observed_at": time.time(),
                       "unavailable": {**out.get("unavailable", {}), name: "timeout"}}
            ask.partial = {**sample, "counters": partial}
            return True

        for name, get in (
            ("energy_mj", lambda: nvml.nvmlDeviceGetTotalEnergyConsumption(handle)),
            ("memory_clock_mhz", lambda: nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_MEM)),
        ):
            if name in self.off:
                continue
            if not before(name):
                return out
            try:
                value = get()
                missing = (1 << (32 if name == "memory_clock_mhz" else 64)) - 1
                if type(value) is not int or not 0 <= value < missing:
                    raise ValueError
                out[name] = value
                self.failed.discard(name)
            except Exception as error:  # noqa: BLE001
                self._fail(reader, out, name, error)
        if before("throttle_ns"):
            self._durations(reader, out)
        if not reader._reset:
            out["lifetime"] = self.lifetime
        out["observed_at"] = time.time()
        return out

    def _durations(self, reader: Nvml, out: dict[str, Any]) -> None:
        nvml, handle = reader._nvml, reader._handle
        fields = {}
        for reason, (symbol, key) in _THROTTLE_FIELDS.items():
            name = f"throttle_ns.{reason}"
            if name in self.off:
                continue
            if getattr(nvml, symbol, None) != key:
                self._fail(reader, out, name, AttributeError())
            else:
                fields[reason] = key
        if not fields:
            return
        try:
            values = nvml.nvmlDeviceGetFieldValues(handle, list(fields.values()))
        except Exception as error:  # noqa: BLE001
            for reason in fields:
                self._fail(reader, out, f"throttle_ns.{reason}", error)
            return
        for index, (reason, key) in enumerate(fields.items()):
            name = f"throttle_ns.{reason}"
            try:
                field = values[index]
                if field.fieldId != key or type(field.nvmlReturn) is not int:
                    raise ValueError
                if field.nvmlReturn != 0:
                    raise nvml.NVMLError(field.nvmlReturn)
                if field.valueType != nvml.NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
                    raise ValueError
                total, stamp = field.value.ullVal, field.timestamp
                if (type(total) is not int or not 0 <= total < (1 << 64) - 1
                        or type(stamp) is not int or not 0 < stamp < 1 << 63):
                    raise ValueError
                out.setdefault("throttle_ns", {})[reason] = total
                out.setdefault("throttle_at_us", {})[reason] = stamp
                self.failed.discard(name)
            except Exception as error:  # noqa: BLE001
                self._fail(reader, out, name, error)


class _Activity:
    """One observer. Keep no history or cached sample to repeat on a later flush."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.counters = _DeviceCounters()
        self.off = False
        self.errors = 0
        self.rates_off = False
        self.poll_errors = 0
        self.slow = False
        self.last: float | None = None
        self.warned: set[str] = set()

    def sample(self, uuid: str | None, sequence: int, failure: str | None = None,
               observed_at: float | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": 1, "source": "nvml", "scope": "shared", "sample_id": sequence,
            "observed_at": time.time() if observed_at is None else observed_at, "clock": "unix_seconds", "window": None,
        }
        if uuid is not None:
            out["device"] = hashlib.sha256(f"{self.run_id}\0{uuid}".encode()).hexdigest()[:24]
        if failure:
            out["unavailable"] = dict.fromkeys(_ACTIVITY_FIELDS, failure)
        return out

    def requested(self) -> tuple[str, ...]:
        """Snapshot the next outstanding fields before the worker can disable any of them."""
        if self.off:
            return ()
        if not self.rates_off:
            return _ACTIVITY_FIELDS
        names = ["energy_mj", "memory_clock_mhz", *(f"throttle_ns.{reason}" for reason in _THROTTLE_FIELDS)]
        return tuple(name for name in names if name not in self.counters.off)

    def missed(self, uuid: str | None, sequence: int, cause: str, ask: _Ask) -> dict[str, Any]:
        if ask.activity_requested == _ACTIVITY_FIELDS:
            return self.sample(uuid, sequence, cause)
        out = self.sample(uuid, sequence)
        out["counters"] = {"version": 1, "unavailable": dict.fromkeys(ask.activity_requested, cause)}
        return out

    def read(self, reader: Nvml, sequence: int, ask: _Ask) -> dict[str, Any] | None:
        if self.off:
            return None
        uuid = reader.uuid
        if self.slow:
            self.off = True
            return self.missed(uuid, sequence, "timeout", ask)
        if reader.unavailable is not None or uuid is None or uuid.startswith("MIG-"):
            self.off = True
            return self.missed(uuid, sequence, reader.failure if reader.unavailable else "unsupported", ask)
        now = time.monotonic()
        if self.last is not None and 0 <= now - self.last < 1:
            return None
        completed = None

        def query() -> dict[str, Any]:
            nonlocal completed
            started = time.monotonic()
            if self.rates_off:
                out = self.sample(uuid, sequence)
            else:
                out = self._rates(reader, sequence)
            if not self.counters.stopped:
                out["counters"] = self.counters.read(reader, ask, out)
                if self.rates_off and "unavailable" not in out:
                    out["observed_at"] = out["counters"]["observed_at"]
            self.slow = time.monotonic() - started > NVML_SLOW_SECONDS
            self.off = self.rates_off and self.counters.stopped
            completed = out
            ask.partial = completed
            return out

        try:
            result = _poll_activity(query, uuid)
        except Exception as error:  # noqa: BLE001
            # A failed unlock or timestamp write cannot replace a completed driver's result.
            failure = _activity_error(error)
            self.poll_errors += 1
            if completed is not None and not self.off:
                missed = {**completed.get("unavailable", {}), "coordination": failure}
                completed = {**completed, "unavailable": missed}
            self.off = self.off or failure in ("denied", "unsupported") or self.poll_errors >= 2
            self.last = now
            return completed or self.missed(uuid, sequence, failure, ask)
        if result is not None:
            self.last = now
            self.poll_errors = 0
        return result

    def _rates(self, reader: Nvml, sequence: int) -> dict[str, Any]:
        try:
            rates = reader._nvml.nvmlDeviceGetUtilizationRates(reader._handle)
        except Exception as error:  # noqa: BLE001
            failure = reader._driver_error(error)
            self.errors += 1
            self.rates_off = failure in ("denied", "unsupported") or self.errors >= 2
            return self.sample(reader.uuid, sequence, failure)
        out = self.sample(reader.uuid, sequence)
        for name, attr in zip(_ACTIVITY_FIELDS, ("gpu", "memory")):
            value = getattr(rates, attr, None)
            if type(value) is int and 0 <= value <= 100:
                out[name] = value
            else:
                out.setdefault("unavailable", {})[name] = "driver_error"
        self.errors = self.errors + 1 if len(out.get("unavailable", {})) == 2 else 0
        self.rates_off = self.errors >= 2
        return out


class SystemPart(dict):
    """The memory part read at a flush, waiting in the writer queue for its NVML part."""


class _Ask:
    """One reading the writer thread asks of the NVML thread. The writer never waits on it: it looks
    at `done` at its next flush (`SystemReadings._take`)."""

    __slots__ = ("done", "reading", "activity", "activity_requested", "uuid", "off", "asked", "first",
                 "cancelled", "partial")

    def __init__(self, first: bool, activity_requested: tuple[str, ...], uuid: str | None) -> None:
        self.done = threading.Event()
        self.cancelled = False
        self.partial: dict[str, Any] | None = None
        self.activity_requested = activity_requested
        self.reading: dict[str, Any] | None = None
        self.activity: dict[str, Any] | None = None
        self.uuid = uuid
        self.off = False
        self.asked = time.monotonic()
        self.first = first

    def take_counters(self) -> dict[str, Any] | None:
        """The sampler publishes the completed counters once. Only the writer consumes them."""
        reading = self.reading
        if reading is not None:
            self.reading = None
        return reading


class SystemReadings:
    """One session's readings: CUDA memory at each flush on the training thread, NVML asked for by the
    writer thread and read on the NVML thread, a daemon thread started by the first `write` on a CUDA
    model. Once that thread exists, only it touches `self.nvml`.

    The writer never waits for NVML (the author's decision on L2). Each `write` attaches the newest
    reading that has finished and was not attached yet, then asks for the next one if none is in
    flight. So the first CUDA flush carries no NVML part. `read_at` is the wall-clock time the counters
    finished, so a reader can place it. A reading still in the driver longer than
    `NVML_SLOW_SECONDS` (`NVML_OPEN_SECONDS` for the first) is found at a later flush, never waited
    for: that flush writes the note once and NVML is off for the session."""

    def __init__(self, device: torch.device, *, run_id: str | None = None) -> None:
        self._activity = _Activity(run_id) if run_id is not None and _cuda_device_type(device) else None
        self._request_pending = run_id is not None
        self._sequence = 0
        self.memory = CudaMemory(device)
        self.nvml = Nvml(device, activity=self._activity is not None)
        self._cuda = _cuda_device_type(device)
        self._asks: queue.SimpleQueue[_Ask | None] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._pending: _Ask | None = None
        self._off = False
        self._stuck = False
        self._closed = False

    def flush(self) -> SystemPart:
        """On the training thread, when a block is flushed: the memory part."""
        reading = self.memory.read()
        return SystemPart() if reading is None else SystemPart(cuda=reading)

    def write(self, system: dict[str, Any]) -> dict[str, Any] | None:
        """On the writer thread: add the newest finished NVML part to what `flush` read. Never waits.
        None when empty."""
        reading = self._take()
        flushed = isinstance(system, SystemPart)
        system = dict(system)
        if reading is not None:
            if self._activity is not None:
                sample = reading.get("activity", {})
                failures = {**sample.get("unavailable", {}), **sample.get("counters", {}).get("unavailable", {})}
                if sample and self._stuck:
                    failures["worker"] = "timeout"
                for cause in failures.values():
                    if cause not in self._activity.warned:
                        self._activity.warned.add(cause)
                        warn_safely(f"TensorQuill: NVML device activity unavailable ({cause}).")
            system["nvml"] = reading
        if flushed and (self._request_pending or (self._activity is not None and system)):
            system["activity_version"] = 1
            self._request_pending = False
        return system or None

    def _take(self) -> dict[str, Any] | None:
        """On the writer thread: the reading that finished since the last flush (or the note), and the
        next one asked for. Nothing here waits."""
        if self._off or self._closed:
            return None
        if not self._cuda:
            self._off = True
            return self.nvml.read()
        reading = None
        pending = self._pending
        if pending is not None:
            if not pending.done.is_set():
                partial = pending.partial
                counters = pending.take_counters()
                uuid = pending.uuid
                bound = NVML_OPEN_SECONDS if pending.first else NVML_SLOW_SECONDS
                if time.monotonic() - pending.asked <= bound:
                    return counters
                self._off = self._stuck = True
                pending.cancelled = True
                self._pending = None
                self._asks.put(None)
                label = "the first NVML reading, which opens NVML," if pending.first else "an NVML reading"
                note = dict(counters or {})
                if isinstance(note.get("unavailable"), dict):
                    note["metric_unavailable"] = note["unavailable"]
                note["unavailable"] = f"{label} took over {bound:g} s; NVML is off for this session"
                if self._activity is not None and pending.activity_requested:
                    note["activity"] = partial or self._activity.missed(uuid, self._sequence, "timeout", pending)
                return note
            self._pending = None
            reading = pending.take_counters()
            if pending.activity is not None:
                reading = {**(reading or {}), "activity": pending.activity}
            if pending.off:
                self._off = True
                self._asks.put(None)
                return reading
        first = self._thread is None
        if first:
            thread = threading.Thread(target=self._serve, name="tensorquill-nvml", daemon=True)
            try:
                thread.start()
            except Exception as error:  # noqa: BLE001
                self._off = True
                if self._activity is not None:
                    return {"unavailable": "the NVML thread did not start",
                            "activity": self._activity.sample(None, 1, "driver_error")}
                return {"unavailable": f"the NVML thread did not start: {_reason(error)}"}
            self._thread = thread
        self._sequence += 1
        requested = self._activity.requested() if self._activity is not None else ()
        self._pending = _Ask(first, requested, pending.uuid if pending is not None else None)
        self._asks.put(self._pending)
        return reading

    def _serve(self) -> None:
        """The NVML thread: every NVML call of the session is made here."""
        try:
            while True:
                ask = self._asks.get()
                if ask is None or self._closed or self._stuck:
                    return
                try:
                    reading = self._read()
                    if reading is not None and set(reading) - {"unavailable"}:
                        reading["read_at"] = time.time()
                    ask.uuid = self.nvml.uuid
                    ask.reading = reading
                    if self._activity is not None and not self._closed and not self._stuck:
                        ask.activity = self._activity.read(self.nvml, self._sequence, ask)
                    ask.off = self.nvml.unavailable is not None and self.nvml._reported
                finally:
                    ask.done.set()
        finally:
            self.nvml.close()

    def _read(self) -> dict[str, Any] | None:
        """On the NVML thread: one reading, the note when it fails."""
        try:
            return self.nvml.read()
        except Exception as error:  # noqa: BLE001
            self.nvml.unavailable = _reason(error)
            self.nvml.close()
            reading = None if self.nvml._reported else {"unavailable": self.nvml.unavailable}
            self.nvml._reported = True
            return reading

    def close(self) -> None:
        """On the writer thread, at the end: the NVML thread shuts NVML down and exits. It is waited for
        at most `NVML_SLOW_SECONDS`, and not at all for an unfinished activity poll. A reading that
        finished after the last flush is dropped: no record is left to carry it."""
        if self._closed:
            return
        self._closed = True
        if self._pending is not None:
            self._pending.cancelled = True
        if self._thread is None:
            return
        if not self._off:
            self._asks.put(None)
        if not self._stuck and (self._activity is None or self._pending is None or self._pending.done.is_set()):
            self._thread.join(NVML_SLOW_SECONDS)
