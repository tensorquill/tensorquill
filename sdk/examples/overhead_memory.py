"""What an arm of the overhead harness costs in memory, and whether that is safe: the readings and their verdicts.

**The readings**, each taken outside the timed steps (before the first window and after each window's last
timestamp), none of which waits for the device:

- `device`: the CUDA allocator's own counters, `torch.cuda.memory_allocated`, `memory_reserved`,
  `max_memory_allocated`, `max_memory_reserved` (the peaks reset with `reset_peak_memory_stats` before the first
  window) and `memory_stats()`'s `num_ooms` and `num_alloc_retries`.
- `host_pinned`: the CUDA host allocator's counters from `torch.cuda.memory.host_memory_stats()`, which PyTorch
  2.6 does not have (2.15.0 does). Its peaks are PyTorch's best-effort figure, and its bytes are of blocks rounded
  up to a power of two.
- `supplementary_process_memory`: `VmRSS` and `VmLck` of `/proc/self/status`, on Linux. A figure of the whole
  process, never read as pinned bytes and part of no ceiling.
- `supplementary_host_heap`: memray's peak, only in a run that asked for it, which judges no timing.

A reading that could not be made is None beside its reason, never zero.

**The verdicts** (`judge_memory`), an arm against its baseline in the same round, every round: no out-of-memory
error in the arm's process, no allocator retry more than the baseline's (both counted over the whole process), and
no leak (allocated bytes higher after every window, at least three windows, by more in all than the baseline's own
growth). A ceiling is judged only when one is given: the arm's peak of allocated device bytes, or of the host
allocator's `allocated_bytes.peak`, over its baseline's, in the worst round; the reserved peak is recorded and not
judged. Anything a verdict needs that is missing makes it "cannot tell"; a rejection seen in one round stands. An arm
whose transfer fell back from what its session resolved did not measure the capture asked for and cannot be told,
and when the identical capture-off arm fails a check against `off`, no other arm is called met.

**The capture's own buffers** (`capture_buffers`): the ring, the staging tensor of a full block and the kept pinned
buffers, from the counts alone. The device figure is a floor on what capture adds, not an estimate of it: a
compiled model's hooks allocate more. The staging figure takes a loss logged each step as one float64, as a flush
on the CPU moved it.

**What has been run.** On Dec 25, 2026, on an Apple M-series CPU with PyTorch 2.15.0: the arithmetic against a live
session's buffers and a flush through the tests' stand-in for the CUDA copier, and every reading and verdict against
planted counters. Nothing here has been read on a GPU. Only a GPU run can show the counters themselves, that the
pinned buffers appear in the host allocator's statistics, how wide a logged loss is on the device under BF16, and
what any delta is. memray's reader has been run against a stand-in only, never against memray itself.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Mapping

MIB = 2 ** 20
SUPPLEMENTARY_NOTE = "Supplementary OS process metric; NOT equated with CUDA pinned allocator usage"
HOST_HEAP_NOTE = ("Supplementary host heap reading by memray, from a run of its own; part of no ceiling and NOT "
                  "equated with CUDA pinned allocator usage")
HOST_SOURCE = "torch.cuda.memory.host_memory_stats"
HOST_COUNTERS = ("allocated_bytes.current", "allocated_bytes.peak", "active_bytes.current", "active_bytes.peak",
                 "allocations.current", "allocations.peak", "num_host_alloc", "num_host_free",
                 "host_alloc_time.total", "host_alloc_time.max", "host_alloc_time.count")
PROCESS_SOURCE = "/proc/self/status"
PROCESS_FIELDS = ("VmRSS", "VmLck")
MEMRAY_PLATFORMS = ("linux", "darwin")
MIN_GROWTH_WINDOWS = 3
TWIN = "off-again"  # the harness's identical capture-off arm
LOGGED_LOSS_BYTES = 8  # a loss logged each step is moved as one float64 (seen on the CPU stand-in; not on a GPU)
MET, NOT_MET, CANNOT_TELL, REPORTED = "met", "not met", "cannot tell", "reported"


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _amount(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return value


def _lacking(name: str) -> str:
    return f"{name} unavailable on this PyTorch version"


def _call(owner: Any, name: str, said: str) -> tuple[Any, str | None]:
    call = getattr(owner, name, None)
    if call is None:
        return None, _lacking(said)
    try:
        return call(), None
    except Exception as error:  # noqa: BLE001  # a reading that fails is a missing reading, said
        return None, f"{said}() raised {type(error).__name__}: {error}"


# ---- the readings ----------------------------------------------------------------------------


def device_counters(cuda: Any, device_type: str, *, peaks: bool = False) -> dict[str, Any]:
    if device_type != "cuda":
        return {"available": False, "reason": f"the device counters are CUDA's allocator's: this arm ran on {device_type}"}
    out: dict[str, Any] = {"available": True}
    missing: dict[str, str] = {}
    reads = [("allocated_bytes", "memory_allocated"), ("reserved_bytes", "memory_reserved")]
    if peaks:
        reads += [("allocated_peak_bytes", "max_memory_allocated"), ("reserved_peak_bytes", "max_memory_reserved")]
    for key, name in reads:
        value, why = _call(cuda, name, f"torch.cuda.{name}")
        out[key] = _count(value)
        if out[key] is None:
            missing[key] = why or f"torch.cuda.{name}() gave {value!r}, not a count of bytes"
    stats, why = _call(cuda, "memory_stats", "torch.cuda.memory_stats")
    for key, stat in (("ooms", "num_ooms"), ("alloc_retries", "num_alloc_retries")):
        value = stats.get(stat) if isinstance(stats, Mapping) else None
        out[key] = _count(value)
        if out[key] is None:
            missing[key] = why or f"torch.cuda.memory_stats()[{stat!r}] is {value!r}, not a count"
    if missing:
        out["unavailable"] = missing
    return out


def reset_device_peaks(cuda: Any, device_type: str) -> dict[str, Any]:
    if device_type != "cuda":
        return {"reset": False, "reason": f"the device counters are CUDA's allocator's: this arm ran on {device_type}"}
    _, why = _call(cuda, "reset_peak_memory_stats", "torch.cuda.reset_peak_memory_stats")
    return {"reset": True} if why is None else {"reset": False, "reason": why}


def host_counters(cuda: Any) -> dict[str, Any]:
    """The approved counters of CUDA's pinned host allocator, or why there are none."""
    stats, why = _call(getattr(cuda, "memory", None), "host_memory_stats", HOST_SOURCE)
    if why is not None:
        return {"available": False, "reason": why}
    if not isinstance(stats, Mapping) or not stats:
        return {"available": False, "reason": f"{HOST_SOURCE}() gave no counters: CUDA is not initialised in this "
                                              "process, or this build has no host allocator statistics"}
    out: dict[str, Any] = {"available": True, "source": HOST_SOURCE}
    missing = {}
    for key in HOST_COUNTERS:
        out[key] = _amount(stats.get(key))
        if out[key] is None:
            missing[key] = f"{HOST_SOURCE}()[{key!r}] is {stats.get(key)!r}, not a count"
    if missing:
        out["unavailable"] = missing
    return out


def reset_host_peaks(cuda: Any) -> dict[str, Any]:
    name = "torch.cuda.memory.reset_peak_host_memory_stats"
    _, why = _call(getattr(cuda, "memory", None), "reset_peak_host_memory_stats", name)
    return {"reset": True} if why is None else {"reset": False, "reason": why}


def process_memory(platform: str | None = None, status_text: str | None = None) -> dict[str, Any]:
    platform = sys.platform if platform is None else platform
    out: dict[str, Any] = {"available": False, "note": SUPPLEMENTARY_NOTE}
    if not platform.startswith("linux"):
        return {**out, "reason": f"{PROCESS_SOURCE} is Linux's: this platform is {platform}"}
    if status_text is None:
        try:
            status_text = Path(PROCESS_SOURCE).read_text()
        except OSError as error:
            return {**out, "reason": f"{PROCESS_SOURCE} could not be read ({type(error).__name__}: {error})"}
    lines = dict(line.split(":", 1) for line in status_text.splitlines() if ":" in line)
    out.update(available=True, source=PROCESS_SOURCE)
    missing = {}
    for field in PROCESS_FIELDS:
        words = lines.get(field, "").split()
        size = int(words[0]) * 1024 if len(words) == 2 and words[0].isdigit() and words[1] == "kB" else None
        out[f"{field}_bytes"] = size
        if size is None:
            missing[f"{field}_bytes"] = f"{PROCESS_SOURCE} has no {field} line in kB"
    if missing:
        out["unavailable"] = missing
    return out


def host_heap_unavailable(platform: str | None = None) -> str | None:
    """Why memray cannot be used here, or None when it can. memray is imported only by the functions that use it."""
    platform = sys.platform if platform is None else platform
    if not platform.startswith(MEMRAY_PLATFORMS):
        return f"memray runs on Linux and macOS only: this platform is {platform}"
    try:
        import memray  # noqa: F401
    except ImportError:
        return "memray is not installed in this environment"
    return None


def host_heap_tracker(path: Path, *, asked: bool, platform: str | None = None) -> tuple[Any, str | None]:
    """memray's tracker writing to `path`, or None and why."""
    if not asked:
        return None, "memray was not asked for (--memray): it slows the process it measures, so it has a run of its own"
    why = host_heap_unavailable(platform)
    if why is not None:
        return None, why
    import memray

    try:
        return memray.Tracker(str(path)), None
    except Exception as error:  # noqa: BLE001
        return None, f"memray.Tracker raised {type(error).__name__}: {error}"


def host_heap_reading(path: Path) -> dict[str, Any]:
    try:
        import memray

        metadata = memray.FileReader(str(path)).metadata
    except Exception as error:  # noqa: BLE001
        return {"available": False, "note": HOST_HEAP_NOTE,
                "reason": f"memray's file could not be read ({type(error).__name__}: {error})"}
    return {"available": True, "tool": "memray", "version": getattr(memray, "__version__", None), "note": HOST_HEAP_NOTE,
            "peak_bytes": _count(getattr(metadata, "peak_memory", None)),
            "allocations": _count(getattr(metadata, "total_allocations", None))}


class PlantedAllocator:
    """`torch.cuda`'s counters with planted values, for the harness's own tests on a CPU: `ooms`, `retries`, and
    `leak`, the bytes the allocated figure rises by at each reading, `peak`, the bytes over 2,000 of the allocated
    peak. It has no host allocator statistics, as PyTorch 2.6 has none, unless the plan gives `host_peak`, the peak
    of pinned host bytes."""

    def __init__(self, plan: Mapping[str, Any]) -> None:
        self.plan, self.reads, self.memory = dict(plan), 0, None
        if "host_peak" in self.plan:
            self.memory = self

    def host_memory_stats(self) -> dict[str, Any]:
        return {**dict.fromkeys(HOST_COUNTERS, 0), "allocated_bytes.peak": self.plan["host_peak"]}

    def reset_peak_host_memory_stats(self) -> None:
        return None

    def memory_allocated(self) -> int:
        self.reads += 1
        return 1000 + int(self.plan.get("leak", 0)) * (self.reads - 1)

    def memory_reserved(self) -> int:
        return 4096

    def max_memory_allocated(self) -> int:
        return 2000 + int(self.plan.get("peak", 0))

    def max_memory_reserved(self) -> int:
        return 4096

    def memory_stats(self) -> dict[str, Any]:
        return {"num_ooms": self.plan.get("ooms", 0), "num_alloc_retries": self.plan.get("retries", 0)}

    def reset_peak_memory_stats(self) -> None:
        return None


class MemoryWatch:
    """One arm's readings: `begin` after the warm-up, `after_window` after each window's last timestamp, `end`."""

    def __init__(self, cuda: Any, device_type: str) -> None:
        self.cuda, self.device_type = cuda, device_type
        self.block: dict[str, Any] = {}

    def begin(self) -> None:
        device = device_counters(self.cuda, self.device_type)
        host = host_counters(self.cuda) if self.device_type == "cuda" else {
            "available": False, "reason": f"the host counters are CUDA's pinned allocator's: this arm ran on {self.device_type}"}
        process = process_memory()
        self.block = {
            "device": {k: device[k] for k in ("available", "reason") if k in device},
            "host_pinned": {k: host[k] for k in ("available", "reason", "source") if k in host},
            "supplementary_process_memory": {k: process[k] for k in ("available", "note", "reason", "source") if k in process},
        }
        if device["available"]:
            self.block["device"].update(peak_reset=reset_device_peaks(self.cuda, self.device_type),
                                        start=_values(device), after_each_window=[])
        if host["available"]:
            self.block["host_pinned"].update(peak_reset=reset_host_peaks(self.cuda), start=_values(host))
        if process["available"]:
            self.block["supplementary_process_memory"]["start"] = _values(process)

    def after_window(self) -> None:
        if self.block["device"]["available"]:
            self.block["device"]["after_each_window"].append(_values(device_counters(self.cuda, self.device_type)))

    def end(self) -> dict[str, Any]:
        device, host, process = (self.block["device"], self.block["host_pinned"],
                                 self.block["supplementary_process_memory"])
        if device["available"]:
            device["end"] = _values(device_counters(self.cuda, self.device_type, peaks=True))
            for key in ("ooms", "alloc_retries"):
                first, last = device["start"].get(key), device["end"].get(key)
                device[f"{key}_delta"] = None if first is None or last is None else last - first
        if host["available"]:
            host["end"] = _values(host_counters(self.cuda))
        if process["available"]:
            process["end"] = _values(process_memory())
        return self.block


def _values(reading: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in reading.items() if k not in ("available", "note", "source")}


def transfer_modes(init: Mapping[str, Any], manifest: Any, live: list[Any]) -> dict[str, Any]:
    """What the arm asked for (`pinned_flush` of its init, "default" when it gave none), what the session resolved
    (the manifest's `pinned_flush`), and what the live session said after init, after the timed steps and after
    close (`session.pinned_flush`)."""
    resolved = manifest.get("pinned_flush") if isinstance(manifest, Mapping) else None
    resolved = resolved if isinstance(resolved, bool) else None
    after = [value if isinstance(value, bool) else None for value in live]
    return {"requested": init.get("pinned_flush", "default"), "resolved": resolved, "live_after_init": after[0],
            "live_after_timed": after[1], "live_after_close": after[2],
            "fallback": None if resolved is None or None in after else any(value != resolved for value in after)}


# ---- the capture's own buffers ---------------------------------------------------------------


def _aligned(nbytes: int, align: int) -> int:
    return -(-nbytes // align) * align


def capture_buffers(*, every: int, layers: int, params: int, grad_columns: int | None, updates: bool,
                    count_widths: list[int], entropy_routers: int, logged_scalars: int, scalar_bytes: int,
                    entropy_bytes: int = 8, clip: bool = False) -> dict[str, int]:
    """The default capture's buffers in bytes, from the counts and the capture's own constants: the ring (`every`
    rows of each kind), the rows of the step in progress, the staging tensor of a full block (each part rounded up
    to the pinned path's alignment) and the pinned buffers the pool keeps. `grad_columns` is None with no gradient
    ring. The replica and probe rings are not counted. `clip` says whether a clip was recorded in the block."""
    from tensorquill.capture_routers import _ENTROPY_WIDTH
    from tensorquill.capture_stats import _SEEN
    from tensorquill.capture_transfer import _PINNED_ALIGN, _PINNED_MIN_BYTES, PINNED_BUFFERS

    act = layers * (_SEEN + 1) * 4
    grad_row = params * (grad_columns or 2) * 4
    grad = grad_row if grad_columns else 0
    update = params * 2 * 4 if updates else 0
    counts = sum(count_widths) * 8
    entropy = entropy_routers * _ENTROPY_WIDTH * entropy_bytes
    row = act + grad + 2 * 4 + update + counts + entropy
    parts = [every * (act + (grad if params else 0)), every * counts, every * entropy,
             every * 2 * 4 if clip else 0, every * update, every * logged_scalars * scalar_bytes]
    staging = sum(_aligned(part, _PINNED_ALIGN) for part in parts if part)
    buffer = max(_PINNED_MIN_BYTES, 1 << (max(staging, 1) - 1).bit_length())
    step_rows = act + grad_row + 2 * 4 + update + counts + entropy
    return {"ring_bytes": every * row, "step_rows_bytes": step_rows, "staging_bytes": staging,
            "pinned_buffer_bytes": buffer, "pinned_buffers_kept": PINNED_BUFFERS,
            "pinned_kept_bytes": PINNED_BUFFERS * buffer, "device_bytes_at_least": every * row + step_rows + staging}


def session_buffers(session: Any, *, logged_scalars: int, scalar_bytes: int) -> dict[str, Any]:
    """`capture_buffers` for a live session's counts, or why it was not worked out."""
    try:
        from tensorquill.capture_routers import _count_width

        if session._ring_spread is not None or session._ring_obs is not None:
            return {"available": False, "reason": "the replica and probe rings are not counted by this arithmetic"}
        has_ring = bool(session.grad_every or session.weight_every)
        sizes = capture_buffers(
            every=int(session.every), layers=len(session.layer_names), params=len(session.param_names),
            grad_columns=(4 if session.weight_every > 0 else 2) if has_ring else None, updates=bool(session.updates),
            count_widths=[_count_width(spec) for spec in session._routers.values()],
            entropy_routers=len(session._entropy_names), logged_scalars=logged_scalars, scalar_bytes=scalar_bytes,
            entropy_bytes=4 if session.device.type == "mps" else 8)
    except Exception as error:  # noqa: BLE001
        return {"available": False, "reason": f"the session's counts could not be read ({type(error).__name__}: {error})"}
    return {"available": True, **sizes}


def _nbytes(*tensors: Any) -> int:
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def observed_buffers(session: Any) -> dict[str, Any]:
    """The bytes of the session's ring tensors and of its rows for the step in progress, as allocated."""
    try:
        ring = _nbytes(session._ring_act, session._ring_grad, session._ring_clip, session._ring_update,
                       *session._ring_counts.values(), *session._ring_entropy.values())
        rows = _nbytes(session._act, session._grad, session._clip, session._update, *session._counts.values(),
                       *session._entropy.values())
    except Exception as error:  # noqa: BLE001
        return {"available": False, "reason": f"the session's buffers could not be read ({type(error).__name__}: {error})"}
    return {"available": True, "ring_bytes": ring, "step_rows_bytes": rows}


def observed_pool(session: Any) -> dict[str, Any]:
    """The sizes of the pinned buffers the pool holds once the session is closed, or why none was read."""
    pool = getattr(session, "_pool", None)
    if pool is None:
        return {"buffers": None, "reason": "the session made no pinned buffer (the pinned transfer was off or no block was moved)"}
    try:
        with pool.lock:
            return {"buffers": sorted(int(b.numel()) for b in pool.free)}
    except Exception as error:  # noqa: BLE001
        return {"buffers": None, "reason": f"the pool could not be read ({type(error).__name__}: {error})"}


def buffers_agree(worked: dict, seen: dict, kept: dict) -> dict[str, Any]:
    """Whether the allocated ring and the kept pinned buffers are the sizes the arithmetic gives: True, False with
    what differs, or None with what could not be compared."""
    if not worked.get("available") or not seen.get("available"):
        return {"agree": None, "why": worked.get("reason") or seen.get("reason")}
    differs = [f"{key}: worked out {worked[key]}, allocated {seen[key]}" for key in ("ring_bytes", "step_rows_bytes")
               if worked[key] != seen[key]]
    buffers = kept.get("buffers")
    if buffers is not None:
        if len(buffers) > worked["pinned_buffers_kept"]:
            differs.append(f"the pool holds {len(buffers)} buffers, more than the {worked['pinned_buffers_kept']} it keeps")
        if any(size != worked["pinned_buffer_bytes"] for size in buffers):
            differs.append(f"kept pinned buffers of {buffers} bytes, worked out {worked['pinned_buffer_bytes']} each")
    if differs:
        return {"agree": False, "why": "; ".join(differs)}
    if not buffers:
        return {"agree": None, "why": kept.get("reason") or "the pool held no buffer to compare"}
    return {"agree": True, "why": None}


# ---- the verdicts ----------------------------------------------------------------------------


def schema_problems(block: Any) -> list[str]:
    """What is wrong with where an arm's memory block keeps its figures: pinned bytes must be the host allocator's,
    and the process's own figures must sit under their note."""
    if not isinstance(block, Mapping):
        return ["the arm has no memory block"]
    problems = []
    host = block.get("host_pinned")
    if not isinstance(host, Mapping):
        problems.append("no host_pinned block")
    elif host.get("available"):
        if host.get("source") != HOST_SOURCE:
            problems.append(f"host_pinned is not from {HOST_SOURCE}")
        named = [k for part in (host, host.get("start"), host.get("end")) if isinstance(part, Mapping) for k in part]
        if any(k.startswith(PROCESS_FIELDS) for k in named):
            problems.append("host_pinned holds a figure of the process (VmRSS or VmLck)")
    process = block.get("supplementary_process_memory")
    if not isinstance(process, Mapping) or process.get("note") != SUPPLEMENTARY_NOTE:
        problems.append("supplementary_process_memory is missing or lacks its note")
    return problems


def _device(block: Any, part: str) -> Mapping[str, Any]:
    device = block.get("device") if isinstance(block, Mapping) else None
    found = device.get(part) if isinstance(device, Mapping) and device.get("available") else None
    return found if isinstance(found, Mapping) else {}


def _growth(block: Any) -> int | None | bool:
    """The bytes an arm grew by when its allocated bytes rose after every window; False when one window did not
    rise; None when it cannot be told (a reading missing, or fewer than `MIN_GROWTH_WINDOWS` windows)."""
    device = block.get("device") if isinstance(block, Mapping) else None
    windows = device.get("after_each_window") if isinstance(device, Mapping) and device.get("available") else None
    if not isinstance(windows, list) or len(windows) < MIN_GROWTH_WINDOWS:
        return None
    series = [_count(_device(block, "start").get("allocated_bytes"))]
    series += [_count(w.get("allocated_bytes")) if isinstance(w, Mapping) else None for w in windows]
    if None in series:
        return None
    if all(b > a for a, b in zip(series, series[1:])):
        return series[-1] - series[0]
    return False


def _worst(parts: list[str]) -> str:
    return NOT_MET if NOT_MET in parts else CANNOT_TELL if CANNOT_TELL in parts else MET


def _ceiling(deltas: list[int | None], ceiling_mib: Any) -> dict[str, Any]:
    known = [d for d in deltas if d is not None]
    whole = bool(deltas) and len(known) == len(deltas)
    worst = max(known) / MIB if whole else None
    if ceiling_mib is None:
        return {"verdict": REPORTED, "ceiling_mib": None, "worst_delta_mib": worst}
    if _amount(ceiling_mib) is None:  # not a size: nothing is met against it
        return {"verdict": CANNOT_TELL, "ceiling_mib": ceiling_mib, "worst_delta_mib": worst}
    if any(d > ceiling_mib * MIB for d in known):
        verdict = NOT_MET
    else:
        verdict = MET if whole else CANNOT_TELL
    return {"verdict": verdict, "ceiling_mib": ceiling_mib, "worst_delta_mib": worst}


def _plural(n: int, word: str, many: str) -> str:
    return f"{n} {word if n == 1 else many}"


def judge_memory(rounds: Mapping[int, Mapping[str, Any]], arms: list[dict], *, planned_rounds: int,
                 max_vram_delta_mib: float | None = None, max_host_pinned_delta_mib: float | None = None) -> dict[str, dict]:
    """Each arm's memory verdict against its baseline. `rounds[r][name]` is that arm's memory block in round r."""
    out: dict[str, dict] = {}
    for arm in arms:
        name, base = arm["name"], arm.get("baseline")
        if base is None:
            continue
        ooms, retries, growth, why = [], [], [], []
        vram: list[int | None] = []
        pinned: list[int | None] = []
        transfer: dict[str, Any] | None = None
        fell_back = False
        for r in range(planned_rounds):
            mine, theirs = (rounds.get(r) or {}).get(name), (rounds.get(r) or {}).get(base)
            said = f"round {r + 1}"
            if not isinstance(mine, Mapping):
                why.append(f"{said}: the arm has no memory readings")
                ooms.append(CANNOT_TELL), retries.append(CANNOT_TELL), growth.append(CANNOT_TELL)
                vram.append(None), pinned.append(None)
                continue
            if arm.get("init") is not None:
                modes = mine.get("transfer")
                if not isinstance(modes, Mapping) or modes.get("fallback") is None:
                    why.append(f"{said}: the transfer mode was not read through close")
                    fell_back = True
                else:
                    transfer = {"requested": modes.get("requested"), "resolved": modes.get("resolved"),
                                "live": [modes.get("live_after_init"), modes.get("live_after_timed"),
                                         modes.get("live_after_close")]}
                    if modes["fallback"]:
                        why.append(f"{said}: the transfer fell back from what the session resolved, so this arm did "
                                   "not measure the capture asked for")
                        fell_back = True
            why += [f"{said}: {problem}" for problem in schema_problems(mine)]
            unread = mine.get("device")
            if not isinstance(unread, Mapping) or not unread.get("available"):
                reason = unread.get("reason") if isinstance(unread, Mapping) else None
                why.append(f"{said}: no device counter was read ({reason or 'the arm has no device block'})")
                ooms.append(CANNOT_TELL), retries.append(CANNOT_TELL), growth.append(CANNOT_TELL)
                vram.append(None), pinned.append(None)
                continue
            end, base_end = _device(mine, "end"), _device(theirs, "end")
            count = _count(end.get("ooms"))
            ooms.append(CANNOT_TELL if count is None else NOT_MET if count else MET)
            if count is None:
                why.append(f"{said}: the out-of-memory count was not read")
            elif count:
                why.append(f"{said}: {_plural(count, 'out-of-memory error', 'out-of-memory errors')}")
            own, other = _count(end.get("alloc_retries")), _count(base_end.get("alloc_retries"))
            if own is None or other is None:
                retries.append(CANNOT_TELL)
                why.append(f"{said}: the allocator retries of " + ("the arm" if own is None else base) + " were not read")
            elif own > other:
                retries.append(NOT_MET)
                why.append(f"{said}: {_plural(own - other, 'more allocator retry', 'more allocator retries')} than {base} "
                           f"({own} against {other})")
            else:
                retries.append(MET)
            grew, base_grew = _growth(mine), _growth(theirs)
            if grew is None:
                growth.append(CANNOT_TELL)
                why.append(f"{said}: allocated bytes after at least {MIN_GROWTH_WINDOWS} windows were not all read")
            elif grew is False:
                growth.append(MET)
            elif base_grew is None:
                growth.append(CANNOT_TELL)
                why.append(f"{said}: allocated bytes rose after every window and {base}'s own growth was not read")
            elif grew > (base_grew or 0):
                growth.append(NOT_MET)
                why.append(f"{said}: allocated bytes rose after every window, by {grew} bytes in all ("
                           + (f"{base} did not rise after every window, so its growth counts as 0" if base_grew is False
                              else f"{base}: {base_grew}") + ")")
            else:
                growth.append(MET)
            reset = (mine.get("device") or {}).get("peak_reset") if isinstance(mine.get("device"), Mapping) else None
            base_device = theirs.get("device") if isinstance(theirs, Mapping) else None
            base_reset = base_device.get("peak_reset") if isinstance(base_device, Mapping) else None
            peak, base_peak = _count(end.get("allocated_peak_bytes")), _count(base_end.get("allocated_peak_bytes"))
            both_reset = all(isinstance(x, Mapping) and x.get("reset") is True for x in (reset, base_reset))
            vram.append(peak - base_peak if both_reset and peak is not None and base_peak is not None else None)
            pinned.append(_pinned_delta(mine, theirs))
        if not planned_rounds:
            why.append("no round was run")
        invariants = {"ooms": _worst(ooms or [CANNOT_TELL]), "alloc_retries": _worst(retries or [CANNOT_TELL]),
                      "growth": _worst(growth or [CANNOT_TELL])}
        ceilings = {"vram": _ceiling(vram, max_vram_delta_mib), "host_pinned": _ceiling(pinned, max_host_pinned_delta_mib)}
        for key, entry in ceilings.items():
            if entry["verdict"] == NOT_MET:
                why.append(f"the {key} delta is over its ceiling of {entry['ceiling_mib']:g} MiB")
            elif entry["verdict"] == CANNOT_TELL and _amount(entry["ceiling_mib"]) is None:
                why.append(f"the {key} ceiling {entry['ceiling_mib']!r} is not a size in MiB, so nothing is met against it")
            elif entry["verdict"] == CANNOT_TELL:
                why.append(f"the {key} delta against {base} was not read in every round, so its ceiling cannot be told")
        parts = list(invariants.values()) + [e["verdict"] for e in ceilings.values() if e["verdict"] != REPORTED]
        verdict = _worst(parts + ([CANNOT_TELL] if fell_back else []))
        out[name] = {"verdict": verdict, "why": "; ".join(why) or "no out-of-memory error, no excess retry, no leak",
                     "invariants": invariants, "ceilings": ceilings, "transfer": transfer,
                     "transfer_untold": fell_back}
    twins = [a["name"] for a in arms if a["name"] == TWIN]
    noisy = [name for name in twins if out[name]["verdict"] != MET]
    for name, entry in out.items():
        if noisy and name not in twins and entry["verdict"] == MET:
            entry["verdict"] = CANNOT_TELL
            entry["why"] = (f"the identical capture-off arm {noisy[0]} did not pass the same checks "
                            f"({out[noisy[0]]['why']}), so the allocator's counters are not under control")
    return out


def _pinned_delta(mine: Any, theirs: Any) -> int | None:
    """The arm's peak of pinned host bytes over its baseline's, from the host allocator's counters alone."""
    peaks = []
    for block in (mine, theirs):
        if schema_problems(block):
            return None
        host = block["host_pinned"]
        reset = host.get("peak_reset")
        end = host.get("end")
        if not host.get("available") or not isinstance(reset, Mapping) or reset.get("reset") is not True \
                or not isinstance(end, Mapping):
            return None
        peaks.append(_count(end.get("allocated_bytes.peak")))
    return None if None in peaks else peaks[0] - peaks[1]
