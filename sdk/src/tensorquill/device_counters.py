"""Read allocator snapshots and shared device measurements without a training runtime."""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any

from .identity import MAX_EXPECTED_RANKS
from .manifest import RUN_ID_MAX_BYTES, run_id_problem


def inactive_split_share(cuda: dict[str, Any]) -> float | None:
    """Native allocator's inactive split bytes as a fraction of the same flush's reservation."""
    split, reserved = cuda.get("inactive_split_bytes"), cuda.get("reserved")
    if (cuda.get("allocator_backend") == "native" and type(reserved) is int and reserved > 0
            and type(split) is int and 0 <= split <= reserved):
        return split / reserved
    return None


def _delta(before: Any, after: Any) -> int | None:
    if type(before) is int and type(after) is int and 0 <= before <= after < (1 << 64) - 1:
        return after - before
    return None


def throttle_milliseconds(before: int, after: int, *, unit: str) -> float | None:
    """Convert one reason's increase. NVML fields use ns, supplied CLI counters use µs."""
    divisor = {"ns": 1_000_000, "us": 1_000}.get(unit)
    change = _delta(before, after)
    return change / divisor if change is not None and divisor else None


@dataclass(frozen=True)
class CounterInterval:
    """One device interval. Reasons may overlap. No duration is inferred from a flag."""

    device: str
    rank: int
    attempt: int
    start: float
    end: float
    energy_j: float | None
    throttle_ms: dict[str, float]


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class _Poll:
    run: str
    device: str
    rank: int
    attempt: int
    sample: int
    time: float
    poll_id: int | None
    lifetime: int | None
    energy: int | None
    reasons: dict[str, tuple[int, int]]

    def agree(self, other: "_Poll") -> "_Poll | None":
        """Keep only measurements confirmed by both copies of this endpoint."""
        if (self.run, self.device, self.sample, self.poll_id, self.lifetime) != (
                other.run, other.device, other.sample, other.poll_id, other.lifetime):
            return None
        reasons = {k: v for k, v in self.reasons.items() if other.reasons.get(k) == v}
        return replace(self, energy=self.energy if self.energy == other.energy else None, reasons=reasons)


def _poll(record: dict[str, Any], sample: dict[str, Any]) -> _Poll | None:
    counters = _mapping(sample.get("counters"))
    run, device = record.get("run_id"), sample.get("device")
    rank, attempt = record.get("rank"), record.get("attempt")
    number = sample.get("sample_id")
    at = sample.get("observed_at")
    if (not isinstance(run, str) or len(run) > RUN_ID_MAX_BYTES or run_id_problem(run)
            or not isinstance(device, str) or not re.fullmatch("[0-9a-f]{24}", device)
            or type(rank) is not int or not 0 <= rank < MAX_EXPECTED_RANKS
            or any(type(n) is not int or not 0 < n < 1 << 63 for n in (attempt, number))
            or type(at) not in (float, int) or not 0 < at < 1 << 63
            or sample.get("source") != "nvml" or sample.get("scope") != "shared"
            or sample.get("clock") != "unix_seconds"
            or type(sample.get("version")) is not int or sample["version"] != 1):
        return None
    if type(counters.get("version")) is not int or counters["version"] != 1:
        counters = {}
    poll, lifetime = counters.get("poll_id"), counters.get("lifetime")
    measured = counters.get("observed_at")
    if type(poll) is not int or not 0 < poll < 1 << 63:
        poll = None
    if (poll is None or type(lifetime) is not int or not 0 < lifetime < 1 << 63
            or type(measured) not in (float, int) or not 0 < measured < 1 << 63):
        return _Poll(run, device, rank, attempt, number, at, poll, None, None, {})
    unavailable = _mapping(counters.get("unavailable"))
    energy = counters.get("energy_mj")
    if "energy_mj" in unavailable or _delta(0, energy) is None:
        energy = None
    reasons = {}
    for reason in ("sw_power_cap", "sync_boost", "sw_thermal", "hw_thermal", "hw_power_brake"):
        if "throttle_ns" in unavailable or f"throttle_ns.{reason}" in unavailable:
            continue
        stamp = _mapping(counters.get("throttle_at_us")).get(reason)
        total = _mapping(counters.get("throttle_ns")).get(reason)
        if (type(stamp) is int and 0 < stamp < 1 << 63 and 0 <= measured - stamp / 1_000_000 <= 2
                and _delta(0, total) is not None):
            reasons[reason] = (stamp, total)
    return _Poll(run, device, rank, attempt, number, measured, poll, lifetime, energy, reasons)


def _endpoints(records: Iterable[dict[str, Any]]) -> Iterator[_Poll | None]:
    """Hold the last timestamp until all its copies have arrived. None breaks a chain."""
    owner = pending = previous = None
    # Track every observer, even when its readings lose the election.
    order: dict[int, tuple[int, int, int, int]] = {}
    for record in records:
        nvml = _mapping(_mapping(record.get("system")).get("nvml"))
        if record.get("seq") is not None or "activity" not in nvml:
            continue
        current = _poll(record, _mapping(nvml["activity"]))
        step = record.get("step")
        if current is None or type(step) is not int or not 0 <= step < 1 << 63:
            if owner is not None and record.get("rank") == owner.rank:
                yield pending
                pending = None
            continue
        if current == previous:
            continue
        attempt, sample, poll, retained = order.get(current.rank, (0, 0, 0, -1))
        if current.attempt != attempt:
            advances = step > retained
            sample = poll = 0
        else:
            advances = current.sample > sample and (current.poll_id is None or current.poll_id > poll)
        if advances or current.attempt == attempt:
            # A copy may establish a previously missing poll ID without advancing the sample.
            order[current.rank] = (current.attempt, max(sample, current.sample),
                                   max(poll, current.poll_id or 0), max(step, retained))

        if owner is not None and current.rank != owner.rank:
            if current.lifetime is None or current.time - owner.time <= 2 or not advances:
                continue
        elif owner is not None:
            same_attempt = current.attempt == owner.attempt
            incomplete_copy = current.sample == owner.sample and (current.lifetime is None or owner.lifetime is None)
            if same_attempt and (current.time == owner.time or incomplete_copy):
                if pending is not None:
                    pending = pending.agree(current)
                continue
            if not advances or (same_attempt and current.time < owner.time):
                yield pending
                pending = None
                continue
        yield pending
        owner = current
        previous, pending = pending, current if current.lifetime is not None else None
    yield pending


def counter_intervals(records: Iterable[dict[str, Any]]) -> Iterator[CounterInterval]:
    """Read one run's device timeline after attempt resolution.

    Retained training steps must advance across a rank's attempt boundary.
    Attempt IDs carry no chronology. Within an attempt, supply observation
    order independently of the attachment step. A restart may reset the clock.
    The first observer retains priority through a gap of at most two seconds.
    A longer gap, handover, new attempt, device swap, missing poll or observed
    reset starts another baseline. An unobservable reset cannot be ruled out.
    Empty flushes are not polls. Conflicting copies at the same time withhold
    only disputed values. Exact replays never advance the time frontier.
    An older row outside the two retained endpoints can interrupt a delta.
    """
    previous = None
    for current in _endpoints(records):
        before, previous = previous, current
        if (current is None or before is None or current.time - before.time > 2
                or (current.run, current.device, current.rank, current.attempt)
                != (before.run, before.device, before.rank, before.attempt)):
            continue
        if (current.lifetime != before.lifetime or before.poll_id is None
                or current.poll_id != before.poll_id + 1):
            continue
        energy = _delta(before.energy, current.energy)
        durations = {}
        for reason, (end, total) in current.reasons.items():
            if reason not in before.reasons:
                continue
            start, old = before.reasons[reason]
            ms = throttle_milliseconds(old, total, unit="ns")
            if ms is not None and 0 < end - start <= 2_000_000:
                durations[reason] = ms
        if energy is not None or durations:
            yield CounterInterval(current.device, current.rank, current.attempt, before.time, current.time,
                                  energy / 1_000 if energy is not None else None, durations)
