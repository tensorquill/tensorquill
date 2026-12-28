"""Host operation and loader evidence on explicit monotonic clocks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

_PHASES = ("step", "pause", "wait", "forward", "backward", "optimizer", "evaluation",
           "save_submit", "save_complete")
_COMMON = {"rank", "process", "operation"}
_LOADER = _COMMON | {"action", "at_ns", "batch", "origin_pass"}
_SPAN = _COMMON | {"phase", "observed_step", "batch", "checkpoint", "start_ns", "end_ns"}


def _number(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _valid(name: str, kind: str, fields: dict) -> bool:
    if type(fields) is not dict or len(fields) > 10 or any(type(k) is not str or len(k) > 16 for k in fields):
        return False
    keys = fields.keys()
    if not _COMMON <= keys:
        return False
    if name == "loader":
        if kind != "event" or not _LOADER <= keys <= _LOADER | {"group", "purpose"}:
            return False
        if any(not _number(v) for k, v in fields.items() if k not in ("action", "purpose")):
            return False
        action, purpose = fields["action"], fields.get("purpose")
        if type(action) is not str:
            return False
        if action == "consume":
            return (type(purpose) is str and purpose in ("training", "warmup", "evaluation", "probe")
                    and (purpose != "training" or "group" in keys))
        return action in ("start", "ready", "discard") and keys == _LOADER
    phase = fields.get("phase")
    if (name != "phase" or not keys <= _SPAN or type(phase) is not str or phase not in _PHASES
            or any(not _number(v) for k, v in fields.items() if k != "phase")):
        return False
    if ("batch" in keys) == ("checkpoint" in keys):
        return False
    if phase != "evaluation" and phase.startswith("save_") != ("checkpoint" in keys):
        return False
    if "start_ns" in keys and "end_ns" in keys:
        return kind == "span" and fields["start_ns"] <= fields["end_ns"]
    return kind == "event" and ("start_ns" in keys or "end_ns" in keys)


@dataclass(frozen=True)
class PhaseSpan:
    attempt: int
    rank: int
    process: int
    phase: str
    operation: int
    batch: int | None
    checkpoint: int | None
    observed_step: int | None
    start_ns: int | None
    end_ns: int | None
    reason: str | None

    @property
    def elapsed_ms(self) -> float | None:
        """Inclusive host duration, without any claim about device completion."""
        if self.start_ns is None or self.end_ns is None:
            return None
        return (self.end_ns - self.start_ns) / 1_000_000


@dataclass(frozen=True)
class LoaderBatch:
    attempt: int
    rank: int
    operation: int
    batch: int
    origin_pass: int
    worker_process: int | None
    start_ns: int | None
    ready_ns: int | None
    process: int | None
    action: str | None
    at_ns: int | None
    purpose: str | None
    group: int | None
    reason: str | None

    @property
    def worker_ms(self) -> float | None:
        if self.start_ns is None or self.ready_ns is None:
            return None
        return (self.ready_ns - self.start_ns) / 1_000_000

    @property
    def trained_group(self) -> int | None:
        if self.action == "consume" and self.purpose == "training":
            return self.group
        return None


def _loader_batch(key: tuple, facts: list[dict]) -> LoaderBatch:
    worker = set()
    starts = set()
    ready = set()
    endings = set()
    for f in facts:
        action, process, at = f["action"], f["process"], f["at_ns"]
        if action in ("start", "ready"):
            worker.add(process)
            (starts if action == "start" else ready).add(at)
        else:
            endings.add((process, action, at, f.get("purpose"), f.get("group")))
    conflict = any(len(v) > 1 for v in (worker, starts, ready, endings))
    process, action, at, purpose, group = next(iter(endings), (None,) * 5)
    clock, left, right = (next(iter(v), None) for v in (worker, starts, ready))
    if left is not None and right is not None and right < left:
        conflict = True
    if action == "consume" and clock == process and any(t > at for t in starts | ready):
        conflict = True
    if conflict:
        return LoaderBatch(*key, None, None, None, None, None, None, None, None, "conflict")
    reason = None if left is not None and right is not None else "missing_worker"
    return LoaderBatch(*key, clock, left, right, process, action, at, purpose, group,
                       reason if action else "incomplete")


@dataclass(frozen=True)
class StepTiming:
    elapsed_ms: float | None
    active_ms: float | None
    wait_ms: float | None
    wait_fraction: float | None
    covered_ms: float | None
    reason: str | None


def _union(intervals: list[tuple[int, int]]) -> int:
    total = end = 0
    for left, right in sorted(intervals):
        total += max(0, right - max(left, end))
        end = max(right, end)
    return total


@dataclass(frozen=True)
class PhaseEvidence:
    spans: tuple[PhaseSpan, ...]
    batches: tuple[LoaderBatch, ...]
    reasons: tuple[str, ...]
    _timing_gaps: frozenset[tuple[int, ...]] = frozenset()

    def timing(self, step: PhaseSpan, *, pauses_known: bool = False) -> StepTiming:
        """Clip observations to one step and one process clock.

        covered_ms is the union of observed operations including evaluation and saves.
        Only compute a wait fraction with explicit coverage of pause boundaries.
        """
        left, right = step.start_ns, step.end_ns
        if step.phase != "step" or step not in self.spans or left is None or right is None:
            return StepTiming(None, None, None, None, None, step.reason or "absent")
        clock = step.attempt, step.rank, step.process
        if any(scope in self._timing_gaps for scope in ((), clock[:2], clock)):
            return StepTiming(step.elapsed_ms, None, None, None, None, "unreadable")
        pauses, waits, operations = [], [], []
        wait_gap = False
        for span in self.spans:
            if (span.attempt, span.rank, span.process) != (step.attempt, step.rank, step.process):
                continue
            if span.phase == "step":
                continue
            begin, finish = span.start_ns, span.end_ns
            if begin is not None and begin >= right:
                continue
            if finish is not None and (finish < left or (finish == left and begin != left)):
                continue
            if begin is None or finish is None:
                if span.phase == "pause":
                    pauses_known = False
                if span.phase == "wait":
                    wait_gap = True
                continue
            start, end = max(left, begin), min(right, finish)
            if span.phase == "pause":
                pauses.append((start, end))
            elif span.phase == "wait":
                waits.append((start, end))
            else:
                operations.append((start, end))
        covered = _union(operations) / 1e6 if operations else None
        if pauses_known is not True:
            return StepTiming(step.elapsed_ms, None, None, None, covered, "unknown_pauses")
        paused = _union(pauses)
        active = right - left - paused
        if not active:
            return StepTiming(step.elapsed_ms, 0.0, 0.0 if waits and not wait_gap else None, None,
                              covered, "no_active_time")
        if wait_gap or not waits:
            return StepTiming(step.elapsed_ms, active / 1e6, None, None, covered,
                              "incomplete" if wait_gap else "missing_wait")
        wait = _union(pauses + waits) - paused
        return StepTiming(step.elapsed_ms, active / 1e6, wait / 1e6, wait / active, covered, None)


def _span(key: tuple, facts: list[dict]) -> PhaseSpan:
    attempt, rank, process, phase, operation, target, number = key
    values = [{f[k] for f in facts if k in f} for k in ("start_ns", "end_ns", "observed_step")]
    start, end, step = (next(iter(v)) if len(v) == 1 else None for v in values)
    reason = "incomplete" if start is None or end is None else None
    if any(len(v) > 1 for v in values) or (reason is None and end < start):
        reason = "conflict"
        start = end = None
    return PhaseSpan(attempt, rank, process, phase, operation, number if target == "batch" else None,
                     number if target == "checkpoint" else None, step, start, end, reason)


def read_phases(observations: Iterable[tuple[int, int, str, dict]]) -> PhaseEvidence:
    """Read selected (attempt, rank, name, measurement) observations from one run.

    Supply up to 4096 selected entries from the phases source, including their
    parent coordinates. Larger windows return only an overflow reason. Select
    training rows after resolving superseded attempts. Use the observation's
    own step when known. A delivery step alone cannot place an asynchronous event.
    """
    groups = defaultdict(list)
    draws = defaultdict(list)
    reasons = set()
    gaps = set()
    for index, item in enumerate(observations):
        if index >= 4096:
            return PhaseEvidence((), (), ("overflow",))
        if not _readable(item):
            reasons.add("unreadable")
            scope = _timing_gap(item)
            if scope is not None:
                gaps.add(scope)
            continue
        attempt, rank, name, measurement = item
        f = measurement["value"].copy()
        if name == "loader":
            draws[attempt, rank, f["operation"], f["batch"], f["origin_pass"]].append(f)
            continue
        target = "batch" if "batch" in f else "checkpoint"
        key = (attempt, rank, f["process"], f["phase"], f["operation"], target, f[target])
        groups[key].append(f)
    spans = tuple(_span(key, groups[key]) for key in sorted(groups))
    batches = tuple(_loader_batch(key, draws[key]) for key in sorted(draws))
    reasons.update(s.reason for s in (*spans, *batches) if s.reason)
    if not spans and not batches and not reasons:
        reasons.add("absent")
    return PhaseEvidence(spans, batches, tuple(sorted(reasons)), frozenset(gaps))


def _readable(item: tuple) -> bool:
    if type(item) is not tuple or len(item) != 4:
        return False
    attempt, rank, name, m = item
    if not (_number(attempt) and _number(rank) and type(name) is str and type(m) is dict):
        return False
    return (_known_entry(name, m) and _valid(name, m["kind"], m.get("value"))
            and m["value"]["rank"] == rank)


def _known_entry(name: str, m: dict) -> bool:
    if len(m) > 5 or any(type(k) is not str or k not in ("name", "source", "version", "kind", "value") for k in m):
        return False
    return (type(m.get("name", name)) is str and m.get("name", name) == name
            and type(m.get("source")) is str and m["source"] == "phases"
            and type(m.get("version")) is int and m["version"] == 1
            and type(m.get("kind")) is str)


def _timing_gap(item: tuple) -> tuple[int, ...] | None:
    """Use only trusted coordinates. An empty prefix affects every step."""
    if type(item) is not tuple or len(item) != 4:
        return ()
    attempt, rank, name, entry = item
    if not (_number(attempt) and _number(rank)):
        return ()
    if type(name) is str and name == "loader":
        return None
    if type(name) is str and name == "phase" and type(entry) is dict and _known_entry(name, entry):
        fields = entry.get("value")
        if (type(fields) is dict and len(fields) <= 10 and all(type(k) is str for k in fields)
                and _number(fields.get("rank")) and fields["rank"] == rank and _number(fields.get("process"))):
            return attempt, rank, fields["process"]
    return attempt, rank
