"""Moving a flushed block's device values to the host, below `Session`: the blocking copies, and the
pinned-memory path of `init(pinned_flush=True)` (one staging tensor, one copy on a copy stream into a pinned
host buffer, its values taken out on the writer thread). Moved out of `capture.py` as it stood, which
re-exports every name here, so `tensorquill.capture.<name>` still resolves.

- The blocking copies: `_cpu_copy`, `_scalars_to_cpu`.
- The pinned path: its buffers and limits (`PINNED_BUFFERS`, `_PinnedPool`), the copier of a CUDA device
  (`_CudaCopies`, `_record_stream`, `_pinned_backend`), one flush's transfer (`_Moves`, `_Transfer`,
  `_Pending`), and each kind of value's two halves, gathered on the device and settled on the host
  (`_scalars_gather` and `_scalars_settle`, `_checkpoints_gather` and `_checkpoints_settle`,
  `_data_gather` and `_data_settle`).

`Session` looks `_pinned_backend` up in `capture.py`'s namespace, where tests replace it; `_CudaCopies`
looks `_record_stream` up here, where its test replaces it.

Imports torch and the standard library only. It must not import `capture.py` or any other module of the
package: `capture.py` imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable, Mapping, Sequence

import torch


_CounterRead = tuple[dict[str, Any], Any, torch.Tensor, bool]


@dataclass(slots=True)
class _Block:
    """One flushed block of step records (and optional trailing scalar-only records) ready for `Session._decode`."""

    steps: list[int]
    lrs: list[list[float] | None] | None = None
    floats: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    spreads: torch.Tensor | None = None
    clips: torch.Tensor | None = None
    clip_seen: list[Any] | None = None
    grad_seen: list[bool] | None = None
    weight_seen: list[Any] | None = None
    spread_seen: list[bool] | None = None
    scalars: list[dict[str, Any]] | None = None
    probes: list[dict[str, Any] | None] | None = None
    stamps: list[float] | None = None
    amps: list[dict[str, Any]] | None = None
    data_rows: list[dict[str, Any] | None] | None = None
    checkpoints: list[dict[str, Any] | None] | None = None
    checkpoint_reads: list[list[_CounterRead]] | None = None
    waits: list[tuple[float, float | None] | None] | None = None
    system: dict[str, Any] | None = None
    refused: Mapping[str, str] | None = None
    announce: Mapping[str, str] | None = None
    updates: torch.Tensor | None = None
    update_seen: list[bool] | None = None
    update_why: Mapping[str, str] | None = None
    grad_why: Mapping[str, str] | None = None
    obs: torch.Tensor | None = None
    obs_sig: torch.Tensor | None = None
    obs_seen: list[Any] | None = None
    scopes: list[list[int] | None] | None = None
    param_names: Sequence[str] | None = None
    moe_source: Mapping[str, Mapping[str, str]] | None = None
    layers_not_read: Mapping[str, str] | None = None
    entropy: torch.Tensor | None = None
    passes: torch.Tensor | None = None
    scalar_records: list[dict[str, Any]] | None = None
    measurements: Any = None

    def read_counters(self) -> None:
        """On the writer, settle a blocking flush's unpinned device counters before decoding."""
        if self.checkpoint_reads:
            for reads in self.checkpoint_reads:
                for read in reads:
                    _read_counter(*read)
            self.checkpoint_reads = None

    @classmethod
    def empty(cls, scalar_records: list[dict[str, Any]] | None = None) -> "_Block":
        return cls(steps=[], scalar_records=scalar_records)


def _cpu_copy(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone() if tensor.device.type == "cpu" else tensor.detach().cpu()


PINNED_BUFFERS = 2
_PINNED_ALIGN = 16
_PINNED_MIN_BYTES = 4096


def _record_stream(tensor: torch.Tensor, stream: Any) -> None:
    tensor.record_stream(stream)


class _CudaCopies:
    """The copy stream of one CUDA device and the pinned buffers it copies into. `cuda` is `torch.cuda`
    (a stand-in in the tests). Nothing here waits: `copy` returns the event the writer waits for."""

    def __init__(self, device: torch.device, cuda: Any = None) -> None:
        self.cuda = torch.cuda if cuda is None else cuda
        self.device = device
        self.stream = self.cuda.Stream(device=device)

    def buffer(self, nbytes: int) -> torch.Tensor:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)

    def copy(self, staging: torch.Tensor, host: torch.Tensor) -> Any:
        ready = self.cuda.Event()
        ready.record(self.cuda.current_stream(self.device))
        self.stream.wait_event(ready)
        with self.cuda.stream(self.stream):
            host[: staging.numel()].copy_(staging, non_blocking=True)
        _record_stream(staging, self.stream)
        done = self.cuda.Event(blocking=True)
        done.record(self.stream)
        return done

    def read(self, staging: torch.Tensor) -> torch.Tensor:
        """A blocking read of `staging` on the writer thread, ordered after the pack (the copy stream
        waits for it), for a copy whose event could not be waited for."""
        with self.cuda.stream(self.stream):
            return staging.cpu()


def _pinned_backend(device: torch.device) -> Any:
    """The copier for `device`; raises, saying why, where there is none."""
    if device.type != "cuda":
        raise RuntimeError(f"it needs a CUDA device, and this session's device is {device.type}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this process")
    return _CudaCopies(device)


class _PinnedPool:
    """The host buffers: `PINNED_BUFFERS` kept and reused, more taken while the writer holds those.
    Taken on the training thread, given back by the writer once it has taken a block's values out."""

    def __init__(self, copier: Any) -> None:
        self.copier = copier
        self.lock = threading.Lock()
        self.free: list[torch.Tensor] = []
        self.kept = 0

    def take(self, nbytes: int) -> tuple[torch.Tensor, bool]:
        with self.lock:
            for i, buffer in enumerate(self.free):
                if buffer.numel() >= nbytes:
                    return self.free.pop(i), True
            if self.free:
                self.free.pop()
                self.kept -= 1
            keep = self.kept < PINNED_BUFFERS
            if keep:
                self.kept += 1
        size = max(_PINNED_MIN_BYTES, 1 << (max(nbytes, 1) - 1).bit_length()) if keep else nbytes
        try:
            return self.copier.buffer(size), keep
        except BaseException:
            if keep:
                with self.lock:
                    self.kept -= 1
            raise

    def give(self, buffer: torch.Tensor, kept: bool) -> None:
        if kept:
            with self.lock:
                self.free.append(buffer)


class _Moves:
    """The tensors one flush hands to the writer, by index."""

    def __init__(self) -> None:
        self.parts: list[torch.Tensor] = []
        self.pinned_only: set[int] = set()
        self.counters: set[int] = set()

    def add(self, tensor: torch.Tensor) -> int:
        self.parts.append(tensor)
        return len(self.parts) - 1

    def counter(self, value: torch.Tensor) -> int:
        """Only owned snapshots can travel to the writer without a host copy."""
        part = value.detach().reshape(1)
        if value.device.type == "cpu":
            return self.add(part)
        if hasattr(value, "_tensorquill_counter_stream"):
            part._tensorquill_counter_stream = value._tensorquill_counter_stream
        else:
            # A tensor supplied directly in checkpoint_manifest can still change after the flush.
            part = part.clone()
            if value.is_cuda or value.is_xpu:
                part._tensorquill_counter_stream = torch.get_device_module(value.device).current_stream(value.device)
            elif value.is_mps and hasattr(torch.mps, "current_stream"):
                part._tensorquill_counter_stream = torch.mps.current_stream()
        index = self.add(part)
        self.counters.add(index)
        return index


class _Transfer:
    """One flush's parts. A packed part has (offset, nbytes, dtype, shape), an unpacked one its
    tensor, already on the host except for checkpoint snapshots the writer still needs to read."""

    def __init__(self, layout: list[Any], event: Any = None, buffer: torch.Tensor | None = None,
                 kept: bool = False, staging: torch.Tensor | None = None, pool: _PinnedPool | None = None) -> None:
        self.layout, self.event, self.buffer, self.kept, self.staging, self.pool = layout, event, buffer, kept, staging, pool

    def take(self, failed: Callable[[BaseException], Any]) -> list[torch.Tensor]:
        """On the writer: wait for the copy, take the values out, give the buffer back. A wait that raises
        reads the kept staging tensor instead (`failed` returns the reader) and turns the path off."""
        if self.event is None:
            return self.layout
        try:
            source = self.buffer
            try:
                self.event.synchronize()
            except Exception as error:  # noqa: BLE001
                reader = failed(error)
                source = reader(self.staging)
            return [part if isinstance(part, torch.Tensor)
                    else source[part[0] : part[0] + part[1]].view(part[2]).reshape(part[3]).clone()
                    for part in self.layout]
        finally:
            self.drop()

    def drop(self) -> None:
        """Give the buffer back unread (a block passed over). A copy still in flight into it is on the one
        copy stream, so the next copy into it comes after; the next read waits for its own event."""
        if self.buffer is not None and self.pool is not None:
            self.pool.give(self.buffer, self.kept)
        self.buffer = self.staging = self.event = None


class _Pending:
    """A queued item of the pinned path: what the training thread gathered, and its transfer. `held` is
    the newest step's half, kept by the writer for the release that follows (`kind="release"`)."""

    def __init__(self, kind: str, data: dict[str, Any], transfer: _Transfer, source: "_Pending | None" = None) -> None:
        self.kind, self.data, self.transfer, self.source = kind, data, transfer, source
        self.held: _Block | None = None
        self.measurements = data.get("measurements")
        self.queued = False
        self.settled = False


class _LossBatch:
    """One detached stack per device per flush, read only by the writer."""

    def __init__(self, terms: list[torch.Tensor]) -> None:
        self.stack = torch.stack(terms)
        self.ready = (torch.cuda.current_stream(self.stack.device).record_event()
                      if self.stack.device.type == "cuda" else None)
        self.host: list[float] | None = None

    def value(self, index: int) -> float:
        if self.host is None:
            if self.ready is not None:
                torch.cuda.current_stream(self.stack.device).wait_event(self.ready)
            self.host = self.stack.tolist()
        return self.host[index]


def _loss_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep loss transfer independent of user scalar dtypes and of blocking ring copies."""
    groups: dict[torch.device, list[int]] = {}
    for i, row in enumerate(rows):
        value = row.get("loss_value")
        if isinstance(value, torch.Tensor):
            groups.setdefault(value.device, []).append(i)
    out = list(rows)
    references = {}
    for i, row in enumerate(rows):
        if "terms" not in row.get("loss_weighting", {}):
            continue
        note = row["loss_weighting"]
        terms = [dict(term) for term in note["terms"]]
        out[i] = {**row, "loss_weighting": {**note, "terms": terms}}
        for term in terms:
            for key, tensor in term.items():
                if isinstance(tensor, torch.Tensor):
                    references.setdefault((tensor.device, tensor.dtype), []).append((term, key))
    for locations in references.values():
        try:
            batch = _LossBatch([term[key] for term, key in locations])
        except Exception:
            batch = None
        for offset, (term, key) in enumerate(locations):
            term[key] = (batch, offset)
    for indices in groups.values():
        batch = _LossBatch([rows[i]["loss_value"] for i in indices])
        for offset, i in enumerate(indices):
            out[i] = {**out[i], "loss_value": (batch, offset)}
    return out


def _scalars_gather(rows: list[dict[str, Any]], moves: _Moves) -> tuple[list[dict[str, Any]], list[tuple[int, list[tuple[int, str]]]]]:
    """`_scalars_to_cpu`'s first half, on the device: each device's tensors stacked (to the dtype of its
    first, as there) and added to `moves`. Returns copies of the rows and where each value goes."""
    by_device: dict[torch.device, list[tuple[int, str, torch.Tensor]]] = {}
    for i, row in enumerate(rows):
        for name, value in row.items():
            if isinstance(value, torch.Tensor):
                by_device.setdefault(value.device, []).append((i, name, value))
    plan = [
        (moves.add(torch.stack([t.to(entries[0][2].dtype) for _, _, t in entries])), [(i, name) for i, name, _ in entries])
        for entries in by_device.values()
    ]
    return [dict(row) for row in rows], plan


def _scalars_settle(gathered: tuple[list[dict[str, Any]], list[Any]], values: list[torch.Tensor]) -> list[dict[str, Any]]:
    rows, plan = gathered
    for index, keys in plan:
        for (i, name), value in zip(keys, values[index].tolist()):
            rows[i][name] = value
    return rows


_Plan = list[tuple[dict[str, Any], Any, int, bool]]


def _kept_in(held: Any, moves: _Moves, plan: _Plan, whole: bool) -> Any:
    """A dict of a checkpoint note copied, with each one-element tensor in it added to `moves`; `held` itself where it
    holds none. A tensor on `meta` holds no value and is left as it is."""
    if not isinstance(held, dict) or not any(isinstance(v, torch.Tensor) and v.numel() == 1 and v.device.type != "meta"
                                             for v in held.values()):
        return held
    held = dict(held)
    for key, value in held.items():
        if isinstance(value, torch.Tensor) and value.numel() == 1 and value.device.type != "meta":
            plan.append((held, key, moves.counter(value), whole))
    return held


def _note_numbers(note: Any, moves: _Moves, plan: _Plan) -> Any:
    """A checkpoint note (a row's `load`, `save` or one of its `more_saves`) with each number `Session.checkpoint` kept
    on its device (`data._keeping_device_numbers`: in a component, in an entry of `optimizers`, in `counters`) added to
    `moves`, on copies of the dicts that hold one; the note itself where it holds none. A counter settles as a whole
    number."""
    if not isinstance(note, dict):
        return note
    before, out = len(plan), dict(note)
    components, each = note.get("components"), note.get("optimizers")
    if isinstance(components, dict):
        out["components"] = {kind: _kept_in(identity, moves, plan, False) for kind, identity in components.items()}
    if isinstance(each, list):
        out["optimizers"] = [_kept_in(entry, moves, plan, False) for entry in each]
    if isinstance(note.get("counters"), dict):
        out["counters"] = _kept_in(note["counters"], moves, plan, True)
    return out if len(plan) > before else note


def _checkpoints_gather(
    rows: list[dict[str, Any] | None], moves: _Moves,
) -> tuple[list[dict[str, Any] | None], list[tuple[int, _Plan]]]:
    """A resumed optimizer's `step` tensor, and each number a checkpoint note kept on its device (`_note_numbers`),
    added to `moves`, on a copy of its row (the training thread may still change the row of a held step)."""
    out: list[dict[str, Any] | None] = []
    plans = []
    for row in rows:
        if row is None:
            out.append(None)
            continue
        plan: _Plan = []
        snapshot = row.get("optimizer") if row else None
        if snapshot is not None and isinstance(snapshot.get("step_after"), torch.Tensor):
            value = snapshot["step_after"]
            row = {**row, "optimizer": {**snapshot}}
            if value.numel() == 1:
                plan.append((row["optimizer"], "step_after", moves.counter(value), False))
            else:
                row["optimizer"]["step_after"] = None
        each = row.get("optimizers") if row else None
        if isinstance(each, list) and any(isinstance(s, dict) and isinstance(s.get("step_after"), torch.Tensor)
                                          for s in each):
            row = {**row, "optimizers": [dict(s) if isinstance(s, dict) else s for s in each]}
            for snapshot in row["optimizers"]:
                value = snapshot.get("step_after") if isinstance(snapshot, dict) else None
                if isinstance(value, torch.Tensor):
                    if value.numel() == 1:
                        plan.append((snapshot, "step_after", moves.counter(value), False))
                    else:
                        snapshot["step_after"] = None
        for name in ("load", "save"):
            note = row.get(name) if row else None
            kept = _note_numbers(note, moves, plan)
            if kept is not note:
                row = {**row, name: kept}  # type: ignore[dict-item]
        more = row.get("more_saves") if row else None
        if isinstance(more, list):
            kept_saves = [_note_numbers(note, moves, plan) for note in more]
            if any(a is not b for a, b in zip(kept_saves, more)):
                row = {**row, "more_saves": kept_saves}  # type: ignore[dict-item]
        if plan:
            plans.append((len(out), plan))
        out.append(row)
    return out, plans


def _read_counter(held: dict[str, Any], key: Any, value: torch.Tensor, whole: bool) -> None:
    """Read a snapshot on the writer, or an already staged host value."""
    if value.device.type != "cpu":
        stream = getattr(value, "_tensorquill_counter_stream", None)
        if stream is None:
            value = value.cpu()
        else:
            with torch.get_device_module(value.device).stream(stream):
                value = value.cpu()
    number = value.reshape(()).item()
    if whole:
        try:
            number = None if isinstance(number, bool) else int(number)
        except (OverflowError, TypeError, ValueError):
            number = None
        if number is None:
            del held[key]
            return
    held[key] = number


def _checkpoints_settle(
    gathered: tuple[list[dict[str, Any] | None], list[tuple[int, _Plan]]], values: list[torch.Tensor],
    pending: list[list[_CounterRead]] | None = None,
) -> list[dict[str, Any] | None]:
    """Keep unstaged device reads with their step until the writer takes it, including a held step's release."""
    rows, plans = gathered
    for i, plan in plans:
        for held, key, index, whole in plan:
            value = values[index]
            if pending is not None and value.device.type != "cpu":
                if not pending:
                    pending.extend([] for _ in rows)
                pending[i].append((held, key, value, whole))
            else:
                _read_counter(held, key, value, whole)
    return rows


def _scalars_to_cpu(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace logged tensors with Python floats: one transfer per device for the block."""
    moves = _Moves()
    gathered = _scalars_gather(rows, moves)
    return _scalars_settle(gathered, [_cpu_copy(part) for part in moves.parts])


def _data_gather(
    rows: list[Any], moves: _Moves, *, pinned: bool = True, from_signal: Callable[[BaseException], bool] | None = None
) -> tuple[list[Any], list[int], list[tuple[int, list[tuple[int, int, str]]]]]:
    """Stack deferred counts by device and whether a blocking fallback is allowed."""
    by_device: dict[tuple[torch.device, bool], list[tuple[int, int, str, torch.Tensor]]] = {}
    deferred_rows: list[int] = []
    for i, row in enumerate(rows):
        if row is not None and hasattr(row, "deferred_tensors") and hasattr(row, "finalize"):
            deferred_rows.append(i)
            for mb, field, tensor in row.deferred_tensors():
                packed = field.startswith("packed.")
                if not packed or pinned:
                    by_device.setdefault((tensor.device, packed), []).append((i, mb, field, tensor))
    # Keep packed reductions separable if staging fails after this gather. Both
    # stacks travel in the same pinned copy on the normal path.
    plan = []
    for (_, packed), entries in by_device.items():
        try:
            index = moves.add(torch.stack([t.to(torch.int64).reshape(()) for _, _, _, t in entries]))
        except Exception as error:
            if not packed or (from_signal is not None and from_signal(error)):
                raise
            continue  # unresolved packed keys settle as unavailable
        if packed:
            moves.pinned_only.add(index)
        plan.append((index, [(i, mb, field) for i, mb, field, _ in entries]))
    return list(rows), deferred_rows, plan


def _data_settle(
    gathered: tuple[list[Any], list[int], list[tuple[int, list[tuple[int, int, str]]]]],
    values: list[torch.Tensor],
) -> list[dict[str, Any] | None]:
    rows, deferred_rows, plan = gathered
    if not deferred_rows:
        return rows
    resolved: dict[int, dict[tuple[int, str], int]] = {}
    for index, keys in plan:
        for (i, mb, field), value in zip(keys, values[index].tolist()):
            resolved.setdefault(i, {})[(mb, field)] = int(value)
    out: list[dict[str, Any] | None] = list(rows)
    for i in deferred_rows:
        out[i] = rows[i].finalize(resolved.get(i, {}))
    return out
