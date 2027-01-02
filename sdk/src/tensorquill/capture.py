"""Tier 0 and Tier 1 capture: per-layer activation statistics, gradient and weight norms,
learning rates and MoE load.

Rules this module follows (see the Capture SDK section of the v3 plan):

- Forward hooks are registered once, before the model's first compiled call, and never changed: they stay
  after `close()`, and the next session on the model that would register the same ones takes them over (`_Hooks`).
- A hook only computes fixed-size statistics and writes them in place into a buffer that
  was allocated once on the model's device. No `.cpu()`, no I/O, no Python-side state.
- After each optimizer step the buffers are copied into one row of an on-device ring.
  Every `every` steps the ring moves to the CPU and a worker thread hands it to the sink.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import errno
import itertools
import logging
import math
import numbers
import operator
import os
import queue
import shlex
import shutil
import tempfile
import sys
import threading
import time
import warnings
import weakref
from dataclasses import dataclass, replace as _replace
from pathlib import Path
from types import FunctionType, GeneratorType
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Sequence

import torch
from torch import nn
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)

from .data import (
    FOLDER_TENSORS,
    DataStep,
    LoaderPass,
    WatchedLoader,
    _clean_dataset_reference,
    _dataset_mapping,
    _identity,
    _keeping_device_numbers,
    batch_reference,
    batch_token_stats,
    checkpoint_manifest,
    data_fields,
    dataset_info,
    explicit_token_stats,
    files_manifest,
    folder_tensor_coverage,
    folder_text,
    list_folder,
    load_manifest,
    optimizer_entries,
    optimizer_state_id,
    optimizer_step_value,
    shares_live,
)
from . import datawait
from .reply_endings import reply_endings_for
from .distributed import (
    FINGERPRINT_WIDTH,
    PROJECTION_NAME,
    SIGNATURE_NAME,
    _observation_table,
    _replica_exclusions,
    _spread_and_unread,
    _reason_code,
    _unread_reason,
    fold64_finish,
    group_ranks,
    name_v1_seed,
    slice_table,
    unwrap_local,
)
from .flight_errors import _without_traceback
from .probe import (
    _finish_attention,
    ProbeState,
    find_head,
    input_signature,
    install_head_hook,
    install_probe_hooks,
    probe_callable,
    run_probe,
    fsdp_units,
)
from .beatfile import BeatFile
from .sink import (
    COMPRESS_ENV,
    COMPRESS_FORMS,
    OUTPUT_FOLDER,
    JsonlSink,
    MemorySink,
    Sink,
    clear_end_marker,
    fallback_folder,
    fallback_folder_unchanged,
    fallen_back_files,
    falls_back,
    records_file_name,
    records_file_of,
    resolve_records_path,
    take_turn,
    write_end_marker,
    write_stop_notice,
)
from .measurements import _Buffer as _MeasurementBuffer
from .system import SystemPart, SystemReadings
from . import manifest as _manifest
from . import probe_ranks as _probe_ranks
from . import readers as _readers
from . import resume_config as _resume_config
from . import router_registry as _router_registry
from . import capture_names as _names
from . import capture_updates as _updates
from . import capture_experts as _experts
from . import capture_context as _context
from . import capture_integrity as _integrity
from . import capture_health as _health
from .capture_updates import (
    UPDATES_HOOKS_OFF, UPDATES_NO_OPTIMIZER, _BY_READER, _NO_OPTIMIZER_WHY, _PROFILE_WRAPPER_CODE, _READER_OPTIMIZERS,
    _READER_ROWS, _READER_SKIPPED, _UPDATE_ROWS, _UPDATE_SKIPPED, _ReaderFlag, _bare_step, _keeps_moments, _not_adam,
    _own_step, _profile_wrapper_code,
)
from .identity import BOUNDS as _BOUNDS
from .tracker import LaunchRead, RunInfo, _capture_run, _placement, _rank, _world_size, resolve_run, tracker_labels
from .tracker import pass_exchange as _tracker_pass_exchange
from . import environment as _environment
from ._batch_plan import BatchNote, SessionPlan, add_note, checked_plan, noted, rows_of, whole
from .disabled import DisabledSession
from .capture_tensors import (
    ACTIVATION_UNREAD, PARTIAL_UNREAD, COMPILED_UNREAD_SUFFIX, GRADIENT_UNREAD, WEIGHT_UNREAD, known_tensor_readers, norm_input,
)
from .capture_stats import (
    STATS, _SEEN, _LOW_PRECISION, LayerFilter, _first_tensor, _PLAIN_TYPES, _compiled_subclass, _output_unread,
    _Traced, _stats_hook, _message, _short, _short_cleaned, _DTensor, _real, _version_setter_takes_sequences, _VERSION_SETTER_TAKES_SEQUENCES,
    _restore_versions, _NotRecomputed, _add_compiled, _copy_rows, _entropy_update_compiled, _row_max_compiled, _set_row_compiled, _mark_static,
    _leaf_layers, _block_layers, _root_leaf, _select_layers, _recomputing, _Evaluating, _evaluating, _Held,
    _skip_forward, _add_square, _SQUARE_SPLIT, _SQUARE_SHIFT, _SQUARE_SHRINK, _SQUARE_TINY, _SQUARE_GROW_SHIFT,
    _SQUARE_GROW, _norm_of_squares, _from_signal_handler, _foreach_norm, _move_statistics,
)
from .capture_passes import PassCapture, declaration
from .evidence_passes import Passes
from .capture_routers import (
    Router, _detached, _routing_map, _tokens, _index_range_problem, _router_source, _refusal, _AutoIndices, _auto_refusal,
    _not_indices, _unusable, _ids_per_token, _ids_per_token_why, _PROBABILITIES_TOKENS, _ENTROPY_WIDTH,
    _probabilities_tolerance, _token_entropy, _count_width, _router_hook, _check_router, _entropy_fix,
    _entropy_refusal, _custom_family, _router_stats, _entropy_entry, _same_reading,
)
from .capture_transfer import (
    _Block, _cpu_copy, PINNED_BUFFERS, _PINNED_ALIGN, _PINNED_MIN_BYTES,
    _record_stream, _CudaCopies, _pinned_backend, _PinnedPool, _Moves, _Transfer, _Pending, _LossBatch, _loss_rows,
    _scalars_gather, _scalars_settle, _checkpoints_gather, _checkpoints_settle, _scalars_to_cpu,
    _data_gather, _data_settle,
)
from .capture_files import (
    _undo, _open_default_sink, _open_records_file, _shown, _brief_error, _restore_file, _claim_manifest, _shared_file,
    _last_training_step, _numbering_found, _numbering_restarts,
)
from .capture_options import (
    RestoredProgress, _OMITTED, _resume_start, _group_across_ranks,
    WEIGHT_EVERY, CAPTURE_MODES, _sharded, _explicit_step, _counted_step, _Plan, _plan_session,
    _check_given_optimizers, _select_replica_params, _beat_interval, _compress_form, _min_free_bytes,
    _ownership, _holds_shard_view,
)
from .capture_step import (
    _weighting_term, _weighting_values,
    _check_microbatches,
    FOREIGN_STEPS_WARNING,
    NotAStep,
    _CALLER_SKIPPED,
    _CLIP_CALLS,
    _CLIP_WHOLE,
    _CLOSURE_READER,
    _MICROBATCHES,
    _MICROBATCHES_NOTED,
    _OPTIMIZER_SKIPPED,
    _FLAG_NOT_READ,
    _SKIP_FLAG_NOT_READ,
    SKIP_APPLIED,
    SKIP_NEITHER,
    SKIP_NOT_FINITE,
    SKIP_SKIPPED,
    _DYNAMO_DIR,
    _ON_A_DEVICE,
    _SCALED_OPTIMIZERS,
    _SKIPPED_OPTIMIZERS,
    _ScalerWatch,
    _StepAccount,
    _OptimizerHooks,
    _caller_frame,
    _closure_reader,
    _skipped_by,
    _frame_key,
    _given_rates,
    _group_sizes,
    _initialising_state,
    _install_scaler_watch,
    _learning_rates,
    _on_stack,
    _optimizer_snapshot,
    _scaler_watch,
    _steps_optimizer,
)
from .capture_frozen import (
    FROZEN_SAMPLES, _META as _FROZEN_META, check_options as _frozen_options, enabled as _frozen_enabled,
    _own_dispatch, record_entry as _frozen_record, start as _frozen_start,
)

SCHEMA_VERSION = 1
SCALARS_SCHEMA_VERSION = 2
PROBE_EVERY = 1000
QUEUE_STEPS = 400
QUEUE_MIN_RINGS = 2
CLOSE_SECONDS = 60.0
STOPPED_CLOSE_SECONDS = 1.0
EXIT_CLOSE_SECONDS = 10.0
STOP_SAID = ("no later step is written, nor a scalar still pending, and the records file gets no end marker: once "
             "the writer has ended, <name>.stop.json beside it says capture stopped, with the reason and the step, so "
             "the file reads as stopped, not as closed. The cause is session.writer_error.")
INDEX_CACHE_SIZE = 32


_log = logging.getLogger("tensorquill")

DEFAULT_MIN_FREE_BYTES = 1 << 30
RESERVE_CHECK_SECONDS = 10.0


def _free_bytes(folder: Path) -> int:
    """The bytes free to this user on `folder`'s filesystem (`shutil.disk_usage`: `statvfs`'s
    `f_bavail * f_frsize` on POSIX). Tests replace it. Measured on Nov 29, 2026 (M1 Pro, macOS, local
    APFS disk, load about 8): 22.8 us a call, the median of 200 calls; a network filesystem was not
    measured, and a hung one would hold the writer thread here, never the training thread."""
    return shutil.disk_usage(folder).free


class DiskReserveError(RuntimeError):
    """The records folder's filesystem had less free space than the reserve (`init(min_free_bytes=)`)."""


def _probe_target(model: nn.Module) -> nn.Module:
    """The module the probe's forward runs on: the module inside a `DistributedDataParallel` wrapper, else
    `model`. A forward through the wrapper is a collective and changes the next training step: before it DDP
    broadcasts rank 0's buffers (`_sync_buffers`, with `broadcast_buffers` at its default), and a forward made
    without gradients leaves `require_forward_param_sync` False, so the next training forward makes no buffer
    broadcast (two Gloo ranks on an Apple M1 Pro, macOS, PyTorch 2.15.0, Dec 1, 2026: the probe's step made one
    collective more and the next step one fewer). The module inside runs no collective and leaves the wrapper's flags as they were. A
    callable `probe=` therefore receives the module inside. Read by type, so an FSDP1 wrapper, which has a
    `module` too, is never unwrapped (the probe is off under FSDP1, `_sharded`)."""
    if isinstance(model, nn.parallel.DistributedDataParallel):
        return model.module
    return model


_PLAIN = (str, int, float, bool, type(None))


def _same(one: Any, other: Any) -> bool:
    """`_differ`'s comparison: the same object, or plain values alike (dicts, lists and tuples of the same type, and
    strings, numbers, booleans and None, a NaN equal to a NaN). Any other value is never compared by value."""
    if one is other:
        return True
    kind = type(one)
    if kind is not type(other):
        return False
    if kind is float:
        return one == other or (one != one and other != other)
    if kind in _PLAIN:
        return one == other
    if kind is dict:
        return one.keys() == other.keys() and all(_same(value, other[key]) for key, value in one.items())
    if kind is list or kind is tuple:
        return len(one) == len(other) and all(_same(a, b) for a, b in zip(one, other))
    return False


def _differ(one: Any, other: Any) -> bool:
    """Whether two checkpoint notes differ, for the warning of a replaced save. Only their plain values are compared
    (`_same`): a value of any other type, a tensor among them, counts as the same only where both notes hold that
    very object, so a tensor's values are never read and no device is synchronised. Nothing is raised into training:
    a note that cannot be walked (one that holds itself) counts as differing."""
    try:
        return not _same(one, other)
    except Exception:  # noqa: BLE001
        return True


def _check_after_step(after_step: int | None) -> None:
    if after_step is not None and (type(after_step) is not int or after_step < 0):
        raise TypeError(f"after_step= takes the step a checkpoint followed, a whole number from 0, not {after_step!r}")


def _after_load_beside(kept: Any, newer: Mapping[str, Any]) -> bool:
    """Preserve both reported folders at one step. Also keep both saves when the newer one was made
    after a load still waiting for its record (`after_load`) and the kept one before it, which that load may repeat."""
    if isinstance(kept, dict) and "folder" in kept and "folder" in newer:
        return True
    return newer.get("after_load") is True and isinstance(kept, dict) and kept.get("after_load") is not True


class _TableOnUse:
    """The session's table of recorded names (`capture_names`), made from `_given_names` the first time a name is
    asked of it (by the router registry, while the session is planned, after the plan's own checks of the model and
    `layers=`) or when the session is made."""

    def __init__(self, model: Any, layers: Any) -> None:
        self._model, self._layers, self._table = model, layers, None

    def made(self) -> Any:
        if self._table is None:
            self._table = _names.RecordedNames(_given_names(self._model, self._layers))
        return self._table

    def recorded(self, name: str) -> str:
        return self.made().recorded(name)


def _given_names(model: Any, layers: Any) -> list[str]:
    """The names a session is given when it starts, in the order they are cleaned (`capture_names`): the model's
    modules, its parameters, then the names of `layers=` where it is a list of names."""
    found = [name for name, _ in model.named_modules() if name]
    found += [name for name, _ in model.named_parameters(remove_duplicate=False)]
    if layers is not None and not isinstance(layers, str) and not callable(layers):
        found += [name for name in layers if isinstance(name, str)]
    return found


def _warn(message: str, stacklevel: int = 2) -> None:
    """`warnings.warn(message, RuntimeWarning)` for code the training thread reaches, which must
    never raise into training. Under `python -W error` (or any filter that makes a
    `RuntimeWarning` an error) `warnings.warn` raises the warning instead: it is then logged
    on the `tensorquill` logger, which prints it to stderr when no handler is set, and the
    caller goes on. A filter that ignores the warning still silences it."""
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=_manifest._pointing(stacklevel + 1))
    except Exception:  # noqa: BLE001
        try:
            _log.warning("%s", message)
        except Exception:  # noqa: BLE001
            pass


def _tell(line: str) -> None:
    """`line` on standard error, for the person who runs the job: where the records go, said once as a
    session starts and once as it closes (`init(quiet=...)`, `TENSORQUILL_QUIET`). Never on standard output,
    which may be the job's own data, and never as a warning, so `python -W error` changes nothing. Never
    raises: with no standard error (`sys.stderr` None), or one that is closed or broken, nothing is said.
    On the process's own standard error the line goes straight to its file descriptor, after what the job
    wrote there before, so a line that could not be written is not left in the stream's buffer: Python
    flushes that buffer at exit, and a failure there makes the process exit with status 120 (measured with
    file descriptor 2 closed, Python 3.12, Dec 3, 2026). Another stream (one a test or the job put in its
    place) is written to as it is."""
    try:
        stream = sys.stderr
        if stream is None:
            return
        if stream is sys.__stderr__:
            try:
                fd = stream.fileno()
            except Exception:  # noqa: BLE001  a stream with no file descriptor: written to as it is, below
                fd = None
            if fd is not None:
                stream.flush()
                data = (line + "\n").encode(getattr(stream, "encoding", None) or "utf-8", "backslashreplace")
                while data:
                    data = data[os.write(fd, data):]
                return
        stream.write(line + "\n")
        stream.flush()
    except Exception:  # noqa: BLE001  a line for the reader never stops a run
        pass


def _records_lines(records_file: Path, run_id: str | None, world: int) -> tuple[str, str]:
    """The two lines a session says of its records file on rank 0 (`_tell`): as it starts, the file and
    the command that reads it; as it closes, the file again and the command that serves the UI page.
    The path is made absolute at the start, so the closing line names the same file and folder when the
    job has changed its working folder since."""
    path = os.path.abspath(records_file)
    folder = os.path.dirname(path)
    command = f"python -m tensorquill {shlex.quote(path)}"
    serve_command = f"python -m tensorquill serve --records {shlex.quote(folder)} --ui"
    ranks = f", rank 0 of {world} (each rank writes a records file of its own)" if world > 1 else ""
    named = f"run {run_id}" if run_id else "this run"
    return (
        f"TensorQuill: recording {named}{ranks} to {path}. Read it with: {command}",
        f"TensorQuill: closed; the records of {named}{' (rank 0)' if world > 1 else ''} are in {path}. Open the page with: {serve_command}",
    )


def _finite_or_text(value: float) -> float | str:
    """A fingerprint as the observation writes it (contract 1): a finite number as it is, and
    otherwise `"nan"`, `"inf"` or `"-inf"`, in the record itself, since not every path a record
    takes (a `MemorySink`, the stream's row) goes through the JSONL sink's own conversion."""
    if math.isfinite(value):
        return float(value)
    return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")


_clip_sessions: list["Session"] = []
# At most two wrappers: the one around the first function ever watched, and the latest around another.
_clip_wrappers: list[Callable[..., Any]] = []
_clip_watching: Callable[..., Any] | None = None
_value_watching: Callable[..., Any] | None = None
_value_wrappers: list[Callable[..., Any]] = []
_UNKNOWN_CLIP_PARAMETERS = "the clipping parameters could not be observed without changing the call"
_LIST_ITERATOR = type(iter([]))
_UNKNOWN_CLIP_ORDER = "the norm type could not be checked without another conversion"


def _queue_rings(every: int) -> int:
    """Rings of `every` steps the writer may fall behind: `max(QUEUE_MIN_RINGS, ceil(QUEUE_STEPS /
    every))`, so 400 at every=1, 8 at the default 50, 4 at 100 and 2 from every=200 up."""
    return max(QUEUE_MIN_RINGS, math.ceil(QUEUE_STEPS / every))


def _queue_blocks(every: int) -> int:
    """The writer queue's size in blocks: `_queue_rings` rings. A full ring is queued as two blocks,
    all but its newest step and then that step (`_hold_newest`), one when it is one step."""
    return _queue_rings(every) * (1 if every == 1 else 2)


class _WriterQueue(queue.Queue):
    """The writer's queue, which keeps the item the writer took last, so that the training thread can tell
    whether an item it was handing over when an exception cut the hand-over short is in (`holds`). The item
    is kept under the queue's lock, on the writer thread, which no signal handler runs on; it stays referenced
    until the writer takes the next one.

    The training thread puts through `offer`, which waits for the queue's lock at most `QUEUE_LOCK_SECONDS`: an
    exception raised into the training thread inside `queue.Queue.put` (at the return of `Condition.__enter__`)
    can leave the lock taken for good, and `put_nowait` would then wait on it for ever. The writer holds the
    lock for a few microseconds a block, so a lock not free within that bound is taken as lost and capture stops
    (`Session._queue_lost`). Limits: a writer held inside the lock for longer (the process stopped and resumed,
    extreme CPU starvation) is taken as lost too, where `put_nowait` waited and wrote everything; the lock was
    seen taken in none of about 85,000 real puts. A signal handler that calls `close()` while the training thread
    is inside `offer`'s `with` block (a few microseconds a block) finds the lock taken by its own thread, and after
    the bound capture stops."""

    last_taken: Any = None

    def _get(self) -> Any:
        item = super()._get()
        self.last_taken = item
        return item

    def _lock_lost(self) -> bool:
        """Whether the lock stayed taken for `QUEUE_LOCK_SECONDS`. Only the training thread, the one signal handlers
        run on, can lose it, so once it is seen free the `with` that follows waits at most for the writer's few
        microseconds. The `with` takes it in C, with no point between its taking and the block where an exception
        raised into this thread could come, on CPython 3.10 to 3.13 by their bytecode (SETUP_WITH, or BEFORE_WITH
        with no periodic check); `acquire(timeout=...)` returns to Python first, which has one. On 3.14 the
        `__enter__` call is a CALL that ends with a periodic check before SETUP_WITH, so a handler can run with the
        lock taken and outside the block, leaving it taken: the bound then stops capture, and nothing hangs."""
        if not self.mutex.locked():
            return False
        for _ in range(100):
            time.sleep(0)
            if not self.mutex.locked():
                return False
        ends = time.monotonic() + QUEUE_LOCK_SECONDS
        while self.mutex.locked():
            if time.monotonic() >= ends:
                return True
            time.sleep(0.0005)
        return False

    def holds(self, item: Any) -> bool | None:
        """Whether `item` was put: still in the queue, or the last item the writer took; None when the queue's lock
        stayed taken (`_lock_lost`). Asked only before the training thread puts another item, so an item taken
        earlier is the last taken. Never waits longer than `QUEUE_LOCK_SECONDS` for a lost lock."""
        if self._lock_lost():
            return None
        with self.mutex:
            return self.last_taken is item or any(queued is item for queued in self.queue)

    def offer(self, item: Any, timeout: float = 0.0) -> str:
        """`put` that never waits on a lost lock: "put", "full" (no room within `timeout` seconds, none by default),
        or "locked" (the lock stayed taken, `_lock_lost`; nothing was put)."""
        if self._lock_lost():
            return "locked"
        with self.mutex:
            ends = time.monotonic() + timeout
            while self.maxsize > 0 and self._qsize() >= self.maxsize:
                left = ends - time.monotonic()
                if left <= 0:
                    return "full"
                self.not_full.wait(left)
            self._put(item)
            self.unfinished_tasks += 1
            self.not_empty.notify()
            return "put"


QUEUE_LOCK_SECONDS = 1.0

SCALARS_LOCK_SECONDS = 1.0

SCALARS_FLUSH_SECONDS = 10.0

_is_dynamo_compiling = torch.compiler.is_dynamo_compiling


_scalar_sessions: "weakref.WeakSet[Any]" = weakref.WeakSet()


def _renew_scalars_locks() -> None:
    """In a child process just forked (`os.register_at_fork`): each open session's scalars lock, the hand-over's lock,
    condition and marks are made again, as `logging` makes its handlers' locks again. A lock
    another thread of the parent held at the fork would stay taken in the child, where that thread does not exist:
    every log there waited the lock's bound, and a log under "eval" or close() waited for the hand-over's lock for
    ever."""
    global _optimizer_lock
    _optimizer_lock = threading.RLock()
    for session in list(_scalar_sessions):
        try:
            session._new_scalars_locks()
        except Exception:  # noqa: BLE001  a child that cannot log under the lock still runs
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew_scalars_locks)


class _MirrorCall(dict):
    """The values the scalar mirror hands to `Session.log` (`mirror._log_into`). Its type is the mark that the call
    is the mirror's, carried by the call itself and never set on the session, so a value another thread logs
    meanwhile is never taken for the mirror's. `take` is the mirror's explicit-wins rule (`mirror._take`), which
    `log` runs under the session's scalars lock with the write it decides (`Session._write_scalars`)."""

    __slots__ = ("take",)

WRITER_WAKE_SECONDS = 1.0


_RING_LISTS = (
    "_steps", "_ring_lr", "_ring_ts", "_ring_scalars", "_ring_amp", "_ring_probe", "_ring_grad_seen",
    "_ring_weight_seen", "_ring_clip_seen", "_ring_update_seen", "_ring_no_optimizer", "_ring_spread_seen",
    "_ring_scope", "_ring_obs_seen", "_ring_data", "_ring_checkpoint", "_ring_wait",
)
_RING_STATE = _RING_LISTS + ("_held", "_scalar_records")
_NOTES_SAID = ("_update_why_written", "_grad_why_written", "_router_refusals_written", "_router_forms",
               "_layers_not_read_written")


# Keep inactive optimizer hook slots stable while PyTorch iterates them. This
# stdlib no-op accepts the three positional arguments and returns None. Dynamo
# skips its frame without a graph break in the optimizer's hook loop.
_noop_hook = contextlib.nullcontext().__exit__


_last_attempt = 0
_attempt_lock = threading.RLock()


def _next_attempt() -> int:
    """This moment in Unix milliseconds, and never the same value twice in one process."""
    global _last_attempt
    now = time.time_ns() // 1_000_000
    with _attempt_lock:
        attempt = _last_attempt = max(now, _last_attempt + 1)
    return attempt


def _coming_attempt() -> int:
    """The least attempt `_next_attempt` can give next, without taking it or reading the clock: what
    `init` checks against the server's Int64 bound before the stream starts (`flight.attach`), as the
    session takes its attempt later. Past the bound it is exactly the one taken, since the clock in
    milliseconds is far below it; a session started in between on another thread can only make the
    one taken larger. It reads no clock, so a caller that replaces this module's `time` changes nothing."""
    return _last_attempt + 1


_handing_over = threading.local()


def _attempt_handed_over() -> int | None:
    return getattr(_handing_over, "attempt", None)


def _clip_wrapper(original: Callable[..., Any], *, value: bool = False) -> Callable[..., Any]:
    """The function put in `original`'s place while a session watches clipping. It calls `original`, always the
    same one, so a reference kept to it still clips after the last close, and a function that itself calls an
    earlier wrapper (one a library put around it while a session was open) never comes back to this one. Only the
    wrapper in place now (`_clip_watching`) records, so a call that passes through two of them is recorded once."""

    known = (type(original) is FunctionType and original.__module__ in ("torch.nn.utils", "torch.nn.utils.clip_grad")
             and original.__name__ == ("clip_grad_value_" if value else "clip_grad_norm_")
             and original.__code__.co_filename == torch.nn.utils.clip_grad.__file__)

    def wrapper(parameters: Any, *args: Any, **kwargs: Any) -> Any:
        if value:
            sessions = [s for s in _clip_sessions if s._clip_details is not None] if _value_watching is wrapper else []
        else:
            sessions = list(_clip_sessions) if _clip_watching is wrapper else []
        if not torch.compiler.is_compiling():
            return _eager_clip(original, known, parameters, args, kwargs, sessions, value=value)
        if value:
            for session in sessions:
                session._clip_compiled = True
            return original(parameters, *args, **kwargs)
        if not isinstance(parameters, torch.Tensor):
            if known:
                with torch.no_grad():
                    items = list(parameters)
                if not items and isinstance(parameters, GeneratorType):
                    return original(parameters, *args, **kwargs)
                parameters = items
            elif type(parameters) is not list and type(parameters) is not tuple:
                for session in sessions:
                    session._clip_calls = _ClipCall()
                    session._clip_compiled = True
                    session._clip_unread = _UNKNOWN_CLIP_PARAMETERS
                    if session._clip_details is not None and session._not_a_step is None:
                        session._clip_details.unobserved_parameters()
                return original(parameters, *args, **kwargs)
        watching = [s for s in sessions if _clips_session(s, parameters)]
        if watching:
            params = (parameters,) if isinstance(parameters, torch.Tensor) else parameters
            first_id, single = id(params[0]), len(params) == 1
        total_norm = original(parameters, *args, **kwargs)
        for session in watching:
            session._clip_calls = _ClipCall()
            session._clip_compiled = True
            details = session._clip_details
            if details is not None:
                slot = session._param_index.get(first_id)
                details.compiled = (_ClipCall(), details.compiled[0], slot, single)
            l2 = _clip_is_l2(args, kwargs)
            if l2 is None:
                session._clip_unread = _UNKNOWN_CLIP_ORDER
            elif l2:
                session._record_grad_norm(total_norm, whole=False, watched=True)
        return total_norm

    wrapper.original = original  # type: ignore[attr-defined]
    return wrapper


def _begin_clip(watching, sessions, parameters, known, args, kwargs, *, value, partial=False):
    for session, step, details in sessions:
        try:
            if (session._step_ends != step or session._clip_details is not details
                    or session._closed_call("clip_grad_norm_()") or not _clips_session(session, parameters)):
                continue
        except Exception as error:
            if _from_signal_handler(error):
                raise
            continue
        call = None
        if details is not None and session._not_a_step is None:
            try:
                call = details.begin(parameters, session._param_index, known,
                                     args[0] if args else kwargs.get("clip_value" if value else "max_norm"),
                                     args[1] if len(args) > 1 else kwargs.get("norm_type", 2.0),
                                     streamed=type(parameters) is _ClipParameters)
                if value and call.facts:
                    if known:
                        call.facts["algorithm"] = "value"
                    call.facts.pop("norm_type", None)
                if partial:
                    call.facts.pop("parameters", None)
                    call.facts.pop("gradients", None)
            except Exception as error:
                if _from_signal_handler(error):
                    raise
                details.unobserved()
        complete = (session._numerical_context is not None and known and not value and not partial
                    and _health.full_clip(session, parameters))
        watching.append((session, step, details, call, complete))


class _ClipOrder:
    """Keep torch's one conversion of a plain CPU scalar, at the point where torch requests it."""

    def __init__(self, order: torch.Tensor):
        self.order = order
        self.value = None

    def __float__(self) -> float:
        self.value = float(self.order)
        return self.value


def _clip_iterator(parameters: Any) -> bool:
    return type(parameters) is _LIST_ITERATOR or type(parameters) is itertools.chain


def _eager_clip(original, known, parameters, args, kwargs, sessions, *, value=False):
    """Keep watchers at entry. Let the caller consume generators in its own grad mode."""
    if not sessions:
        return original(parameters, *args, **kwargs)
    sessions = [(s, s._step_ends, s._clip_details) for s in sessions]
    order = args[1] if len(args) > 1 else kwargs.get("norm_type", 2.0)
    observed_order = None
    if (known and not value and type(order) is torch.Tensor and order.device.type == "cpu" and order.layout == torch.strided
            and not order.is_nested and not order.is_complex() and not order.is_quantized and order.numel() == 1):
        observed_order = _ClipOrder(order)
        if len(args) > 1:
            args = (args[0], observed_order, *args[2:])
        else:
            kwargs = {**kwargs, "norm_type": observed_order}
    watching = []
    seen = []

    streams = []

    def finish_stream(partial):
        for entry, observed in streams:
            _begin_clip(watching, [entry], observed, known, args, kwargs, value=True, partial=partial)
        streams.clear()

    def observe_value(source):
        streams.extend((entry, entry[0].clip_parameters()) for entry in sessions)
        for param in source:
            for _, observed in streams:
                observed.add(param)
            yield param
        finish_stream(False)

    def observed(source):
        for param in source:
            seen.append(param)
            yield param
        _begin_clip(watching, sessions, seen, known, args, kwargs, value=value)
        seen.clear()

    try:
        if issubclass(type(parameters), torch.Tensor) or type(parameters) is tuple or type(parameters) is list:
            _begin_clip(watching, sessions, parameters, known, args, kwargs, value=value)
        elif value and (known or type(parameters) is GeneratorType or _clip_iterator(parameters)):
            parameters = observe_value(parameters)
        elif type(parameters) is GeneratorType:
            parameters = observed(parameters)
        elif known:
            with torch.no_grad():
                seen.extend(parameters)
            parameters, seen = seen, []
            _begin_clip(watching, sessions, parameters, known, args, kwargs, value=value)
        elif _clip_iterator(parameters):
            parameters = itertools.chain(observed(parameters))
        else:
            for session, step, details in sessions:
                if (session._step_ends == step and session._clip_details is details
                        and not session._closed_call("clip_grad_norm_()")):
                    if not value:
                        session._clip_calls = _ClipCall()
                        session._clip_unread = _UNKNOWN_CLIP_PARAMETERS
                    if details is not None and session._not_a_step is None:
                        details.unobserved_parameters()
            return original(parameters, *args, **kwargs)
        total_norm = original(parameters, *args, **kwargs)
    except BaseException:
        if streams:
            finish_stream(True)
        if seen:
            _begin_clip(watching, sessions, seen, known, args, kwargs, value=value, partial=True)
        for _, _, _, call, _ in watching:
            if call is not None:
                with contextlib.suppress(Exception):
                    call.failed()
        raise
    if streams:
        finish_stream(True)
    if seen:
        _begin_clip(watching, sessions, seen, known, args, kwargs, value=value, partial=True)
    if observed_order is not None:
        order = observed_order.value
    else:
        order = _clip_order(order)
    l2 = _clip_is_l2((), {"norm_type": order})
    for session, step, details, call, complete in watching:
        try:
            if session._clip_details is not details or session._closed_call("clip_grad_norm_()"):
                continue
            if call is not None:
                try:
                    if known and not value and type(order) is float and call.facts:
                        call.facts = {**call.facts, "norm_type": order}
                    call.finish(None if value else total_norm)
                except Exception as error:
                    if _from_signal_handler(error):
                        raise
            if value:
                continue
            if session._step_ends != step or session._clip_details is not details:
                continue
            session._clip_calls = _ClipCall()
            if l2 is None:
                session._clip_unread = _UNKNOWN_CLIP_ORDER
            elif l2:
                session._record_grad_norm(total_norm, whole=False, watched=True, complete=complete)
        except Exception as error:
            if _from_signal_handler(error):
                raise
            continue
    return total_norm


def _clip_wrapper_for(original: Callable[..., Any], *, value: bool = False) -> Callable[..., Any]:
    """The wrapper around `original`: the one made before when it is the first function ever watched or the latest
    other one, so sessions that find the same function in place install the same object (compiled code that
    calls it is guarded on which object it is)."""
    wrappers = _value_wrappers if value else _clip_wrappers
    for wrapper in wrappers:
        if wrapper.original is original:  # type: ignore[attr-defined]
            return wrapper
    wrapper = _clip_wrapper(original, value=value)
    del wrappers[1:]
    wrappers.append(wrapper)
    return wrapper


class _ClipCall:
    """Invalidate earlier markers on return, even when the norm cannot enter the L2 total.
    An eager aggregate replaces this token with a count above every previous count."""

    __slots__ = ()


class _ClipParameters:
    """Observe ownership during the caller's single pass without retaining parameters."""

    def __init__(self, session):
        self.owner = weakref.ref(session)
        self.step = session._step_ends
        self.seen = False
        self.matches = False
        self.incomplete = False
        self.indices = []
        self.members = 0
        self.count = 0
        self.outside = False
        self.unindexed = {}
        self.gradients = "none"

    def add(self, parameter: Any) -> None:
        """Observe a parameter as the clipping function consumes it."""
        session = self.owner()
        if session is None or session.closed or self.step != session._step_ends or not session._clip_watched:
            return
        try:
            if not issubclass(type(parameter), torch.Tensor):
                self.incomplete = True
                return
            self.seen = True
            if not self.matches:
                self.matches = id(parameter) in session._param_ids or (
                    id(parameter) in session._frozen_ids and parameter.requires_grad
                    and _clips_unfrozen(session, (parameter,)))
            if session._clip_details is None and session._numerical_context is None:
                return
            slot = session._param_index.get(id(parameter))
            # Count multiplicity as well as distinct slots. Ignore only known inactive weights.
            if self.count <= 65536 and not (
                    slot is None and id(parameter) in session._frozen_ids
                    and type(parameter) in (torch.Tensor, torch.nn.Parameter)
                    and not parameter.requires_grad and parameter.is_leaf and parameter.grad is None):
                self.count += 1
            if self.indices is not None:
                if slot is None or len(self.indices) == 64:
                    self.indices = None
                else:
                    self.indices.append(slot)
            if slot is not None and slot < 65536:
                self.members |= 1 << slot
            elif slot is not None:
                self.outside = True
            elif id(parameter) in session._frozen_ids and parameter.requires_grad:
                if len(self.unindexed) < 64:
                    self.unindexed[id(parameter)] = weakref.ref(parameter)
                else:
                    self.outside = True
            if slot is None or type(parameter) not in (torch.Tensor, torch.nn.Parameter) or not parameter.is_leaf:
                self.gradients = None
            elif self.gradients is not None and parameter.grad is not None:
                self.gradients = "present"
        except Exception as error:
            if _from_signal_handler(error):
                raise
            self.incomplete = True


class _ClipMarker:
    """One use of a clipping boundary, or the lifetime of a missing boundary."""

    __slots__ = ("_session", "_calls", "_covers", "_complete", "_unknown", "_observation", "_unavailable",
                 "_delegated", "_members", "_thread", "_unindexed", "_slot", "__weakref__")

    def __init__(self, session: "Session | None", calls: "int | _ClipCall" = 0, *, unknown: str | None = None) -> None:
        self._unknown = unknown
        self._observation = None
        self._unavailable = None
        self._delegated = None
        self._slot = None
        self._session = session
        self._calls = calls
        self._covers = self._complete = False

    @property
    def covers_tracked_parameters(self) -> bool:
        """Whether the observed group contains each indexed trainable parameter exactly once.

        Known frozen weights without gradients are ignored. Other extra inputs give False.
        This reflects membership when the marker was made and stays the same after record().
        Incomplete or unavailable observations give False. It does not establish that clipping
        finished, changed gradients or covered the whole model or distributed job.
        """
        return self._covers

    def _matches(self, parameters, index):
        """Keep active membership separate from the per-call serialization limit."""
        if self._observation is None or self._thread is not threading.current_thread():
            return False
        if type(parameters) is _ClipParameters:
            return bool(parameters.members & self._members) or any(
                key in self._unindexed and ref() is not None and self._unindexed[key]() is ref()
                for key, ref in parameters.unindexed.items())
        params = (parameters,) if isinstance(parameters, torch.Tensor) else parameters
        for param in params:
            slot = index.get(id(param))
            if slot is not None and slot < 65536 and self._members & (1 << slot):
                return True
            ref = self._unindexed.get(id(param))
            if ref is not None and ref() is param:
                return True
        return False

    def _settle(self, session, norm, failed):
        """Finish one registration. Only a failed delegation can supply a separate recovery."""
        details, call, l2, value, start = self._observation
        self._observation = None
        delegated, self._delegated = self._delegated, None
        self._thread = None
        if self._slot is not None:
            details.markers.pop(self._slot, None)
        if details is not session._clip_details or session._closed_call("before_clip()"):
            return
        if value or failed is True:
            norm = None
        current, previous, slot, single = details.compiled
        if current is not start and norm is not None and l2 is not False:
            if slot is not None and slot < 65536 and self._slot is not None and self._members & (1 << slot):
                return
            if not single or slot is None or previous is not start or self._slot is None:
                session._clip_unread = _UNKNOWN_CLIP_PARAMETERS
                return
        if delegated is not None:
            if norm is None or not delegated.recover():
                return
            if l2 is True:
                session.record_grad_norm(norm)
                return
            if l2 is False:
                return
            call = None
        if call is None:
            if self._unknown == _UNKNOWN_CLIP_ORDER:
                details.unobserved()
            else:
                latest = details.latest
                if latest is not None and latest.returned is not None and latest.returned() is norm:
                    return
            if norm is not None:
                session._clip_unread = self._unknown
            return
        call.observed(norm, failed)
        if norm is not None and l2 is True and details is session._clip_details:
            session._record_grad_norm(norm, whole=False, complete=self._complete)

    def record(self, norm: Any, *, failed: bool = False) -> None:
        """Finish this marker once, using the pre-clip norm returned by the caller.

        Pass None when no norm was returned. Use failed=True on an exception.
        Neither contributes to the L2 total. With detailed observations an exception
        marks the attempt failed. An observed inner operation keeps its own result.
        For a missing boundary, record(None) ends the interval of unknown coverage.
        """
        session, self._session = self._session, None
        if self._unavailable is not None:
            self._unavailable.discard(self)
            self._unavailable = None
            return
        if self._observation is not None and session is not None:
            try:
                self._settle(session, norm, failed)
            except Exception as error:
                if _from_signal_handler(error):
                    raise
            return
        if (session is not None and self._unknown == _UNKNOWN_CLIP_ORDER and failed is True
                and session._clip_calls == self._calls and session._clip_details is not None):
            session._clip_details.unobserved()
        if session is not None and failed is not True and norm is not None and session._clip_calls == self._calls:
            if not self._unknown:
                if self._complete:
                    session._record_grad_norm(norm, whole=False, complete=True)
                else:
                    session.record_grad_norm(norm)
            elif not session._closed_call("before_clip()"):
                session._clip_calls = _ClipCall()
                session._clip_unread = self._unknown
                if torch.compiler.is_compiling():
                    session._clip_compiled = True
                elif (self._unknown == _UNKNOWN_CLIP_ORDER and session._clip_details is not None
                      and session._not_a_step is None):
                    session._clip_details.unobserved()


def _clip_order(order: Any) -> Any:
    """Normalize only a native float subclass whose conversion cannot invoke a caller override."""
    if type(type(order)) is type and issubclass(type(order), float) and type(order).__float__ is float.__float__:
        return float.__float__(order)
    return order


def _clip_is_l2(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool | None:
    """Whether a `clip_grad_norm_(parameters, max_norm, norm_type=2.0, ...)` call computes an
    L2 norm, the only kind recorded. Torch's and Accelerate's both take `norm_type` after
    `max_norm`, and torch reads it with `float()`, so `2`, `2.0` and `"2"` are L2. Another
    norm is not recorded: `record_grad_norm` adds up the squares of a step's norms into one
    L2 total, which means nothing for an L1 or max norm."""
    norm_type = args[1] if len(args) > 1 else kwargs.get("norm_type", 2.0)
    if type(norm_type) not in (int, float, str):
        return None
    try:
        return float(norm_type) == 2.0
    except (OverflowError, TypeError, ValueError) as error:
        if _from_signal_handler(error):
            raise
        return None if isinstance(error, OverflowError) else False


def _clips_session(session: "Session", parameters: Any) -> bool:
    """Whether the parameters given to `clip_grad_norm_` (a list, or one tensor) include any
    of `session`'s trainable ones. Not the first alone: in a LoRA or PEFT model the first is a
    frozen base weight, and the Hugging Face `Trainer` clips `model.parameters()`. The walk
    stops at the first trainable parameter, a few in for such a model.

    A parameter frozen at `init` that is trainable now counts too (BUG-26): it joins the session's
    trainable ones only at the optimizer's step (`_take_unfrozen`), after the clipping, so on the
    step it was unfrozen it was missed and that step had no `clip_grad_norm`. Looked for only when
    no parameter matched otherwise, through the session's weak references, so an id another tensor
    took after a frozen parameter was freed never matches.

    A plain loop with `in`, not `set.isdisjoint(map(id, parameters))`: inside a compiled function, Dynamo of
    PyTorch 2.11 traces `isdisjoint` given an iterator by comparing the iterator with the set's first element
    alone, so a call that did not clip that one parameter was not recorded (seen on 2.11.0, with the eager and
    inductor backends, Dec 27, 2026; the same wrong value on 2.12 and 2.13 in CI; 2.15.0 compares every element)."""
    if isinstance(parameters, torch.Tensor):
        parameters = (parameters,)
    if type(parameters) is _ClipParameters:
        return parameters.matches and parameters.owner() is session and parameters.step == session._step_ends
    ids = session._param_ids
    for param in parameters:
        if id(param) in ids:
            return True
    return bool(session._frozen) and _clips_unfrozen(session, parameters)


def _clips_unfrozen(session: "Session", parameters: Any) -> bool:
    """Whether `parameters` holds one of `session`'s parameters frozen at `init` that is trainable now."""
    trainable = {}
    for _, ref in session._frozen:
        param = ref()
        if param is not None and param.requires_grad:
            trainable[id(param)] = param
    return bool(trainable) and any(trainable.get(id(p)) is p for p in parameters)


def _watch_clipping(session: "Session") -> None:
    """Record the norm `torch.nn.utils.clip_grad_norm_` returns while `session` is open.

    The norm is computed anyway when gradients are clipped, so recording it is free. A call
    counts for the session when any of its parameters is one of the session's trainable
    ones, so a model whose first parameter is frozen (LoRA, PEFT) is covered. Only an L2 norm
    (`norm_type` 2, the default) is recorded: a call with another norm type records nothing
    as `clip_grad_norm`, and a run with no recorded `clip_grad_norm` has its spikes judged on
    `grad_norm` where that is recorded, which is read after clipping, so a spike that
    clipping flattened can go unseen.
    Lightning calls `torch.nn.utils.clip_grad_norm_` and discards the result, so this
    also covers Lightning's `gradient_clip_val`. Callers that bound the function before
    `init` (`from torch.nn.utils import clip_grad_norm_`) bypass it; they, and Megatron,
    whose optimizer returns the norm from `step()`, can call `record_grad_norm` instead.

    The function wrapped is the one `torch.nn.utils.clip_grad_norm_` holds when the first session starts to
    watch, read each time: one a library put there after an earlier session closed is the one called, and the
    one the last close puts back (CS-4: the first function ever seen was kept, so the library's was passed over
    and then replaced by torch's). `torch.nn.utils.clip_grad.clip_grad_norm_` gets the same wrapper when it holds
    the same function, as PyTorch leaves it. When it holds another, it is left alone: a replacement that
    calls it is then recorded once, by the wrapper around the replacement, and a call made through that
    name alone is not recorded.
    """
    global _clip_watching, _value_watching
    import torch.nn.utils as nn_utils
    import torch.nn.utils.clip_grad as clip_module

    if not _clip_sessions:
        same = clip_module.clip_grad_norm_ is nn_utils.clip_grad_norm_
        _clip_watching = _clip_wrapper_for(nn_utils.clip_grad_norm_)
        nn_utils.clip_grad_norm_ = _clip_watching  # type: ignore[assignment]
        if same:
            clip_module.clip_grad_norm_ = _clip_watching  # type: ignore[assignment]
    if session._clip_details is not None and not any(s._clip_details is not None for s in _clip_sessions):
        same = clip_module.clip_grad_value_ is nn_utils.clip_grad_value_
        _value_watching = _clip_wrapper_for(nn_utils.clip_grad_value_, value=True)
        nn_utils.clip_grad_value_ = _value_watching  # type: ignore[assignment]
        if same:
            clip_module.clip_grad_value_ = _value_watching  # type: ignore[assignment]
    _clip_sessions.append(session)


def _unwatch_clipping(session: "Session") -> None:
    """Stop recording for `session`; when it was the last one watching, put back the function the wrapper is
    around, on each of the two names that still holds the wrapper. A function another library put there since
    stays in place."""
    import torch.nn.utils as nn_utils
    import torch.nn.utils.clip_grad as clip_module

    if session in _clip_sessions:
        _clip_sessions.remove(session)
        value = _value_watching
        if value is not None and not any(s._clip_details is not None for s in _clip_sessions):
            if nn_utils.clip_grad_value_ is value:
                nn_utils.clip_grad_value_ = value.original  # type: ignore[attr-defined]
            if clip_module.clip_grad_value_ is value:
                clip_module.clip_grad_value_ = value.original  # type: ignore[attr-defined]
        watching = _clip_watching
        if not _clip_sessions and watching is not None:
            if nn_utils.clip_grad_norm_ is watching:
                nn_utils.clip_grad_norm_ = watching.original  # type: ignore[attr-defined]
            if clip_module.clip_grad_norm_ is watching:
                clip_module.clip_grad_norm_ = watching.original  # type: ignore[attr-defined]


class _Hooks:
    """The forward hooks one session put on a model, and what they close over.

    They stay on the model after `close()`: taking a hook off a module that was traced with it makes PyTorch
    compile the module again, and so does putting another on (CS-1: every session added a set, so each one
    compiled the model again and the ninth left it uncompiled; CS-3: the sets piled up, each still at work).
    So there is one set, and the next session on the model takes it over when it would put the very same
    hooks on: the same watched modules in the same order, the same routers read the same way, the same probe
    blocks and head, on the same device. It takes the set's buffers too, which the compiled code writes
    as constants of its graph, so it reads what that code computes with nothing compiled again. A session
    that would put other hooks on takes the closed set off first (`_drop_kept_hooks`) and puts its own on,
    which a compiled model answers with one compilation.

    Between sessions the set is free (`owner` None, or a session that was never made): in eager mode its hooks
    return at once (`_Evaluating.live`), and compiled code goes on writing the buffers, which nobody reads.

    The set lives exactly as long as its hooks or its session do, and nothing else holds it: the hooks do,
    through the two objects they close over (`_Evaluating.kept` and the probe state's `kept`, which the set
    in turn holds only weakly), and so does the session that owns it. `_hook_sets`, where the next session
    looks for it, holds it weakly. So a model that is collected takes its hooks, the set and every buffer
    with it, at once and with no later `init`, also when what the user gave (a router's function, the probe)
    holds the model. The model and the owner are held weakly."""

    __slots__ = ("model", "owner", "handles", "layers", "routers", "probe", "custom", "act", "stat_idx", "phase",
                 "layer_problems", "layer_traced", "held", "counts", "entropy", "router_traced", "probe_state",
                 "compiled_before", "tensor_readers", "passes", "__weakref__")

    def __init__(self, session: "Session", model: nn.Module, plan: _Plan, modules: Mapping[str, nn.Module]) -> None:
        self.model = weakref.ref(model)
        self.owner: Any = weakref.ref(session)
        self.handles: list[Any] = session._handles
        self.tensor_readers = plan.tensor_readers
        self.layers = [weakref.ref(module) for _, module in plan.selected]
        self.routers = [(name, weakref.ref(modules[name]), spec, name in session._entropy)
                        for name, spec in session._routers.items()]
        sites = _probe_sites(session._probe_fn is not None, plan, modules)
        self.probe = None if sites is None else [(name, None if module is None else weakref.ref(module))
                                                 for name, module in sites]
        self.custom = session._router_family is not None
        self.passes = session._passes
        self.act, self.stat_idx = session._act, session._stat_idx
        self.layer_problems, self.layer_traced = session._layer_problems, session._layer_traced
        self.held = session._held_forwards
        self.counts, self.entropy = session._counts, session._entropy
        self.router_traced = session._router_traced
        self.compiled_before = session._compiled_before
        self.bind(session)

    def bind(self, session: "Session") -> None:
        """Tie the set to the two objects `session`'s hooks close over, which keep it while the hooks are on."""
        phase, state = session._evaluating, session._probe_state
        self.phase, self.probe_state = weakref.ref(phase), weakref.ref(state)
        phase.kept = self
        if self.probe is not None:
            state.kept = self  # type: ignore[attr-defined]

    def free(self) -> bool:
        return self.owner is None or self.owner() is None

    def fits(self, model: nn.Module, plan: _Plan, modules: Mapping[str, nn.Module], device: torch.device,
             probe: bool, custom: bool, every: int) -> bool:
        """Whether a session with this plan would put on `model` the very hooks this set holds, all still there."""
        if self.model() is not model or self.act.device != device or self.custom != custom:
            return False
        if len(self.tensor_readers) != len(plan.tensor_readers) or any(
                old is not new for old, new in zip(self.tensor_readers, plan.tensor_readers)):
            return False
        if (self.passes is None) != (plan.passes is None):
            return False
        if self.passes is not None and not self.passes.matches(plan, modules, every):
            return False
        if len(self.layers) != len(plan.selected) or len(self.routers) != len(plan.routers):
            return False
        if any(ref() is not module for ref, (_, module) in zip(self.layers, plan.selected)):
            return False
        for (name, ref, spec, entropy), (new, new_spec) in zip(self.routers, plan.routers.items()):
            if (name != new or ref() is not modules.get(name) or not _same_reading(spec, new_spec)
                    or entropy != (name in plan.entropy_routers)):
                return False
        sites = _probe_sites(probe, plan, modules)
        if (sites is None) != (self.probe is None):
            return False
        if sites is not None and (len(sites) != len(self.probe) or any(
                name != was or (None if ref is None else ref()) is not module
                for (name, module), (was, ref) in zip(sites, self.probe))):
            return False
        return all(handle.id in (handle.hooks_dict_ref() or ()) for handle in self.handles)

    def renew(self) -> None:
        """Make the set as a new one is, for the session that takes it over: nothing counted, nothing refused."""
        if self.passes is not None:
            self.passes.buffer.zero_()
        for buf in (self.act, *self.counts.values(), *self.entropy.values()):
            buf.zero_()
        for problems in self.layer_problems:
            problems.clear()
        for traced in (*self.layer_traced, *self.router_traced.values()):
            traced.why = traced.fix = None
        for held in self.held:
            held.n = 0
        phase, state = self.phase(), self.probe_state()
        if phase is not None:
            phase.on = False
        if state is not None:
            ProbeState.__init__(state)

    def let_go(self, session: "Session") -> None:
        """`session` no longer owns the set: its hooks do nothing more in eager mode. Only the owner lets go."""
        if self.owner is not None and self.owner() is session:
            self.owner = None
            session._evaluating.live = False


def _probe_sites(probe: bool, plan: _Plan, modules: Mapping[str, nn.Module]) -> Any:
    """Where the probe's hooks go: each block by name, then the head under "" (None without one); None with no
    probe."""
    if not probe:
        return None
    return [*plan.probe_blocks, ("", modules[plan.head[0]] if plan.head[0] is not None else None)]


_hook_sets: "weakref.WeakSet[_Hooks]" = weakref.WeakSet()
_hooks_lock = threading.RLock()


def _compiled_before(model: nn.Module, selected: Sequence[tuple[str, nn.Module]]) -> list[tuple[str, tuple[int, ...], str]]:
    """Each module of `model` that was compiled when `init` ran and has watched modules inside it: its name (""
    for the model), their rows, and how it shows. Code compiled before the hooks were put on holds none of them
    for the modules it calls, so they never run (CS-2). The hooks of the compiled module itself are called
    outside its compiled code, so it is not among its own rows.

    It shows in two ways. A module compiled in place (`Module.compile()`) carries the compiled call, whatever
    its class. Compiled code already made sits on the forward's code, for a module compiled in place and for
    `torch.compile(model)` alike, when the forward is the user's or a library's; PyTorch's own modules compiled
    directly (a bare `nn.Sequential`) keep theirs on a wrapper shared by all of them, which says nothing of one
    model, so `torch.compile` of such a model called before `init` is not seen (a stated limit).

    A list, not a verdict: `compile()` may not have been followed by a call yet, and the forward's code is its
    class's, so another model of the class leaves the same mark (`Session._layers_not_read` judges). Asked when
    a session puts its hooks on and kept with them (`_Hooks.compiled_before`): a later session that takes the
    hooks over is judged on what was compiled before the hooks were there, not on the code traced with them
    since. The compiler is asked only when it is loaded. Never raises."""
    if not selected:
        return []
    try:
        entries = getattr(sys.modules.get("torch._dynamo.eval_frame"), "_debug_get_cache_entry_list", None)
        rows = {id(module): row for row, (_, module) in enumerate(selected)}
        held: dict[Any, bool] = {}
        found = []
        for name, module in model.named_modules():
            how = "was compiled in place" if getattr(module, "_compiled_call_impl", None) is not None else None
            code = getattr(getattr(module, "forward", None), "__code__", None)
            if entries is not None and code is not None:
                if code not in held:
                    held[code] = bool(entries(code))
                if held[code]:
                    how = "held compiled code"
            if how is not None:
                inside = tuple(sorted(rows[id(m)] for m in module.modules() if m is not module and id(m) in rows))
                if inside:
                    found.append((name, inside, how))
        return found
    except Exception:  # noqa: BLE001
        return []


def _take_kept_hooks(session: "Session", model: nn.Module, plan: _Plan, modules: Mapping[str, nn.Module]) -> Any:
    """A free set of hooks on `model` that fits `session`, now its own and made new, or None. Never raises:
    with None the session puts its own hooks on."""
    try:
        with _hooks_lock:
            for hooks in list(_hook_sets):
                if hooks.free() and hooks.fits(model, plan, modules, session.device, session._probe_fn is not None,
                                               session._router_family is not None, session.every):
                    hooks.owner = weakref.ref(session)
                    hooks.renew()
                    return hooks
    except Exception:  # noqa: BLE001
        pass
    return None


def _drop_kept_hooks(model: nn.Module, but: Any) -> None:
    """Take off `model` every free set of hooks other than `but`: a session has just put other hooks on, so the
    module's hooks have changed already and a closed session's would only stay as dead weight. Never raises."""
    try:
        with _hooks_lock:
            for hooks in [h for h in list(_hook_sets) if h is not but and h.model() is model and h.free()]:
                _hook_sets.discard(hooks)
                for handle in hooks.handles:
                    handle.remove()
    except Exception:  # noqa: BLE001
        pass


_GRAD_WARNING = r"The \.grad attribute of a Tensor that is not a leaf Tensor"
_COMPILER_MODULES = r"torch\._(dynamo|subclasses)\."


def _ignore_compiler_grad_warning() -> None:
    """Put in place, when it is not in `warnings.filters` already, one warnings filter that ignores PyTorch's warning
    "The .grad attribute of a Tensor that is not a leaf Tensor" where PyTorch's compiler raises it (`torch._dynamo.*`
    and `torch._subclasses.*`). Each `init` looks for it, so a filter list put back by `warnings.catch_warnings()` or
    emptied by `warnings.resetwarnings()` gets it again, and a filter the user added after an earlier `init`, such as
    `warnings.simplefilter("error")`, stays ahead of it.

    When a model's own graph break makes the compiler give up a forward, each forward hook is compiled as a frame of its
    own, taking the block's output, which is not a leaf and requires gradients. The compiler reads `.grad` on every such
    input and hides its warning by replacing `warnings.showwarning`, which `python -W error` does not honour, so the
    warning was raised into training from capture's hooks. PyTorch 2.6 hid it with a filter of its own on this message,
    in place only around that read. Measured on Dec 26, 2026: it raised on PyTorch 2.15.0 and 2.11.0 (macOS, Python
    3.12) and not on 2.6.0 (Linux, Python 3.11). TensorQuill never takes the filter out, not at `close()` either: the
    hooks stay registered and their frames can still be compiled. A filter list emptied or put back after the last
    `init` is without it until the next `init`. A user's own `.grad` read in their own code still warns. Nothing changes
    inside a hook and nothing compiles differently."""
    for action, message, category, module, line in warnings.filters:
        if (action == "ignore" and getattr(message, "pattern", None) == _GRAD_WARNING and category is UserWarning
                and getattr(module, "pattern", None) == _COMPILER_MODULES and line == 0):
            return
    warnings.filterwarnings("ignore", message=_GRAD_WARNING, category=UserWarning, module=_COMPILER_MODULES)


class Session:
    """One model's capture. Create it with `tensorquill.init`."""

    _closing_line: str | None = None
    _release_manifest: Callable[[], None] | None = None
    _measurements: _MeasurementBuffer | None = None

    def __init__(
        self,
        model: nn.Module,
        *,
        run: RunInfo,
        every: int,
        sink: Sink,
        layers: LayerFilter | Sequence[str] | str | None,
        routers: Mapping[str, Router | int] | str | None,
        grads: bool | int = True,
        weights: bool | int = True,
        auto_step: bool,
        replica_group: Any = None,
        start_step: int = 0,
        clip_norm: bool = True,
        clip_details: bool = False,
        replica_every: int = WEIGHT_EVERY,
        replica_projection: bool = True,
        probe: Any = None,
        probe_every: int = PROBE_EVERY,
        scaler: Any = None,
        replica_params: Any = None,
        system: bool = False,
        data_wait: bool = False,
        updates: bool = False,
        probe_head: str | bool | None = None,
        ends_step: Any = None,
        mirror_scalars: bool = False,
        pinned_flush: bool = _OMITTED,  # type: ignore[assignment]
        min_free_bytes: int | None = None,
        token_entropy: bool = False,
        passes: Passes | None = None,
        replica_probe: bool = False,
        optimizers: Any = None,
        frozen_check: Any = False,
        frozen_samples: int = FROZEN_SAMPLES,
        _expert_plan: Any = None,
        _diagnostic_context: Any = None,
        _integrity_enabled: bool = False,
        _numerical_context: Any = None,
        update_readers: Any = None,
        attention_readers: Any = None,
        gradient_readers: Any = None,
        tensor_readers: Any = None,
        dataset_readers: Any = None,
        checkpoint_readers: Any = None,
        router_readers: Any = None,
        _plan: _Plan | None = None,
        _full_capture: bool = True,
        _beat_seconds: float | None = None,
        _names_given: Any = None,
        _attempt: int | None = None,
    ) -> None:
        _retire_counting_sessions(model)
        _frozen_options(frozen_check, frozen_samples)
        table = _TableOnUse(model, layers) if _names_given is None else None
        plan = _plan if _plan is not None else _plan_session(
            model, every=every, layers=layers, routers=routers, grads=grads, weights=weights,
            replica_every=replica_every, probe=probe, probe_every=probe_every, probe_head=probe_head,
            replica_params=replica_params, scaler=scaler, ends_step=ends_step, auto_step=auto_step,
            mirror_scalars=mirror_scalars, start_step=start_step, token_entropy=token_entropy, passes=passes,
            replica_probe=replica_probe, optimizers=optimizers, updates=updates, update_readers=update_readers,
            dataset_readers=dataset_readers, checkpoint_readers=checkpoint_readers,
            tensor_readers=tensor_readers,
            attention_readers=attention_readers, gradient_readers=gradient_readers, router_readers=router_readers,
            shown=None if table is None else table.recorded,
        )
        self._experts = _expert_plan
        self._diagnostic_context, self._read_factor_scales = _diagnostic_context or (None, None)
        self._integrity = _integrity.Integrity() if _integrity_enabled else None
        self._numerical_context = _numerical_context
        self._numerical_clip = self._numerical_refusal = -1
        self._update_table = plan.update_table if plan.update_table is not None else _updates.EMPTY
        self._names = _names_given if table is None else table.made()
        self._checkpoint_names = _names.RecordedNames()
        said = self._names.news() if _names_given is None else None
        if said:
            _warn(said, stacklevel=2)
        self._given: list[Callable[[], Any]] = [_weak_or_strong(opt) for opt in (optimizers or ())]
        every, start_step = int(every), int(start_step)
        grad_every, weight_every = plan.grad_every, plan.weight_every
        self.run = run
        self.attempt = _next_attempt() if _attempt is None else _attempt
        self.every = every
        self.grad_every = grad_every
        self.weight_every = weight_every
        self.weights = weight_every > 0
        self.replica_every = replica_every
        self._replica_projection = replica_projection
        self.probe_every = probe_every
        self._probe_fn = plan.probe_fn
        self._probe_off = plan.probe_off
        # On a model sharded across ranks, until the ranks' options are compared, last in making the session.
        self._probe_ranks = plan.probe_ranks and self._probe_fn is not None
        self._step_ends = 0
        self._probe_passed_at = -1
        if self._probe_off is not None:
            self._say_probe_off(stacklevel=5)
        self._model_held: Any = model
        self.auto_step = auto_step
        self._sink = sink
        self._replica_group = replica_group

        params = plan.params
        self._gradient_readers = plan.gradient_readers
        self._tensor_readers = plan.tensor_readers
        self._dataset_readers = plan.dataset_readers
        self._checkpoint_readers = plan.checkpoint_readers
        self._params = [p for _, p in params]
        self._reader_params = tuple(self._params)
        self._param_ids = {id(p) for p in self._params}
        self._param_index = {id(p): index for index, p in enumerate(self._params)}
        self.param_names = [name for name, _ in params]
        self._slice_table = slice_table(params)
        self._slices_written: str | None = None
        everything = list(model.named_parameters())
        self._model_param_ids = {id(p) for _, p in everything}
        recorded = {id(p) for p in self._params}
        self._frozen: list[tuple[str, weakref.ref[torch.Tensor]]] = [
            (name, weakref.ref(p)) for name, p in everything if id(p) not in recorded
        ]
        self._frozen_ids = {id(p) for _, p in everything if id(p) not in recorded}
        self._frozen_watch: Any = None
        replicas = plan.replicas
        self._replica_params = [p for _, p in replicas]
        self.replica_names = [name for name, _ in replicas]
        self.device = _buffers_device(self._params or [p for _, p in everything])

        selected = plan.selected
        self.layer_names = [name for name, _ in selected]
        by_name = layers is not None and not isinstance(layers, str) and not callable(layers)
        self._layers_named = list(self.layer_names) if by_name else []
        self._no_layers_selected = _full_capture and not selected and (layers is None or isinstance(layers, str))
        modules = dict(model.named_modules())
        self._zero_buffers: dict[str, str] = {}
        self._routers = dict(plan.routers)
        self._router_problems: dict[str, list[tuple[str, str | None]]] = {name: [] for name in self._routers}
        self._router_traced: dict[str, _Traced] = {name: _Traced() for name in self._routers}
        self._router_problems_said: set[str] = set()
        self._said_lock = threading.Lock()
        self._router_first: dict[str, tuple[str, str | None]] = {}
        self._router_refusals_written: set[str] = set()
        self._auto_chosen: dict[str, str] = {}
        self._auto_refused: dict[str, str] = {}
        self._router_family = _custom_family(plan.auto)
        if plan.auto is not None:
            self._say_auto(plan.auto)
        for name, reason in plan.router_refused.items():
            self._auto_refused[name] = reason
            self._router_problems_said.add(name)
            _warn(f"TensorQuill is not counting the router {self._names.recorded(name)!r}: {reason}. "
                  "Its expert loads are not recorded.")
        self._router_forms: dict[str, str] = {}

        n_layers, n_params = len(self.layer_names), len(self._params)
        self._layer_problems: list[list[str]] = [[] for _ in range(n_layers)]
        self._layer_traced: list[_Traced] = [_Traced() for _ in range(n_layers)]
        self._layers_ever_read: set[int] = set()
        self._hooks_ran = False
        self._owner_seen = False
        self._hooks_late_said = False
        self._layers_not_read_written: set[str] = set()
        self._layers_named_written = False
        f32 = {"dtype": torch.float32, "device": self.device}
        self._act = torch.zeros(n_layers, _SEEN + 1, **f32)
        self._stat_idx = torch.arange(_SEEN + 1, dtype=torch.int64, device=self.device)
        self._grad = torch.zeros(n_params, 4 if weight_every > 0 else 2, **f32)
        self._exact_weights = self.device.type != "mps"
        self._rows_by_put = self.device.type == "mps"
        self._prev_weight: torch.Tensor | None = None
        self._weights_retried: set[int] = set()
        self._unsupported_weights: dict[int, tuple[tuple[Any, ...], str]] = {}
        self._weight_dtypes: dict[str, int] = {}
        self._weight_16bit: frozenset[int] = frozenset()
        self._spread: torch.Tensor | None = None
        self._replica_unread_here: dict[tuple[str, int], str] = {}
        self._replica_unread_said: set[tuple[str, int]] = set()
        self._spread_shape_said = False
        self._lr_on_device_said = False
        self._counts = {
            name: torch.zeros(_count_width(spec), dtype=torch.int64, device=self.device)
            for name, spec in self._routers.items()
        }
        self._ring_act = torch.zeros(every, n_layers, _SEEN + 1, **f32)
        self._ring_grad: torch.Tensor | None = (
            torch.zeros(every, *self._grad.shape, **f32) if grad_every > 0 or weight_every > 0 else None
        )
        self._ring_grad_seen: list[bool] = []
        self._ring_weight_seen: list[Any] = []
        self._clip = torch.zeros(2, **f32)
        self._clip_host_norms = self.device.type in ("mps", "cuda") and all(
            type(p) in _PLAIN_TYPES and p.device == self.device for _, p in everything
        )
        self._clip_writers = 0
        self._ring_clip = torch.zeros(every, 2, **f32)
        self._clip_recorded = False
        self._clip_compiled = False
        self._clip_details = None
        if clip_details:
            from .capture_clipping import ClipDetails
            self._clip_details = ClipDetails()
        self._clip_unread: str | None = None
        self._clip_unread_said = False
        self._clip_unreadable_said = False
        self._foreign_steps = 0
        self._clip_calls: int | _ClipCall = 0
        self._clip_expiry: _ClipCall | None = None
        self._clip_calls_most = 0
        self._clip_step_calls = 0
        self._clip_whole: bool | None = None
        self._ring_clip_seen: list[Any] = []
        self.updates = bool(updates)
        self._update = torch.zeros(n_params if self.updates else 0, 2, **f32)
        self._ring_update = torch.zeros(every, *self._update.shape, **f32)
        self._update_recorded = False
        self._updates_handed: str | None = None
        self._reader_skipped: tuple[_ReaderFlag, ...] | None = None
        self._optimizers_stepped: frozenset[int] = frozenset()
        self._ring_update_seen: list[bool] = []
        this = weakref.ref(self)
        self._updates_tracker = _updates.UpdateTracker(
            self._update_table,
            self._params,
            self._param_index,
            self.param_names,
            index_fn=lambda indices: this()._index(indices),  # type: ignore[union-attr]
            rows_by_put=self._rows_by_put,
            warn_fn=_warn,
            from_signal_fn=_from_signal_handler,
        )
        self._ring_spread: torch.Tensor | None = None
        self._ring_spread_seen: list[int] = []
        self._obs_group: list[int] | None = None
        self._obs_seeds = [name_v1_seed(name) for name in self.replica_names]
        self._ring_obs: torch.Tensor | None = None
        self._ring_obs_sig: torch.Tensor | None = None
        self._ring_obs_seen: list[Any] = []
        self._obs_unread_said: set[str] = set()
        self._probe_unread_said: set[str] = set()
        self._obs_failed_said = False
        self._obs_device_name: dict[str, Any] | None = None
        if replica_group is not None and not isinstance(replica_group, torch.Tensor) and self._replica_params:
            self._obs_group, why = group_ranks(replica_group)
            if self._obs_group is None:
                _warn(
                    f"TensorQuill writes no replica observation for this session: {why}, so the records "
                    "could not say which ranks it is to be compared with. The explicit calls are unchanged.",
                    stacklevel=4,
                )
        self._obs_excluded = (_replica_exclusions(self._replica_params, self._obs_group)
                              if self._obs_group else frozenset())
        self._spread_scope: list[int] | None = None
        self._ring_scope: list[list[int] | None] = []
        self.launch: str | None = run.launch if run.rank == 0 or run.launch_source is None else None
        self._launch_read: LaunchRead | None = None
        self._launch_parked = False
        if run.rank != 0 and run.launch_source is not None:
            this = weakref.ref(self)
            try:
                self._launch_read = LaunchRead(read_run=lambda: getattr(this(), "run", None))
                self._launch_parked = True
            except Exception:  # noqa: BLE001
                self._launch_read = None
        self._launch_confirmed = False
        self.launch_read_seconds: float | None = None
        self._ring_counts = {
            name: torch.zeros(every, *counts.shape, dtype=torch.int64, device=self.device)
            for name, counts in self._counts.items()
        }
        self._counts_list = list(self._counts.values())
        self._ring_counts_list = list(self._ring_counts.values())
        self._entropy_names = list(plan.entropy_routers)
        entropy_dtype = torch.float32 if self.device.type == "mps" else torch.float64
        self._entropy = {name: torch.zeros(_ENTROPY_WIDTH, dtype=entropy_dtype, device=self.device) for name in self._entropy_names}
        self._ring_entropy = {name: torch.zeros(every, _ENTROPY_WIDTH, dtype=entropy_dtype, device=self.device)
                              for name in self._entropy_names}
        self._entropy_list = list(self._entropy.values())
        self._hooks: _Hooks | None = _take_kept_hooks(self, model, plan, modules)
        kept = self._hooks
        self._compiled_before = _compiled_before(model, selected) if kept is None else kept.compiled_before
        if kept is not None:
            self._act, self._stat_idx = kept.act, kept.stat_idx
            self._layer_problems, self._layer_traced = kept.layer_problems, kept.layer_traced
            self._router_traced = kept.router_traced
            self._counts = {name: kept.counts[name] for name in self._routers}
            self._entropy = {name: kept.entropy[name] for name in self._entropy_names}
            self._counts_list, self._entropy_list = list(self._counts.values()), list(self._entropy.values())
        self._passes = None
        if plan.passes is not None:
            self._passes = kept.passes if kept is not None else PassCapture(plan, modules, self.device, every)
            self._counts_list.append(self._passes.buffer)
            self._ring_passes = torch.zeros(every, self._passes.buffer.numel(), dtype=torch.int64, device=self.device)
            self._ring_counts_list.append(self._ring_passes)
        self._ring_entropy_list = list(self._ring_entropy.values())
        self._entropy_refused: dict[str, str] = dict(plan.entropy_refused or {})
        self._entropy_refused_written: set[str] = set()
        for name, why in self._entropy_refused.items():
            _warn(f"TensorQuill is not reading the token entropy of the router {self._names.recorded(name)!r}: {why}.")
        self._grad_idx_cache: dict[tuple[int, ...], torch.Tensor] = {}
        self._grad_why: dict[str, str] = {}
        self._grad_why_written: set[str] = set()
        for buf in (self._act, self._stat_idx, *self._counts_list, *self._entropy_list):
            _mark_static(buf)

        self._evaluating = (None if kept is None else kept.phase()) or _Evaluating()
        self._held_forwards = ([_Held() for _ in range(len(plan.selected) + len(self._routers))] if kept is None
                               else kept.held)
        self._handles: list[Any] = []
        self._probe_state = (None if kept is None else kept.probe_state()) or ProbeState()
        self._probe_state.shown = self._names.recorded
        self._probe_state.tensor_readers = plan.tensor_readers
        if self._probe_fn is not None:
            state = self._probe_state
            state.head_name, state.head_found_by, state.head_note = plan.head
            state.head_off = probe_head is False
            state.readers = list(plan.attention_readers)
        self._compare = False
        self._compare_off: str | None = None
        self._probe_input = probe
        if replica_probe:
            if self._probe_off is not None:
                self._compare_off = self._probe_off
            elif self._probe_ranks:
                self._compare_off = (
                    "the model is sharded across ranks, so every rank's probe runs one forward with the same gathered"
                    " parameters, and the ranks' activations can differ only by their probe batches"
                )
            else:
                lacks = [what for what, missing in (
                    ("probe= (the same fixed batch on every rank)", self._probe_fn is None),
                    ("replica_group= (a process group whose ranks can be read)", self._obs_group is None),
                ) if missing]
                if lacks:
                    _warn(f"TensorQuill does not compare the ranks' activations (replica_probe=True): it needs "
                          f"{' and '.join(lacks)}. Nothing is written for it, and the check reads not configured.",
                          stacklevel=4)
                else:
                    self._compare = True
                    self._probe_state.compare = True
        self._compare_coverage: dict[str, Any] = {}
        if self._compare:
            selected = {id(p) for p in self._replica_params}
            named = list(self._model.named_parameters())
            left = [name for name, p in named if id(p) not in selected]
            self._compare_coverage = {"count": len(named), "not_observed": len(left),
                                      **({"first_not_observed": left[:5]} if left else {})}

        self._steps: list[int] = []
        self._ring_lr: list[list[float] | None] = []
        self._ring_ts: list[float] = []
        self._ring_scalars: list[dict[str, Any]] = []
        self._ring_amp: list[dict[str, Any]] = []
        self._pending_scalars: dict[str, Any] = {}
        self._late_said = False
        self._close_said: list[str] | None = None
        self._new_scalars_locks()
        _scalar_sessions.add(self)
        self._lock_slow_said = False
        self._mirror_marks: dict[tuple[str, int], dict[str, Any]] = {}
        self._late_traced: dict[str, Any] = {}
        self._scalar_records: list[dict[str, Any]] = []
        self._scalars_unread_said = False
        self._scalar_seq = itertools.count()
        self._ring_probe: list[dict[str, Any] | None] = []
        self._probe_off_written = False
        self._data_step: DataStep | None = None
        self._ring_data: list[Any] = []
        self._pending_checkpoint: dict[str, Any] = {}
        self._pending_worker_save = False
        self._load_waiting: tuple[int | None] | None = None
        self._ring_checkpoint: list[dict[str, Any] | None] = []
        self._handed_checkpoints: collections.deque[list[dict[str, Any]]] = collections.deque()
        self._late_save_said = False
        self._late_save_lock = threading.Lock()
        self._deferred_saves: list[dict[str, Any]] = []
        self._snapshot_due = start_step > 0
        self._snapshot_before: int | None = None
        self._each_snapshot: dict[int, int | None] | None = None
        self._each_lead_steps = 0
        self._tensor_serials: Any = ({}, itertools.count(1))
        self._start_step = start_step
        self._next_step = start_step
        self._resume_position: dict[str, Any] | None = None
        self._batch_plan: SessionPlan | None = None
        self._training_loss: tuple[str, Any, int, bool] | None = None
        self._loss_weighting: dict[str, Any] | None = None
        self._loss_invalid = self._loss_warned = False
        self._restart_held: tuple[Path, str, int, int] | None = None
        self._steps_committed = 0
        self._grads_recorded = False
        self._read_now: set[int] = set()
        self._read_all = False
        self._grads_partial = False
        self._by_hand = self._newest_by_hand = False
        self._dist_opt_seen = False
        self._shards_judged: weakref.WeakKeyDictionary[Any, tuple[int, ...]] = weakref.WeakKeyDictionary()
        self._one_views: tuple[torch.Tensor, dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]], dict[int, Any]] | None = None
        self._obs_at: weakref.WeakKeyDictionary[Any, tuple[Any, list[int], torch.Tensor]] = weakref.WeakKeyDictionary()
        self._held_at: weakref.WeakKeyDictionary[Any, tuple[Any, tuple[int, ...]]] = weakref.WeakKeyDictionary()
        self._lead_reads_cache: tuple[Any, tuple[int, ...] | None] | None = None
        self._grad_scratch: torch.Tensor | None = None
        self._spread_recorded = 0
        self._owned: weakref.WeakKeyDictionary[Any, tuple[bool, tuple[int, ...]]] = weakref.WeakKeyDictionary()
        self._new_trainable_said: set[str] = set()
        self._trainable_scan_at = 0
        self._probe_gathered: dict[int, torch.Tensor] = {}
        self._ring_no_optimizer: list[bool] = []
        self._weights_before: torch.Tensor | None = None
        self._not_exact_before: Any = None
        self._held: dict[str, Any] | None = None
        self._closed = False
        self._pid = os.getpid()
        self._phase = "train"
        self._not_a_step: NotAStep | None = None
        self._ticks = 0
        self._error: BaseException | None = None
        self._error_said: tuple[str, str] | None = None
        self._pinned_mode = False
        self.pinned_flush = False
        self._copier: Any = None
        self._pool: _PinnedPool | None = None
        self._said_later: collections.deque[str] = collections.deque()
        self._pinned_off_said = False
        if _use_pinned_flush(pinned_flush, self.device):
            try:
                self._copier = _pinned_backend(self.device)
            except Exception as error:  # noqa: BLE001  never into training: the blocking path, said once
                message = _message(error, format)
                self._say_pinned_off(type(error).__name__ if message is None else message, now=True)
            else:
                self._pinned_mode = self.pinned_flush = True
        self._system = SystemReadings(self.device, run_id=self.run.run_id) if system else None
        self._data_timing = False
        self._data_timer_generation = 0
        self._timed_before_loaders = False
        self._data_thread = threading.get_ident()
        self._raised_before = id(sys.exc_info()[1])
        self._exit_close = False
        self._fetching = False
        self._loader_watch = 0
        self._pending_data_wait = 0.0
        self._last_step_clock: float | None = None
        self._paused_seconds = 0.0
        self._pause_began: float | None = None
        self._ring_wait: list[tuple[float, float | None] | None] = []
        self._queue: _WriterQueue = _WriterQueue(maxsize=_queue_blocks(every))
        self._handing: Any = None
        self._lock_gone = False
        self._hand_over_saved: tuple[int, list[Any], list[Any]] | None = None
        self._queue_ended = False
        self._close_owed = False
        self._close_interrupt: BaseException | None = None
        self._closer: threading.Thread | None = None
        self._close_blocks: list[Any] | None = None
        self._launched: Any = None
        self._update_moved = False
        self._update_spare: torch.Tensor | None = None
        self._stopped = False
        self.writer_error: BaseException | None = None
        self._stop_reason: str | None = None
        self._written_step: int | None = None
        self._min_free_bytes = _min_free_bytes(min_free_bytes)
        reserve_file = records_file_of(sink) if self._min_free_bytes else None
        self._reserve_folder: Path | None = reserve_file.parent if reserve_file is not None else None
        self._reserve_looked: float | None = None
        self._reserve_unread_said = False
        self._beat_seconds = _beat_seconds
        self._beat_file: BeatFile | None = None
        self._notice_lock = threading.Lock()
        self._notice_owed = False
        self._writer_done = False
        self._notice_claimed = False
        self._close_by: float | None = None
        self._worker = threading.Thread(target=self._drain, name="tensorquill-writer", daemon=True)
        self._clip_watched = clip_norm
        self._step_account = _StepAccount(
            self,
            auto_step=auto_step,
            scaler=plan.scaler,
            ends_step=ends_step,
            warn_fn=_warn,
            from_signal_fn=_from_signal_handler,
            capture_ns=globals(),
        )
        self._optimizer_handles: list[Any] = []

        undo: list[Callable[[], Any]] = []
        try:
            self._install(undo, plan=plan, modules=modules, clip_norm=clip_norm, auto_step=auto_step,
                          data_wait=data_wait)
            if _frozen_enabled(frozen_check):
                self._frozen_watch = _frozen_start(model, frozen_check, frozen_samples, weight_every or WEIGHT_EVERY,
                                                   _warn, tensor_readers=self._tensor_readers)
            _close_at_exit(self)
        except BaseException:
            _undo(undo)
            raise
        if kept is None:
            _drop_kept_hooks(model, self._hooks)
        if plan.probe_ranks:
            self._compare_probe_options(model, plan, auto_step=auto_step, ends_step=ends_step, start_step=start_step)

    def _say_probe_off(self, stacklevel: int) -> None:
        _warn(
            f"TensorQuill: the probe is off for this session: {self._probe_off}. A rank that skipped it or"
            " left it part-way would leave the ranks' collectives mismatched. Everything else is captured as"
            " usual; the record of the first step says so under `probe`, and the checks that read the probe"
            " are reported as unavailable.",
            stacklevel=stacklevel,
        )

    def _compare_probe_options(self, model: nn.Module, plan: _Plan, *, auto_step: bool, ends_step: Any,
                               start_step: int) -> None:
        """Compare this rank's probe options with the other ranks' through the store (`probe_ranks.compare`), on a
        model sharded across ranks whose probe would run on every rank, and turn the probe off with the reason when
        they do not agree. The last thing a session does as it is made: once a rank has given its options, a rank
        whose `init` then raised would leave the others to run a probe it has no session to run. What `init` does
        after the session is made (keeping the manifest, stopping capture for a sink it could not write, saying where
        the records go, warning of restarted numbering) never raises. Never raises."""
        try:
            stepping = ("manual" if not auto_step else "scaler" if plan.scaler is not None
                        else "ends_step" if ends_step is not None else "lead")
            options = {"probe": self._probe_fn is not None, "probe_every": int(self.probe_every),
                       "stepping": stepping, "start_step": int(start_step), "units": len(fsdp_units(model))}
            if plan.resumed:
                options["resume"] = True
            on, why, warning = _probe_ranks.compare(options, self._probe_fn is not None)
        except Exception as error:  # noqa: BLE001  no options given: the others turn theirs off when their wait runs out
            on, why, warning = False, f"this rank could not compare its probe options ({_short_cleaned(error)})", None
        if self._probe_fn is not None and not on:
            self._probe_ranks, self._probe_fn, self._probe_off = False, None, why
            if self._compare_off is not None:
                self._compare_off = why
            self._say_probe_off(stacklevel=6)
        if warning is not None:
            _warn(warning, stacklevel=5)

    def _install(
        self, undo: list[Callable[[], Any]], *, plan: _Plan, modules: Mapping[str, nn.Module], clip_norm: bool,
        auto_step: bool, data_wait: bool,
    ) -> None:
        """What the session changes outside itself, each registered in `undo` as it is made: the
        forward hooks, the heartbeat's step counter, the writer thread, the clipping and scaler
        hooks, the scalar mirror, the optimizer hooks and the data-loader timer; then the end
        marker and stop notice of an earlier run are removed, the one effect that is not undone, so
        it happens only once all else has; last, the beat file's thread starts, which writes its
        first beat at once (`beatfile.py`).

        The forward hooks are a closed session's on this model when they are the very hooks this one would
        put on (`_Hooks`, taken over as the session was made): then none is added or removed, which is what
        keeps a compiled model from compiling again, and undoing gives them back as they were kept."""
        _ignore_compiler_grad_warning()
        kept = self._hooks
        if kept is not None:
            self._handles = kept.handles
            for name, traced in kept.router_traced.items():
                traced.problems = self._router_problems[name]
            self._probe_state.blocks = list(plan.probe_blocks) if self._probe_fn is not None else []
            kept.bind(self)
            undo.append(lambda: kept.let_go(self))
            self._evaluating.live = True
        else:
            # Each handle is kept as its hook goes on, so a module that refuses its hook part of the way
            # leaves none behind: those already on are taken off as `init` fails.
            undo.append(lambda: [handle.remove() for handle in self._handles])
            prepared = _readers._prepared_linear_type()
            self._evaluating.peak_dtype = self._numerical_context is not None
            targets = self._passes.outputs if self._passes is not None else {}
            for row, (name, module) in enumerate(plan.selected):
                hook = _stats_hook(self._act, self._stat_idx, row, self._evaluating, self._layer_problems[row],
                                   self._held_forwards[row], self._layer_traced[row],
                                   tensor_readers=self._tensor_readers, pass_target=targets.get((name, False)))
                if type(module) is prepared:
                    hook = _readers._prepared_linear_hook(hook)
                self._handles.append(module.register_forward_hook(hook))
            for i, (name, spec) in enumerate(self._routers.items()):
                self._handles.append(modules[name].register_forward_hook(
                    _router_hook(
                        self._counts[name], spec, self._router_problems[name], self._evaluating,
                        self._held_forwards[len(plan.selected) + i], self._entropy.get(name),
                        self._router_traced[name], custom=self._router_family is not None,
                        tensor_readers=self._tensor_readers, pass_target=targets.get((name, True)),
                    )
                ))
            if self._passes is not None:
                self._passes.install(self._model, self._handles, self._evaluating)
            if self._probe_fn is not None:
                for block in plan.probe_blocks:
                    install_probe_hooks([block], self._probe_state, self._handles)
                self._probe_state.blocks = list(plan.probe_blocks)
                head = plan.head[0]
                if head is not None:
                    self._handles += install_head_hook(modules[head], self._probe_state)
            hooks = self._hooks = _Hooks(self, self._model, plan, modules)
            with _hooks_lock:
                _hook_sets.add(hooks)
            undo.append(lambda: _hook_sets.discard(hooks))

        sender = getattr(self._sink, "sender", None)
        if sender is not None and hasattr(type(sender), "attempt"):
            sender_attempt_before = sender.attempt
            sender.attempt = self.attempt
            undo.append(lambda: setattr(sender, "attempt", sender_attempt_before))
        beat = getattr(self._sink, "heartbeat", None)
        if beat is not None:
            had, before = hasattr(beat, "counter"), getattr(beat, "counter", None)
            had_attempt, attempt_before = hasattr(beat, "attempt"), getattr(beat, "attempt", None)

            def give_back() -> None:
                if had:
                    beat.counter = before
                else:
                    vars(beat).pop("counter", None)
                if had_attempt:
                    beat.attempt = attempt_before

            _handing_over.attempt = self.attempt
            try:
                beat.counter = lambda: self._steps_committed + self._ticks
            finally:
                _handing_over.attempt = None
            undo.append(give_back)

        def stop_writer() -> None:
            self._queue.put(None)
            self._worker.join()

        self._worker.start()
        undo.append(stop_writer)
        if clip_norm:
            _watch_clipping(self)
            undo.append(lambda: _unwatch_clipping(self))
        if self._step_account.scaler is not None:
            self._step_account.watch_scaler(self._step_account.scaler)
            undo.append(self._step_account.unwatch_scaler)
        if plan.mirror_scalars:
            from . import mirror

            mirror.watch(self)
            undo.append(lambda: mirror.unwatch(self))
        handle = _OptimizerSubscription(self)
        self._optimizer_handles.append(handle)
        undo.append(handle.remove)
        if data_wait:
            self.watch_loaders()
            undo.append(lambda: datawait.unwatch(self))
        path = records_file_of(self._sink)
        if path is not None:
            take_turn(path, self.attempt)
        interval = _beat_interval(self._beat_seconds)
        if path is not None and interval is not None:
            this = weakref.ref(self)

            def work() -> int | None:
                session = this()
                return None if session is None else session._steps_committed + session._ticks

            beat_file = BeatFile(path, run_id=self.run.run_id, rank=self.run.rank, attempt=self.attempt,
                                 counter=work, interval=interval, phase=self._phase)
            undo.append(beat_file.close)
            beat_file.start()
            self._beat_file = beat_file
        if path is not None:
            clear_end_marker(path)

    def _owns(self, optimizer: Any) -> bool:
        groups = optimizer.param_groups
        sizes = _group_sizes(optimizer)
        try:
            found = self._owned.get(optimizer)
        except TypeError:
            owned = any(id(p) in self._model_param_ids for group in groups for p in group["params"])
            self._owner_seen = self._owner_seen or owned
            return owned
        if found is not None and found[1] == sizes:
            return found[0]
        owned = any(id(p) in self._model_param_ids for group in groups for p in group["params"])
        self._owned[optimizer] = (owned, sizes)
        self._owner_seen = self._owner_seen or owned
        return owned

    def _optimizer_ownership(self, raw: bool = False) -> dict[str, Any]:
        """Whether an optimizer that has stepped holds each trainable parameter, read at a
        weight check. Ownership can only be established from optimizers seen stepping, so it
        is reported as unknown, never as "not held", when that is not the case: the optimizer
        hooks are off (`auto_step=False`), or no optimizer that stepped holds any of this
        model's parameters (DeepSpeed ZeRO, Megatron and FSDP1 step flattened or copied
        parameters). A parameter left out on purpose also shows as not held; the detector
        only uses this to explain a stalled norm, never as an alarm of its own.
        """
        return _ownership(self._holding(), self._model_param_ids, self.param_names, self._params, self.auto_step, raw)

    def _weight_seen_now(self, not_read: dict[str, str]) -> dict[str, Any]:
        """What a weight check keeps for the writer (`_decode`): the ownership and dtypes the record says, the
        16-bit names, and, for `_moved_without_grad` (no record carries them), `holders`, how many optimizers
        that have stepped hold this model's parameters, `foreign`, whether any of those holds a tensor that is
        not one of this model's parameters, the reader's zero-buffer explanations, and `read_at_step`: the names of the
        parameters only the optimizer whose step ends each step holds, when its step is PyTorch's own
        (`_torch_step`) and steps are counted from it (`auto_step`). Gradients are read at that optimizer's step, and a PyTorch optimizer leaves a
        parameter with no `.grad` as it was, so such a parameter that had no gradient there and changed was
        changed by something else. On the training thread, at weight checks only: one pass over the stepping
        optimizers' parameter lists, no device work."""
        lead = None
        read_at_step: frozenset[str] = frozenset()
        try:
            holding = self._holding()
        except Exception:  # noqa: BLE001
            holding = []
        holders = len(holding)
        try:
            foreign = any(
                id(p) not in self._model_param_ids
                for optimizer in holding
                for group in optimizer.param_groups for p in group["params"]
            )
        except Exception:  # noqa: BLE001
            foreign = True
        try:
            lead = self._step_account.lead() if self._step_account.lead is not None else None
            if self.auto_step and lead is not None and _torch_step(type(lead)) and not self._may_give_back(lead):
                others: set[int] = set()
                for optimizer, (owned, _) in list(self._owned.items()):
                    if owned and optimizer is not lead:
                        others.update(id(p) for group in optimizer.param_groups for p in group["params"])
                mine = {id(p) for group in lead.param_groups for p in group["params"]}
                read_at_step = frozenset(
                    name for name, p in zip(self.param_names, self._params) if id(p) in mine and id(p) not in others
                )
        except Exception:  # noqa: BLE001
            read_at_step = frozenset()
        return {"trainability": (_health.trainability(self._params, self._frozen)
                                 if self._numerical_context is not None else None),
                "ownership": self._optimizer_ownership(), "held": self._optimizer_ownership(raw=True),
                "dtypes": self._weight_dtypes, "sixteen": self._weight_16bit,
                "holders": holders, "foreign": foreign, "read_at_step": read_at_step,
                "zero_reasons": self._zero_buffers.copy(), "not_read": not_read}

    def _may_give_back(self, optimizer: Any) -> bool:
        """Whether something could set a gradient on `optimizer`'s parameters between this session's read
        (its global step pre-hook) and the step itself, so that a parameter with no `.grad` at the read may
        still be stepped on one: the optimizer's own step pre-hooks (PyTorch runs the global ones first, then
        the instance's `_optimizer_step_pre_hooks`, on 2.6 and 2.15 alike), or a global step pre-hook registered
        after this session's that is not another session's. A `step` set on the instance that wraps the class's
        runs before every hook, so before the read, and is no such case. Not covered: another thread setting a
        gradient during the step. Read on the host at weight checks only; True when it cannot be read."""
        try:
            if getattr(optimizer, "_optimizer_step_pre_hooks", None):
                return True
            ours = self._optimizer_handles[0].id if self._optimizer_handles else None
            hooks = getattr(sys.modules.get("torch.optim.optimizer"), "_global_optimizer_pre_hooks", None)
            if ours is None or hooks is None:
                return True
            keys = list(hooks)
            return not keys or keys[-1] != ours
        except Exception:  # noqa: BLE001
            return True

    def _should_record_grads(self) -> bool:
        return (
            self._cadence(self.grad_every) or self._should_check_weights()
            or (self.updates and (not self._clip_recorded or self._clip_unread is not None))
        )

    def _should_check_weights(self) -> bool:
        return self._cadence(self.weight_every)

    def _grads_wanted(self) -> bool:
        return self._should_record_grads() or self._step_account.weight_check_owed

    def _cadence(self, every: int) -> bool:
        return every > 0 and (self._steps_committed + 1) % every == 0

    def _note_foreign_step(self, optimizer: Any = None) -> None:
        if self._step_account.lead is not None or self._foreign_steps < 0:
            return
        if self._foreign_steps == 0 and optimizer is not None and self._replaced_parameters(optimizer):
            self._foreign_steps = -1
            _warn(
                "TensorQuill is not counting this optimizer's steps: it holds parameters the model has now "
                "that replaced the ones it had when tensorquill.init ran (to_empty on a model made on meta, or "
                "a parameter assigned after init), and the session reads the old ones, so no step is recorded "
                "until an optimizer of those steps. Call tensorquill.init after to_empty, once the parameters "
                "are materialised.",
                stacklevel=3,
            )
            return
        self._foreign_steps += 1
        if self._foreign_steps == FOREIGN_STEPS_WARNING:
            self._foreign_steps = -1
            _warn(
                f"TensorQuill has recorded no steps: {FOREIGN_STEPS_WARNING} optimizer steps ran, none on this "
                "model's parameters. If your framework steps copies of the weights (DeepSpeed ZeRO, "
                "Megatron-LM), pass auto_step=False and call session.record_step(...) (or session.step()) after each update.",
                stacklevel=2,
            )

    def _replaced_parameters(self, optimizer: Any) -> bool:
        """Whether `optimizer` holds a parameter the model has now that it did not have at `init`: one
        pass over the model's parameters, on the host, at the first step of an optimizer that holds
        none of the session's, once a session. Never raises."""
        try:
            now = {id(p) for p in self._model.parameters()} - self._model_param_ids
            return bool(now) and any(id(p) in now for group in optimizer.param_groups for p in group["params"])
        except Exception:  # noqa: BLE001
            return False

    @property
    def _update_why_written(self) -> set[str]:
        return self._updates_tracker._why_written

    @_update_why_written.setter
    def _update_why_written(self, value: set[str]) -> None:
        self._updates_tracker._why_written = value

    def is_follower(self, optimizer: Any) -> bool:
        """Whether `optimizer` steps after another optimizer already ended this session's step, so that what it
        reports (the loss back-propagated for it, say) belongs to the step just recorded.

        With several optimizers on one model under automatic steps, the first one that ever steps leads and its
        steps end TensorQuill's; the others are followers. False for the lead, with manual steps
        (`auto_step=False`), with a scaler or `ends_step=` (they end the step), before the first step, after
        `flush()` emptied the steps in memory, after the lead was freed, on a closed session or one whose capture
        stopped, for an optimizer that holds none of the model's parameters, and for anything with no
        `param_groups`; one that cannot be hashed or weakly referenced answers as one that can, over the same
        parameters. It never raises. Ask it on the training thread just before `optimizer.step()`: the answer is
        of that moment, and the next step can change which optimizer leads."""
        if self._closed_call("is_follower()"):
            return False
        try:
            return self._step_account.follows(optimizer)
        except Exception:  # noqa: BLE001  never raises into training
            return False

    def record_training_loss(self, loss: Any, *, loss_name: str | None = "train/loss", log: bool = False,
                             weighting: Mapping[str, Any] | None = None) -> None:
        """Identify one successful backward's scalar, after weighting and before AMP scaling.

        Call outside compiled code before the update. Pass None to discard an abandoned group.
        An invalid contribution makes the group unavailable. With log=True, also emit the
        group's scalar when it commits. Explicit scalar values remain independent.

        To check the objective, pass weighting on every contribution with objective (token_mean
        or microbatch_mean), precision (float32 or float64), independent loss_sum before division,
        target_count after masking, and rank_reduction (local, ddp_mean or global). The last two
        reductions require world_size and a shared window_id unique to this update across launches.
        """
        if (self._closed_call("record_training_loss()") or loss_name is None or self._phase != "train"
                or self._not_a_step is not None or threading.get_ident() != self._data_thread):
            return
        if loss is None:
            self._loss_weighting = None
            self._training_loss, self._loss_invalid = None, False
            return
        if self._loss_invalid:
            if weighting is not None:
                self._loss_weighting = {}
            return
        current = self._training_loss
        boundary = self._step_ends
        try:
            if type(log) is not bool or type(loss_name) is not str or not loss_name.strip():
                raise ValueError
            loss_name.encode("utf-8")
            self._recorded_name(loss_name, stacklevel=3)
            if type(loss) is torch.Tensor:
                if (not loss.is_floating_point() or loss.layout != torch.strided or loss.is_nested
                        or loss.is_meta or loss.numel() != 1):
                    raise ValueError
                dtype = torch.float64 if loss.dtype == torch.float64 else torch.float32
                value = loss.detach().reshape(()).to(dtype=dtype, copy=True)
            elif isinstance(loss, numbers.Real) and not isinstance(loss, bool):
                value = float(loss)
            else:
                raise ValueError
            count = 0
            if current is not None:
                name, previous, count, logged = current
                log = log or logged
                if (name != loss_name or (isinstance(previous, torch.Tensor) and isinstance(value, torch.Tensor)
                                          and previous.device != value.device)):
                    raise ValueError
                if type(value) is float and isinstance(previous, torch.Tensor):
                    previous = previous.double()
                elif type(previous) is float and isinstance(value, torch.Tensor):
                    value = value.double()
                value = previous + value
            reference = _weighting_term(self._loss_weighting, count, loss, weighting)
            if (boundary == self._step_ends and not self._closed_call("record_training_loss()")
                    and self._phase == "train" and self._not_a_step is None and self._training_loss is current):
                self._loss_weighting = reference
                self._training_loss = (loss_name, value, count + 1, log)
        except Exception:
            if boundary == self._step_ends:
                if weighting is not None or self._loss_weighting is not None:
                    self._loss_weighting = {}
                self._training_loss, self._loss_invalid = None, True
            if not self._loss_warned:
                self._loss_warned = True
                _warn("TensorQuill could not identify the training loss for this update.", stacklevel=2)

    def training_forward(self, *, limit=None, lengths=None, padding=None, attention=None):
        """Declare one original training call. Wrap only the model call, outside compiled code.

        Supply (unit, stage, maximum) and (unit, stage, host lengths) independently.
        Pair flattened padding booleans with (convention, effective host key mask).
        """
        if self._integrity is None:
            return contextlib.nullcontext()
        return self._integrity.forward(self, limit, lengths, padding, attention)

    def record_schedule(self, advances, rates, *, atol):
        """Declare group rates expected at the next optimizer step, after advances scheduler steps."""
        if self._integrity is not None:
            self._integrity.schedule(self, advances, rates, atol)

    def record_adam(self, group, *, configured, arithmetic, effective, complement, complement_from):
        """Report actual scalar coefficients from inside an owned second-moment update."""
        if self._integrity is not None:
            self._integrity.adam(group, configured, arithmetic, effective, complement, complement_from)

    def record_microbatches(self, count: int | Literal["unknown"] | None) -> None:
        """State the running number of microbatches for the next automatic step, without adding data notes.

        Each call replaces the count. None restores counting from training notes and drops the rows given to
        record_batch_rows() since the last step. As with step(), zero means a known empty update. A count given for a
        step that raised is dropped with it, as its rows are. For manual steps give the count to step() or
        record_step() instead.

        "unknown" says that the loop cannot tell the count, as where an optimizer runs its closure again and each run
        notes the same batch. The step's record then has no `microbatches`. Its data notes stay, with their number as
        `microbatches_noted`, and are no count. The rows given to record_batch_rows() for it are dropped, and a batch
        plan does not judge its microbatches, rows or examples. The step after it is counted as ever.
        """
        if self.auto_step and not self._closed_call("record_microbatches()") and self._not_a_step is None:
            unknown = isinstance(count, str) and count == "unknown"
            stated = "unknown" if unknown else _check_microbatches(count)
            if self._step_account.step_depth:
                self._step_account.drop_raised()
            self._step_account.microbatches = stated
            if count is None and self._batch_plan is not None:
                self._batch_plan.stated = []

    def record_batch_rows(self, *, batch: Any = None, rows: int | None = None) -> None:
        """State the rows of one trained microbatch for `init(batch_plan=...)`, without adding data notes.

        Call it once for each microbatch of the update, on the thread that made the session. Give the `batch`, whose
        rows are read from the shape of a two-dimensional `input_ids`, or `rows`, a whole number, which wins.

        The calls are no count: they are recorded only for an update whose count is given too, to step(),
        record_step() or record_microbatches(), and equals their number. Training batches noted with data() or
        watch_loader() always win. Rows that cannot be read, or calls that disagree with the count, leave the
        update's rows unknown. Nothing is read without a plan that has `rows`, outside phase `train` or inside
        not_a_step().
        """
        plan = self._batch_plan
        if (self._closed_call("record_batch_rows()") or plan is None or "rows" not in plan.plan
                or self._phase != "train" or self._not_a_step is not None
                or threading.get_ident() != self._data_thread):
            return
        if self._step_account.step_depth:
            self._step_account.drop_raised()
        held = rows_of(batch) if rows is None else whole(rows)
        if rows is not None and (held is None or held < 0):
            held = None
            if not plan.warned:
                plan.warned = True
                _warn("TensorQuill: record_batch_rows(rows=...) must be a whole number of 0 or more. The rows of this "
                      "update are recorded as unknown; this is said once.", stacklevel=2)
        add_note(plan.stated, BatchNote(rows=held))

    def record_probe_attention(
        self, name: str, query: Any, key: Any, *, attn_mask: Any = None, is_causal: bool = False,
        scale: float | None = None, window_size: tuple[int, int] | None = None, softcap: float | None = None,
        score_mod: Any = None, mask_mod: Any = None, cu_seqlens_q: Any = None, cu_seqlens_k: Any = None,
    ) -> bool:
        """Offer one custom attention call to this thread's active probe.

        Pass the actual query and key inputs once, only for a call the probe does not already observe.
        Dense inputs are [batch, heads, tokens, width]. Packed inputs are [tokens, heads, width] and
        need both cumulative length vectors. A true mask entry is visible. Window edges of -1 are
        unbounded. Causal or windowed calls need equal query and key lengths in each document.
        True means accepted for measurement. Deferred failures appear in attention_not_read.
        """
        if _is_dynamo_compiling() or self._closed or self._stopped:
            return False
        from .probe import record_probe_attention

        return record_probe_attention(
            self._probe_state, name, query, key, attn_mask=attn_mask, is_causal=is_causal, scale=scale,
            window_size=window_size, softcap=softcap, score_mod=score_mod, mask_mod=mask_mod,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        )

    @torch.no_grad()
    def record_grads(self) -> None:
        """Record per-parameter gradient norms now.

        With `auto_step` this runs just before `optimizer.step()`, which is after any
        gradient clipping. Call it yourself before clipping to record unclipped norms. With
        several optimizers the hooks read each optimizer's parameters at its own step instead
        (`_read_own_grads`, Dec 5, 2026). Called by hand, this reads every parameter now, and
        that read stays the step's: a later optimizer's own read only fills a parameter it left
        without a norm (`_merge_read`'s `fill_only`).

        Nothing here raises into training. A gradient that cannot be read is left out on its
        own, with no norm in `grad_norms` (so none in `grad_norm` either), and the others keep
        theirs: one on `meta`, which holds no values, a nested gradient, a norm that would
        require a device read back to CPU buffers, or one whose norm raised, found by reading the
        rest of its group one at a time. Which parameters, and why, is said once per parameter
        under `grads_not_read` on the first record written after it was found. Conversion failures
        travel with each affected step and withhold its total while retaining readable peers. A gradient that is
        not there (None) is passed over here; one cleared or moved before this read, found later
        from a weight that changed with no gradient (`_moved_without_grad`), goes under
        `grads_not_read` too. A sparse gradient is read from its stored values, as the weight check
        reads a sparse weight.

        Where a gradient is absent, ask the selected gradient readers in order.
        A refusal is recorded for this parameter and ends the search.

        The parameters read are those trainable at `init`, and, unless the session is in the
        router-only mode, one frozen at `init` from its first trainable step. In the router-only
        mode a parameter unfrozen after `init` is not read here, and nothing says so (SDK-01).
        """
        if self._closed_call("record_grads()"):
            return
        if self._frozen:
            self._take_unfrozen()
        if self._grads_recorded:
            self._grad.zero_()
        try:
            self._read_grads(None, self._grad)
        except Exception as error:  # noqa: BLE001  never into training (Gemini F-05), as the hooks (AUDIT A-14)
            if _from_signal_handler(error):
                raise
            self._stop(error, f"reading the gradients raised {_short(error)}")
            return
        self._grads_recorded = self._read_all = True
        self._by_hand = True

    @torch.no_grad()
    def _read_grads(self, indices: Sequence[int] | None, into: torch.Tensor, at: torch.Tensor | None = None) -> None:
        """The norms of the gradients of the parameters at `indices` of `_params` (None: every one), in columns 0
        (the norm) and 1 (1.0: read) of `into`'s rows at those positions; a parameter with no gradient leaves its row
        as it was. What `record_grads` reads and how, also for one optimizer's parameters at its own step
        (`_read_own_grads`) and for what the step's end reads (`_read_lead_grads`, `_read_rest`).

        `at`: `indices` as a device index tensor (`_held_index`), used when every one of them had a gradient of one
        device and dtype, so that no index is made at the step. One parameter of float32 or 16 bits on `into`'s
        device has its norm written straight into its row (review of 175e54e2: the general read cost an optimizer per
        parameter about 8 ms a step more for 200 of them on the CPU).

        Runs on the training thread at the optimizer's step or the step's end. A gradient whose reading raises is kept
        under `grads_not_read` by the error's type's name alone (`reading it raised RuntimeError`): its message is
        never read here, so none of it is written."""
        n_params = len(self._params)
        if n_params == 0:
            return

        groups: dict[tuple[torch.device, torch.dtype], list[tuple[int, torch.Tensor]]] = {}
        host_wait = "gradient norm reduction would require a host wait"
        cpu = into.device.type == "cpu"
        prepared = {}
        sources = {}
        for index in range(n_params) if indices is None else indices:
            param = self._params[index]
            grad = param.grad
            converted = False
            if grad is None:
                for reader in self._gradient_readers:
                    grad = reader.read(param, self._reader_params, self._dist_opt_seen, prepared,
                                       tensor_readers=self._tensor_readers)
                    if grad is None:
                        continue
                    if grad is GRADIENT_UNREAD:
                        # Carry refusal with this read through closure merges and delayed flushes.
                        into[index, 1].fill_(2.0)
                        grad = None
                    elif isinstance(grad, str):
                        self._grad_not_read(index, grad)
                        grad = None
                    else:
                        sources[index] = reader
                        converted = prepared.pop("converted", False)
                    break
                if grad is None:
                    continue
            elif self._zero_buffers:
                self._zero_buffers.pop(self.param_names[index], None)
            try:
                if type(grad) is not torch.Tensor:
                    grad, converted = norm_input(grad, self._tensor_readers)
                    if grad is None:
                        sources.pop(index, None)
                        into[index, 1].fill_(2.0)
                        continue
                why = _grad_unread(grad)
                grad = why if why is not None else _norm_values(grad, into, host_wait)
                if grad is None or isinstance(grad, str):
                    sources.pop(index, None)
                    if grad is not None:
                        if converted:
                            into[index, 1].fill_(2.0)
                        else:
                            self._grad_not_read(index, grad)
                    continue
                if converted:
                    out = torch.float32 if grad.dtype in _LOW_PRECISION else None
                    norm = torch.linalg.vector_norm(grad, 2, dtype=out).reshape(())
                    if norm.device != into.device:
                        norm = _move_statistics(norm, into)
                    into[index, 0].copy_(norm)
                    into[index, 1].fill_(1.0)
                    continue
            except Exception as error:  # noqa: BLE001
                sources.pop(index, None)
                if converted:
                    into[index, 1].fill_(2.0)
                else:
                    self._grad_not_read(index, f"reading it raised {type(error).__name__}")
                continue
            groups.setdefault((grad.device, grad.dtype), []).append((index, grad))

        if (indices is not None and len(indices) == 1 and len(groups) == 1 and into.dtype == torch.float32):
            ((device, dtype), items), = groups.items()
            if device == into.device and (dtype == torch.float32 or dtype in _LOW_PRECISION) and not items[0][1].is_complex():
                position, grad = items[0]
                try:
                    torch.linalg.vector_norm(grad, 2, dtype=torch.float32, out=into[position, 0])
                    into[position, 1].fill_(1.0)
                    groups = {}
                except Exception:  # noqa: BLE001  the general read below says why
                    pass
        for (_, dtype), items in groups.items():
            out = torch.float32 if dtype in _LOW_PRECISION else None
            try:
                stacked = torch.stack(_foreach_norm([grad for _, grad in items], out))
                if stacked.device != into.device:
                    stacked = None if cpu else _move_statistics(stacked, into)
                if stacked is not None:
                    stacked = stacked.to(self._grad)
            except Exception:  # noqa: BLE001
                stacked = None
            if stacked is None:
                for index, grad in items:
                    try:
                        norm = torch.linalg.vector_norm(grad, 2, dtype=out).reshape(())
                        if norm.device != into.device:
                            if cpu:
                                sources.pop(index, None)
                                self._grad_not_read(index, host_wait)
                                continue
                            norm = _move_statistics(norm, into)
                        into[index, 0].copy_(norm)
                        into[index, 1].fill_(1.0)
                    except Exception as error:  # noqa: BLE001
                        source = sources.pop(index, None)
                        kind = type(error).__name__
                        why = source.refuse(kind) if source else f"reading it raised {kind}"
                        self._grad_not_read(index, why)
                continue
            if len(items) == n_params:
                into[:, 0].copy_(stacked)
                into[:, 1].fill_(1.0)
            else:
                every = at is not None and indices is not None and len(items) == len(indices)
                idx = at if every else self._index(tuple(index for index, _ in items))
                _copy_rows(into[:, :2], idx, torch.stack((stacked, torch.ones_like(stacked)), dim=1),
                           self._rows_by_put)
        if sources:
            notices = {}
            for index, reader in sources.items():
                if reader.zero_reason is not None:
                    self._zero_buffers[self.param_names[index]] = reader.zero_reason
                else:
                    self._zero_buffers.pop(self.param_names[index], None)
                if reader.notice:
                    notices[reader] = notices.get(reader, 0) + 1
            for reader, count in notices.items():
                _warn(reader.notice(count), stacklevel=3)
                reader.notice = None

    def _read_lead_grads(self, lead: Any, parked: tuple[tuple[int, ...], torch.Tensor] | None = None) -> None:
        """At the step of the optimizer that ends the step (or, under a scaler, the one that leads): the gradients
        of the parameters it holds and of those no other optimizer that stepped since its last step holds
        (`_lead_reads`); each of those others reads what it holds at its own step (`_read_own_grads`). With one
        optimizer, every parameter, as before.

        `parked`: the positions it holds and the scratch its closure's read left them in (`_parked_for`), for an
        optimizer that took the lead after a step with a closure: those are taken from the scratch, merged where a
        gradient was found, and only the others are read from `.grad`, which its update did not touch."""
        if self._frozen:
            self._take_unfrozen()
        indices = self._lead_reads(lead)
        if parked is not None and parked[1].shape[0] == len(self._params):
            held, scratch = parked
            mine = set(held)
            rest = [i for i in (range(len(self._params)) if indices is None else indices) if i not in mine]
            if rest:
                self._read_grads(rest, self._grad)
            self._merge_read(held, self._grad, False, self._held_index(lead), scratch=scratch)
        else:
            self._read_grads(indices, self._grad)
        if indices is None:
            self._read_all = True
        else:
            self._read_now.update(indices)
        self._grads_recorded = True

    def _read_own_grads(self, optimizer: Any, parked: tuple[tuple[int, ...], torch.Tensor] | None = None) -> None:
        """At the step of an optimizer that does not end the step (Dec 5, 2026): the gradients of the parameters it
        holds, read now, on the device, in place. Before, gradients were read only where the step ends, so a
        parameter only such an optimizer steps, on a gradient made after that read and cleared before the next (a
        GAN's generator after its critic), had none, and one whose gradient there was not the one its optimizer
        stepped on (a critic read at the generator's step) had the wrong norm.

        Where the step this optimizer belongs to has ended already (it steps after the lead, the default with
        several optimizers: `_after_optimizer_step`'s `follows`), the read is merged into that step's row of the
        ring, parameter by parameter where a gradient was there, and only when that step read gradients. Otherwise
        (a loss scaler's update or `ends_step=` ends the step later) it goes into the step still pending, when
        that step reads gradients. A parameter read twice in one step keeps the later read that found a gradient:
        an optimizer that steps several times in one step leaves its last read. `parked`: what its closure's read
        left in a scratch (`_parked_for`), taken in place of `.grad`, which its update may have changed. Never
        raises into training."""
        try:
            entry = self._held_entry(optimizer)
            indices = entry[1]
            if not indices:
                return
            if not self._step_account.commit_on_update and bool(self._steps) and self._step_account.ends_step is None:
                if not (self._ring_grad_seen and self._ring_grad_seen[-1]):
                    return
                newest = self._newest_row()
                if (parked is None and len(indices) == 1 and not self._newest_by_hand
                        and self._read_one(indices[0], newest)):
                    self._mark_held("gradread")
                    return
                row = self._grad_ring()[newest]
                self._merge_read(indices, row, self._newest_by_hand, self._held_index(optimizer),
                                 scratch=None if parked is None else parked[1])
                self._mark_held("gradread")
            elif self._grads_wanted():
                if parked is not None:
                    self._merge_read(indices, self._grad, self._by_hand, self._held_index(optimizer), scratch=parked[1])
                elif self._by_hand:
                    self._merge_read(indices, self._grad, True, self._held_index(optimizer))
                else:
                    self._read_grads(indices, self._grad, self._held_index(optimizer))
                self._read_now.update(indices)
                self._grads_partial = True
        except Exception as error:  # noqa: BLE001  nothing here may stop a run
            if not self.__dict__.get("_own_read_said"):
                self._own_read_said = True
                _warn(f"TensorQuill could not read the gradients of an optimizer that does not end the step "
                      f"({_short(error)}); its parameters' norms are left out where it raised.", stacklevel=4)

    @torch.no_grad()
    def _read_one(self, position: int, row: int) -> bool:
        """The norm of one parameter's `.grad` written straight into ring row `row` at `position`, for an optimizer
        that holds one parameter (an optimizer per parameter): two device operations into views kept for the ring
        (`_one_views`), no scratch, no index. Only for a plain dense float32 or 16-bit `.grad` on the session's
        device; False, with nothing written, for anything else (absent gradient, another layout, device or
        dtype), which the general read then takes. Measured on an Apple M1 Pro's CPU, Dec 5, 2026, 200 optimizers
        stepped in backward (16x16 weights, batch 8): see the commit."""
        grad = self._params[position].grad
        if type(grad) is not torch.Tensor or grad.is_nested or grad.numel() == 0:
            return False
        views = self._one_views
        ring = self._ring_grad
        if views is None or views[0] is not ring:
            ring = self._grad_ring()
            if ring.dtype != torch.float32 or ring.shape[1] != len(self._params):
                return False
            views = self._one_views = (ring, {}, {})
        if views[2].get(position) is not grad.dtype or grad.layout is not torch.strided:
            if grad.dtype not in _ONE_DTYPES or grad.layout != torch.strided or grad.device != ring.device:
                return False
            views[2][position] = grad.dtype
        at = views[1].get((row, position))
        if at is None:
            at = views[1][(row, position)] = (ring[row, position, 0], ring[row, position, 1])
        torch.linalg.vector_norm(grad, 2, dtype=torch.float32, out=at[0])
        at[1].fill_(1.0)
        return True

    @torch.no_grad()
    def _merge_read(self, indices: Sequence[int], row: torch.Tensor, fill_only: bool,
                    index: torch.Tensor | None = None, scratch: torch.Tensor | None = None) -> None:
        """Read the gradients at `indices` into a scratch and merge them into `row` (a step's `[n, >=2]` rows) where
        a gradient was found; with `fill_only` (the step was read by hand, `record_grads`), only into rows that hold
        no read yet. Only the rows at `indices` are touched (through `index`, their device index, when given), so an
        optimizer per parameter adds work of its own size. `scratch`: a read made already (a parked one), merged
        as it is. On the device, no sync."""
        if row.shape[0] != len(self._params):
            return
        if scratch is None:
            scratch = self._grad_scratch
            if scratch is None or scratch.shape[0] != row.shape[0] or scratch.device != row.device:
                scratch = self._grad_scratch = torch.zeros(row.shape[0], 2, dtype=row.dtype, device=row.device)
            self._read_grads(indices, scratch, index)
            clear = True
        else:
            clear = False
        if len(indices) == 1:
            position = indices[0]
            new, old = scratch[position], row[position, :2]
            take = new[1:2] > 0
            if fill_only:
                take = take & (old[1:2] == 0)
            old.copy_(torch.where(take, new, old))
            if clear:
                new.zero_()
            return
        if index is None:
            index = self._index(tuple(indices))
        new, old = scratch.index_select(0, index), row[:, :2].index_select(0, index)
        take = new[:, 1:2] > 0
        if fill_only:
            take = take & (old[:, 1:2] == 0)
        _copy_rows(row[:, :2], index, torch.where(take, new, old), self._rows_by_put)
        if clear:
            scratch.index_fill_(0, index, 0.0)

    def _read_rest(self) -> None:
        """At `scaler.update()`, which ends the step: the parameters no optimizer's step read this step (every one
        when none did, as before; with several optimizers, those of one the scaler skipped, whose hooks never
        ran, so that an Inf or NaN gradient that made it skip is still read)."""
        if self._read_all:
            return
        if not self._grads_recorded and not self._grads_partial and self._frozen:
            self._take_unfrozen()
        n = len(self._params)
        rest = [i for i in range(n) if i not in self._read_now]
        if rest:
            self._read_grads(None if len(rest) == n else rest, self._grad)
        self._read_all = self._grads_recorded = True

    def _lead_reads(self, lead: Any) -> tuple[int, ...] | None:
        """The positions in `_params` the optimizer ending the step reads at its step: those it holds, and those
        none of the optimizers that stepped since its last step holds (`_others_at_lead`, kept before it is
        cleared). None for every one, when no such other holds one it does not. Kept for the same optimizers, group
        sizes and parameter count, so a step adds one pass over the stepping optimizers' group sizes on the host;
        None when it cannot be told."""
        try:
            if self._step_account.commit_on_update:
                mine = self._held_indices(lead)
                return None if len(mine) == len(self._params) else mine
            others = [o for ref in self._step_account.others_at_lead if (o := ref()) is not None and o is not lead]
            if not others:
                return None
            sizes = _group_sizes
            key = (id(lead), sizes(lead), tuple((id(o), sizes(o)) for o in others), len(self._params))
            cached = self._lead_reads_cache
            if cached is not None and cached[0] == key:
                return cached[1]
            mine = set(self._held_indices(lead))
            theirs: set[int] = set()
            for other in others:
                theirs.update(self._held_indices(other))
            reads = None if not theirs - mine else tuple(
                i for i in range(len(self._params)) if i in mine or i not in theirs
            )
            self._lead_reads_cache = (key, reads)
            return reads
        except Exception:  # noqa: BLE001
            return None

    def _held_indices(self, optimizer: Any) -> tuple[int, ...]:
        """The positions in `_params` of the parameters `optimizer` holds, kept with its group sizes and the
        parameter count and judged again when either changes. Host work only."""
        return self._held_entry(optimizer)[1]

    def _held_entry(self, optimizer: Any) -> tuple[Any, tuple[int, ...], list[Any]]:
        """`_held_indices`'s entry: the key it was judged at, the positions, and a one-item list that holds their
        index tensor on the session's device once one was made (`_held_index`), kept with them so that an optimizer
        per parameter (Hugging Face's layer-wise optimizers, PyTorch's optimizer-in-backward recipe) makes it once, not
        once a step. Constructing the index directly on device avoids a blocking copy from host integers."""
        key = (_group_sizes(optimizer), len(self._params))
        found = self._held_at.get(optimizer)
        if found is not None and found[0] == key:
            return found
        ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        entry = (key, tuple(i for i, p in enumerate(self._params) if id(p) in ids), [None])
        try:
            self._held_at[optimizer] = entry
        except TypeError:
            pass
        return entry

    def _held_index(self, optimizer: Any) -> torch.Tensor | None:
        """The positions `optimizer` holds as an index tensor on the session's device, made once for its group sizes
        (`_held_entry`); None for one that holds none, or that cannot be kept (not weakly referenceable)."""
        entry = self._held_entry(optimizer)
        if not entry[1] or self._held_at.get(optimizer) is not entry:
            return None
        if entry[2][0] is None:
            entry[2][0] = _device_index(entry[1], self._grad.device)
        return entry[2][0]

    def _newest_row(self) -> int:
        """The ring row the newest step's device values sit in: its place in the ring, or, for the step kept back
        when the ring filled (`self._held`), the row it was written in, which nothing overwrites before it is
        released (`_commit` releases it before it writes a row)."""
        held = self._held
        if held is not None and held.get("row") is not None:
            return int(held["row"])
        return len(self._steps) - 1

    def _learn_owner(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        """The global step pre-hook of a session with `auto_step=False`: what `optimizer` holds, kept for
        `optimizer_ownership` (`_owns`). Ends no step and reads nothing. Host work, never raises."""
        if self._closed:
            return
        try:
            if _initialising_state(_caller_frame(1)):
                return
            if not self._owns(optimizer):
                self._note_shards(optimizer)
            else:
                self._step_account.update_pending = True
        except Exception:  # noqa: BLE001
            pass

    def _note_shards(self, optimizer: Any) -> None:
        """For an optimizer that holds none of this model's parameters: whether it holds a view of part of a
        parameter's own storage. Mixed-precision copies share no storage and are no such
        view. Judged once for each optimizer and group sizes, on the host: one pass over its tensors and the
        session's parameters' storages. Never raises."""
        if self._dist_opt_seen:
            return
        try:
            sizes = tuple(len(group["params"]) for group in optimizer.param_groups)
            if self._shards_judged.get(optimizer) == sizes:
                return
            try:
                self._shards_judged[optimizer] = sizes
            except TypeError:
                pass
            if _holds_shard_view(optimizer, self._params, self._model_param_ids):
                self._dist_opt_seen = True
        except Exception:  # noqa: BLE001
            pass

    def _holding(self) -> list[Any]:
        """The optimizers known to hold this model's parameters: those seen stepping (`_owned`), and those given as
        `init(optimizers=...)` that hold one now. On the host, at weight checks."""
        found = [optimizer for optimizer, (owned, _) in list(self._owned.items()) if owned]
        for ref in self._given:
            optimizer = ref()
            if optimizer is None or any(optimizer is known for known in found):
                continue
            try:
                if any(id(p) in self._model_param_ids for group in optimizer.param_groups for p in group["params"]):
                    found.append(optimizer)
            except Exception:  # noqa: BLE001
                pass
        return found

    def _observe_again(self, optimizer: Any) -> None:
        """After an optimizer that stepped later than the lead in the same iteration: when the newest step was
        observed for the drift check (`_observe_replicas`), the compared parameters this optimizer holds are
        observed again, as its step left them, into that step's row (Dec 5, 2026; SDK-06: before, they were read as
        they were before its step). The same step's record on every rank, so ranks still pair by step. One more
        read of this optimizer's compared parameters, on observed steps only (every `replica_every`); no
        transfer, no collective. Never raises: one that cannot be made leaves the lead's observation."""
        try:
            seen = self._ring_obs_seen[-1] if self._ring_obs_seen else None
            if not isinstance(seen, dict) or self._ring_obs is None or self._ring_obs_sig is None:
                return
            device = self._ring_obs.device
            sizes = tuple(len(group["params"]) for group in optimizer.param_groups)
            kept = self._obs_at.get(optimizer)
            if kept is None or kept[0] != sizes or kept[2].device != device:
                ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
                found = [i for i, p in enumerate(self._replica_params) if id(p) in ids]
                kept = (sizes, found, torch.tensor(found, dtype=torch.int64, device=device))
                try:
                    self._obs_at[optimizer] = kept
                except TypeError:
                    pass
            idx, index = kept[1], kept[2]
            if not idx:
                return
            table, sums, reasons, metas = _observation_table(
                [self._replica_params[i] for i in idx], [self._obs_seeds[i] for i in idx],
                projection=self._replica_projection, device=device,
                excluded=frozenset(j for j, i in enumerate(idx) if i in self._obs_excluded),
            )
            width = table.shape[1] - 1
            if width != seen["width"]:
                return
            rows = torch.zeros(len(idx), self._ring_obs.shape[-1], dtype=self._ring_obs.dtype, device=device)
            rows[:, :width].copy_(table[:, :width])
            rows[:, FINGERPRINT_WIDTH].copy_(table[:, width])
            row = self._newest_row()
            self._ring_obs[row].index_copy_(0, index, rows)
            self._ring_obs_sig[row].index_copy_(0, index, sums.to(self._ring_obs_sig.dtype))
            names = [self.replica_names[i] for i in idx]
            new_metas = list(seen["metas"])
            for i, meta in zip(idx, metas):
                new_metas[i] = meta
            unread = {name: why for name, why in seen["unread"].items() if name not in names}
            unread.update({name: why for name, why in zip(names, reasons) if why is not None})
            for name, why in zip(names, reasons):
                if why is not None and name not in self._obs_unread_said:
                    self._obs_unread_said.add(name)
                    _warn(f"TensorQuill is not observing the parameter {name!r} for the cross-GPU drift check: {why}. "
                          "It is listed under the observation's unread, and a reader leaves it out of the comparison.",
                          stacklevel=5)
            self._ring_obs_seen[-1] = {**seen, "metas": new_metas, "unread": unread}
            self._mark_held("obs")
        except Exception as error:  # noqa: BLE001  nothing here may stop a run
            if not self._obs_failed_said:
                self._obs_failed_said = True
                _warn(f"TensorQuill could not observe again, after a later optimizer's step, the parameters it holds "
                      f"for the drift check ({_short(error)}); the step's observation is the one made before it.",
                      stacklevel=5)

    def _grad_ring(self) -> torch.Tensor:
        """The ring's gradient rows, made the first time a step with gradients read is committed in
        the router-only mode (`record_grads` called by hand); made at `init` in every other mode."""
        if self._ring_grad is None:
            self._ring_grad = torch.zeros(self.every, *self._grad.shape, dtype=self._grad.dtype, device=self._grad.device)
        return self._ring_grad

    def _grad_not_read(self, index: int, why: str) -> None:
        """Keep why parameter `index`'s gradient was not read, for `grads_not_read` (`_flush`)."""
        self._grad_why.setdefault(self.param_names[index], why)
        if self._numerical_context is not None:
            self._numerical_refusal = self._step_ends

    def _new_grad_why(self) -> dict[str, str]:
        """The parameters whose gradients were found unreadable since the last record that said so."""
        found = {name: why for name, why in self._grad_why.items() if name not in self._grad_why_written}
        self._grad_why_written.update(found)
        return found

    def _moved_without_grad(
        self, names: Sequence[str], steps: list[int], grad: torch.Tensor | None, grad_seen: list[bool],
        weight_seen: list[Any], seen_cols: list[list[float]] | None = None,
        check_rows: Mapping[int, list[list[float]]] | None = None,
    ) -> dict[int, dict[str, str]]:
        """Parameters whose weight changed between two weight checks while no gradient was there at any
        step between them that read gradients, by the index of the record of the later check, for
        `grads_not_read`. Where the later check knows which parameters an optimizer that has stepped holds
        (`optimizer_ownership` "known", under `auto_step`) and every tensor those optimizers hold is one of this
        model's parameters, only those are named: a weight no optimizer holds that changes is moved by the job's
        own code (an EMA target or codebook, an averaged copy, a decay by hand, a state loaded mid-run), not by
        a step whose gradient went unread. Where an optimizer holds a tensor outside the model (`foreign`:
        fp32 master copies of 16-bit weights, whose gradients the loop moves there before the step), a weight
        none holds may be stepped through it, so a changed one is named with the reason that ownership is not
        known. That names healthy runs too: a session that watches part of what the optimizer trains (one
        submodule, or a model beside a loss module with weights of its own) and holds a weight changed by the
        job's own code with no gradient (an EMA copy inside the watched part). The reason says no gradient was
        there when gradients were read: they are read once a step, at the step boundary, which with several
        optimizers is the step of the one that ends each step (the lead), and the reason says so then. That
        holds whether the loop cleared or moved the gradient first or another optimizer stepped on a
        gradient made after the read (a GAN's generator, whose gradient its loop clears before the critic's
        next step). Where it is not known
        (`auto_step=False`, or no stepping optimizer holds this model's parameters, as under DeepSpeed ZeRO),
        every such parameter is named, with a reason that says ownership was not known and the weight may
        have been changed outside an optimizer: the gradient check could not be made for it, and it is not
        passed as made. Nor is a parameter held only by the optimizer whose step ends each step named, when
        that step is PyTorch's own, at both checks (`read_at_step`, `_weight_seen_now`): gradients are read at
        its step, and it leaves a parameter with no `.grad` alone. Not when something could set a gradient
        between the read and the step (`_may_give_back`: the optimizer's own step pre-hooks, or a later global
        step pre-hook); then such a parameter is named, and a healthy one changed
        by the job's own code is named too.
        A parameter held by an optimizer whose step is its own, or by another optimizer too, that gets no
        gradient and is changed by the job's own code is still named. A gradient that was there and is gone was cleared or moved before it was read: a loop that calls
        `session.step()` after `zero_grad()`, or a framework that adds `param.grad` into another tensor
        and sets it to None after backward, where no reader found it. A parameter that gets no gradient for
        a normal reason (unused in the forward, frozen) is not named: a torch optimizer leaves its weight as it was. Judged only over
        an interval whose every step read gradients (not with `grads=N` above 1), from the second weight
        check on, and said once per parameter. A weight changed outside the optimizer with no gradient
        is named too. A 16-bit weight whose update rounds away does not change, and is not named.

        A reader can also identify an all-zero buffer whose weight changed between checks.

        Called by the writer thread alone (`_decode`), from the block's rows already on the host: no
        device work and nothing on the training thread. Never raises: on an error it says nothing.

        `grad` is the block's gradient rows, steps by parameters by columns (norm, seen, weight norm,
        unchanged), as a tensor on the host. A step's seen and non-zero names are taken from whole columns
        (`seen_cols`, given by `_decode` or read here, and one column of flags for a seen non-zero norm),
        with the truth of a Python float: a seen flag that is NaN counts as seen. Only a weight check step
        is read as rows (`check_rows`, given by `_decode`, else read here). Measured on an Apple M1 Pro
        (Dec 11, 2026, CPython 3.12.3, PyTorch 2.15.0), a block of 49 steps of 290 parameters, each step
        reading gradients and none a weight check: 8.8 microseconds a step, against 32.4 when every row
        was read by a generator."""
        try:
            state = self.__dict__.get("_unread_moves")
            if state is None:
                state = self._unread_moves = {"had": set(), "every": True, "since": None, "said": set()}
            found: dict[int, dict[str, str]] = {}
            nonzero_cols = None
            for i, step in enumerate(steps):
                if grad is None or not grad_seen[i]:
                    state["every"] = False
                    continue
                if nonzero_cols is None:
                    if seen_cols is None:
                        seen_cols = grad[:, :, 1].tolist()
                    nonzero_cols = (grad[:, :, 1].eq(2) | (grad[:, :, 1].eq(1) & grad[:, :, 0].ne(0))).tolist()
                state["had"].update(itertools.compress(names, seen_cols[i]))
                state.setdefault("nonzero", set()).update(itertools.compress(names, nonzero_cols[i]))
                if not weight_seen[i]:
                    continue
                rows = check_rows[i] if check_rows is not None and i in check_rows else grad[i].tolist()
                if not rows or len(rows[0]) < 4:
                    continue
                since, said = state["since"], state["said"]
                if state["every"] and since is not None:
                    seen = weight_seen[i] if isinstance(weight_seen[i], dict) else {}
                    ownership = seen.get("held") or seen.get("ownership") or {}
                    base = f"weight changed, but no gradient was there when gradients were read at steps {since + 1} to {step}"
                    why = unknown = base
                    exempt: set[str] = set()
                    if ownership.get("state") == "known":
                        unheld = set(ownership.get("unheld") or ())
                        exempt = (seen.get("read_at_step") or frozenset()) & (state.get("read_at_step") or frozenset())
                        if seen.get("holders", 0) > 1:
                            why += " (with several optimizers, each at its own step)"
                        if seen.get("foreign", True):
                            unknown = base + (
                                "; whether an optimizer holds it is not known (an optimizer that stepped holds "
                                "tensors that are not this model's parameters), so it may have been changed "
                                "outside an optimizer"
                            )
                        else:
                            exempt = exempt | unheld
                    else:
                        unheld = set(names)
                        unknown = base + (
                            "; whether an optimizer holds it is not known "
                            f"({ownership.get('reason', 'no optimizer ownership recorded')}), "
                            "so it may have been changed outside an optimizer"
                        )
                    numerical = self._numerical_context is not None
                    moved = {
                        name: (unknown if name in unheld else why) for name, row in zip(names, rows)
                        if row[3] == 0 and name not in state["had"] and name not in exempt
                        and (numerical or name not in said and name not in self._grad_why_written)
                    }
                    buffers = seen.get("zero_reasons", {})
                    moved.update({
                        name: buffers[name].format(start=since + 1, step=step) for name, row in zip(names, rows)
                        if row[3] == 0 and name in buffers and name in state["had"]
                        and name not in state["nonzero"]
                        and (numerical or name not in said and name not in self._grad_why_written)
                    })
                    if moved:
                        if numerical:
                            # A repeated omission still invalidates this read, even with no new warning.
                            moved = {name: reason for name, reason in moved.items()
                                     if name not in said and name not in self._grad_why_written}
                        said.update(moved)
                        found[i] = moved
                seen_now = weight_seen[i] if isinstance(weight_seen[i], dict) else {}
                state["had"], state["every"], state["since"], state["nonzero"] = set(), True, step, set()
                state["read_at_step"] = seen_now.get("read_at_step") or frozenset()
            return found
        except Exception:  # noqa: BLE001
            return {}

    def _index(self, key: tuple[int, ...]) -> torch.Tensor:
        """The positions `key` as an index tensor on the session's device. The `INDEX_CACHE_SIZE`
        sets used most recently are kept; one not kept is made again on the device."""
        cache = self._grad_idx_cache
        idx = cache.pop(key, None)
        if idx is None:
            idx = _device_index(key, self._grad.device)
            if len(cache) >= max(INDEX_CACHE_SIZE, 2 * len(self._held_at)):
                del cache[next(iter(cache))]
        cache[key] = idx
        return idx

    @staticmethod
    def _weight_identity(param: torch.Tensor, prior: tuple[Any, ...] = ()) -> tuple[Any, ...]:
        """PyTorch's swap_tensors exchanges attribute dictionaries even when identity and shape stay fixed.
        A subclass that hides its attributes keeps the metadata key alone, without repeating the failed lookup."""
        key = id(param), type(param), param.dtype, param.device, param.shape
        if key == prior:
            return key
        try:
            return (*key, id(vars(param)))
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            return key

    @torch.no_grad()
    def _record_weights(self) -> dict[str, str]:
        """Retry ordinary failures on the next check. Remember an unimplemented norm on a custom tensor
        after its individual retry fails. A lazy parameter can be read as soon as it materializes."""
        n_params = len(self._params)
        dtype = torch.float64 if self._exact_weights else torch.float32
        current = torch.zeros(n_params, dtype=dtype, device=self._grad.device)
        groups: dict[tuple[torch.device, torch.dtype], list[tuple[int, torch.Tensor]]] = {}
        dtypes: dict[str, int] = {}
        sixteen: list[int] = []
        unread: list[int] = []
        not_read: dict[str, str] = {}
        inexact: list[int] = []
        host_wait = "weight norm reduction would require a host wait"
        for index, param in enumerate(self._params):
            reason = None
            if type(param) is not nn.Parameter:
                if nn.parameter.is_lazy(param):
                    reason = "the parameter is not initialized yet"
                    # Materialization can change any group. Avoid uploading a new index.
                    if len(self._weights_retried) != n_params:
                        self._weights_retried.update(range(n_params))
                elif (prior := self._unsupported_weights.get(index)) is not None:
                    if prior[0] == self._weight_identity(param, prior[0]):
                        reason = prior[1]
                    else:
                        del self._unsupported_weights[index]
            data = param
            if not reason:
                converted, materialized = norm_input(param, self._tensor_readers)
                if converted is None:
                    reason = WEIGHT_UNREAD
                else:
                    data = converted.detach()
            name = str(data.dtype).removeprefix("torch.")
            dtypes[name] = dtypes.get(name, 0) + 1
            if data.dtype in _LOW_PRECISION:
                sixteen.append(index)
            if reason:
                current[index].fill_(math.nan)
                not_read[self.param_names[index]] = reason
                continue
            if data.device.type == "meta":
                unread.append(index)
                continue
            data = _norm_values(data, current, host_wait)
            if data is None:
                inexact.append(index)
                continue
            if isinstance(data, str):
                current[index].fill_(math.nan)
                not_read[self.param_names[index]] = data
                continue
            if data.is_complex():
                data = torch.view_as_real(data.resolve_conj())
            if materialized:
                # A conversion can materialize a full floating copy. Reduce it before converting the next weight.
                exact = self._exact_weights and data.device.type != "mps"
                if not exact:
                    inexact.append(index)
                out = dtype if exact else (torch.float32 if data.dtype in _LOW_PRECISION else None)
                try:
                    norm, = _foreach_norm([data], out)
                    if norm.device != current.device:
                        norm = _move_statistics(norm, current)
                    current[index].copy_(norm)
                except Exception as error:  # noqa: BLE001
                    if _from_signal_handler(error):
                        raise
                    current[index].fill_(math.nan)
                    not_read[self.param_names[index]] = WEIGHT_UNREAD
                continue
            groups.setdefault((data.device, data.dtype), []).append((index, data))
        self._weight_dtypes = dtypes
        self._weight_16bit = frozenset(sixteen)
        for (device, param_dtype), items in groups.items():
            exact = self._exact_weights and device.type != "mps"
            out = dtype if exact else (torch.float32 if param_dtype in _LOW_PRECISION else None)
            indices = tuple(i for i, _ in items)
            if not exact:
                inexact.extend(indices)
            try:
                norms = torch.stack(_foreach_norm([data for _, data in items], out))
                if norms.device != current.device:
                    if current.device.type == "cpu":
                        for index in indices:
                            current[index].fill_(math.nan)
                            not_read[self.param_names[index]] = host_wait
                        continue
                    norms = _move_statistics(norms, current)
                norms = norms.to(current)
            except Exception as error:  # noqa: BLE001
                if _from_signal_handler(error):
                    raise
                # A single unsupported tensor can abort a batched reduction. Write the survivors
                # directly, without uploading a new index. NaN also excludes the next comparison.
                self._weights_retried.update(indices)
                for index, data in items:
                    try:
                        norm, = _foreach_norm([data], out)
                        if norm.device != current.device and current.device.type == "cpu":
                            current[index].fill_(math.nan)
                            not_read[self.param_names[index]] = host_wait
                            continue
                        if norm.device.type == "cpu" and current.device.type == "mps":
                            norm = _move_statistics(norm, current)
                        current[index].copy_(norm, non_blocking=True)
                    except Exception as failure:  # noqa: BLE001
                        if _from_signal_handler(failure):
                            raise
                        current[index].fill_(math.nan)
                        reason = f"weight norm reduction raised {type(failure).__name__[:80]}"
                        not_read[self.param_names[index]] = reason
                        if isinstance(failure, NotImplementedError) and _own_dispatch(type(data)) and not data.is_nested:
                            self._unsupported_weights[index] = (self._weight_identity(self._params[index]), reason)
                continue
            if len(items) == n_params:
                current.copy_(norms)
            elif (self._weights_retried and indices not in self._grad_idx_cache
                    and not self._weights_retried.isdisjoint(indices)):
                # Preserve the retry's direct writes when a recovered group has no cached index.
                for index, norm in zip(indices, norms.unbind()):
                    current[index].copy_(norm)
            else:
                _copy_rows(current, self._index(indices), norms, self._rows_by_put)
        if unread:
            current.index_fill_(0, self._index(tuple(sorted(unread))), math.nan)
        self._grad[:, 2].copy_(current)
        blind = set(unread) | set(inexact)
        before, self._weights_not_exact = getattr(self, "_weights_not_exact", frozenset()), frozenset(blind)
        if not self._exact_weights or self._prev_weight is None:
            self._grad[:, 3].fill_(-1.0)
        else:
            compared = torch.isfinite(current) & torch.isfinite(self._prev_weight)
            same = (current == self._prev_weight).to(self._grad.dtype)
            self._grad[:, 3].copy_(torch.where(compared, same, torch.full_like(same, -1.0)))
            if blind or before:
                self._grad[:, 3].index_fill_(0, self._index(tuple(sorted(blind | before))), -1.0)
        if self._exact_weights:
            # Replaced, never written in place: a step end taken back goes back to the one before (`commit_cut`).
            self._prev_weight = current
        return not_read

    _updates_off_said = False

    def record_updates(self, optimizer: Any) -> None:
        """Read the size of the update `optimizer` has just applied to each of this model's
        parameters, for this step's record (`update_rms`). Needs `init(..., updates=True)`.

        Called automatically after every `optimizer.step()` with `auto_step`. Call it yourself
        after the step with `auto_step=False`. An optimizer that is not Adam or AdamW is not
        read, and the record says why once (`update_not_read`). It never raises: on a session made without
        `updates=True` it records nothing and says so once, in a warning that `python -W error` turns into a
        line on the `tensorquill` logger. With `auto_step=False`
        a step ended without this call says once that it should be made (`auto_step=False`); one whose calls
        were given only optimizers holding none of this model's parameters says that (`no optimizer`).

        Under a `GradScaler` given to `init`, the sizes of an optimizer the scaler skipped on a step
        are left out of that step's record, whether this is called before or after `scaler.update()`
        (the verdicts it took are kept as device scalars until `session.step()`). So are those of a step whose
        `session.step(skipped=)` was given the optimizer's own flag and it reads skipped. When `session.step()`
        comes before `scaler.update()`, they are taken off the step just ended while it is still in
        memory; a `flush()` or `close()` between the two hands it to the writer first, and its
        record keeps the sizes read.
        """
        if self._closed_call("record_updates()"):
            return
        if not self.updates:
            if not self._updates_off_said:
                self._updates_off_said = True
                _warn("TensorQuill is not recording update sizes: record_updates() was called on a session made "
                      "without updates=True (pass updates=True to tensorquill.init). Said once per session.",
                      stacklevel=3)
            return
        if self._updates_tracker.read_step(optimizer, self._update, self._next_step, manual=True):
            self._update_recorded = True
        held = self._updates_handed == "held" or self._update_recorded or self._updates_tracker.holds_any(optimizer)
        self._updates_handed = "held" if held else "unheld"
        self._step_account.take_reader_skipped(optimizer)

    def _unobserved_clip(self, norm_type, value):
        if self._clip_details is not None:
            self._clip_details.unobserved_parameters()
        if value or _clip_is_l2((), {"norm_type": _clip_order(norm_type)}) is False:
            return _ClipMarker(None)
        marker = _ClipMarker(self, self._clip_calls, unknown=_UNKNOWN_CLIP_PARAMETERS)
        if self._clip_details is not None:
            marker._observation = (self._clip_details, None, True, False, self._clip_details.compiled[0])
        else:
            self._clip_expiry = _ClipCall()
        return marker

    def clip_parameters(self) -> _ClipParameters:
        """Observe an iterable during the clipping function's own pass over its inputs.

        Call add(parameter) on the result for each parameter as it is consumed, then
        pass the collection to before_clip on this session and step. An empty
        collection cannot establish ownership. No parameter is retained. Detailed records keep
        at most 64 exact indices. Nested matching uses the first 65,536 model slots
        and at most 32 simultaneous open markers. A larger set or extra active
        marker can leave coverage incomplete.
        """
        return _ClipParameters(self)

    def before_clip(
        self, parameters: Any, *, norm_type: Any = 2.0, algorithm: str | None = None, limit: Any = None,
        source: str | None = None, source_version: str | None = None, unscale: str | None = None,
    ) -> _ClipMarker:
        """Observe your own clipping function without running it twice.

        Pass a list, a single tensor or a completed `clip_parameters()` collection. A one-shot
        iterator is left untouched, and the session warns once when it cannot inspect
        the input. Call `marker.record(norm)` with the return value on the same step.
        A watched L2 norm contributes once to `clip_grad_norm` when the parameters
        include a trainable parameter of this session. An opaque norm order is never
        converted again and can withhold the total. The torch watch still sees inner
        operations. Closed, stopped and excluded sessions make inert markers.

        With `clip_details=True` and automatic clipping enabled, pass `algorithm="norm"`,
        `"value"` or `"custom"` to record an eager attempt, its `limit` and a known
        `unscale` stage (`"before"`, `"after"` or `"not_scaled"`). Known adapters can
        supply `source` and a numeric `source_version`. Other names become custom.
        Finish the marker on the calling thread. An inner watched operation uses
        the same slot. A return alone supplies a norm only. Value clipping never
        contributes a norm. Compiled coverage can be incomplete.

        With an algorithm, `parameters=None` instead marks the current step and
        subsequent steps with the marker still open as having unknown coverage.
        This marker counts no call. Keep it until the boundary becomes observable
        again, then call `marker.record(None)`.
        """
        if self._not_a_step is not None or self._closed_call("before_clip()"):
            return _ClipMarker(None)
        value = type(algorithm) is str and algorithm == "value"
        compiled = torch.compiler.is_compiling()
        if parameters is None and algorithm is not None:
            if self._clip_watched and self._clip_details is not None:
                if compiled:
                    self._clip_compiled = True
                    return _ClipMarker(None)
                details = self._clip_details
                details.unobserved_parameters()
                if details.unavailable is None:
                    details.unavailable = weakref.WeakSet()
                marker = _ClipMarker(None)
                marker._unavailable = details.unavailable
                details.unavailable.add(marker)
                return marker
            return _ClipMarker(None)
        details = self._clip_details
        streamed = type(parameters) is _ClipParameters
        iterator = None
        if streamed:
            if parameters.owner() is not self or parameters.step != self._step_ends or not self._clip_watched:
                return _ClipMarker(None)
            if not parameters.seen or parameters.incomplete:
                return self._unobserved_clip(norm_type, value)
        elif not isinstance(parameters, torch.Tensor):
            try:
                iterator = iter(parameters)
                unread = ("an iterator, which would be used up before the clipping function reads it"
                          if iterator is parameters else None)
            except Exception as error:
                if _from_signal_handler(error):
                    raise
                unread = "which cannot be read as a list of parameters"
            if unread is not None:
                if not self._clip_unreadable_said:
                    self._clip_unreadable_said = True
                    _warn(
                        f"TensorQuill's before_clip() was given a {type(parameters).__name__}, {unread}, so it was "
                        "not read and this marker records no clip_grad_norm (pass a list, such as "
                        "list(model.parameters()), or one tensor). A clip made through "
                        "torch.nn.utils.clip_grad_norm_ is still recorded. Said once per session."
                    )
                if algorithm is not None and self._clip_watched and self._clip_details is not None:
                    return self._unobserved_clip(norm_type, value)
                return _ClipMarker(None)
        if self._clip_watched:
            l2 = _clip_is_l2((), {"norm_type": _clip_order(norm_type)})
            observe = (not compiled and self._numerical_context is not None and l2 is True
                       and type(algorithm) is str and algorithm == "norm")
            if algorithm is not None and details is not None and not compiled:
                try:
                    group = parameters if streamed else self.clip_parameters()
                    if not streamed:
                        if iterator is None:
                            group.add(parameters)
                        else:
                            while True:
                                try:
                                    parameter = next(iterator)
                                except StopIteration:
                                    break
                                group.add(parameter)
                    if details is not self._clip_details or self.closed:
                        return _ClipMarker(None)
                    if group.incomplete or group.outside:
                        return self._unobserved_clip(norm_type, value)
                    if not group.matches:
                        return _ClipMarker(None)
                    marker = _ClipMarker(self, self._clip_calls,
                                         unknown=_UNKNOWN_CLIP_ORDER if not value and l2 is None else None)
                    marker._members = group.members
                    marker._covers = (bool(group.members)
                                      and group.members.bit_count() == len(self._param_index) == group.count)
                    if observe and marker._covers:
                        marker._complete = _health.full_clip(self, self._params)
                    marker._unindexed = group.unindexed.copy()
                    marker._thread = threading.current_thread()
                    if details.register(marker, group, algorithm, limit, norm_type, source, source_version,
                                        unscale, l2=l2, value=value):
                        return marker
                    return self._unobserved_clip(norm_type, value)
                except Exception as error:
                    if _from_signal_handler(error):
                        raise
                    if details is self._clip_details:
                        return self._unobserved_clip(norm_type, value)
                    return _ClipMarker(None)
            if compiled and algorithm is not None and self._clip_details is not None and _clips_session(self, parameters):
                self._clip_compiled = True
            if not value and l2 is not False and _clips_session(self, parameters):
                self._clip_expiry = _ClipCall()
                marker = _ClipMarker(self, self._clip_calls, unknown=_UNKNOWN_CLIP_ORDER if l2 is None else None)
                if observe:
                    if streamed:
                        marker._complete = (not parameters.outside and parameters.members.bit_count()
                                            == len(self._param_index) == parameters.count
                                            and _health.full_clip(self, self._params))
                    else:
                        marker._complete = _health.full_clip(self, parameters)
                return marker
        return _ClipMarker(None)

    def record_grad_norm(self, norm: torch.Tensor | float, *, whole: bool = False) -> None:
        """Record the total gradient norm (L2, before clipping) computed this step.

        The watch records the value `torch.nn.utils.clip_grad_norm_` returns automatically.
        Call this method with a norm computed elsewhere, such as the `grad_norm` that
        Megatron's `optimizer.step()` returns. If all parameters at init were plain tensors
        on one MPS or CUDA device, a manually supplied real CPU scalar can contribute without
        a device transfer. Other device mismatches, including those from watched clipping,
        withhold the step total. A tensor that holds no values to read, judged from its
        device and layout alone (on `meta`, nested, sparse),
        is not read and never raises: the step it was given in has no `clip_grad_norm`, and the
        session says why once.

        `whole=True` says the norm was already reduced across the job's ranks (OLMo-core's total is), so it is
        the job's value, the same on every rank, and not this rank's slice of a sharded model: the step's record
        then carries `clip_grad_norm_whole: true`, when every call of the step said so, and the readers call it
        the job's. A call inside a compiled region never marks it. Nothing is reduced here.

        A DTensor placed `Replicate` has the same value on every rank of its mesh, so on a mesh of every rank of the job
        it is the job's and is marked as with `whole=True`: what `clip_grad_norm_` returns under FSDP2 (read with
        PyTorch 2.11 and 2.15). On a smaller mesh (one pipeline stage's, a slice of a larger mesh) it is that mesh's
        total and is recorded without the mark. One with a `Partial` placement holds only this rank's addend of the
        norm and is not recorded; the session says why once.
        """
        if torch.compiler.is_compiling():
            self._clip_compiled = True
        elif self._clip_details is not None and self._not_a_step is None and not self._closed_call("record_grad_norm()"):
            details = self._clip_details
            try:
                details.manual(norm, whole)
            except Exception as error:
                if _from_signal_handler(error):
                    raise
                details.unobserved()
            if details is not self._clip_details:
                return
        self._record_grad_norm(norm, whole=whole)

    def _refuse_clip(self, step: int | None, reason: str) -> None:
        if step is None or (step == self._step_ends and not self._closed_call("record_grad_norm()")):
            self._clip_calls = _ClipCall()
            self._clip_unread = reason

    @torch.no_grad()
    def _record_grad_norm(self, norm: torch.Tensor | float, *, whole: bool, watched: bool = False,
                          complete: bool = False) -> None:
        if self._closed_call("record_grad_norm()"):
            return
        compiled = torch.compiler.is_compiling()
        step = None if compiled else self._step_ends
        if isinstance(norm, torch.Tensor):
            value = norm.detach()
            if type(value) is not torch.Tensor:
                if _DTensor is not None and isinstance(value, _DTensor):
                    if any(p.is_partial() for p in value.placements):
                        self._refuse_clip(step, "it is a DTensor with a Partial placement, which holds only this rank's"
                                          " addend of the norm, not the total (record_grad_norm(norm.full_tensor(),"
                                          " whole=True) records the total)")
                        return
                    whole = whole or (all(p.is_replicate() for p in value.placements)
                                      and _mesh_is_the_jobs(value.device_mesh))
                value = unwrap_local(value)
            unread = _value_unread(value)
            if unread is not None:
                self._refuse_clip(step, unread)
                return
            if value.numel() != 1:
                return
            if value.device != self._clip.device and not (
                not watched and self._clip_host_norms and type(norm) is torch.Tensor
                and value.device.type == "cpu" and not value.is_complex() and not value.is_quantized
            ):
                self._refuse_clip(step, "the norm and capture buffer are on different devices")
                return
            if not compiled and hasattr(torch.Tensor, "has_names") and value.has_names():
                value = value.rename(None)
            value = value.reshape(())
        else:
            value = float(norm)
        if compiled:
            _add_square(self._clip, value)
            self._clip_recorded = True
            self._clip_calls = _ClipCall()
            self._clip_whole = False
        elif step == self._step_ends:
            target = self._clip
            self._clip_writers += 1
            try:
                _add_square(target, value)
                if target is not self._clip:
                    return
                self._clip_recorded = True
                self._clip_whole = bool(whole) and self._clip_whole is not False
                self._clip_calls_most += 1
                self._clip_calls = self._clip_calls_most
                self._clip_step_calls += 1
                if self._numerical_context is not None and (
                        complete or not watched and whole is True and _health.full_clip(self, self._params)):
                    self._numerical_clip = step
            finally:
                if target is self._clip:
                    self._clip_writers -= 1

    def _numerical_gradients(self, ticks: int) -> tuple[bool, bool]:
        """Bind coverage to this commit before the clipping counters are cleared."""
        pre = (self._numerical_clip == ticks and self._clip_step_calls == 1 and self._clip_recorded
               and not self._clip_compiled and self._clip_unread is None)
        return pre, self._read_all and self._numerical_refusal != ticks

    def _cut_clip_sum(self) -> None:
        """Retire an incomplete sum if an eager write is still running at the step boundary."""
        if self._clip_writers:
            self._clip = torch.zeros_like(self._clip)
            self._clip_writers = 0
            self._clip_recorded = False

    def record_measurement(self, name: str, measurement: dict[str, Any], *, step: int | None = None) -> None:
        """Report an observed value outside compiled code using plain Python data.

        Supply kind and value, optionally source (default plain), version (1), units, cadence,
        entity, numeric dimensions and metadata, population and reduction. Keep names and
        labels short (64 characters) and public. Never include private IDs or text.

        With an explicit step, a scalar gets its own sequenced row. Otherwise the last
        training step released at the next flush carries the observation. No step means
        no attachment. Keep observation times in the sample, event or paired span.
        Calls retain list order (up to 32). A vector or matrix requires shape, distinct
        axes, dtype, population, flat values and a boolean mask (None for masked values).
        Distributions carry edges, counts, underflow, overflow, finite, nan, posinf and neginf.

        Use read_measurements from tensorquill.measurements to check for omissions.
        All added observations share 64 KiB per row, with up to 4096 values per array
        and 128 histogram bins. The pending and queued inputs share a 512 KiB budget.
        """
        if _is_dynamo_compiling() or self._closed or self._stopped:
            return
        try:
            if self._measurements is None:
                self.__dict__.setdefault("_measurements", _MeasurementBuffer())
            self._measurements.add(name, measurement, step, self, _from_signal_handler)
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise

    def record_evaluation(
        self, score: dict[str, Any], *, step: int, checkpoint: dict[str, int] | None = None,
        baseline: dict[str, int] | None = None,
    ) -> str | None:
        """Queue one saved score outside compiled code without advancing training.

        Prepare the score with tensorquill.evaluation.score or a summary reader.
        A pending offer is confirmed by its sequenced record. Supply checkpoint
        and baseline references to completed saves in this run for comparison.
        """
        if _is_dynamo_compiling():
            return None
        if self._closed:
            return "closed"
        if self._stopped:
            return "capture_failed"
        try:
            from .evaluation import envelope

            value = envelope(score, step=step, checkpoint=checkpoint, baseline=baseline)
            if self._measurements is None:
                self.__dict__.setdefault("_measurements", _MeasurementBuffer())
            return self._measurements.add_evaluation(value, step, self)
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            return "invalid" if isinstance(error, ValueError) else "capture_failed"

    def record_clip_call(
        self, norm: Any = None, *, algorithm: str = "custom", outcome: str = "completed",
        limit: float | None = None, norm_type: float | None = None, gradients: str | None = None,
        scope: str | None = None, unscale: str | None = None, optimizer: int | None = None,
        group: int | None = None, coefficient: Any = None, changed: Any = None, comparison: str | None = None,
    ) -> None:
        """With clip_details=True, report one eager clipping call without adding to clip_grad_norm.

        For example, after clipping an optimizer group with torch, pass its returned norm tensor to
        session.record_clip_call(norm, optimizer=0, group=1, unscale="after"). Only that same live tensor
        from the most recent watched call annotates it. Otherwise this adds a separate call. Use nonnegative
        integer slots for optimizer and group. Omit unknown facts.

        Algorithm is norm, value or custom. Outcome is attempted, failed, completed or norm_only.
        Supply the pre-clip norm, limit, norm_type, gradients (present or none), scope (rank or whole)
        and unscale stage (before, after or not_scaled) when known. Report a coefficient only when directly
        observed. Report changed only after comparing the stored gradients (comparison="all" or "sample").
        Scalar tensors are copied on device. Neither invocation nor the coefficient proves a stored change.
        """
        if torch.compiler.is_compiling():
            self._clip_compiled = True
        elif self._clip_details is not None and self._not_a_step is None and not self._closed_call("record_clip_call()"):
            details = self._clip_details
            try:
                details.explicit(norm, algorithm, outcome, limit, norm_type, gradients, scope,
                                 unscale, optimizer, group, coefficient, changed, comparison)
            except Exception as error:
                if _from_signal_handler(error):
                    raise
                details.unobserved()

    def log(self, values: Mapping[str, Any] | None = None, *, step: Any = None, whole: bool = False,
            **named: Any) -> None:
        """Record scalars such as the loss for the step in progress, without a GPU sync.

        `session.log({"train/loss": loss})` or `session.log(loss=loss)`. Values are
        Python numbers or one-element tensors. A tensor that holds no values to read, judged from
        its device and layout alone (on `meta`, nested, sparse), raises `ValueError` before anything
        is recorded, as does an integer of more than 4300 digits, which no JSON reader takes. A tensor is copied on its device and moved
        to the CPU with the rest of the step data every `every` steps, so logging a CUDA
        loss does not stall training. Call it before `optimizer.step()`: with automatic
        step counting, the step ends there, and a value logged afterwards belongs to the
        next step. A name logged twice in one step keeps the last value. Images, tables
        and other non-scalar values raise `TypeError`, as does a Python complex number; pass the tracker the same
        values it already logs, not a replacement for it. A one-element complex tensor does not raise: a record
        holds real numbers, so it is left out, said in a warning that names it, and the other values of the call
        are recorded (log its real and imaginary parts, or its magnitude, as values of their own). The same holds
        in `log_after_step` and `record_step`.

        Under `session.phase("eval")` (or `set_phase("eval")`, which the Lightning and Hugging
        Face callbacks set) a value is recorded on the newest step, the one the evaluation
        followed, while that step is still in memory: it is the ring's last row, or the step
        kept back when the ring last filled, until the next step ends, a `flush()` or `close()`.
        A value still pending at `close()` goes there too, unless that step already holds its
        name. With no step in memory (before the first step, or after `flush()` with no step
        since) it is left out, said once per session in a warning that shows the call below
        (`_no_step_for`). A record already written is never changed.

        `step=N` records the values at step `N` of their own: a scalar-only record (contract
        section 4.2), never a training step, whatever the phase and whether or not a step is in
        memory. `N` is an integer of 0 or more. `step=None` is the same as leaving `step=` out.
        A bool (`True`, `False`), a float (`1.0` too), a string or anything else that is not an
        integer raises `TypeError`, and a negative integer `ValueError`, before anything is
        recorded. A tensor value is copied on its device and read with the block that writes the
        record, so the call adds no sync. The record is written with the next block of step
        records, at an explicit `flush()` (also with no step in memory), or at `close()`; the
        writer thread writes it, as it writes step records. Records of one session are numbered
        `seq` 0, 1, 2... in the order of these calls, and a reader takes the highest `seq` where
        two meet at a step. A key `"step"` in the dictionary is an ordinary scalar.

        `whole=True` with `step=N` says the values are the job's, already reduced across ranks before
        they were logged and the same on every rank (a framework's reduced loss, say), not this rank's own:
        the record carries `"whole": true`. Leave it out for a value a rank computed alone. It marks a
        scalar-only record only, so `whole=True` without `step=` raises `ValueError`, and a `whole` that is
        not a bool raises `TypeError` (a scalar named `"whole"` goes in the dictionary), before anything
        is recorded.

        The record is made eagerly. Inside a function compiled with `torch.compile(fullgraph=True)`,
        `step=N` therefore raises Dynamo's `torch._dynamo.exc.Unsupported` before anything is
        recorded. Call it outside the compiled function, which is where a value logged outside a
        step belongs, or compile without `fullgraph`: the call is then one graph break, compiled
        once. A call without `step=` (or with `step=None`) is traced as before.
        """
        if self._closed_call("log()"):
            return
        if type(whole) is not bool:
            raise TypeError(f"whole= takes True or False, got {type(whole).__name__}; a scalar named whole goes in the "
                            "dictionary")
        if step is not None:
            self._log_at(step, dict(values or {}, **named), whole)
            return
        if whole:
            raise ValueError("whole=True marks the values of a scalar-only record as the job's; give their step with step=")
        converted = self._scalar_values(dict(values or {}, **named))
        if _is_dynamo_compiling():
            if self._evaluating.on:
                self._log_late(converted)
            else:
                self._pending_scalars.update(converted)
            return
        self._write_scalars(converted, values.take if type(values) is _MirrorCall else None)

    def log_after_step(self, values: Mapping[str, Any], *, add: bool = False) -> None:
        """Report scalars for the step just completed, in any phase, without a device read.

        Replace matching names, or add to them with `add=True`, while the newest step is
        buffered. After a flush, record the supplied values alone at that step as one
        scalar-only record. Before the first step use `start_step`. Invalid reports are
        left out together. Call outside compiled code, before ending another step.
        """
        if self._closed_call("log_after_step()"):
            return
        try:
            if type(add) is not bool or any(not isinstance(name, str) for name in values):
                raise TypeError
            converted = self._scalar_values(values)
            if not converted:
                return
            before = None
            update = converted
            for attempt in range(101):
                self._take_traced_late()
                locked = None
                try:
                    locked = self._take_for_newest()
                    if self._closed_call("log_after_step()"):
                        return
                    count, number, size = self._completed_scalar_target()
                    if before is None:
                        committed, step = count, number
                    # A handler on the thread doing a handoff cannot wait for its own copy.
                    if not size or committed != count or self._freezers:
                        self._append_scalar_record(step, converted)
                        return
                    row = self._ring_scalars[size - 1]
                    if not add or (before is not None and all(row.get(k) is before.get(k) for k in converted)):
                        self._ring_scalars[size - 1] = {**row, **update}
                        self._mark_held("scalars")
                        return
                    if attempt == 100:
                        break
                    before = row
                finally:
                    if locked:
                        self._give()
                # Device arithmetic stays outside the lock. Retry if another log changed a summand.
                update = converted.copy()
                for name, value in converted.items():
                    if name in before:
                        prior = before[name]
                        # A committed loss can still be FP32. Match the precision of session.log.
                        if (isinstance(prior, torch.Tensor) and prior.dtype == torch.float32
                                and prior.device.type != "mps"):
                            prior = prior.double()
                        update[name] = prior + value
                if any(type(total) is int and abs(total) >= _TOO_MANY_DIGITS for total in update.values()):
                    break
        except Exception:  # noqa: BLE001  a failed report must not stop training
            pass
        _warn("TensorQuill could not record the values passed to log_after_step().", stacklevel=2)

    def _completed_scalar_target(self) -> tuple[int, int, int]:
        """Committed count, scalar step number and buffered row count under the scalars lock.

        Until a step end clears commit_cut, a deferred close can still take its row back.
        Use the counts and number from before that step, even if it has advanced _next_step.
        """
        number = self._suggested_step()
        cut = self._step_account.commit_cut
        if cut is not None:
            rows, _, committed, _, _, previous, _ = cut
            return committed, previous, rows
        return self._steps_committed, number, len(self._ring_scalars)

    @torch.compiler.disable
    def _log_at(self, step: Any, values: Mapping[str, Any], whole: bool = False) -> None:
        """`log(values, step=step, whole=whole)`: one scalar-only record, reserving `seq` and `ts` after
        every check. A call with no values writes nothing and takes no `seq`. When concurrent structured
        reports reach the writer first, it advances any overtaken sequence before writing.

        Always run eagerly: inside a compiled function it is one graph break, and neither the step, nor
        `seq`, nor the pending list is a guard, so a new step on every call compiles nothing again
        (without it each call recompiled, until Dynamo's limit). Under `fullgraph=True` it cannot be
        traced, a stated limit: Dynamo raises its `Unsupported` there, before anything is recorded."""
        step = _explicit_step(step)
        converted = self._scalar_values(values)
        if not converted:
            return
        locked = None
        try:
            locked = self._take()
            self._append_scalar_record(step, converted, whole)
        finally:
            if locked:
                self._give()

    def _append_scalar_record(self, step: int, converted: dict[str, Any], whole: bool = False) -> None:
        """Append one checked scalar-only record under the scalars lock."""
        row = self._scalar_record(step, converted, whole)
        (self._scalar_records if self._measurements is None else self._measurements.pending).append(row)

    def _scalar_record(self, step: int, converted: dict[str, Any], whole: bool = False) -> dict[str, Any]:
        return {
            "schema_version": SCALARS_SCHEMA_VERSION,
            "record": "scalars",
            "run_id": self.run.run_id,
            "rank": self.run.rank,
            "attempt": self.attempt,
            "step": step,
            "seq": next(self._scalar_seq),
            "ts": time.time(),
            "scalars": converted,
            **({"whole": True} if whole else {}),
        }

    @staticmethod
    def _scalar_values(items: Mapping[Any, Any]) -> dict[str, Any]:
        """`log`'s checks and copies: Python numbers as `int` or `float`, a one-element tensor copied
        on its own device (never read). Raises before anything is recorded. A one-element complex tensor is left
        out, judged from its dtype and said in a warning that names it (`_say_complex_left_out`, which never raises),
        and the values beside it are returned: the copy to a real dtype kept its real part alone, behind a PyTorch
        warning that `python -W error` raised out of `log`. A caller writes nothing for an empty result."""
        out: dict[str, Any] = {}
        for name, value in items.items():
            if not isinstance(name, str) or not name:
                raise TypeError(f"scalar names must be non-empty strings, got {name!r}")
            if isinstance(value, torch.Tensor):
                tensor = value.detach()
                if type(tensor) is not torch.Tensor:
                    tensor = unwrap_local(tensor)
                unread = _value_unread(tensor)
                if unread is not None:
                    raise ValueError(f"{name}: {unread}")
                if tensor.numel() != 1:
                    raise ValueError(f"{name}: expected one value, got shape {tuple(tensor.shape)}")
                if tensor.is_complex():
                    _say_complex_left_out(name, tensor.dtype)
                    continue
                dtype = torch.float32 if tensor.device.type == "mps" else torch.float64
                out[name] = tensor.reshape(()).to(dtype, copy=True)
            elif isinstance(value, numbers.Integral):
                number = int(value)
                if (not _is_dynamo_compiling() and number.bit_length() > _MOST_INT_BITS
                        and abs(number) >= _TOO_MANY_DIGITS):
                    raise ValueError(
                        f"{name}: an integer of more than 4300 digits, which a record cannot hold (Python reads no "
                        "longer integer from JSON); a float that large is not finite either"
                    )
                out[name] = number
            elif isinstance(value, numbers.Real):
                try:
                    out[name] = float(value)
                except OverflowError:
                    raise ValueError(
                        f"{name}: a {type(value).__name__} too large for a float (past about 1.8e308), which a "
                        "record cannot hold; an integer that large is kept exactly when logged as an int"
                    ) from None
            else:
                raise TypeError(f"{name}: expected a number or one-element tensor, got {type(value).__name__}")
        return out

    def _newest_scalars(self) -> dict[str, Any] | None:
        """The scalars of the newest step still in memory (the ring's last row, or the step kept back
        when the ring filled, which is then its only row), or None when no step is. A flush on the training
        thread empties the ring's lists and refills them one by one: read from another thread in between, an
        empty `_ring_scalars` beside a step reads as no step, not an IndexError."""
        rows = self._ring_scalars
        return rows[-1] if self._steps and rows else None

    def _new_scalars_locks(self) -> None:
        """The scalars lock and what goes with it, made at `init` and again in a forked child (`_renew_scalars_locks`):
        `_scalars_lock`; and the
        hand-over's marks (`_freezers`, each thread handing the ring over with its count), under a lock of their own
        that only `_freeze_scalars`, `_thaw_scalars`, `_handed_over_elsewhere` and `_wait_thawed` take, with its
        condition (`_thawed`)."""
        self._scalars_lock = threading.RLock()
        self._freeze_lock = threading.RLock()
        self._thawed = threading.Condition(self._freeze_lock)
        self._freezers: dict[int, int] = {}

    def _take(self) -> bool:
        """Take the scalars lock; whether it was taken. Waits at most `SCALARS_LOCK_SECONDS`; past that, this one write
        is made without the lock (said once per session) and the next take tries again: nothing is latched.

        A lock left taken can only belong to the thread signal handlers run on (an exception raised into it between
        the lock's taking and its section's note of it, or in the section's `finally` before the lock is given back, as
        W&B's run-stop checker raises KeyboardInterrupt in the main thread). A thread that finds the lock its own
        while none of its frames is inside a locked section holding it (`_section_holds`) gives it back first: a lock
        left taken is healed at its owner's next locked section, the next step's end at the latest. The frames are
        looked at, and nothing is counted: a count kept by each section (`n += 1` in its `try`, `n -= 1` in its
        `finally`) can be cut between two bytecodes by an exception raised into the thread on Python 3.10 and 3.11,
        which check for one there, and is then wrong for the rest of the session (CI's Python 3.10 cell, Dec 5, 2026:
        a lock left taken for good at the 41st of 60 interrupts). Never raises."""
        lock = self._scalars_lock
        try:
            if lock._is_owned() and not self._section_holds():
                while lock._is_owned():
                    lock.release()
        except Exception:  # noqa: BLE001  a lock that is not an RLock (a test's stand-in)
            pass
        if self._hold_scalars():
            return True
        if not self._lock_slow_said:
            self._lock_slow_said = True
            _warn("TensorQuill's scalars lock was not free within "
                  f"{SCALARS_LOCK_SECONDS:g} s (another thread held it: a process stopped and resumed, a long pause): "
                  "this value was written without it, so a mirrored value written at the same moment could have "
                  "replaced an explicit one. Later writes take the lock again. Said once per session.", stacklevel=4)
        return False

    def _section_holds(self) -> bool:
        """Whether a frame of this thread, other than the section now taking the lock, is inside one of this session's
        locked sections and holds the lock or may: each section keeps its take in a local named `locked`, None from
        its start until its take is stored (it may have the lock already) and True from then to its return. The
        innermost frame whose `locked` is None is the section making this take and is passed over. A section an
        exception was raised out of has no frame left, so a lock it left taken is not held by any. Read only when the lock is
        found this thread's own at a take (a signal handler's take inside a section, or a lock left taken): never in
        200 plain steps with a log each and an "eval" log every tenth (counted on an Apple M1 Pro, Dec 5, 2026). It
        rests on every taker of the lock being a function of this module that keeps its take in `locked`
        that starts at None (`test_scalar_mirror_threads_r3.py` holds that). With `locked` starting at False, a
        handler that logged between a section's take and the storing of it gave the section's lock back, and the
        section wrote without it: an independent review counted that in about 0.3% of real signals with a logging
        handler (173 of 62,713 on Python 3.10, 142 of 63,142 on 3.12, 184 of 62,536 on 3.14) and in none of about
        91,500 on each with the None start (an Apple M1 Pro, Dec 5, 2026)."""
        frame = sys._getframe(2)
        taker = True
        while frame is not None:
            if frame.f_globals is globals():
                names = frame.f_locals
                if names.get("self") is self and "locked" in names:
                    held = names["locked"]
                    if held is None and taker:
                        taker = False
                    elif held is True or held is None:
                        return True
            frame = frame.f_back
        return False

    def _hold_scalars(self) -> bool:
        """`_take`'s taking of the lock itself: at once if free, else within `SCALARS_LOCK_SECONDS`. An exception
        raised into this thread right after it took the lock leaves it taken with no section holding it, which `_take`
        heals at this thread's next take."""
        lock = self._scalars_lock
        if lock.acquire(False) or lock.acquire(True, SCALARS_LOCK_SECONDS):
            return True
        return False

    def _give(self) -> None:
        """Give back a take of `_take`'s. A signal handler that ran on this thread between the take and its section's
        note of it may have healed the lock already (`_take`): there is then nothing to give back."""
        try:
            self._scalars_lock.release()
        except RuntimeError:
            pass

    def _take_for_newest(self) -> bool:
        """`_take`, for a write to the newest step's row: while another thread hands the ring over to the writer (it
        copies that row and then drops or replaces it), the lock is given back and the hand-over waited for
        (`_wait_thawed`), then taken again; so the write lands on the row the hand-over leaves, or finds no step in
        memory and is said left out, never on a row already copied. A hand-over cannot start while the lock is held
        (`_freeze_scalars` takes it)."""
        locked = self._take()
        while locked and self._handed_over_elsewhere():
            self._give()
            locked = False
            self._wait_thawed()
            locked = self._take()
        return locked

    def _handed_over_elsewhere(self) -> bool:
        me = threading.get_ident()
        with self._freeze_lock:
            return any(thread != me for thread in self._freezers)

    def _write_scalars(self, values: dict[str, Any], take: Callable[..., dict[str, Any]] | None = None) -> None:
        """`log`'s write, made eagerly: `values` (already checked and copied, `_scalar_values`) go on the step in
        progress, or under the "eval" phase on the newest step in memory, after what a compiled function logged late
        (`_late_traced`). `take` is the scalar mirror's rule (`_MirrorCall`, `mirror._take`): given the mirror's
        marks, where the values go and that row, it returns the values the mirror may write there; with it, a value
        left out is said to be the mirror's.

        One operation under the session's scalars lock (`_take`): where the values go, the mirror's choice, and the
        write. So for any order of one `session.log` and one mirrored log of a key on one step, on any two threads,
        the step keeps the explicit value; a step's end (`_commit`) moves the row on and counts the step under the
        same lock, so a value lands on exactly one step. Nothing under the lock reads a tensor, does I/O, calls a
        tracker or warns: a value left out is said once it is given back (`_say_left_out`). The writer thread never
        takes it: the rows it writes are copies made on the training thread (`_scalars_to_cpu`, `_scalars_gather`).
        A write to the newest step's row waits while another thread hands the ring over (`_take_for_newest`)."""
        if not values:
            return
        said = None
        locked = None
        try:
            if self._evaluating.on:
                locked = self._take_for_newest()
                said = self._drain_traced_held() if self._late_traced else None
                where, row = ("newest", self._steps_committed), self._newest_scalars()
            else:
                locked = self._take()
                where, row = ("pending", self._steps_committed), self._pending_scalars
            if row is None:
                left_out = self._no_step_for(values, "log", mirrored=take is not None)
                said = said if said is not None else left_out
            else:
                if take is not None:
                    values = take(self._mirror_marks, where, row, values)
                if values:
                    if where[0] == "newest":
                        try:
                            self._ring_scalars[-1] = {**row, **values}
                        except IndexError:
                            said = said or self._no_step_for(values, "log", mirrored=take is not None)
                        else:
                            self._mark_held("scalars")
                    else:
                        row.update(values)
        finally:
            if locked:
                self._give()
        if said is not None:
            self._say_left_out(said)

    def _drain_traced_held(self) -> str | None:
        """Under the scalars lock: what a compiled function logged late (`_log_late`) goes on the newest step, a
        name logged again keeping the last value. Emptied in place, so the traced function's guard on it holds.
        Returns the warning to give for values left out for want of a step, or None."""
        traced = self._late_traced
        if not traced:
            return None
        values = dict(traced)
        traced.clear()
        row = self._newest_scalars()
        if row is None:
            return self._no_step_for(values, "log")
        try:
            self._ring_scalars[-1] = {**row, **values}
        except IndexError:
            return self._no_step_for(values, "log")
        self._mark_held("scalars")
        return None

    def _log_late(self, values: dict[str, Any]) -> None:
        """Values logged after the newest step ended (under the "eval" phase): on that step while it is
        in memory, a name logged again keeping the last value (`_write_scalars`)."""
        if not values:
            return
        if _is_dynamo_compiling():
            self._late_traced.update(values)
            return
        self._write_scalars(values)

    def _take_traced_late(self) -> None:
        """Put on the newest step what a compiled function logged late (`_log_late`), eagerly: at the
        next eager `log` under "eval", the mirror's next value, the next step's end, `flush()` and
        `close()`."""
        if not self._late_traced:
            return
        said = None
        locked = None
        try:
            locked = self._take_for_newest()
            said = self._drain_traced_held()
        finally:
            if locked:
                self._give()
        if said is not None:
            self._say_left_out(said)

    def _freeze_scalars(self, frozen: list[bool]) -> None:
        """Mark this thread as handing the ring over (`_hand_over`), so a write to the newest step's row from another
        thread waits until it is done (`_take_for_newest`). The scalars lock is taken first, so a write under way
        ends before the mark is made. `frozen[0]` is set before the mark is counted, so the caller's `finally` gives
        back any mark made, even when an exception raised into this thread cuts this short; giving back one never
        made changes nothing (`_thaw_scalars`). Never waits for another thread's hand-over."""
        locked = None
        try:
            locked = self._take()
            with self._freeze_lock:
                me = threading.get_ident()
                frozen[0] = True
                self._freezers[me] = self._freezers.get(me, 0) + 1
        finally:
            if locked:
                self._give()

    def _thaw_scalars(self) -> None:
        """`_freeze_scalars` undone, once; the threads waiting are woken when no hand-over is left."""
        with self._freeze_lock:
            me = threading.get_ident()
            count = self._freezers.get(me, 0) - 1
            if count > 0:
                self._freezers[me] = count
            else:
                self._freezers.pop(me, None)
            self._thawed.notify_all()

    def _wait_thawed(self) -> None:
        """With the scalars lock given up: wait while another thread hands the ring over, on the hand-over's own lock
        and condition (held by `_freeze_scalars` and `_thaw_scalars` for a dictionary operation each), so the wait
        and its taking back are bounded whatever becomes of the scalars lock. At most `SCALARS_FLUSH_SECONDS`; a
        hand-over still running then is taken as one whose mark was never given back (a thread that died in it, a
        device that hangs) and forgotten, so no later write waits for it."""
        me = threading.get_ident()
        ends = time.monotonic() + SCALARS_FLUSH_SECONDS
        with self._freeze_lock:
            while any(thread != me for thread in self._freezers):
                left = ends - time.monotonic()
                if left <= 0:
                    for thread in [thread for thread in self._freezers if thread != me]:
                        del self._freezers[thread]
                    return
                self._thawed.wait(left)

    def _say_left_out(self, message: str) -> None:
        """Give the warning `_no_step_for` made for a value left out, after the scalars lock is given back. It was
        marked said under the lock, so two threads never both give it; an exception raised into this thread
        before it was given (a signal handler's) marks it unsaid again, so the next value left out says it."""
        try:
            _warn(message, stacklevel=4)
        except BaseException:
            self._late_said = False
            raise

    def _ride_newest(self) -> None:
        """Before a flush that writes every step in memory (`flush()`, `close()`): saves still waiting for a row
        (`_place_deferred`), each of whose rows in memory already carries a save, go on the newest row under
        `more_saves`, oldest first, each with its own `after_step`; its `save` stays as it was. With no step in memory
        they wait."""
        if self._deferred_saves and self._steps:
            row = self._ring_checkpoint[-1] or {}
            row["more_saves"] = [*row.get("more_saves", []), *self._deferred_saves]
            self._ring_checkpoint[-1] = row
            self._deferred_saves = []

    def _leave_out_deferred(self) -> None:
        """At `close()`: saves still waiting for a row go on the newest step in memory (`_ride_newest`); with none in
        memory, no record is left to carry them, and they are left out and said once in a warning, as a load after the
        last step is that finds no row (`_attach_pending_load`)."""
        self._deferred_saves.extend(self._pending_checkpoint.pop("more_saves", []))
        pending = self._pending_checkpoint.pop("save", None)
        if pending is not None:
            self._deferred_saves.append(pending)
        self._ride_newest()
        if self._deferred_saves:
            steps = [save["after_step"] for save in self._deferred_saves]
            self._deferred_saves = []
            numbered = ", ".join(str(step) for step in steps if step is not None)
            when = f"after the last step (after steps {numbered})" if numbered else "before the first step"
            if numbered and None in steps:
                when = f"before the first step and after steps {numbered}"
            _warn(f"TensorQuill: checkpoint saves recorded {when} were left out of "
                  "the records: no step in memory to carry them", stacklevel=3)

    def _attach_pending_load(self) -> None:
        """At `close()`: a checkpoint load recorded after the last step, which no step follows (the Hugging Face
        `Trainer`'s `load_best_model_at_end` loads after the last step and before `on_train_end`), goes on the newest
        step in memory, as a save after it does, with `after_step` naming that step (lane H1, Dec 5, 2026; it was
        dropped). The snapshot it armed is not taken: no optimizer step follows. With no step in memory (none since
        the last flush), or a load already on that step, it is left out, as a save is with no step to carry it, and said
        once in a warning."""
        load = self._pending_checkpoint.get("load")
        if load is None:
            return
        row = (self._ring_checkpoint[-1] or {}) if self._steps and self._ring_checkpoint else None
        if row is None or "load" in row:
            del self._pending_checkpoint["load"]
            _warn("TensorQuill: a checkpoint load recorded after the last step was left out of the records: "
                  + ("no step in memory to carry it (none since the last flush)" if row is None else
                     "the last step already carries a load recorded before it"), stacklevel=3)
            return
        load["after_step"] = self._next_step - 1
        try:
            self._ring_checkpoint[-1] = {**row, "load": load}
        except IndexError:
            del self._pending_checkpoint["load"]
            _warn("TensorQuill: a checkpoint load recorded after the last step was left out of the records: "
                  "no step in memory to carry it (none since the last flush)", stacklevel=3)
            return
        del self._pending_checkpoint["load"]
        self._snapshot_due = False

    def _attach_pending(self) -> None:
        """At `close()`: what was logged since the last step ended goes on the newest step in memory,
        but for a name that step already holds (a loop that logs its loss after `optimizer.step()`
        has every loss one step late, and the last one pending: it does not replace the step's own).
        Under the scalars lock, as `log` writes."""
        said = None
        locked = None
        try:
            locked = self._take_for_newest()
            pending = self._pending_scalars
            if pending:
                row = self._newest_scalars()
                if row is None:
                    said = self._no_step_for(pending, "close")
                else:
                    added = {name: value for name, value in pending.items() if name not in row}
                    if added:
                        try:
                            self._ring_scalars[-1] = {**row, **added}
                        except IndexError:
                            said = self._no_step_for(pending, "close")
                        else:
                            self._mark_held("scalars")
                self._pending_scalars = {}
        finally:
            if locked:
                self._give()
        if said is not None:
            self._say_left_out(said)

    def _log_mirrored(self, values: _MirrorCall) -> None:
        """`log(values)` for values the mirror brought from a tracker's call (`mirror._log_into`). The call's type
        (`_MirrorCall`) is the mark: `log` runs the mirror's rule with its write under the scalars lock, and a
        value left out is said to be the mirror's, which cannot pass a step (section Q5, Q7). Through `self.log`
        itself, so what replaces `log` on the session sees the mirror's call too."""
        self.log(values)

    def _suggested_step(self) -> int:
        """The step a value with no step in memory is shown to be logged at (section Q5's table): the
        step training starts at (`start_step`, unless a step was committed), else the last step training
        finished. Host integers the session keeps, the ones `_record_manifest` uses: no device read."""
        return self._next_step if self._steps_committed == 0 else self._next_step - 1

    def _no_step_for(self, values: Mapping[str, Any], at: str, mirrored: bool = False) -> str | None:
        """A scalar with no step in memory to be recorded on, and no `step=`: left out, said once per
        session (`WAVE_AL_CONTRACT.md` section Q5, the owner's decision of Nov 24).

        A record already written is never changed, and the value is not put on a later step. The
        warning names the case and shows the explicit call that records it, `log({...}, step=N)`,
        which writes a scalar-only record, with `N` from `_suggested_step`. `at` is "log" for a value
        logged under "eval", "close" for one pending at `close()`. A value the mirror brought (its
        mark, `_MirrorCall`, passed here as `mirrored`; at "close", a pending value that is the very object
        the mirror stored, `_mirror_marks`) gets one more sentence: the mirror passes no step (Q7). The text
        is the case of the first value left out; later ones are left out silently. This is the one
        place that decides it. Called under the scalars lock: it returns the warning for the caller to give
        once the lock is given back (`_say_left_out`), or None when it was said already or is held.

        Inside `close()` the warning is held (`_close_said`) until the writer has ended, and given
        only if capture has not stopped by then (lane AR-5, the coordinator's rule): once capture
        has stopped for a cause, a value pending at `close()` is lost with the steps after the stop,
        and the stop's one warning is what the session says. Before, which was said depended on how
        far the writer thread had got when `close()` took the value as pending."""
        if self._late_said:
            return None
        names = sorted(values)
        shown = ", ".join(repr(n) for n in names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
        if self._steps_committed == 0:
            case = "it was logged before the first training step (a baseline evaluation)"
            which = "the step training starts at"
        elif at == "close":
            case = "it was still pending at close() after flush() with no training step since"
            which = "the last step training finished"
        else:
            case = "it was logged after flush() with no training step since (an evaluation after flush())"
            which = "the last step training finished"
        if not mirrored and at == "close":
            mine = self._mirror_marks.get(("pending", self._steps_committed)) or {}
            mirrored = any(name in mine and mine[name] is values[name] for name in names)
        mirror = (" It came from your tracker's log call through mirror_scalars, which cannot pass a step (the "
                  "tracker's own step is ignored): call session.log(..., step=...) yourself for it.") if mirrored else ""
        message = (
            f"TensorQuill left out the scalar{'s' if len(names) != 1 else ''} {shown}: {case}, when no step is in "
            "memory. To record it, log it with an explicit step, which writes a scalar-only record: "
            f"session.log({{{names[0]!r}: value}}, step={self._suggested_step()}), {which}.{mirror} Said once per "
            "session."
        )
        if self._close_said is not None:
            self._close_said.append(message)
            self._late_said = True
            return None
        self._late_said = True
        return message

    def data(
        self,
        indices: Any = None,
        *,
        epoch: int | None = None,
        sampler_epoch: int | None = None,
        shuffle: bool | None = None,
        data_rank: int | None = None,
        shard: Any = None,
        offset: int | None = None,
        batch: Any = None,
        input_tokens: int | None = None,
        pad_tokens: int | None = None,
        loss_tokens: int | None = None,
        shift_labels: bool = True,
        ignore_index: int = -100,
        pad_token_id: int | None = None,
        batch_ref: bool | Mapping[str, Any] = False,
        batch_index: int | None = None,
        dataset_revision: str | None = None,
        dataset_name: str | None = None,
        dataset: Mapping[str, str] | None = None,
        token_stats: Mapping[str, Any] | None = None,
        reply_endings: Any = None,
        reply_counts: Mapping[str, Any] | None = None,
        packed: Mapping[str, Any] | None = None,
        batch_units: Mapping[str, Any] | None = None,
    ) -> None:
        """Note one batch drawn for the step in progress: its sample indices (or ids), which
        are hashed (and stored as a bounded retrievable reference only when `batch_ref=True`),
        where the data stands, and optional token and loss-mask counts.

        `epoch` is the pass over the data; `sampler_epoch` the sampler's own epoch (what
        `DistributedSampler.set_epoch` set); `shuffle` whether the order is meant to change
        from pass to pass (None: unknown); `data_rank` which share of the data this process
        reads (a `DistributedSampler`'s rank; ranks that are meant to read the same data, such
        as a tensor-parallel group, give the same value); `shard` and `offset` where a
        streaming dataset stands. Pass `batch=` (a dict with `input_ids`/`labels`/`loss_mask`)
        or explicit `input_tokens=`/`pad_tokens=`/`loss_tokens=` to record per-microbatch token
        and loss-mask counts; `shift_labels` follows Hugging Face's causal-LM shift convention
        when `labels` is supplied without `shift_labels` or `loss_mask`. Call once per batch,
        micro-batches included. `session.watch_loader(loader)` calls it for you, and a loop that
        fetches batches ahead calls it through `session.loader_pass(loader)`.

        For packed causal rows, pass `packed={"position_policy": "reset", "lengths": [[3, 2]]}`
        or choose continuous positions. Keep independent lengths or declared independent offsets
        for every row. The packed checks store counts only and never infer attention isolation.

        `batch_units=` says what this microbatch holds, for a session with `init(batch_plan=...)`: `{"rows": 4,
        "examples": 11, "pass_end": True}`, each key optional. `rows` are its physical rows, read from the shape of a
        two-dimensional `input_ids` in `batch` when not given; `examples` are the original examples in them, which are
        never inferred; `pass_end` says it is the last microbatch of its pass over the data, without which a short last
        group is not known to be legitimate. A value that cannot be read is said once and leaves its unit unknown.
        Counted in phase `train` alone, and ignored without a plan.

        `reply_endings=` (a `tensorquill.reply_endings.ReplyEndings`, opt-in) also counts, in `batch`, each assistant
        reply's ending by whether its terminator is a loss target (row 29, `reply_terminator_masked`), kept on the
        device until the flush; `reply_counts=` is such a count made already (`reply_endings.reply_endings_for`).
        """
        if self._closed_call("data()"):
            return
        if self._data_step is None:
            self._data_step = DataStep()
        stats = token_stats
        count_failed = False
        if stats is None:
            if input_tokens is not None or pad_tokens is not None or loss_tokens is not None:
                stats = explicit_token_stats(
                    input_tokens=input_tokens,
                    pad_tokens=pad_tokens,
                    loss_tokens=loss_tokens,
                    defer_device=True,
                )
            elif batch is not None:
                try:
                    stats = batch_token_stats(
                        batch,
                        shift_labels=shift_labels,
                        ignore_index=ignore_index,
                        pad_token_id=pad_token_id,
                        defer_device=True,
                    )
                except Exception as error:
                    if _from_signal_handler(error):
                        raise
                    count_failed = True
                    _warn("TensorQuill could not read token counts for this batch.")
        ref: Mapping[str, Any] | None = None
        try:
            # The hash, the plan's count and the reference share one read: an iterator gives its items once, and so may
            # a subclass of list or tuple. `list(indices)` would also ask for a length, which may raise.
            if (
                (self._batch_plan is not None or batch_ref is not False)
                and type(indices) not in (list, tuple)
                and isinstance(indices, Iterable)
                and not isinstance(indices, (str, bytes, bytearray, memoryview, torch.Tensor))
            ):
                # On Python 3.13 a comprehension asks an iterator for __iter__ twice.
                items = []
                for index in indices:
                    items.append(index)
                indices = items
            identity = _identity(indices)
        except Exception as error:  # noqa: BLE001 - an object's own iteration may raise anything
            if _from_signal_handler(error):
                raise
            indices, identity = None, (None, False)
            # Called through a loader pass, with a plan or without, the loop that noted the batch is one frame up.
            caller = sys._getframe().f_back
            _warn("TensorQuill could not read this batch's sample indices.",
                  stacklevel=3 if caller is not None and caller.f_code is LoaderPass.data.__code__ else 2)
        try:
            if isinstance(batch_ref, Mapping):  # asked first: a mapping's own truth may raise
                candidate = dict(batch_ref)
                _clean_dataset_reference(candidate, self._dataset_readers)
                ref = candidate
            elif batch_ref:
                ref = batch_reference(indices, batch_index=batch_index, shard=shard, offset=offset)
        except Exception as error:  # noqa: BLE001 - the hash and the counts stand without it
            if _from_signal_handler(error):
                raise
            _warn("TensorQuill could not read this batch's reference.")
        ds = _dataset_mapping(dataset, self._dataset_readers) if isinstance(dataset, Mapping) else (
            dataset_info(None, revision=dataset_revision, name=dataset_name, session=self)
            if (dataset_revision is not None or dataset_name is not None)
            else None
        )
        reply = reply_counts
        if reply is None and reply_endings is not None:
            reply = reply_endings_for(batch, reply_endings, pad_token_id=pad_token_id)
        observation = None
        if self._phase == "train" and packed is not None and not self._stopped:
            from ._packed import measure

            observation = measure(
                batch, packed, shift_labels, ignore_index, self._data_step.batches,
                self._data_step.trained, self.device if self.pinned_flush else None, _from_signal_handler,
            )
        self._data_step.add(
            indices,
            data_fields(epoch=epoch, sampler_epoch=sampler_epoch, shuffle=shuffle, data_rank=data_rank,
                        shard=shard, offset=offset),
            token_stats=stats,
            batch_ref=ref,
            dataset=ds,
            world_size=_world_size() if stats is not None else None,
            reply=reply,
            identity=identity,
        )
        if count_failed:
            self._data_step.fields["coverage_complete"] = False
        if self._phase == "train":
            if observation is not None:
                self._data_step.packed.append(observation)
            self._data_step.trained += 1
            if self._batch_plan is not None:
                self._note_units(batch_units, indices, batch, epoch)

    def _note_units(self, units: Any, indices: Any, batch: Any, epoch: Any) -> None:
        """Count one training microbatch against the batch plan. Never raises into training."""
        plan = self._batch_plan
        show, shown = getattr(plan.noting, "shown", None), None
        try:
            if show is not None:
                shown = show(indices)
            note, wrong = noted(units, indices=indices, batch=batch, epoch=epoch, shown=shown)
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            note = BatchNote(None if shown is None else shown.pass_key)
            wrong = f"batch_units could not be read ({type(error).__name__})"
        add_note(self._data_step.groups, note)
        plan.drawn(note.pass_key)
        if wrong is not None and not plan.warned:
            plan.warned = True
            _warn(f"TensorQuill: {wrong}. That unit of the microbatch is recorded as unknown; this is said once.",
                  stacklevel=3 if show is None else 4)

    def watch_loader(
        self,
        loader: Any,
        *,
        ids: Callable[[Any], Any] | None = None,
        epoch: int = 0,
        batch_stats: bool = False,
        batch_refs: bool = False,
        shift_labels: bool = True,
        ignore_index: int = -100,
        pad_token_id: int | None = None,
        dataset_revision: str | None = None,
        dataset_name: str | None = None,
        reply_endings: Any = None,
    ) -> WatchedLoader:
        """Iterate `loader` through this instead, and each batch is noted with `session.data`.

        For a map-style dataset the sample indices are the ones the loader's batch sampler
        yields, read as it yields them (in order, with or without worker processes). An
        `IterableDataset` has no indices: pass `ids`, a callable that takes a batch and returns
        its sample ids (CPU values). Pass `batch_stats=True` to record per-microbatch input,
        padding, and loss-bearing token counts (CPU-side, no device sync); pass `batch_refs=True`
        to keep bounded retrievable sample references beside the hash fingerprint. Pass
        `reply_endings=` (a `tensorquill.reply_endings.ReplyEndings`) to count each batch's reply endings by whether
        their terminator is a loss target (`reply_terminator_masked`). On a closed session it returns `loader`
        itself, untouched.
        """
        if self._closed_call("watch_loader()"):
            return loader
        return WatchedLoader(
            self,
            loader,
            ids=ids,
            epoch=epoch,
            batch_stats=batch_stats,
            batch_refs=batch_refs,
            shift_labels=shift_labels,
            ignore_index=ignore_index,
            pad_token_id=pad_token_id,
            dataset_revision=dataset_revision,
            dataset_name=dataset_name,
            reply_endings=reply_endings,
        )

    def loader_pass(self, loader: Any) -> LoaderPass:
        """One pass over `loader`, for a loop that fetches batches ahead of training them, where `watch_loader` would
        note a batch as it is fetched. Make one for each pass:

            p = session.loader_pass(loader)
            p.data(indices, inputs=batch, batch_index=i)  # where batch i of the pass is trained
            p.exhausted()                                 # once the loader has run out

        `p.data` takes the arguments of `session.data`. With `init(batch_plan=...)` it also counts the microbatch by
        what the loader shows. A fetched batch that is never trained is not noted, and a pass left early is not
        `exhausted`.
        """
        return LoaderPass(self, loader)

    def checkpoint(self, state: Mapping[str, Any], *, event: str = "save", model_state: Any = None,
                   after_step: int | None = None, path: str | Path | None = None, folder: str | Path | None = None,
                   resume_config: Any = None, resume_allowed: Any = ()) -> None:
        """Record what a checkpoint holds: call it with the dict passed to `torch.save`
        (`event="save"`) or the one loaded to resume (`event="load"`, before the first step, or
        before the next step for a rollback inside the run).

        The manifest names the components found (model, optimizer, scheduler, scaler, rng,
        data position) with cheap identities: counts, the optimizer's step, the scheduler's
        `last_epoch`, the loss scale. Such a number held on a device (the step counter of a fused Adam, or of state
        loaded with `map_location` to the device) is copied there by the call, which reads nothing on the host, and
        read by the writer, in the pinned transfer when possible. A save names the last step taken at the start of the call
        (`after_step`, null before the first step). A load goes on the next step. On a load only,
        `after_step=n` records the step the save followed as `saved_after_step`. Omit it when unknown.
        The detectors say what a resume did not restore, for a load inside an attempt too, compared at the
        step it resumes at (`data_checks.ResumeState._loaded_inside`).

        At a load the checkpoint's tensors are also compared with the model given to `init`, by
        name and shape (`tensors` on the manifest; CHECKPOINT_TENSOR_CONTRACT.md): the model is
        read from its modules' own parameter and buffer tables, never through `state_dict()`, and
        no tensor's values are read. `model_state=` is the mapping passed to `load_state_dict`
        (`model_state=state["model"]`), which says which entry is the model's; without it the
        entry is found by its key and its names. A save is not compared, and `model_state` is
        not read there.

        Give `folder=` to include a known checkpoint directory, redacted as in checkpoint_files,
        without listing it. Omit it to keep the location private. Saves with an observed path or
        folder can share one step. Repeated unnamed mapping saves keep the latest as before.

        `resume_config=` (opt-in; `tensorquill.training_config(...)` or a mapping of its fields) records the training
        configuration for `resume_config_mismatch`: at a save it is written to a sidecar beside `path` (the file
        the state was saved to), at a load the sidecar beside `path` is read and the saved configuration recorded
        beside this one, for the judge to compare; `resume_allowed=` names fields changed on purpose
        (`resume_config.py`). Without `resume_config=` nothing of this runs and no file is touched.

        A save handed over from another thread once `close()` has begun is not recorded, and said, as with
        `checkpoint_files`; a call after `close()` on the session's own thread does nothing and says nothing.
        """
        readers = self._checkpoint_readers
        if self._closed_call("checkpoint()"):
            self._refuse_late_save(event, self._checkpoint_step())
            return
        waiting = self._load_waiting
        current_step = self._checkpoint_step()
        _check_after_step(after_step)
        if after_step is not None and event == "save":
            raise ValueError('after_step= on checkpoint() names the save to load. Pass event="load".')
        try:
            with _keeping_device_numbers():
                manifest = (load_manifest(state, self._model, model_state=model_state,
                                          checkpoint_readers=readers) if event == "load"
                            else checkpoint_manifest(state, checkpoint_readers=readers))
        except Exception as error:  # noqa: BLE001  nothing in the manifest may stop the training (lane H1, round 5)
            _warn(f"TensorQuill could not note this checkpoint {event} ({type(error).__name__}), so it is not on the "
                  "records.", stacklevel=2)
            return
        try:
            live = shares_live(state, self._model, self._live_optimizers())
            identity = optimizer_state_id(state, self._tensor_serials)
        except Exception:  # noqa: BLE001  nothing here may stop the training
            live = identity = None
        if live:
            manifest["shares_live"] = live
        if identity:
            manifest["state_id"] = identity
        if event == "load" and after_step is not None:
            manifest["saved_after_step"] = after_step
        if resume_config is not None:
            self._resume_config(manifest, event, resume_config, path, resume_allowed, current_step)
        self._record_manifest(manifest, event, current_step, waiting=waiting, folder=folder, located=path is not None)

    def _live_optimizers(self) -> list[Any]:
        """The lead optimizer and those seen stepping since it last did: the ones whose state a checkpoint dict may hold."""
        found = []
        lead = self._step_account.lead() if self._step_account.lead is not None else None
        if lead is not None:
            found.append(lead)
        try:
            found.extend(o for o in list(self._step_account.since_lead) if o is not lead)
        except TypeError:
            pass
        return found

    def checkpoint_files(self, folder: str | Path, *, event: str = "save", after_step: int | None = None,
                         record_folder: bool = False, resume_config: Any = None, resume_allowed: Any = ()) -> None:
        """Record a checkpoint folder. The selected checkpoint readers classify its files
        and describe the components and counters that the layout can establish.

        At a load the model's weights in the folder are also compared with the model given to
        `init`, by name and shape, as `checkpoint` compares a state dict (`tensors` on the
        manifest; CHECKPOINT_TENSOR_CONTRACT.md, the folder section): a safetensors index
        and its shards, or the `.safetensors` files, of each of which only the 8-byte header length
        and the JSON header are read, never a tensor's bytes. A folder with only pickled weights
        (`.bin`, `.pt`) is not opened, and a header that cannot be trusted is refused: both read
        `{"state": "unavailable", "why": "folder"}`, a refusal with its reason. A save opens no
        file. `resume_config=` and `resume_allowed=` are `checkpoint`'s, with the sidecar inside the folder.

        A folder whose contents are not read is still recorded, with no component and `contents: {"state":
        "unavailable", "why": ...}` saying why: named by a URL (`s3://`, `gs://` and the like, never looked at:
        `remote`), not there (`missing`), not listed (`unreadable`), or unrecognized (`layout`).
        Component checks then read `not_checked`. A listed folder can still supply independent
        tensor evidence. With `record_folder=True` the folder is on the record
        under `folder`. The location can reveal a user or bucket name. TensorQuill removes URL
        userinfo, parameters, query and fragment and lists the removed parts under `folder_removed`.

        `after_step=` names the step a save followed, for a save that completed in the background while later steps
        ran (OLMo-core's asynchronous checkpoint): it goes on that step's record while the step is in memory, else on
        the oldest later one that carries no save, else on the next step's, keeping its own `after_step`. An
        intervening load keeps the save under `more_saves` if needed so the reader sees it in time. One still
        waiting at `flush()` or `close()` goes on the newest record under `more_saves` (OLMo-core's save of an
        earlier step completing after the last update); one with no step in memory at `close()` is left out, said
        once. A save from a thread other than the one that made the session is
        handed to that thread, which records it at its next step end, `flush()` or `close()`, as having followed the
        step given, or the newest committed when the call was made. One handed over once `close()` has begun, also
        one already inside this call when `close()` runs, is not recorded: the first is said in a warning naming the
        step it followed, once a session, which under `python -W error` is logged instead of raised, on either
        thread. A call after `close()` on the session's own thread does nothing and says nothing. For a load,
        `after_step=` names the step the loaded checkpoint was saved after (the step OLMo-core's folder name holds),
        written on the load as `saved_after_step`; the load is still on the first step after it. Run on macOS with
        Python 3.12 and PyTorch 2.15.0, Dec 17, 2026."""
        readers = self._checkpoint_readers
        if self._closed_call("checkpoint_files()"):
            self._refuse_late_save(event, self._checkpoint_step() if after_step is None else after_step)
            return
        waiting = self._load_waiting
        saved_at = self._checkpoint_step() if after_step is None else after_step
        _check_after_step(after_step)
        text = os.fspath(folder)
        text = text.decode(errors="replace") if isinstance(text, bytes) else text
        names, why = list_folder(text)
        manifest = files_manifest(names or (), plan=readers,
                                  folder=text if event == "load" and names is not None else None)
        if why is None and not manifest["components"] and "contents" not in manifest:
            why = "layout"
        if why is not None:
            manifest["contents"] = {"state": "unavailable", "why": why}
        if event == "load":
            try:
                manifest["tensors"] = (folder_tensor_coverage(folder, self._model, names, plan=readers)
                                       if names is not None
                                       else dict(FOLDER_TENSORS))
            except Exception:  # noqa: BLE001  nothing here may stop the training
                manifest["tensors"] = {**FOLDER_TENSORS, "why": "error"}
        if event == "load" and after_step is not None:
            manifest["saved_after_step"] = after_step
        if resume_config is not None:
            self._resume_config(manifest, event, resume_config, folder, resume_allowed, saved_at)
        self._record_manifest(manifest, event, saved_at, explicit=after_step is not None, waiting=waiting,
                              folder=text if record_folder is True else None, located=True)

    def checkpoint_manifest(self, manifest: dict[str, Any], *, event: str = "save",
                            folder: str | Path | None = None) -> None:
        """Record a checkpoint note taken earlier with `tensorquill.load_manifest` (a load) or
        `tensorquill.checkpoint_manifest` (a save), as `checkpoint` and `checkpoint_files` record theirs:
        for a checkpoint read before the session existed, whose dict is no longer at hand once it does (a
        framework restores before capture starts, say).

        An explicit `folder=` adds its redacted location without reading the directory.
        A folder on the note keeps same-step saves distinct without disclosing the location.
        The note's `folder` and `folder_removed` entries are never copied to the record.
        The session copies the dict's top level and writes nothing to the dict given, so a key added to it or
        replaced in it afterwards reaches no record, and one note can be recorded twice. The values inside are not
        copied: leave them as they are once the note is recorded, since a change inside one made before the record
        is written is written with it. A load goes on the first step after the call, as with
        `checkpoint(state, event="load")`; record it from the training thread. A save from another thread is
        handed to the training thread, which records it at its next step end, `flush()` or `close()`, as one from
        `checkpoint_files` is, and one handed over once `close()` has begun is not recorded, and said, as there. The
        note is recorded as given: unlike `checkpoint`, nothing is read from the live
        model or optimizers, so the record has no `state_id` or `shares_live`. A value the writer cannot encode is
        not checked here; capture then stops with one warning, as for any record it cannot write.

        Raises `TypeError` for anything that is not a dict and `ValueError` for an `event` other than
        `"save"` or `"load"`; on a closed session, or one whose capture stopped, it does nothing, and says nothing
        but of a save handed over from another thread."""
        if self._closed_call("checkpoint_manifest()"):
            self._refuse_late_save(event, self._checkpoint_step())
            return
        if not isinstance(manifest, dict):
            raise TypeError("checkpoint_manifest() takes the dict tensorquill.load_manifest or "
                            f"checkpoint_manifest returns, not {type(manifest).__name__}")
        waiting = self._load_waiting
        after_step = self._checkpoint_step()
        note = dict(manifest)
        located = note.pop("folder", None) is not None or folder is not None
        note.pop("folder_removed", None)
        self._record_manifest(note, event, after_step, waiting=waiting, folder=folder, located=located)

    def _checkpoint_step(self) -> int | None:
        """Read once before building a manifest. A worker can still be reading it when another step ends."""
        return self._next_step - 1 if self._steps_committed else None

    def _resume_config(self, manifest: dict[str, Any], event: str, given: Any, target: Any, allowed: Any,
                       after_step: int | None) -> None:
        """`manifest["resume_config"]` for `checkpoint` and `checkpoint_files` (`resume_config.save_entry`,
        `load_entry`). Never raises: a failure is recorded as a sidecar not written, or a load not compared."""
        if event not in ("save", "load"):
            return
        try:
            snapshot = _resume_config.as_snapshot(given)
            rank = int(self.run.rank)
            if event == "save":
                manifest["resume_config"] = _resume_config.save_entry(
                    snapshot, target, rank=rank, world_size=_world_size(), attempt=self.attempt,
                    after_step=after_step)
            else:
                allow = [allowed] if isinstance(allowed, str) else list(allowed or ())
                manifest["resume_config"] = _resume_config.load_entry(snapshot, target, rank=rank, allowed=allow)
        except Exception:  # noqa: BLE001
            manifest["resume_config"] = ({"v": _resume_config.CONFIG_VERSION, "sidecar": "failed"} if event == "save"
                                         else {"v": _resume_config.CONFIG_VERSION, "state": "unavailable",
                                               "why": "error"})

    def _record_manifest(self, manifest: dict[str, Any], event: str, after_step: int | None, *,
                         explicit: bool = False, waiting: tuple[int | None] | None = None,
                         folder: str | Path | None = None, located: bool = False) -> None:
        """`waiting` is `_load_waiting` as the call read it, before it read the step. A save carries `after_load: true`
        when a load recorded on the training thread was still waiting for its step's record then and the save followed
        the same step that load did: it was made after that load, so the readers do not take it as a save the load
        could have repeated (`data_checks.ResumeState`); for any later load it is a save like any other. The key is
        absent on every other save, also one given with `after_step=` that names an earlier step. `_load_waiting` is
        cleared only once the step that carries the load has been counted, so a call that reads it before the step and
        the step after, in any order the step's end comes between them, gets either the mark with the step the load
        followed or no mark with a later step."""
        if event not in ("save", "load"):
            raise ValueError('event must be "save" or "load"')
        if folder is not None:
            manifest["folder"], removed = folder_text(os.fspath(folder))
            if removed:
                manifest["folder_removed"] = removed
            else:
                manifest.pop("folder_removed", None)
        if event == "save":
            manifest["after_step"] = after_step
            if waiting is not None and waiting[0] == after_step:
                manifest["after_load"] = True
            else:
                manifest.pop("after_load", None)
            if threading.get_ident() != self._data_thread:
                held = [manifest]  # taken out by `list.pop`, by close() or by this call, never by comparing manifests
                self._handed_checkpoints.append(held)
                if self._closed:  # `close()` sets this before it takes the hand-overs in
                    try:
                        held.pop()
                    except IndexError:  # taken in by `close()`
                        return
                    try:
                        self._handed_checkpoints.remove(held)  # an emptied list equals only another emptied one
                    except Exception:  # noqa: BLE001  one left behind is passed over by `_place_handed`
                        pass
                    self._refuse_late_save(event, after_step)
                return
        self._place_handed(later=True)
        self._place_manifest(manifest, event, explicit, located)
        if self._deferred_saves:
            self._place_deferred()

    def _refuse_late_save(self, event: str, after_step: int | None) -> None:
        """Say that a save handed over from another thread once `close()` has begun is not on the records: once a
        session, naming the step it followed (the step before the session's first, for one taken before it), through
        `_warn`, which logs it instead under `python -W error`. Nothing is said of a load, of a call on the session's
        own thread, or after capture stopped, whose one warning was given then."""
        if event != "save" or not self._closed or self._stopped or threading.get_ident() == self._data_thread:
            return
        with self._late_save_lock:
            said, self._late_save_said = self._late_save_said, True
        if said:
            return
        step = self._start_step - 1 if after_step is None else after_step
        _warn(f"TensorQuill: a checkpoint save after step {step} was handed over from another thread after close() "
              "began, so it is not on the records.", stacklevel=3)

    def _place_handed(self, later: bool = False) -> None:
        """A handed save already names the step it followed, even when that is None. With `later`, let the
        caller place these saves together with its own."""
        handed = self._handed_checkpoints
        while handed:
            try:
                held = handed.popleft()
            except IndexError:
                break
            try:
                manifest = held.pop()
            except IndexError:  # taken back by its own call, made after `close()` began
                continue
            if manifest["after_step"] is None and not self._steps_committed:
                self._add_save(self._pending_checkpoint, manifest)
                self._pending_worker_save = True
                continue
            self._deferred_saves.append(manifest)
        if self._deferred_saves and not later:
            self._place_deferred()

    @staticmethod
    def _add_save(row: dict[str, Any], manifest: dict[str, Any]) -> None:
        """Keep tied saves together in the order record_saves reads them, newest in save."""
        if "save" in row:
            row.setdefault("more_saves", []).append(row["save"])
        row["save"] = manifest

    def _place_deferred(self) -> None:
        """Saves given with the step they followed (`after_step=`, or handed from another thread): each on that step's
        row while it is in memory, else on the oldest row of a later step that carries no save; one with no such row
        waits for the next step's row. A save takes its own step's row from a save of an earlier step placed there,
        which is placed again. A save taken before the first step (`after_step` None) followed no step: it is earlier
        than every step, so any row free of a save takes it. Keep an earlier save beside a load under
        more_saves if necessary. Once the reader reaches the load it cannot look ahead for that save."""
        rows = list(zip(range(len(self._ring_checkpoint)), self._steps))
        waiting, moved = [], []
        for manifest in self._deferred_saves:
            step = manifest["after_step"]
            own = [at for at, at_step in rows if at_step == step]
            row = (self._ring_checkpoint[own[-1]] or {}) if own else None
            riding = row.get("save") if row is not None else None
            if row is None or (riding is not None and riding.get("after_step") == step):
                waiting.append(manifest)
                continue
            if riding is not None:
                moved.append(riding)
            row["save"] = manifest
            self._ring_checkpoint[own[-1]] = row
        left = []
        for manifest in waiting + moved:
            step = manifest["after_step"]
            for at, at_step in rows:
                if step is not None and at_step <= step:
                    continue
                row = self._ring_checkpoint[at] or {}
                if "save" not in row or row["save"]["after_step"] == step:
                    self._add_save(row, manifest)
                    self._ring_checkpoint[at] = row
                    break
                if "load" in row:
                    row.setdefault("more_saves", []).append(manifest)
                    break
            else:
                left.append(manifest)
        self._deferred_saves = left

    def _place_manifest(self, manifest: dict[str, Any], event: str, explicit: bool, located: bool) -> None:
        if event == "save":
            last = manifest["after_step"]
            if explicit:
                self._deferred_saves.append(manifest)
                return
            if self._steps:
                row = self._ring_checkpoint[-1] or {}
                riding = row.get("save")
                if (isinstance(riding, dict) and riding.get("after_step") == last
                        and (located or _after_load_beside(riding, manifest))):
                    self._add_save(row, manifest)
                    self._ring_checkpoint[-1] = row
                    return
                row["save"] = manifest
                self._ring_checkpoint[-1] = row
                if isinstance(riding, dict) and riding.get("after_step") != last:
                    self._deferred_saves.append(riding)
                    self._place_deferred()
                elif isinstance(riding, dict) and _differ(riding, manifest):
                    when = "before the first step" if last is None else f"after step {last}"
                    _warn(f"TensorQuill: a newer checkpoint save {when} replaced the earlier one in the records",
                          stacklevel=4)
                return
            if last is None and self._pending_worker_save:
                self._pending_worker_save = False
                self._add_save(self._pending_checkpoint, manifest)
                return
            if "save" in self._pending_checkpoint and (located or _after_load_beside(self._pending_checkpoint["save"], manifest)):
                self._add_save(self._pending_checkpoint, manifest)
                return
            if "save" in self._pending_checkpoint and _differ(self._pending_checkpoint["save"], manifest):
                when = "before the first step" if last is None else f"after step {last}"
                _warn(f"TensorQuill: a newer checkpoint save {when} replaced the earlier one in the records",
                      stacklevel=4)
        else:
            if "load" in self._pending_checkpoint:
                self._unmark_saves()
            self._load_waiting = (self._checkpoint_step(),)
            self._snapshot_due = True
            self._each_snapshot = {} if isinstance(manifest.get("optimizers"), list) else None
            self._each_lead_steps = 0
        self._pending_checkpoint[event] = manifest

    def _unmark_saves(self) -> None:
        """A load replaced by another before a step, or lost with a step taken back: the saves marked `after_load` for it
        that are still in memory (pending, waiting for a row, or on the newest row) lose the mark, since they were made
        before the load that will be written, if any. One already handed to the writer keeps it, and the readers then
        leave out a save the next load could have repeated."""
        if self._load_waiting is None:
            return
        step = self._load_waiting[0]
        rows = [self._pending_checkpoint, *(self._ring_checkpoint[-1:] if self._steps else [])]
        found = [*self._deferred_saves, *(save for row in rows if row
                                          for save in [row.get("save"), *row.get("more_saves", [])])]
        for save in found:
            if isinstance(save, dict) and save.get("after_load") is True and save.get("after_step") == step:
                del save["after_load"]

    def _ensure_spread_buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._spread is None or self._ring_spread is None:
            spread_device = torch.device("cpu") if self.device.type == "mps" else self.device
            n_params = len(self._replica_params)
            self._spread = torch.zeros(n_params, FINGERPRINT_WIDTH + 1, dtype=torch.float64, device=spread_device)
            self._ring_spread = torch.zeros(
                self.every, n_params, FINGERPRINT_WIDTH + 1, dtype=torch.float64, device=spread_device
            )
        return self._spread, self._ring_spread

    @torch.no_grad()
    def record_replica_spread(self, group_or_spread: Any = None) -> None:
        """Record cross-GPU parameter relative spread `(norm, sum, projection)` for this step.

        Pass a replication `ProcessGroup` (or rely on `replica_group` passed to `init`), or
        pass a precomputed `[n_params, 3]` (or older `[n_params, 2]`) tensor from
        `spread_from_fingerprints`.

        With a group, a replicated parameter that some replica cannot read (on `meta`, nested or
        sparse, or one whose reading raised) is still gathered, so every rank enters the same
        collective, and is then left out of `replica_spread` on every rank, never written as a
        spread: a warning names it once, at the next flush. A NaN weight that was read still
        reads as drift.

        A table of another shape (rows other than one per compared parameter, or other than 2 or 3
        columns) is not recorded and is said once in a warning; what this step recorded before it
        stays as it was. Nothing is broadcast to parameters the table has no row for.

        With a group this is a collective: every rank of the group must call it on the same step, and
        it waits for them, as any collective does. It first exchanges one fixed-size row per rank
        (`distributed._exchange`): how many parameters each compares, its table's device type,
        whether it can gather it, and its projection setting. Where any rank cannot gather, or the
        ranks compare different numbers of parameters or are on different device types, no rank
        gathers and each names every parameter once in a warning with the same reason; otherwise
        every rank gathers. A rank that compares no parameter, or whose session has stopped, still
        takes part. It is the only way the session gathers: the scheduled check is each rank's own observation (`replica`), with no
        collective. Where the group's global ranks can be read and the rank knows its launch, the
        record also says what the spread covers (`replica_spread_scope`); a precomputed table has
        no scope.
        """
        if self._closed:
            return
        target = self._replica_group if group_or_spread is None else group_or_spread
        if not self._replica_params:
            if target is not None and not isinstance(target, torch.Tensor):
                self._gather_and_drop(target)
            return
        if target is None:
            raise ValueError("pass a replication process group or precomputed spread tensor")
        if self._stopped:
            if not isinstance(target, torch.Tensor):
                self._gather_and_drop(target)
                self._spread_recorded = 1
            return
        if isinstance(target, torch.Tensor) and not self._spread_table_fits(target):
            return
        spread_buf, _ = self._ensure_spread_buffers()
        unread: torch.Tensor | None = None
        if isinstance(target, torch.Tensor):
            spread = target.to(spread_buf)
            self._spread_scope = None
        else:
            self._spread_scope = group_ranks(target)[0]
            spread, unread, reasons = _spread_and_unread(
                self._replica_params, target, projection=self._replica_projection, device=spread_buf.device
            )
            for name, why in zip(self.replica_names, reasons):
                if why is not None:
                    self._replica_unread_here.setdefault((name, _reason_code(why)), why)
        width = spread.shape[-1]
        spread_buf.zero_()
        spread_buf[:, :width].copy_(spread)
        if unread is not None:
            spread_buf[:, -1].copy_(unread)
        self._spread_recorded = width

    def _spread_table_fits(self, table: torch.Tensor) -> bool:
        """Whether a precomputed spread table is `[n_params, 2]` or `[n_params, 3]` for this
        session's compared parameters; if not, said once, never raised (from its shape alone)."""
        n = len(self._replica_params)
        if table.ndim == 2 and table.shape[0] == n and table.shape[1] in (2, FINGERPRINT_WIDTH):
            return True
        if not self._spread_shape_said:
            self._spread_shape_said = True
            _warn(
                f"TensorQuill did not record the replica spread table passed to record_replica_spread: its shape is "
                f"{list(table.shape)}, and this session compares {n} parameter{'s' if n != 1 else ''}, so it must "
                f"be [{n}, 2] or [{n}, {FINGERPRINT_WIDTH}] (see spread_from_fingerprints).",
                stacklevel=4,
            )
        return False

    def _say_replica_unread(self, spreads: torch.Tensor, seen: Sequence[int],
                            say: Callable[[str], None] | None = None) -> None:
        """Name each replicated parameter left out of the cross-GPU check, once for each reason it is
        left out for (its code), from the block's spreads, already on the CPU: no transfer and no sync
        is added. The same on every rank, since every rank leaves out the same rows; the reason is
        this rank's own words when this rank could not read the parameter for that code, else what
        another replica said. Keyed by the name alone, a parameter left out later for another reason
        was not said again, and the words were this rank's first reason whatever the code."""
        codes = spreads[..., -1]
        for row, width in enumerate(seen):
            if not width or not bool(codes[row].any()):
                continue
            for name, code in zip(self.replica_names, codes[row].tolist()):
                key = (name, int(code))
                if not code or key in self._replica_unread_said:
                    continue
                self._replica_unread_said.add(key)
                why = self._replica_unread_here.get(key) or f"on another replica in the group, {_unread_reason(code)}"
                message = (f"TensorQuill is not comparing the parameter {name!r} across replicas: {why}. It is left "
                           "out of replica_spread, so the cross-GPU drift check does not cover it.")
                if say is None:
                    _warn(message, stacklevel=4)
                else:
                    say(message)

    def _observe_replicas(self, row: int) -> dict[str, Any] | None:
        """This step's replica observation (contract 1) into row `row` of the observation ring:
        each compared parameter's fingerprints (norm, sum and, unless `replica_projection=False`,
        the `name-v1` projection) and its `fold64-v1` sum, all left on the device, so the step adds
        no transfer and no synchronisation; the block's flush moves them with the rest. No
        collective and no store: nothing here waits for another rank. Returns what the record needs
        from the host (the columns, the device type, each parameter's shape and dtype as read, and
        why one was not read), or None when it could not be made, which is said once. Never
        raises."""
        try:
            device = torch.device("cpu") if self.device.type == "mps" else self.device
            n = len(self._replica_params)
            if self._ring_obs is None or self._ring_obs_sig is None:
                self._ring_obs = torch.zeros(self.every, n, FINGERPRINT_WIDTH + 1, dtype=torch.float64, device=device)
                self._ring_obs_sig = torch.zeros(self.every, n, dtype=torch.int64, device=device)
            table, sums, reasons, metas = _observation_table(
                self._replica_params, self._obs_seeds, projection=self._replica_projection, device=device,
                excluded=self._obs_excluded,
            )
            width = table.shape[1] - 1
            self._ring_obs[row].zero_()
            self._ring_obs[row, :, :width].copy_(table[:, :width])
            self._ring_obs[row, :, FINGERPRINT_WIDTH].copy_(table[:, width])
            self._ring_obs_sig[row].copy_(sums)
        except Exception as error:  # noqa: BLE001  nothing here may stop a run
            if not self._obs_failed_said:
                self._obs_failed_said = True
                _warn(f"TensorQuill could not make this step's replica observation ({_short(error)}); a step "
                      "without one reads as not covered for this rank.", stacklevel=5)
            return None
        unread = {name: why for name, why in zip(self.replica_names, reasons) if why is not None}
        for name, why in unread.items():
            if name not in self._obs_unread_said:
                self._obs_unread_said.add(name)
                _warn(
                    f"TensorQuill is not observing the parameter {name!r} for the cross-GPU drift check: {why}. "
                    "It is listed under the observation's unread, and a reader leaves it out of the comparison.",
                    stacklevel=5,
                )
        settings = _manifest.observation_settings(self._observed_device_name(device))
        return {"width": width, "device": device.type, "metas": metas, "unread": unread, "settings": settings}

    def _observed_device_name(self, device: torch.device) -> dict[str, Any]:
        """The name of the device the observations are made on, read once and kept: the CUDA device's name
        (`torch.cuda.get_device_name`, read only for a CUDA device, which the step has used already), else the
        device type and the machine (`platform.machine`, no subprocess). An entry as the settings hold one. Read at
        the first observation, on the training thread at a step's end: an error the reading raises is kept by its
        type's name alone, its message never read."""
        found = getattr(self, "_obs_device_name", None)
        if found is None:
            try:
                if device.type == "cuda":
                    found = {"value": str(torch.cuda.get_device_name(device))}
                else:
                    import platform

                    found = {"value": f"{device.type} {platform.machine()}".strip()}
            except Exception as error:  # noqa: BLE001  nothing here may stop a run
                found = {"not_read": f"reading it raised {type(error).__name__}"}
            self._obs_device_name = found
        return found

    def _start_launch_read(self) -> LaunchRead:
        """Begin the second read of the launch (`tracker.LaunchRead`), once: at the end of the first
        step, so this rank has finished a step since `init` (contract 2), and rank 0 of its start has
        had that long to set its launch. On a rank other than 0 the reader's thread was started at
        `init`, parked; here it is let go, an `Event.set` (no thread is started on the training
        thread: starting one there took up to 90 ms under a load average of 31). The store is read on
        that thread, never on the training thread or the writer's. Rank 0 and a job of one rank have
        no thread. A run replaced after `init` (tests do it) is read from a thread started here.
        Never raises: a read that cannot start leaves the launch null."""
        read = self._launch_read
        if read is None:
            try:
                read = LaunchRead(self.run)
            except Exception:  # noqa: BLE001
                read = LaunchRead(None)
            self._launch_read = read
        elif self._launch_parked:
            self._launch_parked = False
            read.go()
        return read

    def _write_plan_launch(self, records: list[dict[str, Any]]) -> None:
        """The launch, by which the ranks' updates are matched, on the first record written once it is known, and
        again on a record that writes the plan again. On the writer thread, which does not wait for it."""
        plan, launch = self._batch_plan, self._launch_for_records()
        if launch is None:
            return
        for record in records:
            if "batch_units" in record and (not plan.launch_written or "batch_plan" in record):
                record["batch_units"] = {**record["batch_units"], "launch": launch}
                plan.launch_written = True

    def _launch_for_records(self) -> str | None:
        """The launch the records carry, on the writer thread, which never waits for it: what the
        second read gave once it has returned (kept, with how long it took, `launch_read_seconds`),
        and null while it is still out, so a record never carries the launch `init` read where the
        second read would have replaced it. A store that hangs leaves every record's launch null; one
        that fails, null; one that answers late, null until it does and its answer after."""
        if not self._launch_confirmed:
            done, launch = self._start_launch_read().result()
            if not done:
                return None
            self._launch_confirmed = True
            self.launch = launch
            self.launch_read_seconds = self._launch_read.seconds
            self._drop_launch_source()
        return self.launch

    def _drop_launch_source(self) -> None:
        """Let go of the store the second read used, once it is made (or the session closed), so a
        session the caller still holds does not keep the process group's store alive."""
        try:
            if self.run.launch_source is not None:
                self.run = _replace(self.run, launch_source=None)
        except Exception:  # noqa: BLE001
            pass

    def _observation_record(self, fp: list[list[float]], sums: list[int], seen: dict[str, Any],
                            launch: str | None) -> dict[str, Any]:
        """The `replica` key of one record (contract 1), from the row's values on the host."""
        width = seen["width"]
        params: dict[str, Any] = {}
        for name, row, total, (shape, dtype) in zip(self.replica_names, fp, sums, seen["metas"]):
            if name in seen["unread"]:
                continue
            params[name] = {
                "shape": shape,
                "dtype": dtype,
                "fp": [_finite_or_text(v) for v in row[:width]],
                "sig": str(fold64_finish(total, dtype, shape)),
            }
        return {
            "v": 1,
            "launch": launch,
            "group": list(self._obs_group or []),
            "device": seen["device"],
            "projection": PROJECTION_NAME if width == FINGERPRINT_WIDTH else None,
            "signature": SIGNATURE_NAME,
            "params": params,
            "unread": dict(seen["unread"]),
            **({"settings": seen["settings"]} if isinstance(seen.get("settings"), dict) else {}),
        }

    def _say_lr_on_device(self, stacklevel: int = 4) -> None:
        if not self._lr_on_device_said:
            self._lr_on_device_said = True
            _warn("TensorQuill does not record a learning rate passed to session.step(lr=...) as a tensor that "
                  "is not on the CPU: reading it would make this thread wait for the device. The steps given one "
                  "have no lr in their record. Pass it as a Python float, or as a tensor on the CPU.",
                  stacklevel=stacklevel)

    def _say_numbering(self, step: int | None, stacklevel: int) -> None:
        """At the first `step()` or `record_step()` of a session `init` found numbering from 0 over a rank's records
        of its run ID (`_restart_held`, with `auto_step=False` only): the one warning when this step is numbered 0,
        else nothing, and the finding let go of either way, so it is said at most once. A host comparison and no I/O.
        `stacklevel` counts from this method, as `_warn`'s does."""
        held, self._restart_held = self._restart_held, None
        if held is not None and (self._next_step if step is None else step) == 0:
            _warn(_numbering_restarts(*held), stacklevel=stacklevel)

    def step(
        self,
        step: int | None = None,
        lr: float | Sequence[float] | None = None,
        skipped: bool | torch.Tensor | None = None,
        microbatches: int | None = None,
        skip_flag_not_read: str | None = None,
    ) -> None:
        """Mark the end of one optimizer step. Only for `auto_step=False`.

        Use this when the optimizer hooks cannot see the step, as when a framework steps copies
        of the weights (DeepSpeed ZeRO, Megatron-LM). A `torch.amp.GradScaler`, which skips
        `optimizer.step()` on overflow, needs neither: pass it to `init` as `scaler=` and the
        step ends at `scaler.update()`. Pass `lr` (one value per parameter group, or a single
        value: a number, a NumPy float or a 0-d tensor on the CPU) to record the learning rate. A
        tensor that is not on the CPU, alone or in the sequence, is not read, since reading it would
        wait for the device: the step's record has no `lr`, and that is said once.

        `step` numbers this step as `log`'s `step=` does: an integer of 0 to 2**63 - 1 (a NumPy
        integer is taken as one). A bool, a float, a tensor or anything else that is not an integer
        raises `TypeError`, and a negative number or one past 2**63 - 1 `ValueError`, here, after a
        wrong `skipped` and before a wrong `lr` is refused and before anything of the step is
        recorded; a closed session, or one whose capture has stopped, returns without raising.

        The first call on a session that `init` found numbering from 0 over a rank's records of this run ID
        (`init`'s `start_step`) gives that one warning when this step is numbered 0, and nothing otherwise.

        Call it once per optimizer update that was due, not at an accumulation microstep: a
        microstep is not a step. Pass `skipped=True` when the update was due and did not happen
        (Megatron-LM's `skipped=not update_successful`), `skipped=False` when it was applied.

        An optimizer that decides on the device whether to apply its update (OLMo-core's SkipStepAdamW,
        whose `step_skipped` is `1 - factor`) gives its flag as a 0-d tensor of any device and dtype:
        1 means skipped, 0 applied. Nothing of it is read here: a copy is made on its own device (so the
        optimizer may overwrite its flag in place) and read at the flush with the step's other device
        values, so it adds no wait for the device. On the pinned path a flag on a GPU other than the
        session's is copied to the host on the training thread at the flush, a blocking copy, as any value
        on such a device is; one on the CPU is not waited for. A flag that is not finite, or neither 0
        nor 1, is never read as applied: the record says the update was skipped and, unless the scaler
        skipped it anyway, why its flag could not be read (`step_skipped_not_read`), and the evidence
        names those steps under `not_checked` (`skip_flag`, which makes `grad_spike` and `update_spike`
        `unavailable`), so the run reads degraded. So is a flag that holds no values to read, told from its
        device and layout alone (one on `meta`, a sparse one): the step is recorded the same way, with the
        reason as `step_skipped_not_read`, nothing is raised and capture goes on. A flag that
        cannot be given as `skipped` (an optimizer's that is not a 0-d tensor, say) is told instead by
        `skip_flag_not_read`, a sentence saying why: the update reads the same way, with that sentence as
        `step_skipped_not_read`. It takes a str alone (else `TypeError`) and not with `skipped`
        (`ValueError`), checked with `skipped`. A
        weight check that falls on an update the optimizer skipped is made, since the skip is known only
        at the flush, and lists the weights it left unchanged; `stalled_weights` leaves a skipped update
        out, as it does a scaler's.

        The record's `step_skipped` is then true when you, the optimizer's flag or the scaler given to
        `init` says so, and `step_skipped_by` says who: `"caller"`, `"scaler"` or `"both"` for a
        bool, `"optimizer"` for a tensor; on an update the scaler skipped it says `"scaler"` whatever the flag
        reads: a GradScaler that skips does not call the optimizer's `step()`, so the flag is the previous
        update's, unless the optimizer sets `_step_supports_amp_scaling`, when it is handed the scaler's
        `found_inf` and its flag cannot tell a skip of its own from the scaler's. A caller's or an optimizer's skip
        on an update the scaler was seen to apply (a completed `scaler.step` with no Inf or NaN,
        even when `scaler.update()` will run later) also carries
        `scaler_applied: true`; with no such verdict for this update there is no key. Left out,
        the record says what the scaler said, as before, and nothing without a scaler. `skipped`
        takes only `True`, `False`, `None` or a 0-d tensor, told from its type and dimensions
        alone; anything else, a tensor of one or more dimensions too, raises `TypeError` here, before
        anything of the step is recorded, on the sessions a wrong `lr` raises on: a closed session,
        or one whose capture has stopped, returns without raising for either.

        `microbatches` is how many forwards and backwards (microbatches) this update covered, put on the record as
        `microbatches`; 0 for an update reported with none. Without it the record takes the number of this step's
        `data()` notes made while the phase is `"train"` (one a microbatch, as `data()` asks; `watch_loader` makes
        them), and with neither it has no `microbatches`, which reads unknown, never 1. A count given here that
        differs from the step's notes made in phase `"train"`, where there are any, is the one recorded, with those notes'
        count beside it as `microbatches_noted`; the step's notes of every phase are its `data.batches`. A bool, a
        tensor (its value would need a read of the device) or anything that is not a whole number raises `TypeError`,
        and a negative count `ValueError`, here, with `skipped`'s checks.

        Past those checks nothing of the capture's own is raised: an `Exception` while the step is recorded (a weight
        check whose operator the device lacks, say) takes the step back and stops capture with one warning, as the
        optimizer hooks do; one that is not an `Exception` (KeyboardInterrupt), or that is raised from a signal handler,
        comes out after the step is taken back.
        """
        account = self._step_account
        account.wrapped += 1
        try:
            account.manual_step(step=step, lr=lr, skipped=skipped, microbatches=microbatches,
                                skip_flag_not_read=skip_flag_not_read)
        finally:
            account.wrapped -= 1

    def record_step(
        self,
        *,
        step: int | None = None,
        loss: Any = None,
        grad_norm: Any = None,
        lr: float | Sequence[float] | None = None,
        update_successful: bool | None = None,
        skipped: bool | torch.Tensor | None = None,
        loss_name: str = "train/loss",
        scalars: Mapping[str, Any] | None = None,
        microbatches: int | None = None,
    ) -> None:
        """Record one optimizer update in a single call, for frameworks using `auto_step=False`
        (Megatron-LM, DeepSpeed ZeRO, or custom steppers).

        Keeps the required order in one place: records `grad_norm` (when given), logs `loss`
        (detached if a tensor, under `loss_name`) and any extra `scalars`, then ends the step
        with `step()`, `lr=`, and `skipped=` (derived from `not update_successful` when
        `update_successful=` is given). Pass either `update_successful=` or `skipped=`, not both.
        `skipped=` takes what `step()` takes, an optimizer's 0-d tensor flag too; `update_successful=`
        only a bool. `microbatches=` is `step()`'s. A `not_a_step()` marker still open is ended first, with its one
        warning, so the norm and the values given here are the step's own.

        Every argument is checked before anything is recorded, so a bad `loss`, `scalars`,
        `grad_norm`, `lr`, `step`, `update_successful`, `skipped` or `microbatches` raises without leaving a
        norm, scalar or learning rate behind and without disturbing values already logged before
        this call. An exception raised while the step is being recorded takes the step back
        and comes out. The step's end itself is `step()`, which stops capture with one warning
        instead of raising the capture's own error.
        """
        account = self._step_account
        account.wrapped += 1
        try:
            account.manual_record_step(
                step=step,
                loss=loss,
                grad_norm=grad_norm,
                lr=lr,
                update_successful=update_successful,
                skipped=skipped,
                loss_name=loss_name,
                scalars=scalars,
                microbatches=microbatches,
            )
        finally:
            account.wrapped -= 1

    def _router_refusals(self) -> dict[str, str]:
        """Each refused router's reason: why, and the fixes for how it was named (`_refusal`). On the
        pinned path a router's first reason may be one the writer found (`_router_first`)."""
        self._take_router_traced()
        out: dict[str, str] = dict(self._auto_refused)
        for name, found in self._router_problems.items():
            first = self._router_first.get(name) or (found[0] if found else None)
            if first:
                out[name] = _refusal(self._names.recorded(name), self._routers[name], *first,
                                     device=self._counts[name].device, auto=self._auto_chosen.get(name))
        return out

    def _say_auto(self, auto: Any) -> None:
        """What `routers="auto"` chose, logged once on the `tensorquill` logger at INFO, and each router it
        refused before any hook, said once in a warning as a refused router is (`_say_router_problems`,
        which then leaves it alone). A class not in the registry is said as such."""
        model = _router_registry._display_label(auto.model_class)
        label = f"{model} ({_router_registry._display_label(auto.entry.family)})" if auto.entry is not None else model
        self._auto_chosen = {name: label for name in self._routers}
        self._auto_refused = {name: _auto_refusal(name, why, auto, self._names.recorded(name))
                              for name, why in auto.refused.items()}
        if auto.layout is not None or auto._matches:
            try:
                _log.info("%s", _router_registry._chosen_line(auto, self._names.recorded))
            except Exception:  # noqa: BLE001  # the line is lost, never the session
                pass
        for name, reason in self._auto_refused.items():
            self._router_problems_said.add(name)
            if name == auto.model_class:
                _warn(
                    f"TensorQuill is counting no router for {model} (keeping router-only capture): "
                    f"{reason}. A hand-written routers= map is required; no expert load is recorded."
                )
            else:
                _warn(f"TensorQuill is not counting the router {self._names.recorded(name)!r}: {reason}. Its expert loads are not recorded.")
        if not self._routers and self._auto_refused and auto.model_class not in self._auto_refused:
            _warn(
                f"TensorQuill is counting no router for {model} (keeping router-only capture); "
                "a hand-written routers= map is required. No expert load is recorded."
            )

    def _moe_forms(self, counts: torch.Tensor, n: int, refused: Mapping[str, str]) -> dict[str, dict[str, str]]:
        """Publish the first measured form and declared observation point once per router."""
        out: dict[str, dict[str, str]] = {}
        offset = 0
        for name, spec in self._routers.items():
            size = n * _count_width(spec)
            if name not in self._router_forms and name not in refused:
                source = _router_source(spec, counts[offset : offset + size], n)
                if source is not None:
                    out[name] = source
                    self._router_forms[name] = source["form"]
            offset += size
        return out

    def _take_router_traced(self) -> dict[str, list[tuple[str, str | None]]]:
        """Each router's refusal found by a compiled hook (`_router_hook`), taken into `_router_problems` as its
        first reason when the eager hook found none; `_router_problems` is returned. On the host only: the traced
        hook writes its reason and never reads the list, so taking it adds no guard."""
        for name, traced in self._router_traced.items():
            found = self._router_problems[name]
            if not found and traced.why is not None:
                found.append((traced.why, traced.fix))
        return self._router_problems

    def _layer_firsts(self) -> list[str | None]:
        """Each watched block's first reason its output was not read: found eagerly, or by a compiled hook."""
        return [problems[0] if problems else traced.why
                for problems, traced in zip(self._layer_problems, self._layer_traced)]

    def _layers_not_read(self, floats: torch.Tensor | None, n: int,
                         firsts: Sequence[str | None] | None = None,
                         say: Callable[[str], None] | None = None, routed: bool = False) -> dict[str, str]:
        """`layers_not_read` for this block (contract part 7, the author's word: a once-per-run note of
        a persistent limitation): each watched block whose hook found it could not read its output and
        that was read on no step so far, this block's included, with the hook's reason. Read from the
        `seen` column of the block's statistics, already on the CPU. A failed conversion invalidates
        that observation window and is reported even after an earlier successful read. A block
        named here and read on a later step stays named: the note is said once. On the host, no sync.

        Also the watched modules whose hooks never ran because compiled code made before `init` does not
        hold them (CS-2: such a session recorded no layer and said nothing, and the run read healthy). A
        hook that does not run can give no reason, so this is judged here, from what was seen, in two ways,
        with one warning for both (`say` on the writer).

        When the model is being trained and nothing any hook of the session reads has come by the end of a
        block of steps, every watched module is named: an optimizer that holds the model's parameters was
        seen (`_owns`), yet no watched module was read or refused and no router counted or refused
        (`routed`). That is all that is known, and all the reason says: the model was not called, its
        forward calls none of them, or the code that calls them was compiled before `init`. Nothing of
        PyTorch's is asked, so it
        holds for a model that shows no sign of its compilation (one of PyTorch's own class compiled from
        outside, or called by a compiled function). It is kept to what the records already promise. Steps
        made with no optimizer seen say nothing of a forward, so they name nothing. Modules the user
        listed in `layers=` are the reader's to name when no record carries them
        (`evidence_activations.NEVER_READ`), since one whose output is empty for its first steps and read
        later is never named. And once anything was read, the code that calls the model holds the hooks,
        so a watched module never read is one the model does not call, which is not named, as before.

        And for each module that showed as compiled when the hooks were put on (`_compiled_before`), when
        not one of the watched modules inside it was read or refused on any step so far, they are all
        named, with that as the reason: blocks compiled one by one before `init`, beside others that are
        read. The model itself is left to the first rule when a router ran, which its compiled code then
        holds a hook of."""
        try:
            if floats is not None and n > 0 and self.layer_names:
                size = n * len(self.layer_names) * (_SEEN + 1)
                seen = floats[:size].reshape(n, len(self.layer_names), _SEEN + 1)[:, :, _SEEN]
                self._layers_ever_read.update(int(row) for row in seen.amax(0).nonzero().reshape(-1).tolist())
            if firsts is None:
                firsts = self._layer_firsts()
            found = {
                name: first
                for row, (name, first) in enumerate(zip(self.layer_names, firsts))
                if first and name not in self._layers_not_read_written
                and (row not in self._layers_ever_read or first in (ACTIVATION_UNREAD, PARTIAL_UNREAD)
                     or first.endswith(COMPILED_UNREAD_SUFFIX))
            }
            late: dict[str, str] = {}
            judged = floats is not None and n > 0
            if routed or self._layers_ever_read or any(firsts):
                self._hooks_ran = True
            for unit, rows, how in self._compiled_before if judged else ():
                if any(row in self._layers_ever_read or firsts[row] for row in rows) or (routed and not unit):
                    continue
                where = f"the module {self._names.recorded(unit)!r}" if unit else "the model"
                for row in rows:
                    if self.layer_names[row] not in self._layers_not_read_written:
                        late.setdefault(self.layer_names[row], (
                            f"its forward hook ran on none of the first {n} steps recorded: {where} {how} before "
                            "tensorquill.init, and code compiled before a hook is put on does not hold it"
                        ))
            if judged and not self._hooks_ran and self._owner_seen and not self._layers_named:
                for name in self.layer_names:
                    if name not in self._layers_not_read_written:
                        late.setdefault(name, (
                            f"its output was read on none of the first {n} steps recorded, and no other watched "
                            "module's was, though an optimizer that holds the model's parameters was at work: the "
                            "model was not called on these steps, its forward calls none of them, or the code that "
                            "calls them was compiled before tensorquill.init, and code compiled before a hook is put "
                            "on does not hold it"
                        ))
            found.update(late)
        except Exception:  # noqa: BLE001  # the note is lost, never the block
            return {}
        self._layers_not_read_written.update(found)
        if late and not self._hooks_late_said:
            self._hooks_late_said = True
            names = sorted(late)
            shown = ", ".join(repr(name) for name in names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
            message = (
                f"TensorQuill is not reading the output of {len(names)} watched module(s) ({shown}): none was "
                f"read on the first {n} steps recorded. Code compiled before tensorquill.init does that: it "
                "holds only the hooks that were on a module when it was made, so call tensorquill.init before "
                "the model's first compiled call. A model that was not called on these steps, or whose forward "
                "calls none of them, reads the same. "
                "Their layer statistics are not recorded, and the first record names them under "
                "`layers_not_read`."
            )
            if say is None:
                _warn(message, stacklevel=5)
            else:
                say(message)
        return found

    def _say_router_problems(self, stacklevel: int, refusals: Mapping[str, str] | None = None,
                             say: Callable[[str], None] | None = None) -> None:
        for name, reason in (self._router_refusals() if refusals is None else refusals).items():
            with self._said_lock:
                if name in self._router_problems_said:
                    continue
                self._router_problems_said.add(name)
            message = f"TensorQuill is not counting the router {self._names.recorded(name)!r}: {reason}. Its expert loads are not recorded."
            if say is None:
                _warn(message, stacklevel=stacklevel)
            else:
                say(message)

    def _judge_index_ranges(self, counts: torch.Tensor, n: int) -> None:
        """Refuse a router whose expert ids reached n_experts on any step of this block: from its
        `indices=` function, or from the integer tensor in its output (the author's decision on C06).
        Ids below 0 are no assignment and are only counted (`moe_unassigned`). Read from the counts'
        slot for them (`_count_width`), already on the CPU: the check adds no transfer and no sync.
        Ids from `topk`/`argmax` of logits are always in range."""
        self._take_router_traced()
        offset = 0
        for name, spec in self._routers.items():
            width = _count_width(spec)
            size = n * width
            if not self._router_problems[name]:
                problem = _index_range_problem(spec, counts[offset : offset + size], n, self._steps,
                                               previous=self._router_forms.get(name))
                if problem is not None:
                    self._router_problems[name].append(problem)
            offset += size

    def _commit_scalars(self) -> None:
        """Append the pending scalars to the ring and count the committed step under the scalars lock."""
        locked = None
        try:
            locked = self._take()
            # A reentrant flush may already have taken the provisional step back.
            amp = next(reversed(self._ring_amp), None)
            if amp and amp.get("loss_log"):
                name = amp["loss_name"]
                mirrored = self._mirror_marks.get(("pending", self._steps_committed), {})
                if name not in self._pending_scalars or self._pending_scalars[name] is mirrored.get(name):
                    self._pending_scalars[name] = amp["loss_value"]
            self._ring_scalars.append(self._pending_scalars)
            self._pending_scalars = {}
            self._steps_committed += 1
        finally:
            if locked:
                self._give()
        if self._handed_checkpoints or self._deferred_saves:
            self._place_handed()

    def _take_back_locked(self, on_take_back: Callable[[], None]) -> list[str]:
        """Reset ring rows, counts, and pending values under the scalars lock, returning lost labels."""
        locked = None
        try:
            locked = self._take()
            cut, self._step_account.commit_cut = self._step_account.commit_cut, None
            checkpoint = self._pending_checkpoint
            if cut is not None:
                row, current, steps_committed, probe_off_written, _, _, baseline = cut
                if row < len(self._ring_checkpoint):
                    checkpoint = self._ring_checkpoint[row] or checkpoint
                for name in _RING_LISTS:
                    del getattr(self, name)[row:]
                self._next_step, self._steps_committed, self._probe_off_written = (
                    current, steps_committed, probe_off_written,
                )
                # The next weight check compares with the last one recorded, not with the one lost here.
                self._prev_weight, self._weights_not_exact = baseline
            self._cut_clip_sum()
            self._grads_recorded = self._clip_recorded = self._update_recorded = False
            on_take_back()
            self._grads_partial = self._read_all = self._by_hand = False
            self._read_now.clear()
            self._clip_unread = None
            self._spread_recorded, self._spread_scope, self._clip_step_calls = 0, None, 0
            self._clip_whole = None
            self._clip_compiled = False
            if self._clip_details is not None:
                self._clip_details = self._clip_details.next_step()
            self._reader_skipped = None
            self._optimizers_stepped = frozenset()
            self._updates_handed = None
            # The initial restore predates the interrupted update. Keep its load, never a
            # provisional optimizer snapshot taken during the failed update.
            load = None
            if self._resume_position and not self._steps_committed:
                load = checkpoint.get("load")
                self._pending_checkpoint.pop("load", None)
            lost = sorted(self._pending_scalars) + [
                f"the checkpoint note ({', '.join(sorted(self._pending_checkpoint))})" for _ in [0]
                if self._pending_checkpoint]
            self._unmark_saves()
            self._load_waiting = None
            self._pending_scalars, self._pending_checkpoint = {}, {}
            if load is not None:
                self._pending_checkpoint["load"] = load
                self._load_waiting = (None,)
                self._snapshot_due = True
                self._each_snapshot = {} if isinstance(load.get("optimizers"), list) else None
                self._each_lead_steps = 0
            return lost
        finally:
            if locked:
                self._give()

    def _cadence_probe(self) -> bool:
        if self._probe_ranks:
            return self._probe_fn is not None and self._step_ends % self.probe_every == 0
        return self._probe_fn is not None and self._cadence(self.probe_every)

    def _probe_held_phase(self, run: Callable[[], Any]) -> Any:
        """Run one probe across ranks with the heartbeat and the beat file saying `probe`, then the phase before: while
        a slower rank is awaited inside the probe's gathers the server reads a pause, not a hang."""
        beats = [b for b in (getattr(self._sink, "heartbeat", None), self._beat_file) if b is not None]
        for beat in beats:
            try:
                beat.set_phase("probe")
            except Exception:  # noqa: BLE001
                pass
        try:
            return run()
        finally:
            for beat in beats:
                try:
                    beat.set_phase(self._names.recorded(self._phase))
                except Exception:  # noqa: BLE001
                    pass

    def _probe_unrecorded(self) -> None:
        """At a step end whose record is not written (a stopped or closed session's, or one that raised), on a
        session whose probe runs on every rank: run the probe's pass all the same if it is due and was not run at this
        count, and drop what it gives, so the other ranks' probe gathers meet this rank's. Its errors are dropped too."""
        if self._probe_ranks and self._cadence_probe() and self._probe_passed_at != self._step_ends:
            try:
                self._run_probe()
            except Exception:  # noqa: BLE001  nothing is recorded any more
                pass

    def _run_probe(self) -> dict[str, Any]:
        """One run of the probe, with the devices the parameters are on; on a session whose probe runs on every rank,
        the coordinated pass, noted as run at this count of step ends and announced to the heartbeat."""
        devices = sorted({p.device for p in self._params}, key=str) or [self.device]

        target = _probe_target(self._model)
        if not self._probe_ranks:
            return run_probe(target, self._probe_fn, self._probe_state, devices)
        self._probe_passed_at = self._step_ends
        return self._probe_held_phase(
            lambda: run_probe(target, self._probe_fn, self._probe_state, devices, across_ranks=True))

    def _compare_not_run(self) -> dict[str, Any]:
        """The record's `replica_probe` when the activation compare is not made, with why."""
        return {"group": list(self._obs_group or []), "not_run": self._compare_off}

    def _probe(self) -> dict[str, Any]:
        """One probe pass, on the training thread at a step's end every `probe_every` steps. A probe that fails whole
        is kept, warned of and compared by its error's type's name alone: the message is never read here."""
        hooked = [b for b in (self._act, *self._counts_list, *self._entropy_list) if b.numel() > 0]
        versions = [b._version for b in hooked]
        state = self._probe_state
        state.reshard_failed, state.left_gathered = {}, []
        state.attention_restore_failed, state.attention_reader_failed = {}, {}
        try:
            given = input_signature(self._probe_input) if self._compare else None
            result = self._run_probe()
            if given is not None and isinstance(result.get("replica_probe"), dict):
                made = result["replica_probe"]
                result["replica_probe"] = {"group": list(self._obs_group or []), **{k: made[k] for k in (
                    "device", "device_name", "threads", "signature", "seed")}, "input": given,
                    "parameters": dict(self._compare_coverage), **{k: made[k] for k in ("buffers", "blocks", "unread")}}
            if self._probe_ranks and self._compare_off is not None:
                result["replica_probe"] = self._compare_not_run()
            for name, why in self._probe_state.histograms_unread.items():
                if name not in self._probe_unread_said:
                    self._probe_unread_said.add(name)
                    _warn(f"TensorQuill's probe reads no histogram of the block {name!r}: {why}. The probe's other "
                          "blocks are read; the record has no histogram for this one.", stacklevel=3)
            return result
        except Exception as error:  # noqa: BLE001
            _warn(f"TensorQuill probe failed and was skipped: {type(error).__name__}", stacklevel=3)
            failed: dict[str, Any] = {"error": type(error).__name__}
            if self._compare:
                failed["replica_probe"] = {"group": list(self._obs_group or []), "error": failed["error"]}
            elif self._probe_ranks and self._compare_off is not None:
                failed["replica_probe"] = self._compare_not_run()
            if state.reshard_failed:
                failed["reshard_failed"] = dict(state.reshard_failed)
            if state.attention_restore_failed:
                failed["attention_restore_failed"] = dict(state.attention_restore_failed)
            if state.attention_reader_failed:
                failed["attention_reader_failed"] = dict(state.attention_reader_failed)
            return failed
        finally:
            if hooked:
                torch._foreach_zero_(hooked)
                _restore_versions(hooked, versions)
            self._probe_gathered.update((id(p), p) for p in state.left_gathered)
            if state.reshard_failed:
                many = len(state.reshard_failed) != 1
                shown = ", ".join(f"{name} ({why})" for name, why in state.reshard_failed.items())
                _warn(f"TensorQuill could not shard again after the probe the FSDP2 unit{'s' if many else ''} {shown}:"
                      f" {'they hold their' if many else 'it holds its'} gathered parameters until FSDP2 shards"
                      f" {'them' if many else 'it'} again.", stacklevel=3)
            if state.attention_restore_failed:
                many = len(state.attention_restore_failed) != 1
                shown = ", ".join(f"{name} ({why})" for name, why in state.attention_restore_failed.items())
                _warn(f"TensorQuill's attention reader could not put back after the probe the module{'s' if many else ''}"
                      f" {shown}: {'they' if many else 'it'} may still hold what the reader switched"
                      f" {'them' if many else 'it'} to, and the evidence lists {'them' if many else 'it'} under not_checked"
                      " (attention_not_read) from this step on.", stacklevel=3)

    def _recorded_name(self, name: str, stacklevel: int) -> str:
        """`name` as the run records it (`capture_names`), said once in the session when a name was changed."""
        recorded = self._names.recorded(name)
        said = self._names.news(self._checkpoint_names.cleaned) if recorded != name else None
        if said:
            _warn(said, stacklevel=stacklevel)
        return recorded

    def rebaseline_frozen(self, reason: str = "rebaselined") -> None:
        """Declare that the frozen parameters were changed on purpose (`frozen_check=`): each watched tensor takes a
        new baseline at the next weight check, whose record says `declared: <reason>`, and the interval before it is
        not judged. For a restore or a merge made in a way the check does not see by itself (`load_state_dict`, a
        dtype or device change, a replaced parameter and unfreezing it see themselves). Nothing without the check."""
        watch = self._frozen_watch
        if watch is not None:
            watch.rebaseline(f"declared: {self._recorded_name(str(reason), stacklevel=3)}")

    @contextlib.contextmanager
    def frozen_change(self, reason: str) -> Iterator[None]:
        """`with session.frozen_change("adapter merge"):` around code that changes frozen parameters on purpose (a
        LoRA merge and unmerge, generation with merged weights): a weight check inside the block compares nothing and
        its record says `declared`, and after it every watched tensor takes a new baseline (`rebaseline_frozen`).
        Nothing without the check (`frozen_check=`)."""
        watch = self._frozen_watch
        if watch is None:
            yield
            return
        try:
            text = str(reason)
        except Exception:  # noqa: BLE001
            text = type(reason).__name__
        recorded = self._recorded_name(text, stacklevel=4)
        watch.begin_declared(text)
        try:
            yield
        finally:
            watch.end_declared(text, recorded)

    def flush(self) -> None:
        """Move the ring to the CPU and queue it for the sink, with the scalar-only records logged
        since the last block (`log(..., step=N)`). With no step in the ring they are queued alone,
        so an explicit `flush()` hands every pending record to the writer, as `close()` does. The
        writer thread writes them as it writes step records: `flush()` does not wait for the file.
        Called on another thread while the training thread ends a step, it returns at once and the training thread
        makes it when that step's end is over (`take_ring`); the session stays open."""
        if self._closed_call("flush()"):
            return
        try:
            if not self._step_account.take_ring("flush"):
                return
            skip, abandon = self._step_account.entered_inside_step_end("flush()")
            if skip:
                return
            self._take_traced_late()
            self._place_handed()
            self._ride_newest()
            self._flush(hold_newest=False)
            self._put_scalar_records()
            if abandon is not None:
                self._step_account.commit_abandoned = abandon
        finally:
            try:
                self._step_account.give_ring(flushing=True)
            except BaseException:
                self._step_account.give_ring(flushing=True)
                raise

    def _put_scalar_records(self) -> None:
        """Queue the scalar-only records no block of steps took, in a block with no steps (`_decode`).
        Nothing when none is pending. Never raises (BUG-03: it ran outside the
        guard `_flush` keeps, in `flush()` and `close()`): a value that fails as it is moved is left out
        by `_put`, and anything else that raises here stops capture, as a flush that raises does."""
        if not self._stopped and (self._scalar_records or (self._measurements and self._measurements.scalars)):
            try:
                if self._pinned_mode:
                    self._hand_over(self._put_scalar_records_pinned)
                    return
                self._hand_over(self._put, _Block.empty())
            except Exception as error:  # noqa: BLE001
                if _from_signal_handler(error):
                    raise
                self._stop(error, f"queuing the scalar-only records raised {_short(error)}", reason="flush_error")

    def _hand_over(self, hand: Callable[..., None], *args: Any, **kwargs: Any) -> None:
        """Run `hand`, which takes the ring (or the step kept back, or the scalar-only records) and queues it
        for the writer, its put the last thing it changes. An exception raised into this thread part way (a
        signal handler's, as in `_commit`) would leave the ring's lists part reset, or the item taken and not
        queued: the next block then raised IndexError on the writer, or its steps were lost. So when the
        exception came before the item was put, the ring is set back as it was, with the notes said once that
        the hand-over had taken, row 0 of the update ring if the hand-over had moved the newest step's row there
        (`_hold_newest`), and the pinned transfer it had started given back; the exception goes on, and the next
        flush (`close()`, the next step) hands the ring over again. One that came after the put leaves the
        hand-over done. When the queue's lock stayed taken, whether the item is in cannot be known: nothing is
        set back, so no step can be written twice nor a value land on another step's record, and capture stops
        (`_queue_lost`), so the block may be lost.

        Limits: a second exception raised into this thread while the ring is being set back leaves it part set
        back. On the training thread, once a block: nineteen attributes read and five small sets copied."""
        saved = [getattr(self, name) for name in _RING_STATE]
        notes_said = ("_grad_why_written",) if self._pinned_mode else _NOTES_SAID
        said = [getattr(self, name).copy() for name in notes_said]
        self._handing = self._launched = None
        self._update_moved = False
        outer, self._hand_over_saved = self._hand_over_saved, (threading.get_ident(), saved, said)
        frozen = [False]
        try:
            self._freeze_scalars(frozen)
            hand(*args, **kwargs)
        except BaseException:
            self._set_back_unless_put(saved, said)
            raise
        finally:
            self._hand_over_saved = outer
            if frozen[0]:
                self._thaw_scalars()

    def _set_back_unless_put(self, saved: list[Any], said: list[Any]) -> None:
        """`_hand_over`'s setting back: the ring as `saved` and `said` hold it, unless the item was put."""
        item = self._handing
        held = None if item is None else self._queue.holds(item)
        if held is None and item is not None:
            self._queue_lost()
        elif held and self._measurements is not None:
            self._measurements.commit(item.measurements)
        elif not held:
            notes_said = ("_grad_why_written",) if self._pinned_mode else _NOTES_SAID
            for name, value in zip(_RING_STATE + notes_said, saved + said):
                if name == "_scalar_records" and value is not self._scalar_records:
                    # A concurrent logger may already hold or have appended to the new list.
                    self._scalar_records[:0] = value
                else:
                    setattr(self, name, value)
            try:
                if self._update_moved and self._update_spare is not None:
                    self._ring_update[0].copy_(self._update_spare)
                if self._launched is not None:
                    self._launched.drop()
            except Exception:  # noqa: BLE001  the training's own exception is what goes on
                pass

    def _mend_abandoned_ring(self, current: int, committed: int, baseline: tuple[Any, Any]) -> None:
        for name in _RING_LISTS:
            del getattr(self, name)[:]
        self._next_step, self._steps_committed = current, committed
        self._prev_weight, self._weights_not_exact = baseline

    def _clear_ring_lists(self) -> None:
        names = _RING_LISTS
        for name in names:
            setattr(self, name, [])

    def _flush(self, *, hold_newest: bool) -> None:
        """Move the ring to the CPU and queue it (`_flush_ring`). An exception part way would leave
        the ring's lists longer than the ring and every later step raising (lane U5 saw an
        `IndexError` at each step after one raise here), so it stops capture instead (`_stop`),
        which clears the ring: nothing raises into training from here.

        What a compiled function logged late (`_late_traced`) is put on the newest step first, so
        every path that hands the newest step to the writer drains it (`WAVE_AL_CONTRACT.md` section
        4.8): `_commit`, `flush()`, `close()`, and `_take_unfrozen`, which writes the ring from the
        optimizer's pre-step hook before the next step ends. So a value in that buffer always belongs
        to a step not yet handed to the writer. Eager code only: nothing a traced function reads
        changes. After a stop nothing is drained: the value is lost with its step (a stated limit)."""
        if self._error is not None and not self._stopped:
            self._stop(self._error)
        if self._stopped or self._queue_ended:
            return
        if self._step_account.commit_abandoned is not None:
            self._step_account.mend_abandoned()
        self._take_traced_late()
        self._say_new_trainable()
        try:
            self._hand_over(self._flush_ring, hold_newest=hold_newest)
        except Exception as error:  # noqa: BLE001
            if _from_signal_handler(error):
                raise
            if self._queue_ended:
                return
            self._stop(error, f"moving a block of steps off the device raised {_short(error)}", reason="flush_error")

    def _take_unfrozen(self) -> None:
        """Start recording the parameters frozen at `init` that are trainable now (C12): from this
        step on, each has a gradient norm, a weight check and an update size, under its own name;
        the records before do not name it. The ring is written first (`_flush`), so every step in a
        block has the same parameters; the new ones go at the end of the buffers, so what is kept
        by position (the index cache, the parameters a weight check did not read exactly) stays
        right, and their first weight check compares with nothing. Said once in a warning.

        On the host, no read of a tensor: one pass over the parameters still frozen, on the lead's
        steps that read gradients or update sizes and in `record_grads`. Measured at 0.49 µs a
        parameter on a CPU under a load average of 157, so about 0.5 ms a step for 1,000 frozen
        tensors there; unloaded it was not measured. Nothing for a model with none frozen. The drift
        check across GPUs keeps the parameters chosen at `init`: each rank's observation names the
        same parameters on every step, and an explicit gather exchanges their count first.

        Not in the router-only mode (`capture="routers"`, no gradients, weight checks or update
        sizes on), a stated limit (SDK-01): there a hand `record_grads()` reads the parameters
        trainable at `init` only, and one frozen then and unfrozen later is never recorded and
        not warned of. To record such a parameter, use `capture="full"` or `grads=`."""
        if not (self.grad_every or self.weight_every or self.updates) or self._stopped:
            return
        try:
            if not any((param := ref()) is None or param.requires_grad for _, ref in self._frozen):
                return
            recorded = set(self.param_names)
            new: list[tuple[str, torch.Tensor]] = []
            still: list[tuple[str, weakref.ref[torch.Tensor]]] = []
            for name, ref in self._frozen:
                param = ref()
                if param is None:
                    continue
                if param.requires_grad and name not in recorded:
                    new.append((name, param))
                else:
                    still.append((name, ref))
        except Exception:  # noqa: BLE001
            return
        self._frozen = still
        if not new:
            return
        self._flush(hold_newest=False)
        if self._stopped:
            return
        try:
            self._add_params(new)
        except Exception as error:  # noqa: BLE001
            self._stop(error, f"adding the parameters unfrozen after init raised {_short(error)}", reason="flush_error")
            return
        self._new_trainable_said.update(name for name, _ in new)
        shown = ", ".join(repr(name) for name, _ in new[:5]) + (f" and {len(new) - 5} more" if len(new) > 5 else "")
        _warn(
            f"TensorQuill is recording the parameter{'s' if len(new) != 1 else ''} {shown} from step "
            f"{self._next_step}: trainable now, but frozen when the session started (unfrozen after "
            "tensorquill.init). The records before that step do not name it, and the drift check across "
            "GPUs compares only the parameters trainable at init.",
            stacklevel=4,
        )

    @torch.no_grad()
    def _add_params(self, new: list[tuple[str, torch.Tensor]]) -> None:
        """Append `new` to the recorded parameters and widen the buffers kept per parameter, with the
        ring empty (`_take_unfrozen`). The lists are replaced, not changed in place: a block already
        queued keeps the names it was made with (`_decode`)."""
        k = len(new)
        self._params = self._params + [p for _, p in new]
        self.param_names = self.param_names + [name for name, _ in new]
        self._reader_params = tuple(self._params)
        self._param_ids = {id(p) for p in self._params}
        self._param_index = {id(p): index for index, p in enumerate(self._params)}
        self._grad = torch.cat([self._grad, self._grad.new_zeros(k, self._grad.shape[1])])
        if self._ring_grad is not None:
            self._ring_grad = torch.cat(
                [self._ring_grad, self._ring_grad.new_zeros(self._ring_grad.shape[0], k, self._ring_grad.shape[2])],
                dim=1,
            )
        if self.updates:
            self._update = torch.cat([self._update, self._update.new_zeros(k, self._update.shape[1])])
            self._ring_update = torch.cat(
                [self._ring_update, self._ring_update.new_zeros(self._ring_update.shape[0], k, self._ring_update.shape[2])],
                dim=1,
            )
        if self._prev_weight is not None:
            self._prev_weight = torch.cat([self._prev_weight, self._prev_weight.new_full((k,), math.nan)])
        if self._weights_before is not None:
            self._weights_before = torch.cat([self._weights_before, self._weights_before.new_full((k,), math.nan)])
        self._updates_tracker.set_params(self._params, self._param_index, self.param_names)
        self._owned = weakref.WeakKeyDictionary()
        self._slice_table = slice_table(list(zip(self.param_names, self._params)))
        self._slices_written = None

    def _say_new_trainable(self) -> None:
        """Name once, in a warning, each parameter of the model that is trainable now and was not part
        of it when the session started (added or replaced since `init`): such a parameter has no
        gradient norm and no weight check. One frozen at `init` and unfrozen later is recorded from
        its first trainable step instead (`_take_unfrozen`), and said there. At a flush, at most once
        per `WEIGHT_EVERY` steps, and at close; on the host:
        one pass over the model's parameters, no read of a tensor (about 0.45 ms for 600 parameter
        tensors on a CPU, so under 10 µs a step). Not in the router-only mode, which records
        parameters only by a hand `record_grads()`, and those trainable at `init` only (SDK-01).

        The gathered parameters a probe left registered on a model sharded by FSDP2 (`probe._reshard`: the root
        unit's after a probe that raised, or a unit's whose `reshard()` raised) are not new: the scan holds its
        judgement of them while they are registered and judges the model's parameters as usual once they read
        sharded again. The pass after that is the next one due; a session closed before then says nothing of them."""
        if not (self.grad_every or self.weight_every):
            return
        if not self._closed and self._steps_committed < self._trainable_scan_at:
            return
        self._trainable_scan_at = self._steps_committed + WEIGHT_EVERY
        try:
            named = list(self._model.named_parameters())
            if self._probe_gathered:
                registered = {id(p) for _, p in named}
                self._probe_gathered = {key: p for key, p in self._probe_gathered.items() if key in registered}
            new = [
                name for name, p in named
                if p.requires_grad and id(p) not in self._param_ids and id(p) not in self._frozen_ids
                and id(p) not in self._probe_gathered and name not in self._new_trainable_said
            ]
        except Exception:  # noqa: BLE001
            return
        if not new:
            return
        self._new_trainable_said.update(new)
        shown = ", ".join(repr(name) for name in new[:5]) + (f" and {len(new) - 5} more" if len(new) > 5 else "")
        _warn(
            f"TensorQuill is not recording the parameter{'s' if len(new) != 1 else ''} {shown}: trainable now, "
            "but not part of the model when the session started (added or replaced after tensorquill.init). A "
            "session records the parameters the model had at init; to record these, close it and call "
            "tensorquill.init again.",
            stacklevel=4,
        )

    def _step_scalar_rows(self) -> list[dict[str, Any]]:
        """Reuse the writer's loss value. A late sum also stays out of the blocking scalar copy."""
        rows = self._ring_scalars
        for i, amp in enumerate(self._ring_amp):
            if not amp.get("loss_log"):
                continue
            name = amp["loss_name"]
            value = rows[i].get(name)
            if not isinstance(value, torch.Tensor):
                continue
            if rows is self._ring_scalars:
                rows = rows.copy()
            rows[i] = rows[i].copy()
            if value is amp["loss_value"]:
                del rows[i][name]
            else:
                rows[i][name] = _LossBatch([value])
        return rows

    def _gather_ring(
        self, moves: _Moves, *, n: int, hold_newest: bool, include_records: bool,
    ) -> tuple[dict[str, Any], tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any] | None]]]:
        """Collect all ring buffers and host lists for a flush, adding device tensors to `moves`."""
        has_act = self._act.numel() > 0
        has_grads = any(self._ring_grad_seen) and self._grad.numel() > 0 and self._ring_grad is not None
        floats: int | None = None
        parts = [self._ring_act[:n].reshape(-1)] if has_act else []
        if has_grads:
            parts.append(self._ring_grad[:n].reshape(-1))  # type: ignore[index]
        if self._passes is not None and not self._ring_counts:
            parts.insert(0, self._ring_passes[:n].reshape(-1).view(torch.float32))
        if parts:
            floats = moves.add(torch.cat(parts) if len(parts) > 1 else parts[0])
        counts = (moves.add(torch.cat([ring[:n].reshape(-1) for ring in self._ring_counts_list]))
                  if self._ring_counts else None)
        entropy = (moves.add(torch.cat([ring[:n].reshape(-1) for ring in self._ring_entropy_list]))
                   if self._ring_entropy_list else None)
        spread_seen = self._ring_spread_seen
        spreads = moves.add(self._ring_spread[:n]) if self._ring_spread is not None and any(spread_seen) else None
        obs_seen, scopes = self._ring_obs_seen, self._ring_scope
        observed = any(obs_seen) and self._ring_obs is not None and self._ring_obs_sig is not None
        obs = moves.add(self._ring_obs[:n]) if observed else None  # type: ignore[index]
        obs_sig = moves.add(self._ring_obs_sig[:n]) if observed else None  # type: ignore[index]
        clip_seen = self._ring_clip_seen
        clips = moves.add(self._ring_clip[:n]) if any(clip_seen) else None
        update_seen = self._ring_update_seen
        updates = moves.add(self._ring_update[:n]) if any(update_seen) else None
        amp_rows, raw_scalar_rows, checkpoint_rows, raw_data_rows = (
            self._ring_amp, self._ring_scalars, self._ring_checkpoint, self._ring_data
        )
        amps = _scalars_gather(_loss_rows(amp_rows), moves)
        scalar_rows = self._step_scalar_rows()
        scalars = _scalars_gather(scalar_rows, moves)
        checkpoints = _checkpoints_gather(checkpoint_rows, moves)
        data_rows = _data_gather(
            raw_data_rows, moves, from_signal=_from_signal_handler,
            pinned=self.pinned_flush and self._copier is not None and os.getpid() == self._pid,
        )
        records, observed = self._gather_scalar_records(moves, training=True) if include_records else (None, None)
        no_optimizer, grad_seen, weight_seen = self._ring_no_optimizer, self._ring_grad_seen, self._ring_weight_seen
        steps, lrs, stamps, waits, probes = (self._steps, self._ring_lr, self._ring_ts,
                                             self._ring_wait, self._ring_probe)
        act_size = self._act.numel() if has_act else 0
        data = {
            "n": n, "has_act": has_act, "act_size": act_size, "hold": hold_newest, "steps": steps, "lrs": lrs,
            "floats": floats, "counts": counts, "entropy": entropy, "spreads": spreads, "clips": clips,
            "clip_seen": clip_seen, "grad_seen": grad_seen, "weight_seen": weight_seen, "spread_seen": spread_seen,
            "scalars": scalars, "probes": probes, "stamps": stamps, "amps": amps, "data_rows": data_rows,
            "checkpoints": checkpoints, "waits": waits, "updates": updates, "update_seen": update_seen, "obs": obs,
            "obs_sig": obs_sig, "obs_seen": obs_seen, "scopes": scopes, "param_names": self.param_names,
            "no_optimizer": no_optimizer, "records": records, "measurements": observed,
            "update_why": dict(self._updates_tracker.why),
            "grad_why": self._new_grad_why(),
            "system": self._system.flush() if self._system is not None else None,
            "hook_refusals": ({name: found[0] for name, found in self._take_router_traced().items() if found}
                              if self._pinned_mode else None),
            "layer_firsts": self._layer_firsts() if self._pinned_mode else None,
        }
        return data, (raw_data_rows, raw_scalar_rows, amp_rows, checkpoint_rows)

    def _keep_newest_in_ring(
        self,
        data: dict[str, Any],
        raw_lists: tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any] | None]],
        *,
        hold_newest: bool,
        held_block: _Block | None = None,
        source: _Pending | None = None,
    ) -> None:
        """Reset the ring lists, retaining only the newest step when `hold_newest` is True."""
        self._clear_ring_lists()
        if not hold_newest:
            return
        n, act_size = data["n"], data["act_size"]
        raw_data_rows, scalar_rows, amp_rows, checkpoint_rows = raw_lists
        held_entry: dict[str, Any] = {"block": held_block, "act_size": act_size, "dirty": set(), "row": n - 1}
        if source is not None:
            held_entry["source"] = source
        self._held = held_entry
        self._steps, self._ring_lr, self._ring_ts = data["steps"][-1:], data["lrs"][-1:], data["stamps"][-1:]
        self._ring_data, self._ring_wait, self._ring_no_optimizer = (
            raw_data_rows[-1:], data["waits"][-1:], data["no_optimizer"][-1:],
        )
        self._ring_scalars, self._ring_amp = scalar_rows[-1:], amp_rows[-1:]
        self._ring_probe, self._ring_checkpoint = data["probes"][-1:], checkpoint_rows[-1:]
        self._ring_grad_seen, self._ring_weight_seen = data["grad_seen"][-1:], data["weight_seen"][-1:]
        self._ring_clip_seen, self._ring_spread_seen = data["clip_seen"][-1:], data["spread_seen"][-1:]
        self._ring_update_seen = data["update_seen"][-1:]
        self._ring_obs_seen, self._ring_scope = data["obs_seen"][-1:], data["scopes"][-1:]
        if self.updates and n > 1:
            self._move_newest_update(n)

    @staticmethod
    def _blocking_parts(moves: _Moves) -> list[torch.Tensor]:
        """Leave checkpoint snapshots for the writer and packed-only counts unresolved."""
        return [torch.empty(0, device="cpu") if i in moves.pinned_only
                else part if i in moves.counters else _cpu_copy(part)
                for i, part in enumerate(moves.parts)]

    def _flush_ring(self, *, hold_newest: bool) -> None:
        if self._step_account.probe_owed and not hold_newest:
            self._step_account.run_owed_probe()
        if self._held is not None:
            self._release_held()
            return
        n = len(self._steps)
        if n == 0:
            return
        moves = _Moves()
        data, raw_lists = self._gather_ring(moves, n=n, hold_newest=hold_newest,
                                            include_records=self._pinned_mode and not (hold_newest and n == 1))
        if self._pinned_mode:
            transfer = self._launched = self._launch(moves)
            item = _Pending("block", data, transfer)
            self._keep_newest_in_ring(data, raw_lists, hold_newest=hold_newest, source=item)
            if hold_newest and n == 1:
                return
            self._enqueue_pending(item)
            return
        values = self._blocking_parts(moves)
        block = self._assemble_block(data, values, on_writer=False)
        held_block: _Block | None = None
        if hold_newest:
            block, held_block = self._split_newest(block, data["act_size"])
        self._keep_newest_in_ring(data, raw_lists, hold_newest=hold_newest, held_block=held_block)
        if hold_newest and n == 1:
            return
        self._put(block)

    def _say_pinned_off(self, why: str, *, now: bool) -> None:
        """Turn the pinned copy off for the rest of the session (every later flush reads with a blocking
        copy; blocks are still settled on the writer, in order) and say so once: now, on the training
        thread, or from the writer through `_said_later`."""
        self.pinned_flush = False
        if self._pinned_off_said:
            return
        self._pinned_off_said = True
        message = (f"TensorQuill's pinned flush (pinned_flush=True) is off for the rest of this session: {why}. "
                   "Blocks of steps are moved off the device with a blocking copy instead, as with "
                   "pinned_flush=False; the records are the same.")
        if now:
            _warn(message, stacklevel=5)
        else:
            self._said_later.append(message)

    def _say_later(self) -> None:
        """Say, on the training thread, what the writer found to warn of on the pinned path."""
        while self._said_later:
            try:
                message = self._said_later.popleft()
            except IndexError:
                return
            _warn(message, stacklevel=4)

    def _pinned_wait_failed(self, error: BaseException) -> Callable[[torch.Tensor], torch.Tensor]:
        """On the writer: a copy's event could not be waited for. The path goes off, and the block is read
        from its staging tensor, which the session still holds, with a blocking copy on the writer."""
        self._say_pinned_off(f"waiting for a copy to pinned host memory raised {_short(error)}", now=False)
        return getattr(self._copier, "read", None) or (lambda staging: staging.cpu())

    def _launch(self, moves: _Moves) -> _Transfer:
        """Pack the session's device parts on its current stream for one pinned copy. A checkpoint
        snapshot on another device or left unpacked by a fallback stays on its device for the writer.
        Other unpacked parts use a blocking copy as on the ordinary flush."""
        parts = moves.parts
        copier = self._copier
        if not (self.pinned_flush and copier is not None and os.getpid() == self._pid):
            return _Transfer(self._blocking_parts(moves))
        layout: list[Any] = []
        packed: list[tuple[int, torch.Tensor]] = []
        size = 0
        for index, part in enumerate(parts):
            if part.device == self.device:
                nbytes = part.numel() * part.element_size()
                layout.append((size, nbytes, part.dtype, tuple(part.shape)))
                packed.append((size, part))
                size += -(-nbytes // _PINNED_ALIGN) * _PINNED_ALIGN
            else:
                layout.append(part if index in moves.counters else _cpu_copy(part))
        if not packed:
            return _Transfer(layout)
        try:
            staging = torch.empty(size, dtype=torch.uint8, device=self.device)
            for start, part in packed:
                producer = getattr(part, "_tensorquill_counter_stream", None)
                if producer is not None:
                    current = torch.cuda.current_stream(self.device)
                    if current != producer:
                        current.wait_stream(producer)
                        part.record_stream(current)
                flat = part.detach().reshape(-1)
                if flat.numel():
                    staging[start : start + flat.numel() * flat.element_size()].copy_(flat.view(torch.uint8))
            if self._pool is None:
                self._pool = _PinnedPool(copier)
            buffer, kept = self._pool.take(size)
            try:
                event = copier.copy(staging, buffer)
            except BaseException:
                self._pool.give(buffer, kept)
                raise
        except Exception as error:  # noqa: BLE001  never into training: this flush and the rest read now
            self._say_pinned_off(f"a copy to pinned host memory could not be made ({_short(error)})", now=True)
            return _Transfer(self._blocking_parts(moves))
        return _Transfer(layout, event=event, buffer=buffer, kept=kept, staging=staging, pool=self._pool)

    def _take_records(self, training: bool) -> tuple[list[dict[str, Any]], Any]:
        """First use during a handoff must wait for the next cut with its preceding ordinary logs."""
        active = self._measurements
        pending = []
        if self._scalar_records:
            locked = None
            try:
                locked = self._take()
                pending, self._scalar_records = self._scalar_records, []
            finally:
                if locked:
                    self._give()
        if active is None:
            return pending, None
        ordinary, observed = active.snapshot(training)
        return (pending + ordinary if pending else ordinary), observed

    def _gather_scalar_records(self, moves: _Moves, *, training: bool) -> tuple[Any, Any]:
        """Take the records for a pinned block, adding any scalar tensors to `moves`."""
        pending, observed = self._take_records(training)
        if not pending:
            return None, observed
        rows = [record["scalars"] for record in pending]
        if not any(isinstance(value, torch.Tensor) for row in rows for value in row.values()):
            return (pending, (rows, [])), observed
        try:
            return (pending, _scalars_gather(rows, moves)), observed
        except Exception:  # noqa: BLE001  as `_put`: each value on its own, one that fails left out (BUG-03)
            return (pending, (self._scalar_rows_one_by_one(pending), [])), observed

    def _enqueue_pending(self, item: _Pending) -> None:
        item.queued = True
        self._enqueue(item)

    def _gather_held_release(self, held: dict[str, Any], moves: _Moves) -> dict[str, Any]:
        """Collect fields and modified device slices for releasing the kept-back newest step."""
        dirty = held["dirty"]
        return {
            "act_size": held["act_size"],
            "checkpoints": _checkpoints_gather(self._ring_checkpoint, moves),
            "probes": self._ring_probe,
            "weight_seen": self._ring_weight_seen,
            "update_seen": self._ring_update_seen,
            "scalars": _scalars_gather(self._step_scalar_rows(), moves) if "scalars" in dirty else None,
            "amps": _scalars_gather(_loss_rows(self._ring_amp), moves) if "amp" in dirty else None,
            "updates": moves.add(self._ring_update[:1]) if "update" in dirty else None,
            "grad": moves.add(self._ring_grad[0, :, 2:]) if "grad" in dirty and self._ring_grad is not None else None,
            "gradread": (moves.add(self._ring_grad[held["row"], :, :2])
                         if "gradread" in dirty and self._ring_grad is not None else None),
            "obs": (moves.add(self._ring_obs[held["row"] : held["row"] + 1])
                    if "obs" in dirty and self._ring_obs is not None else None),
            "obs_sig": (moves.add(self._ring_obs_sig[held["row"] : held["row"] + 1])
                        if "obs" in dirty and self._ring_obs_sig is not None else None),
            "obs_seen": list(self._ring_obs_seen),
            "update_why": dict(self._updates_tracker.why),
            "grad_why": self._new_grad_why(),
        }

    def _put_scalar_records_pinned(self) -> None:
        """`_put_scalar_records` on the pinned path: a block with no steps, its tensors moved as a flush's."""
        moves = _Moves()
        records, observed = self._gather_scalar_records(moves, training=False)
        if records is not None or observed is not None:
            transfer = self._launched = self._launch(moves)
            self._enqueue_pending(_Pending("records", {"records": records, "measurements": observed}, transfer))

    def _settle_refusals(self, counts: torch.Tensor | None, n: int, steps: Sequence[int],
                         hook_refusals: Mapping[str, tuple[str, str | None]]) -> dict[str, str]:
        """Each router's refusal for this block, as `_judge_index_ranges` and `_router_refusals` make it on
        the blocking path: its first problem ever; the index ranges judged when the hooks had found none."""
        refused: dict[str, str] = dict(self._auto_refused)
        offset = 0
        for name, spec in self._routers.items():
            size = n * _count_width(spec)
            first = self._router_first.get(name)
            if first is None:
                first = hook_refusals.get(name)
                if first is None and counts is not None:
                    first = _index_range_problem(spec, counts[offset : offset + size], n, steps,
                                               previous=self._router_forms.get(name))
                if first is not None:
                    self._router_first[name] = first
            if first is not None:
                refused[name] = _refusal(self._names.recorded(name), spec, *first, device=self._counts[name].device,
                                         auto=self._auto_chosen.get(name))
            offset += size
        return refused

    def _attach_records(self, block: _Block, records: Any, values: list[torch.Tensor]) -> _Block:
        if records is None:
            return block
        pending, gathered = records
        rows = _scalars_settle(gathered, values)
        block.scalar_records = [{**record, "scalars": row} for record, row in zip(pending, rows) if row]
        return block

    def _assemble_block(self, d: dict[str, Any], values: list[torch.Tensor], *, on_writer: bool) -> _Block:
        """Assemble one `_Block` from gathered metadata and CPU tensors, shared by blocking and pinned flushes."""
        def get(key: str) -> torch.Tensor | None:
            return None if d[key] is None else values[d[key]]

        n = d["n"]
        floats, counts, spreads, clips, updates, obs, obs_sig, entropy = (
            get(key) for key in ("floats", "counts", "spreads", "clips", "updates", "obs", "obs_sig", "entropy")
        )
        passes = None
        if self._passes is not None:
            words = n * self._passes.buffer.numel()
            if counts is not None:
                counts, passes = counts[:-words], counts[-words:].view(n, -1)
            else:
                passes = floats[:2 * words].view(torch.int64).view(n, -1)
                floats = floats[2 * words:]
        amps = _scalars_settle(d["amps"], values)
        scalars = _scalars_settle(d["scalars"], values)
        reads = None if on_writer else []
        checkpoints = _checkpoints_settle(d["checkpoints"], values, reads)
        data_rows = _data_settle(d["data_rows"], values)
        skipped_no_opt = any(
            flag and not (amp and amp.get("step_skipped")) for flag, amp in zip(d["no_optimizer"], amps)
        )
        if on_writer:
            say = self._said_later.append
            refused = self._settle_refusals(counts, n, d["steps"], d["hook_refusals"])
            if counts is not None:
                self._say_router_problems(0, refusals=refused, say=say)
            if spreads is not None:
                self._say_replica_unread(spreads, d["spread_seen"], say=say)
            if skipped_no_opt:
                self._updates_tracker.note_no_optimizer(UPDATES_NO_OPTIMIZER, _NO_OPTIMIZER_WHY, late=True)
            update_why = self._updates_tracker.new_why(d["update_why"])
            layers_why = self._layers_not_read(
                floats if d["has_act"] else None, n, firsts=d["layer_firsts"], say=say,
                routed=bool(d["hook_refusals"]) or (counts is not None and bool(counts.any())))
        else:
            if counts is not None:
                self._judge_index_ranges(counts, n)
                self._say_router_problems(stacklevel=4)
            if spreads is not None:
                self._say_replica_unread(spreads, d["spread_seen"])
            if skipped_no_opt:
                self._updates_tracker.note_no_optimizer(UPDATES_NO_OPTIMIZER, _NO_OPTIMIZER_WHY)
            update_why = self._updates_tracker.unwritten_why()
            refused = self._router_refusals()
            layers_why = self._layers_not_read(
                floats if d["has_act"] else None, n,
                routed=any(self._router_problems.values()) or (counts is not None and bool(counts.any())))
        announce = {name: why for name, why in refused.items() if name not in self._router_refusals_written}
        self._router_refusals_written.update(announce)
        sources = self._moe_forms(counts, n, refused) if counts is not None else {}
        return _Block(
            steps=d["steps"], lrs=d["lrs"], floats=floats, counts=counts, spreads=spreads, clips=clips,
            clip_seen=d["clip_seen"], grad_seen=d["grad_seen"], weight_seen=d["weight_seen"],
            spread_seen=d["spread_seen"], scalars=scalars, probes=d["probes"], stamps=d["stamps"], amps=amps,
            data_rows=data_rows, checkpoints=checkpoints, checkpoint_reads=reads, waits=d["waits"], system=d["system"],
            refused=refused, announce=announce, updates=updates, update_seen=d["update_seen"],
            update_why=update_why, grad_why=d["grad_why"], obs=obs, obs_sig=obs_sig, obs_seen=d["obs_seen"],
            scopes=d["scopes"], param_names=d["param_names"], moe_source=sources, layers_not_read=layers_why,
            entropy=entropy, passes=passes,
        )

    def _patch_held_block(
        self, held: _Block, d: dict[str, Any], values: list[torch.Tensor], *, on_writer: bool,
    ) -> _Block:
        """Apply updates that arrived after a step was held back into its kept `_Block`."""
        held.checkpoint_reads = None if on_writer else []
        held.checkpoints = _checkpoints_settle(d["checkpoints"], values, held.checkpoint_reads)
        held.probes = d["probes"]
        held.weight_seen = d["weight_seen"]
        held.update_seen = d["update_seen"]
        if d["scalars"] is not None:
            held.scalars = _scalars_settle(d["scalars"], values)
        if d.get("amps") is not None:
            held.amps = _scalars_settle(d["amps"], values)
        if d["updates"] is not None:
            held.updates = values[d["updates"]]
        if d["grad"] is not None and held.floats is not None:
            weights = held.floats[d["act_size"] :].view(-1, 4)
            weights[:, 2:] = values[d["grad"]]
        if d.get("gradread") is not None and held.floats is not None:
            rows = values[d["gradread"]]
            held.floats[d["act_size"] :].view(rows.shape[0], -1)[:, :2] = rows
        if d.get("obs") is not None and d.get("obs_sig") is not None:
            held.obs, held.obs_sig, held.obs_seen = values[d["obs"]], values[d["obs_sig"]], d["obs_seen"]
        extra_why = (self._updates_tracker.new_why(d["update_why"]) if on_writer
                     else self._updates_tracker.unwritten_why())
        held.update_why = {**(held.update_why or {}), **extra_why}
        held.grad_why = {**(held.grad_why or {}), **d["grad_why"]}
        return held

    def _settle(self, item: _Pending) -> list[_Block]:
        """The writer's half of a pinned flush, in queue order: wait for the copy, then assemble `_Block`s."""
        if item.kind == "release":
            return self._settle_release(item)
        item.settled = True
        values = item.transfer.take(self._pinned_wait_failed)
        d = item.data
        if item.kind == "records":
            return [self._attach_records(_Block.empty(), d["records"], values)]
        block = self._assemble_block(d, values, on_writer=True)
        if d["hold"]:
            first, item.held = self._split_newest(block, d["act_size"])
            if d["n"] == 1:
                return []
            block = first
        return [self._attach_records(block, d["records"], values)]

    def _settle_release(self, item: _Pending) -> list[_Block]:
        """The held step's block: the half its flush kept (`item.source.held`), with what arrived since."""
        source = item.source
        if source is not None and not source.settled:
            self._settle(source)
        values = item.transfer.take(self._pinned_wait_failed)
        held = None if source is None else source.held
        if held is None:
            return []
        source.held = None  # type: ignore[union-attr]
        d = item.data
        patched = self._patch_held_block(held, d, values, on_writer=True)
        return [self._attach_records(patched, d["records"], values)]

    def _move_newest_update(self, n: int) -> None:
        """Row `n - 1` of the update ring, the step kept back, moved to row 0, its row now. Row 0 as it was is kept
        first (`_update_spare`), so a hand-over cut after the move and before its put sets it back (`_hand_over`):
        the block handed over again reads its first step's own update size. Two device copies of one row, no sync,
        once a block with `updates=True`."""
        row = self._ring_update[0]
        if self._update_spare is None or self._update_spare.shape != row.shape:
            self._update_spare = torch.empty_like(row)
        self._update_spare.copy_(row)
        self._update_moved = True
        row.copy_(self._ring_update[n - 1])

    def _split_newest(self, block: _Block, act_size: int) -> tuple[_Block, _Block]:
        """Split a CPU `_Block` into all steps except the newest, and the newest step."""
        n = len(block.steps)
        first: dict[str, Any] = {}
        held: dict[str, Any] = {}
        for key in ("steps", "lrs", "clip_seen", "grad_seen", "weight_seen", "spread_seen", "scalars", "probes",
                    "stamps", "amps", "data_rows", "checkpoints", "waits", "update_seen", "obs_seen", "scopes"):
            val = getattr(block, key)
            first[key], held[key] = val[:-1], val[-1:]
        if block.checkpoint_reads:
            first["checkpoint_reads"], held["checkpoint_reads"] = block.checkpoint_reads[:-1], block.checkpoint_reads[-1:]
        for key in ("spreads", "clips", "updates", "obs", "obs_sig", "passes"):
            rows = getattr(block, key)
            first[key], held[key] = (None, None) if rows is None else (rows[:-1], rows[-1:].clone())
        floats = block.floats
        if floats is None:
            first["floats"] = held["floats"] = None
        else:
            act = floats[: n * act_size].view(n, act_size)
            grad = floats[n * act_size :].view(n, (floats.numel() - n * act_size) // n)
            first["floats"] = torch.cat([act[:-1].reshape(-1), grad[:-1].reshape(-1)])
            held["floats"] = torch.cat([act[-1], grad[-1]])
        counts = block.counts
        if counts is None:
            first["counts"] = held["counts"] = None
        else:
            parts, offset = [], 0
            for ring in self._ring_counts.values():
                width = ring[0].numel()
                parts.append(counts[offset : offset + n * width].view(n, width))
                offset += n * width
            first["counts"] = torch.cat([part[:-1].reshape(-1) for part in parts])
            held["counts"] = torch.cat([part[-1] for part in parts])
        entropy = block.entropy
        if entropy is None:
            first["entropy"] = held["entropy"] = None
        else:
            rows = entropy.view(len(self._entropy_names), n, _ENTROPY_WIDTH)
            first["entropy"], held["entropy"] = rows[:, :-1].reshape(-1), rows[:, -1:].reshape(-1).clone()
        last = n == 1
        for key in ("announce", "update_why", "grad_why", "moe_source", "layers_not_read"):
            val = getattr(block, key)
            first[key], held[key] = (None, val) if last else (val, {})
        first["system"], held["system"] = None, block.system
        first["refused"] = held["refused"] = block.refused
        first["param_names"] = held["param_names"] = block.param_names
        return _Block(**first), _Block(**held)

    def _release_held(self) -> None:
        """Queue the step kept back when the ring last filled, with what arrived for it since."""
        held, self._held = self._held, None
        if held is None:
            return
        moves = _Moves()
        data = self._gather_held_release(held, moves)
        if self._pinned_mode:
            data["records"], data["measurements"] = self._gather_scalar_records(moves, training=True)
            transfer = self._launched = self._launch(moves)
            self._clear_ring_lists()
            self._enqueue_pending(_Pending("release", data, transfer, source=held["source"]))
            return
        values = self._blocking_parts(moves)
        block = self._patch_held_block(held["block"], data, values, on_writer=False)
        self._clear_ring_lists()
        self._put(block)

    def _mark_held(self, part: str) -> None:
        """The held step's device row `part` changed after it was read (`_release_held`)."""
        if self._held is not None:
            self._held["dirty"].add(part)

    def _put(self, block: _Block) -> None:
        """Hand a block to the writer thread, never waiting for it, attaching pending scalar-only records."""
        if self._stopped:
            return
        pending, block.measurements = self._take_records(bool(block.steps))
        if pending:
            rows = [record["scalars"] for record in pending]
            if any(isinstance(value, torch.Tensor) for row in rows for value in row.values()):
                try:
                    rows = _scalars_to_cpu(rows)
                except Exception:  # noqa: BLE001  never into training, `flush()` or `close()` (BUG-03)
                    rows = self._scalar_rows_one_by_one(pending)
            block.scalar_records = [{**record, "scalars": row} for record, row in zip(pending, rows) if row]
        self._enqueue(block)

    def _enqueue(self, item: Any) -> None:
        """`_put`'s hand-over, for a block or a pinned path's item (`_Pending`): never waits while training."""
        if self._queue_ended:
            return
        if self._close_blocks is not None:
            self._close_blocks.append(item)
            if self._measurements is not None:
                self._measurements.commit(item.measurements)
            return
        self._handing = item
        done = self._queue.offer(item, 0.0 if self._close_by is None else max(self._close_by - time.monotonic(), 0.0))
        if done == "put":
            if self._measurements is not None:
                self._measurements.commit(item.measurements)
            return
        if isinstance(item, _Pending):
            item.queued = False
            item.transfer.drop()
            if item.source is not None and not item.source.queued:
                item.source.transfer.drop()
        if done == "locked":
            self._queue_lost()
            return
        blocks = self._queue.maxsize
        if self._close_by is not None:
            self._stop(RuntimeError(f"the writer had not made room for the last block within {CLOSE_SECONDS:g} s "
                                    "at close"), reason="close_timeout")
            return
        cause = ("for example on a stalled network filesystem (pass sink=tensorquill.JsonlSink(path) on "
                 "local disk)")
        self._stop(RuntimeError(
            f"the writer fell {blocks} blocks ({_queue_rings(self.every) * self.every} steps) behind training, "
            f"{cause}"
        ), reason="writer_behind")

    def _queue_lost(self) -> None:
        """The writer queue's lock stayed taken (`_WriterQueue._lock_lost`): capture stops, with one warning, and
        nothing waits on that lock again (`_stop` and `close()` put through `offer`). The writer, a daemon
        thread, stays blocked on it, and `close()` waits for it only within its bound: the writer never ends, so no
        stop notice is written and the file reads as cut off (`not_closed`), never as closed."""
        self._lock_gone = True
        self._stop(RuntimeError(
            f"the writer queue's lock stayed taken for {QUEUE_LOCK_SECONDS:g} s, as an exception raised into the "
            "training thread inside the queue's put can leave it"), reason="flush_error")

    def _scalar_rows_one_by_one(self, pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The scalar-only records' values when moving them off the device together raised: each tensor
        moved on its own, and one whose move raises left out of its record, the others kept, as a gradient
        whose norm raised is left out on its own (`record_grads`). Said once per session in a warning
        that names the first value left out. Capture goes on: a value of a scalar-only record is not a
        block of steps, so neither the steps after it nor the end marker at `close()` is lost (BUG-03:
        the move raised out of `flush()` and `close()`, which then wrote no end marker and left the
        writer thread running). A value `log` cannot read at all (on `meta`, nested, sparse) is refused
        at the call (`_value_unread`); this is for one that fails as it is moved."""
        rows: list[dict[str, Any]] = []
        left_out: list[tuple[Any, str, BaseException]] = []
        for record in pending:
            row: dict[str, Any] = {}
            for name, value in record["scalars"].items():
                if isinstance(value, torch.Tensor):
                    try:
                        value = _scalars_to_cpu([{name: value}])[0][name]
                    except Exception as error:  # noqa: BLE001
                        left_out.append((record.get("step"), name, error))
                        continue
                row[name] = value
            rows.append(row)
        if left_out and not self._scalars_unread_said:
            self._scalars_unread_said = True
            step, name, error = left_out[0]
            more = f", and {len(left_out) - 1} more" if len(left_out) > 1 else ""
            _warn(
                f"TensorQuill left out the value {name!r} logged at step {step} ({_short(error)} as it was moved off "
                f"the device){more}: the rest of each record is written, and capture goes on. Said once per session.",
                stacklevel=4,
            )
        return rows

    @property
    def _stop_step(self) -> int | None:
        """The step a stopped session names: the last step of the last block its sink took (`_drain`), or None when
        it took none or capture has not stopped. Never the last step committed: the steps a failed sink left in
        the queue, and those not yet handed over, are stored nowhere. Final once the writer has ended, which is
        when the stop notice is written; a beat told at the stop, with the writer still on what was queued,
        names what was written by then. A write that raised may still have left some of its own block's records
        in the file, so the file can hold more than this says, never less."""
        return self._written_step if self._stopped else None

    def _stop(self, cause: BaseException, what: str | None = None, reason: str | None = None, *,
              said: str | None = None) -> None:
        """Stop capture for the rest of the session, on the training thread, and say so once.

        The author's decision on C03: a sink that fails, or a writer a full queue behind, stops
        capture; nothing is raised into training and nothing waits. The cause is kept as
        `writer_error`. Every public entry point then returns at once (`_closed_call`), except
        what the heartbeat reads (`set_phase`, `tick`, `phase`). The forward hooks stay: a flag
        they read under `torch.compile` would be guarded, and flipping it would recompile; their
        buffers are never read again. The clipping and loader hooks come off. The optimizer hooks
        become no-ops (taking them out now could be inside PyTorch's loop over them, which would
        raise) and `close()` removes them; with a `replica_group` too, since the scheduled check
        issues no collective a stopped rank would have to keep entering. On a session whose probe
        runs on every rank of a model sharded across ranks they stay, with the scaler's watch, also
        after `close()`, so the steps go on being counted and the probe run at its steps (`_probe_unrecorded`). `close()` then writes no
        end marker but a stop notice (`sink.write_stop_notice`, `WAVE_AS_CONTRACT.md` section 5.1), so
        the file reads as `capture_stopped`, never as closed; a file whose notice could not be written,
        or that grew past it, reads as cut off.

        A streamed session's heartbeat is told (contract 3): every later beat carries
        `capture_stopped` with `reason`, a short word (`sink_error`, `writer_behind`, `close_timeout`,
        `flush_error`, `disk_reserve`), and the next beat goes at once. The step told there, in the stop
        notice and at the stream's end is the last step written, not the last committed (`_stop_step`).

        `said` replaces the whole warning: `init` gives its own when no records file could be opened
        (`_open_records_file`), since there is then no file for an end marker or a stop notice to go beside."""
        if self._stopped:
            return
        if cause is self._error and self._error_said is not None and what is None:
            what, reason = self._error_said[0], reason or self._error_said[1]
        self._stopped = True
        self.writer_error = _without_traceback(cause)
        self._stop_reason = reason or ("sink_error" if cause is self._error else "stopped")
        for beat in (getattr(self._sink, "heartbeat", None), self._beat_file):
            if beat is None:
                continue
            try:
                beat.stop_capture(self._stop_reason, step=self._stop_step)
            except Exception:  # noqa: BLE001  a beat that cannot be told is the server's limit, not training's
                pass
        self._clear_ring_lists()
        held, self._held = self._held, None
        source = held.get("source") if held else None
        if source is not None and not source.queued:
            source.transfer.drop()
        self._step_account.clear_on_stop()
        self._scalar_records = []
        if self._measurements is not None:
            self._measurements.discard()
        if not self._lock_gone:
            self._queue.offer(None)
        for undo in (lambda: _unwatch_clipping(self), lambda: datawait.unwatch(self), self._unwatch_mirror):
            try:
                undo()
            except Exception:  # noqa: BLE001
                pass
        self._silence_optimizer_hooks()
        try:
            if not self._probe_ranks:
                self._step_account.unwatch_scaler()
        except Exception:  # noqa: BLE001
            pass
        on_writer = cause is self._error
        interrupt = None
        if what is None:
            try:
                what = f"its sink raised {_short(cause)}" if on_writer else _message(cause)
            except BaseException as error:
                interrupt = error
                kind = type(cause).__name__[:200]
                what = f"its sink raised {kind}" if on_writer else kind
            if what is None:
                what = type(cause).__name__
        if on_writer or reason == "sink_error":
            kept = "the records written before that are kept, the steps still queued for the writer are passed over"
        elif reason == "close_timeout":
            kept = ("the writer has not finished, so the steps already handed to it are written only as far as it "
                    "gets before the process ends")
        else:
            kept = ("the steps already handed to the writer are written only as the sink takes them, and close() "
                    f"waits no more than {STOPPED_CLOSE_SECONDS:g} s for it, so those it has not taken when the "
                    "process ends are lost")
        _warn(
            said if said is not None else
            f"TensorQuill stopped capturing for this session: {what}. Training goes on and does not wait; {kept}, "
            + STOP_SAID,
            stacklevel=4,
        )

        if interrupt is not None:
            if not self._closed:
                raise interrupt
            if threading.current_thread() is not self._closer:
                self._close_interrupt = interrupt

    def _count_stopped(self, step: int | None) -> None:
        """A step ended on a stopped session (`session.step()`, or a hook that ran before it was
        made a no-op): only the count goes on. Nothing is gathered: the scheduled check issues no
        collective, so a stopped rank leaves no other rank waiting."""
        current = self._next_step if step is None else step
        self._step_account.stepped = self._step_account.foreign_stepped = False
        self._spread_recorded = 0
        self._spread_scope = None
        self._next_step = current + 1

    def _gather_and_drop(self, group: Any) -> None:
        """An explicit `record_replica_spread(group)` on a rank that records nothing (a stopped
        session, or one that compares no parameter): the other ranks are entering the exchange and
        maybe the gather too, so this one takes part and drops the result."""
        try:
            spread_buf, _ = self._ensure_spread_buffers()
            _spread_and_unread(self._replica_params, group, projection=self._replica_projection,
                               device=spread_buf.device)
        except Exception:  # noqa: BLE001
            pass

    def set_phase(self, phase: str = "train") -> None:
        """Say what the process is doing: `"train"` (the default), `"eval"`, `"checkpoint"`, or
        any short word. While it is not `"train"` and its heartbeats go on, the server does
        not call the missing steps a hang. Under `"eval"`, a forward in eval mode or without
        gradients is also left out of the records (`_evaluating`); without it, only one with
        both. With `data_wait`, the time from a change away from `"train"` to the change back is
        left out of the next step's `step_time`, as its fetches are of `data_wait` (`datawait.py`);
        a phase still not `"train"` when a step ends is taken as training, and that time counts.
        The phase goes to the heartbeat (with `endpoint=`) and to the beat file (`beatfile.py`, a
        session with a records file), each written from its own thread."""
        if self._closed:
            return
        if self._data_timing and (phase == "train") != (self._phase == "train"):
            now = time.perf_counter()
            if phase != "train":
                self._pause_began = now
            elif self._pause_began is not None:
                self._paused_seconds += now - self._pause_began
                self._pause_began = None
        self._phase = phase
        self._evaluating.on = phase == "eval"
        heartbeat = getattr(self._sink, "heartbeat", None)
        if isinstance(phase, str):
            phase = self._recorded_name(phase, stacklevel=3)
        if heartbeat is not None:
            heartbeat.set_phase(phase)
        if self._beat_file is not None:
            self._beat_file.set_phase(phase)

    def tick(self) -> None:
        """Show the server that work is going on during a pause, for example once per
        evaluation batch. A pause whose work stops moving is reported as a suspected hang;
        one that keeps ticking is not limited. The Lightning and Hugging Face callbacks tick
        for you. Cheap: it only adds one to a counter."""
        if self._closed:
            return
        self._ticks += 1

    def watch_loaders(self) -> bool:
        """Record the host time this thread spends in `next()` on any PyTorch `DataLoader`
        during training, as `data_wait` on each step, until the session closes or `unwatch_loaders()`. See
        `tensorquill.datawait`. `init(..., data_wait=True)` calls it. Returns True when this call started the
        timing, and False when the session already timed its loaders, is closed or its capture stopped, so a
        caller undoes with `unwatch_loaders()` only what it started."""
        if self._closed_call("watch_loaders()"):
            return False
        started = self not in datawait._watching
        if started:
            self._timed_before_loaders = self._data_timing
        self._start_data_timing()
        datawait.watch(self)
        return started

    def unwatch_loaders(self) -> None:
        """Undo `watch_loaders()`: the `DataLoader` timer stops counting for this session, and unless the session
        recorded `data_wait` before the `watch_loaders()` that started the timer (through `time_data`), its steps
        carry no `data_wait` again, the step under way too. A `time_data` iterator made after that
        `watch_loaders()` then stops counting as well; call `time_data` again to time it. `watch_loaders()` turns
        the timer on again; when the timing was off in between, the first step after it has only the fetches made
        since and no `step_time`. When the session did record `data_wait` before, the timing stays on, so a
        stretch between `unwatch_loaders()` and `watch_loaders()` is in the next step's `step_time`; mark such
        a stretch with `phase("eval")` instead.
        A loader fetch still under way is discarded even if watching restarts before it finishes.
        Nothing on a session whose loaders are not timed, or a closed one (closing took the timer off)."""
        if self._closed or self not in datawait._watching:
            return
        datawait.unwatch(self)
        if not self._timed_before_loaders:
            self._data_timing = False
            self._pending_data_wait = 0.0

    def time_data(self, iterable: Any) -> "datawait.TimedData":
        """`for batch in session.time_data(loader):` records the host time spent fetching each
        batch, as `data_wait` on each step. Move the batch to the device after this, outside
        the timer. For loops whose loader is not a PyTorch `DataLoader`; with one,
        `watch_loaders()` does the same without changing the loop. On a closed session it
        returns `iterable` itself, untimed."""
        if self._closed_call("time_data()"):
            return iterable
        return datawait.TimedData(iterable, self)

    def _start_data_timing(self) -> None:
        if not self._data_timing:
            self._data_timer_generation += 1
            self._data_timing = True
            self._pending_data_wait = 0.0
            self._last_step_clock = None
            self._paused_seconds = 0.0
            self._pause_began = time.perf_counter() if self._phase != "train" else None

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """`with session.phase("eval"): ...` marks a stretch with no training steps, and goes
        back to the phase it interrupted afterwards, even if the block raises. On a closed
        session, or one closed inside the block, it marks nothing."""
        if self._closed:
            yield
            return
        previous = self._phase
        self.set_phase(name)
        try:
            yield
        finally:
            if not self._closed:
                self.set_phase(previous)

    @property
    def current_phase(self) -> str:
        """The phase the session is in: what `set_phase` or the innermost `phase(...)` still open set, `"train"`
        at first, and `"not_a_step"` while a `not_a_step()` marker opened in `"train"` is open. A read alone:
        from any thread, on a closed session too, it changes nothing, never raises and says nothing. A read
        from another thread may see the phase just before or just after a change made at the same time."""
        return self._phase

    @property
    def closed(self) -> bool:
        """Whether `close()` (or the end of `with session:`, or the interpreter's exit) has closed the session.
        A session whose capture stopped (`stop(error)`, or a sink that failed) stays open until it is closed. A
        read alone, as `current_phase` is."""
        return self._closed

    def state_dict(self) -> dict[str, Any]:
        """A copy of committed progress for a full training checkpoint, or {} when unavailable."""
        account = self._step_account
        step = self._next_step
        if (self._closed_call("state_dict()") or account.commit_cut is not None or account.step_depth
                or account.update_pending or account.commit_abandoned is not None or step >= 2**63
                or self._error is not None or step != self._next_step):
            return {}
        return {"version": 1, "run_id": self.run.run_id, "next_step": int(step)}

    @property
    def next_step(self) -> int:
        """The number the next step ended without `step=` takes: `init`'s `start_step` at first, one more than
        the last step ended after that (one ended with `step=N` makes it N + 1), and the same number again after a
        step end cut short and taken back. It follows the session's count also where no record is written (a
        stopped session, or a closed one that goes on counting for the probe on every rank; any other closed
        session counts no more), and is not the count of steps recorded. A read
        alone, as `current_phase` is: it never moves or reserves a step, and a read from another thread may see
        the number just before or just after a step that ends at the same time."""
        return self._next_step

    def not_a_step(self) -> NotAStep:
        """Mark what runs from this call until the marker's `end()` as no step: a forward and backward that trains
        nothing, such as the warm-up batch a trainer runs before its first step to compile the model (OLMo-core's
        dry run). `with session.not_a_step(): ...` ends it at the block's end, also when the block raises;
        `marker = session.not_a_step()` and later `marker.end()` fit where no block does (a framework's callbacks).

        The hooks run inside it as anywhere, so a model compiled in place is traced with them at its first call
        there, and nothing they or this session's calls gather inside it reaches a record: the layer statistics
        (their largest magnitude too), the router counts and token entropy, the token and batch statistics noted
        with `data()` (so also by `watch_loader`), the gradient norms `record_grads()` reads, a total given to
        `record_grad_norm()`, the update sizes `record_updates()` reads and the replica spread. At its end the step
        in progress holds again what it held when the marker opened, so a marker opened between two microbatches
        keeps the first. The step count does not move. While it is open the phase is `"not_a_step"` (when it was
        `"train"`; another phase is left as it is): a fetch inside it is no `data_wait`, its time is left out of
        the next step's `step_time`, and the heartbeat and the beat file say `not_a_step`, which the server reads
        as a pause, not a hang. Not left out: a value given to `log()` without `step=`, which goes on the next
        step's record as one logged before that step's forwards does (give `step=` for a value of the warm-up
        itself), a checkpoint noted with `checkpoint()`, and what is said once of a layer, a router or a parameter
        that cannot be read.

        A step that ends while it is open (`step()`, `record_step()`, or with automatic steps `optimizer.step()`
        or `scaler.update()`) ends it first, with one warning: nothing that ran inside it is on that step's
        record, which holds what was gathered before the marker opened, and the step is numbered and recorded as
        any other. `close()` ends it too. A second `not_a_step()` while one is open marks nothing (the first one's
        end decides), nor does one on a closed session or one whose capture has stopped. Nothing of its own is
        raised into training: an error in it stops capture with one warning, and an exception raised inside a
        `with` block comes out unchanged, after the marker has ended.

        Its cost: at its start a copy on the device of the step's buffers (the layer statistics, router counts and
        the gradient, total-norm and update-size sums), at its end one copy back; nothing in a hook, and no wait for
        the device."""
        if self._closed_call("not_a_step()") or self._not_a_step is not None:
            return NotAStep()
        marker = NotAStep(self)
        try:
            marker._begin()
        except Exception as error:  # noqa: BLE001  never into training
            marker._session = None
            self._stop(error, f"session.not_a_step() raised {_short(error)}")
            return NotAStep()
        self._not_a_step = marker
        return marker

    def _closed_call(self, what: str) -> bool:
        """Whether the session is closed, so the public call `what` must do nothing. A closed
        session's writer thread has stopped: a step or flush queued for it would fill the writer's
        bounded queue and then wait for good (`_put`). So every public entry point returns at once
        on a closed session: no raise, nothing queued, and no warning, but for a checkpoint save
        handed over from another thread, which its caller says once (`_refuse_late_save`, through
        `_warn`, which logs instead of raising under `python -W error`). `what` names the call for a
        reader of this code. A session whose capture stopped (`_stop`) is the same state for these
        calls: its one warning was given when it stopped."""
        return self._closed or self._stopped or self._step_account.ring_timeout is not None

    def _unwatch_mirror(self) -> None:
        """Stop mirroring tracker scalars into this session (`mirror.py`), taking the wrappers out
        when it was the last session to mirror. Nothing when it never mirrored or the module was
        never loaded."""
        mirror = sys.modules.get(__package__ + ".mirror")
        if mirror is not None:
            mirror.unwatch(self)

    def stop(self, error: BaseException) -> None:
        """Stop capture for the rest of this session because `error` was raised by the caller's own code around
        TensorQuill (a framework integration's callback, say), and say so once in a warning that names it.

        Capture stops as it does when its sink fails: training goes on and does not wait, every public call then
        returns at once, the steps already handed to the writer are written as the sink takes them (`close()`
        waits `STOPPED_CLOSE_SECONDS` for it, so a sink slower than that loses the rest when the process ends),
        and `close()` leaves a stop notice beside the records file instead of the end marker, so the file reads
        as `capture_stopped`, never as closed. On a session that is closed or whose capture has already stopped it
        does nothing and says nothing. Never raises; under `python -W error` the warning is logged on the
        `tensorquill` logger instead.

        A loop that ends its steps by hand (`auto_step=False`) goes on calling `step()` or `record_step()` after a
        stop, once per step as before: they record nothing, and the stopped session counts its steps. On a model
        sharded across ranks whose probe runs on every rank that count decides the probe's steps, and a rank that
        stopped calling `step()` would leave the other ranks waiting in their next probe.
        """
        if self._closed or self._stopped:
            return
        try:
            self._stop(error, f"the code around it raised {_short(error)}")
        except Exception:  # noqa: BLE001  stopping never fails the training it serves
            pass

    @property
    def _model(self) -> Any:
        """The model the session was made on; None once a closed session that holds it weakly
        (`_count_on_after_close`) has seen it collected."""
        held = self._model_held
        return held() if isinstance(held, weakref.ref) else held

    def _count_on_after_close(self) -> None:
        """Keep this closed session counting its step ends and running the probe's pass with the other ranks, as
        long as its model lives and no new session is made on it, without keeping the model alive: the session
        holds the model, its parameters and the update tracker's parameters weakly or not at all from now on, and
        when the model is collected its optimizer hooks and scaler watch come off and the session is let go
        (`_retire_counting_sessions`). Never raises."""
        try:
            model = self._model_held
            self._model_held = weakref.ref(model)
            _counting_after_close[self] = weakref.finalize(model, _retire_counting_session, self)
            self._params = []
            self._replica_params = []
            self._updates_tracker.set_params([], self._param_index, self.param_names)
        except Exception:  # noqa: BLE001  the session then keeps the model until a new session on it
            pass

    def _silence_optimizer_hooks(self) -> None:
        if not self._probe_ranks:
            for handle in self._optimizer_handles:
                handle.silence()

    def _close_after_step(self, exception: BaseException | None, seconds: float | None) -> None:
        """Finish a joined caller's close without making the optimizer wait for the writer."""
        self._silence_optimizer_hooks()
        self._close_blocks = []
        self.close(_exception=exception, _seconds=seconds)

    def _optimizer_still_stepping(self) -> bool:
        """A later optimizer hook may repeat the close before PyTorch finishes iterating its hooks."""
        wrapper = self._step_account.closing_wrapper
        if wrapper is None:
            return False
        try:
            frames = sys._current_frames()
        except Exception:  # Leave the hooks silent if an audit hook refuses the check.
            return True
        for frame in frames.values():
            while frame is not None:
                if frame.f_code is wrapper:
                    return True
                frame = frame.f_back
        return False

    def close(self, *, _exception: BaseException | None = None, _seconds: float | None = None) -> None:
        """Flush what is left and stop the writer. Forward hooks stay on the model, because
        removing a hook from a compiled module triggers a recompile; from here they do nothing more
        in eager mode, and the next session on the model with the same options takes them over
        (`_Hooks`). Once the records file is
        closed and complete, `<name>.end.json` is left beside it (`sink.write_end_marker`), so a
        reader can tell this run from one that was killed. A streamed session's sender is given the
        rank's end first (`_end_state`), which its own close sends on the stream (`WAVE_AS_CONTRACT.md`
        section 9). The beat file's thread is stopped, and the file stays with its last beat. A
        session still open when the interpreter exits is closed by `_close_open_sessions`.

        An exception in flight at the call (in a `finally` or an `except` block) is the outcome, as inside `with
        session:`. Not one that was in flight already when the session was made (a retry inside an `except`), nor a
        `StopIteration`, which a loop over a loader ends with.

        In a process forked from the one that made the session, it touches nothing the parent
        owns (SDK-07): the child's session is closed and the child's own hooks come off, and
        nothing is flushed, queued, written or closed, and no end marker is left, so the parent's
        session and its file are as they were. A fork has no writer thread, so what the child
        recorded is not written: a child that should record calls `tensorquill.init` itself, with
        a records file of its own. As wandb does for a run, the session keeps its creator's
        process ID; it installs no fork handler, which would be the whole process's. Not covered:
        a fork made while the parent's writer was in the middle of a write, whose unflushed part
        the child's interpreter may still write at its own exit (a `sink.py` matter).

        A sink failure never raises into training. An interrupt while reading its message comes out
        after cleanup unless training already raised. A sink that fails here, or a writer that
        has not finished within `CLOSE_SECONDS`, stops capture (`_stop`), as during training: one
        warning, `writer_error` set, and no end marker but a stop notice beside the file, with the
        stop's reason and step (`sink.write_stop_notice`, written from a thread of its own and waited
        for `STOPPED_CLOSE_SECONDS` at most), so it reads as `capture_stopped`. After a stop
        the writer, which may be stuck in the sink, is waited for `STOPPED_CLOSE_SECONDS` at most;
        a sink still in a write is not closed under it (only a stream's heartbeat and sender are
        stopped), and the writer, a daemon thread, does not hold the process. Inside `with
        session:` the training's own exception comes out unchanged.

        A scalar still pending here with no step in memory to take it is said to be left out once
        the writer has ended, and not at all when capture has stopped by then (`_no_step_for`): the
        stop's warning is then the one thing `close()` says, whether the sink's failure came before
        `close()` or during it.

        On a model sharded across ranks whose probe runs on every rank, a rank that closes its session
        while the others train on keeps what a stopped session keeps: its optimizer hooks and its
        scaler's watch stay, its step ends (automatic, or its own `step()` and `record_step()`) are
        still counted, and at each probe step it runs the probe's pass with the others and records
        nothing, so their probes do not wait for it. So does every rank's closed session when all of them have
        closed and the job trains on with the same model: each goes on gathering the whole model at every probe
        step. A new session on the same model takes those hooks off (`_retire_counting_sessions`), as soon as it
        starts to be made, also when making it raises; so does the model's collection, since from its close the
        session holds the model weakly and keeps none of its parameters. A forked child's close takes them off at
        once: a fork is no rank of the job."""
        if _exception is None:
            found = sys.exc_info()[1]
            if id(found) != self._raised_before and not isinstance(found, StopIteration):
                _exception = found
        closer = self._closer
        if closer is not None and closer is not threading.current_thread() and os.getpid() == self._pid:
            if closer.ident is None or threading.current_thread() is self._worker or self._optimizer_still_stepping():
                return
            closer.join(CLOSE_SECONDS if _seconds is None else _seconds)
            if closer.is_alive():
                return
            self._closer = None
            if not self._probe_ranks:
                for handle in self._optimizer_handles:
                    handle.remove()
            _open_sessions.discard(self)
        if self._closed and not self._close_owed:
            return
        try:
            if not self._step_account.take_ring("close", _exception, _seconds):
                return
            if self._not_a_step is not None:
                self._not_a_step.end()
            self._closed, self._close_owed = True, False
            self._gradient_readers = ()
            self._tensor_readers = ()
            self._probe_state.tensor_readers = ()
            self._dataset_readers = None
            self._checkpoint_readers = None
            self._probe_state.readers = []
            self._reader_params = ()
            self._step_account.clear_on_close()
            if self._close_blocks is None:
                _open_sessions.discard(self)
            try:
                forked = os.getpid() != self._pid
            except Exception:  # noqa: BLE001
                forked = False
            counting = self._probe_ranks and not forked
            remove_hooks = not counting and (self._close_blocks is None or forked)
            if counting:
                self._count_on_after_close()
            for undo in (
                lambda: datawait.unwatch(self),
                lambda: [handle.remove() for handle in self._optimizer_handles] if remove_hooks else None,
                lambda: _unwatch_clipping(self),
                lambda: self._hooks.let_go(self) if self._hooks is not None else None,
                self._step_account.unwatch_scaler if not counting else (lambda: None),
                self._unwatch_mirror,
                self._updates_tracker.on_close_cleanup,
            ):
                try:
                    undo()
                except Exception:  # noqa: BLE001
                    pass
            if forked:
                self._replica_group = None
                return
            _, abandon = self._step_account.entered_inside_step_end("close()")
            budget = CLOSE_SECONDS if _seconds is None else max(0.0, min(CLOSE_SECONDS, _seconds))
            deadline = time.monotonic() + budget
            if not self._stopped:
                self._close_by = deadline
                self._close_said = [] if self._close_said is None else self._close_said
                self._take_traced_late()
                self._attach_pending()
                self._place_handed()
                self._leave_out_deferred()
                self._attach_pending_load()
                try:
                    self._updates_tracker.place_late_reasons(self._next_step - 1, bool(self._steps))
                except Exception:  # noqa: BLE001
                    pass
                if self._batch_plan is not None and self._ring_amp:
                    row = self._batch_plan.at_close(self._ring_amp[-1])
                    if row is not None:
                        self._ring_amp[-1] = row
                        self._mark_held("amp")
                self._flush(hold_newest=False)
                self._put_scalar_records()
            if abandon is not None:
                self._step_account.commit_abandoned = abandon
            self._step_account.give_ring()
            deferred = self._close_blocks is not None
            if deferred:
                if self._close_interrupt is not None and self._beat_file is not None:
                    self._beat_file.close(timeout=0.0)
                self._closer = threading.Thread(target=self._finish_close, name="tensorquill-close", daemon=True,
                                                args=(deadline, budget, _exception))
                try:
                    self._closer.start()
                except RuntimeError:
                    self._closer = None
                    self._close_owed = True
        except BaseException:
            self._closed, self._close_owed, self._close_by = True, True, None
            _open_sessions.add(self)
            self._step_account.give_ring()
            raise
        if not deferred:
            self._finish_close(deadline, budget, _exception)
        interrupt, self._close_interrupt = self._close_interrupt, None
        if interrupt is not None and _exception is None:
            raise interrupt

    def _finish_close(self, deadline: float, budget: float, _exception: BaseException | None) -> None:
        """Only writer work moves off the training thread, after it has started any device copies."""
        blocks, self._close_blocks = self._close_blocks, None
        try:
            for block in blocks or ():
                if not self._stopped:
                    self._enqueue(block)
            if not self._stopped:
                done = self._queue.offer(None, max(deadline - time.monotonic(), 0.0))
                self._queue_ended = True
                if done == "locked":
                    self._queue_lost()
                elif done == "full":
                    self._stop(RuntimeError(f"the writer had not taken what was left within {budget:g} s at close"),
                               reason="close_timeout")
            left = max(deadline - time.monotonic(), 0.0)
            wait = min(STOPPED_CLOSE_SECONDS, left) if self._stopped else left
            self._worker.join(wait)
            self._say_later()
            if self._worker.is_alive():
                self._stop(RuntimeError(f"the writer had not finished within {round(wait, 2):g} s at close"),
                           reason="close_timeout")
                try:
                    _close_stream(self._sink, end=self._end_state(_exception))
                except Exception:  # noqa: BLE001
                    pass
            else:
                if self._error is not None:
                    self._stop(self._error)
                _tell_end(self._sink, self._end_state(_exception))
                try:
                    self._sink.close()
                except Exception as error:  # noqa: BLE001
                    self._stop(error, reason="sink_error")
            held, self._close_said = self._close_said, None
            if held and not self._stopped:
                _warn(held[0], stacklevel=3)
            self._replica_group = None
            if self._launch_parked and self._launch_read is not None:
                self._launch_parked = False
                self._launch_read.cancel()
            if not self._worker.is_alive():
                self._drop_launch_source()
        except (KeyboardInterrupt, SystemExit) as error:
            if not self._stopped:
                if _exception is None:
                    raise
                return
            # Preserve the stop notice before letting the caller's interrupt out.
            if threading.current_thread() is not self._closer:
                self._close_interrupt = error
        finally:
            if self._release_manifest is not None:
                self._release_manifest()
            if self._beat_file is not None:
                self._beat_file.close(timeout=max(deadline - time.monotonic(), 0.0))
        records_file = records_file_of(self._sink)
        if records_file is None:
            return
        if self._closing_line is not None:
            line, self._closing_line = self._closing_line, None
            if _exception is None:
                _tell(line)
        if self._stopped:
            if self._notice_turn(by_writer=False):
                run_id, rank, attempt = self.run.run_id, self.run.rank, self.attempt
                reason, step = self._stop_reason, self._stop_step
                fallback = self._pinned_off_said
                _bounded(lambda: write_stop_notice(records_file, run_id=run_id, rank=rank, attempt=attempt,
                                                   reason=reason, step=step, pinned_flush_fallback=fallback),
                         min(STOPPED_CLOSE_SECONDS, max(deadline - time.monotonic(), 0.0)))
            return
        try:
            write_end_marker(records_file, run_id=self.run.run_id, rank=self.run.rank, attempt=self.attempt,
                             exception=_exception, last_step=self._written_step, outcome=self._closed_as(),
                             pinned_flush_fallback=self._pinned_off_said,
                             batch_plan=self._batch_plan is not None,
                             batch_pass_end=self._batch_plan.ended_step() if self._batch_plan else None,
                             _stacklevel=4 if blocks is None else 3)
        except Exception:  # noqa: BLE001
            pass

    def _end_state(self, exception: BaseException | None = None) -> dict[str, Any]:
        """The rank's end as the stream sends it at close (`WAVE_AS_CONTRACT.md` section 9, the sidecar
        contract's states): `{"state": "capture_stopped", "reason", "step"}` once capture has stopped,
        else `{"state": "closed", "outcome": "raised", "exception": <type name>}` when an exception closed
        the session, else `{"state": "closed", "outcome": "closed"}`. A close at the interpreter's exit that
        nobody called has the outcome "unknown": `sys.exit(1)` and the script's end look the same there."""
        end: dict[str, Any] = {"pinned_flush_fallback": True} if self._pinned_off_said else {}
        if self._stopped:
            return {**end, "state": "capture_stopped", "reason": self._stop_reason or "unknown", "step": self._stop_step}
        end.update(state="closed", outcome=self._closed_as())
        if self._batch_plan is not None and self._written_step is not None:
            end["last_step"] = self._written_step
        if exception is not None:
            end.update(outcome="raised", exception=type(exception).__name__)
        if self._batch_plan is not None and (step := self._batch_plan.ended_step()) is not None:
            end["batch_pass_end"] = step
        return end

    def _closed_as(self) -> str:
        return "unknown" if self._exit_close and self._batch_plan is not None else "closed"

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close(_exception=exc[1])

    def _reserve_short(self) -> bool:
        """On the writer thread: whether the records folder's filesystem has less free space than the
        reserve (`init(min_free_bytes=...)`), looked at now if it is due (the first call, then at most
        once every `RESERVE_CHECK_SECONDS`). Under it, the stop is set as a sink's failure is: `_error`
        (a `DiskReserveError`) with its words and the reason `disk_reserve`, which the training thread
        turns into the stop, its one warning, at its next step (`_commit`), or `close()` does. A look that
        fails (the call raises, or gives no number of bytes) is no stop: the reserve is not judged then,
        said once on the `tensorquill` logger at INFO, never as a warning. Never raises."""
        if self._reserve_folder is None or self._error is not None:
            return False
        now = time.monotonic()
        if self._reserve_looked is not None and now - self._reserve_looked < RESERVE_CHECK_SECONDS:
            return False
        self._reserve_looked = now
        try:
            free = _free_bytes(self._reserve_folder)
            if not isinstance(free, int) or isinstance(free, bool) or free < 0:
                raise ValueError(f"the free space read was {free!r}, not a number of bytes")
        except Exception as error:  # noqa: BLE001  the reserve is not judged, and nothing stops
            if not self._reserve_unread_said:
                self._reserve_unread_said = True
                try:
                    _log.info("tensorquill: the free space of %s could not be read (%s), so the min_free_bytes "
                              "reserve is not judged for now; capture goes on.", self._reserve_folder, _short(error))
                except Exception:  # noqa: BLE001
                    pass
            return False
        if free >= self._min_free_bytes:
            return False
        self._error = DiskReserveError(
            f"the filesystem of {self._reserve_folder} had {free:,} bytes free, under the reserve of "
            f"{self._min_free_bytes:,} (min_free_bytes=)")
        self._error_said = (
            f"the filesystem of the records folder {self._reserve_folder} had {free:,} bytes free, under the "
            f"min_free_bytes= reserve of {self._min_free_bytes:,}, so capture stopped to leave that room to the job's "
            "own files (nothing was deleted)", "disk_reserve")
        return True

    def _write_block(self, block: _Block) -> None:
        """Attach clipping observations only after all block-wide decisions, one bounded write at a time."""
        records = self._names.records(self._decode(block), self._checkpoint_names)
        observed = getattr(block, "measurements", None)
        if observed is not None:
            observed.add_scalars(records, len(block.steps))
        if len(records) > len(block.steps) and self._measurements is not None:
            self._measurements.order(records, len(block.steps))
        if not block.steps or self._clip_details is None:
            if observed is not None and block.steps:
                observed.add_training(records[len(block.steps) - 1])
            self._sink.write(records)
            return
        seen = block.clip_seen
        n = len(block.steps)
        batch = []
        calls = 0
        for i, record in enumerate(records):
            count = len(seen[i].rows) if i < n else 0
            if len(batch) == 64 or calls + count > 128:
                self._sink.write(batch)
                self._written_step = block.steps[min(i, n) - 1]
                batch = []
                calls = 0
            if i < n:
                record = {**record, "clipping": seen[i].record(_finite_or_text)}
                seen[i] = bool(seen[i])
                calls += count
                if observed is not None and i == n - 1:
                    observed.add_training(record)
            batch.append(record)
        self._sink.write(batch)

    def _drain(self) -> None:
        """The writer thread. It never raises and never stops training: a sink that raises is kept
        as `_error`, which the training thread turns into a stop at its next step (`_commit`); the
        blocks after it are passed over. Once capture has stopped it writes what was queued before
        the stop and ends when the queue is empty, or at the `None` that `_stop` or `close` put.

        The free-space reserve is looked at here (`_reserve_short`): once as the writer starts, and before
        a write at most once every `RESERVE_CHECK_SECONDS`. Under it, the writer stops as after a sink
        that raised: the block is not written, and the training thread stops capture at its next step."""
        try:
            self._reserve_short()
            while True:
                try:
                    item = self._queue.get(timeout=WRITER_WAKE_SECONDS)
                except queue.Empty:
                    if self._stopped and self._queue.empty():
                        return
                    continue
                if item is None:
                    return
                blocks = [item]
                if self._error is None:
                    try:
                        if isinstance(item, _Pending):
                            blocks = self._settle(item)
                            if blocks:
                                blocks[0].measurements = item.measurements
                        else:
                            item.read_counters()
                    except BaseException as error:  # noqa: BLE001
                        try:
                            message = f"moving a block of steps off the device raised {_short(error)}"
                        except BaseException:  # noqa: BLE001  a failed warning must not hide the lost block
                            message = "moving a block of steps off the device failed"
                        self._error_said = (message, "flush_error")
                        self._error = _without_traceback(error)
                if isinstance(item, _Pending):
                    item.transfer.drop()
                    if item.source is not None:
                        item.source.transfer.drop()
                for block in blocks:
                    if self._error is not None or self._reserve_short():
                        break
                    if self._system is not None and isinstance(block.system, SystemPart):
                        try:
                            block.system = self._system.write(block.system)
                        except Exception:  # noqa: BLE001
                            if type(block.system) is SystemPart:
                                block.system = dict.copy(block.system)
                    try:
                        self._write_block(block)
                        if block.measurements is not None:
                            self._measurements.release(block.measurements)
                        cleaned = self._checkpoint_names.cleaned
                        said = self._names.news(cleaned) if self._names.cleaned or cleaned else None
                        if said:
                            _warn(said)
                        if block.steps:
                            self._written_step = block.steps[-1]
                    except BaseException as error:  # noqa: BLE001
                        self._error = _without_traceback(error)
                if self._stopped and self._queue.empty():
                    return
        finally:
            if self._system is not None:
                self._system.close()
            if self._notice_turn(by_writer=True):
                self._write_stop_notice()

    def _notice_turn(self, *, by_writer: bool) -> bool:
        """Whether the caller writes the stop notice now: the writer as it ends (`by_writer`), or
        `close()` once it owes one. Exactly one of them writes it, once both the notice is owed and
        the writer has ended. Flags only, under a lock that no write is made under."""
        with self._notice_lock:
            if by_writer:
                self._writer_done = True
            else:
                self._notice_owed = True
            if self._notice_owed and self._writer_done and not self._notice_claimed:
                self._notice_claimed = True
                return True
            return False

    def _write_stop_notice(self) -> None:
        records_file = records_file_of(self._sink)
        if records_file is not None:
            write_stop_notice(records_file, run_id=self.run.run_id, rank=self.run.rank, attempt=self.attempt,
                              reason=self._stop_reason, step=self._stop_step, pinned_flush_fallback=self._pinned_off_said)

    def _entropy_entries(self, entropy: torch.Tensor | None, n: int, steps: Sequence[int],
                         refused: Mapping[str, str] | None, counted: Mapping[str, list[bool]],
                         not_logits: Mapping[str, list[tuple[int, int, int, int]]]) -> list[dict[str, dict[str, Any]]]:
        """Each step's `token_entropy` (`token_entropy=True`): for each router read from its logits on that step
        and counted there (`counted`), `{"mean": sum of H / tokens, "tokens": tokens}`, from its buffer's three
        numbers, already on the CPU. On the writer, with no sync. A router is refused for the rest of the
        session (`_entropy_refused`, written once under `token_entropy_refused` and said once), from the first
        step that shows it, when its expert loads are not counted (`moe_refused`), when a forward was read from
        expert ids or a routing map, which hold no logits, and when every token's row on a step of at least
        `_PROBABILITIES_TOKENS` tokens read as probabilities (`_token_entropy`): a softmax of probabilities is near uniform whatever the router does. For a router
        given `scoring="sigmoid"` that last is every value of every token's row within [0, 1], as its sigmoid scores
        are, and no row constant: a share read from such values is at least 0.974 on that step, logits or scores. A
        step with no token read from its logits has `{"mean": None, "tokens": 0, "called": called}`, `called`
        saying whether any forward of the router was counted on the step, and `"held": True` added where its forwards
        were held as possible evaluations (eval mode or no gradients) and none was counted: a router asked for and
        never called, called on no token, or only held, is so named by the reader, never left out (the rule skips
        such an entry otherwise)."""
        out: list[dict[str, dict[str, Any]]] = [{} for _ in range(n)]
        if not self._entropy_names:
            return out
        rows = entropy.reshape(len(self._entropy_names), n, _ENTROPY_WIDTH).tolist() if entropy is not None else None

        def refuse(name: str, why: str) -> None:
            if self._router_family:
                why = f"router reader {self._router_family}: {why}"
            self._entropy_refused[name] = why
            self._said_later.append(f"TensorQuill is not reading the token entropy of the router {self._names.recorded(name)!r}: {why}.")

        for j, name in enumerate(self._entropy_names):
            if name in self._entropy_refused:
                continue
            if refused and name in refused:
                refuse(name, "its expert loads are not counted (moe_refused says why), so its logits are not read either")
                continue
            if rows is None or name not in counted:
                continue
            spec = self._routers[name]
            for i in range(n):
                ids, maps, scored, held = not_logits[name][i]
                if not counted[name][i]:
                    out[i][name] = {"mean": None, "tokens": 0, "called": bool(held)}
                    if held:
                        out[i][name]["held"] = True
                    continue
                total, tokens, probabilities, z_loss_sum, max_abs_logit, logits_forwards = rows[j][i]
                if spec.logits is None:
                    if ids or maps:
                        what = "an integer tensor, read as the chosen experts" if ids else "a routing map"
                        refuse(name, f"its output at step {steps[i]} held {what}, not logits, and token_entropy reads only a "
                                     f"router whose hooked module's output is its logits or that is given logits=: {_entropy_fix(spec)}")
                        break
                elif (self._router_family or (ids + maps and logits_forwards > 0)) and logits_forwards != ids + maps:
                    refuse(name, f"its output at step {steps[i]} supplied usable logits for "
                                 f"{int(logits_forwards)} of {ids + maps} forwards: {_entropy_fix(spec)}")
                    break
                elif (ids or maps or scored) and not logits_forwards > 0:
                    refuse(name, f"its output at step {steps[i]} did not provide a usable logits tensor of width "
                                 f"{spec.n_experts}, so token_entropy cannot read it: {_entropy_fix(spec)}")
                    break
                if not tokens > 0:
                    out[i][name] = {"mean": None, "tokens": 0, "called": bool(scored or logits_forwards > 0)}
                    continue
                if probabilities >= tokens and tokens >= _PROBABILITIES_TOKENS:
                    seen = ("every value of every token's row lay within [0, 1], as sigmoid scores do, and normalised "
                            "sigmoids of values in [0, 1], each between 0.5 and 0.731, are near uniform"
                            if spec.scoring == "sigmoid" else
                            "every token's row was non-negative and summed to 1 within its dtype's rounding, and the "
                            "entropy of a softmax of probabilities is near uniform")
                    refuse(name, f"its output reads as probabilities, not logits: at step {steps[i]} {seen} whatever "
                                 f"the router does: {_entropy_fix(spec)}")
                    break
                out[i][name] = _entropy_entry(spec, total, tokens, z_loss_sum, max_abs_logit)
        return out

    def _decode(self, block: _Block) -> list[dict[str, Any]]:
        """The block's records: its steps' records, then the scalar-only records `_put` gave it, already
        on the CPU (`log(..., step=N)`), as they are. A block with no steps carries only those.

        Each column of the block (a gradient norm, a seen flag, an update) is taken out of its tensor
        whole, and a step's dictionaries are zipped from the columns, kept where a flag is true as a
        Python float is (a NaN flag counts); a weight check step alone is read as rows. The records are
        the same, byte for byte, as when every row was read in Python. Measured on an Apple M1 Pro (Dec 11,
        2026, CPython 3.12.3, PyTorch 2.15.0), a block of 49 steps of 290 parameters with gradients read
        every step: 0.047 ms a record with 32 layers watched, against 0.099 before, and 0.033 against
        0.082 with none."""
        steps = block.steps
        lrs = block.lrs
        floats = block.floats
        counts = block.counts
        spreads = block.spreads
        clips = block.clips
        clip_seen = block.clip_seen
        grad_seen = block.grad_seen
        weight_seen = block.weight_seen
        spread_seen = block.spread_seen
        scalars = block.scalars
        probes = block.probes
        stamps = block.stamps
        amps = block.amps
        data_rows = block.data_rows
        checkpoints = block.checkpoints
        waits = block.waits
        system = block.system
        refused = block.refused
        announce = block.announce
        updates = block.updates
        update_seen = block.update_seen
        update_why = block.update_why
        grad_why = block.grad_why
        obs = block.obs
        obs_sig = block.obs_sig
        obs_seen = block.obs_seen
        scopes = block.scopes
        param_names = block.param_names
        moe_source = block.moe_source
        layers_not_read = block.layers_not_read
        entropy = block.entropy
        scalar_records = block.scalar_records
        if not steps:
            return list(scalar_records or ())
        names = self.param_names if param_names is None else param_names
        n, n_layers, n_params = len(steps), len(self.layer_names), len(names)
        split = n * n_layers * (_SEEN + 1) if n_layers > 0 and floats is not None else 0
        act = act_seen = None
        if n_layers > 0 and floats is not None:
            act_block = floats[:split].reshape(n, n_layers, _SEEN + 1)
            act, act_seen = act_block[:, :, :_SEEN].tolist(), act_block[:, :, _SEEN].tolist()
        grad = (
            floats[split:].reshape(n, n_params, -1)
            if any(grad_seen) and n_params > 0 and floats is not None and floats.numel() > split
            else None
        )
        norms = seen_cols = all_seen = None
        check_rows: dict[int, list[list[float]]] = {}
        if grad is not None:
            seen_block = grad[:, :, 1]
            norms, seen_cols, all_seen = grad[:, :, 0].tolist(), seen_block.tolist(), seen_block.eq(1).all(1).tolist()
            check_rows = {i: grad[i].tolist() for i, weighed in enumerate(weight_seen) if weighed}
        compress, repeat, mul = itertools.compress, itertools.repeat, operator.mul
        spread_rows = (
            spreads.reshape(n, len(self.replica_names), FINGERPRINT_WIDTH + 1).tolist() if spreads is not None else None
        )
        obs_rows = obs.reshape(n, len(self.replica_names), FINGERPRINT_WIDTH + 1).tolist() if obs is not None else None
        sig_rows = obs_sig.reshape(n, len(self.replica_names)).tolist() if obs_sig is not None else None
        needs_launch = (obs_rows is not None and any(obs_seen or ())) or any(
            scope is not None for scope in (scopes or ())
        )
        launch = self._launch_for_records() if needs_launch else None
        moe: dict[str, list[list[int]]] = {}
        counted: dict[str, list[bool]] = {}
        unassigned: dict[str, list[int | None]] = {}
        left_out: dict[str, list[list[int] | None]] = {}
        not_logits: dict[str, list[tuple[int, int, int, int]]] = {}
        offset = 0
        for name, spec in self._routers.items():
            width, e = _count_width(spec), spec.n_experts
            size = n * width
            if not refused or name not in refused:
                rows = counts[offset : offset + size].reshape(n, width).tolist()
                moe[name] = [row[:e] for row in rows]
                counted[name] = [bool(row[2 * e + 7]) if spec.counts is not None else
                                 bool(row[2 * e + 2] or row[2 * e + 4] or row[2 * e + 5]) or not row[2 * e + 6]
                                 for row in rows]
                unassigned[name] = [row[e] if row[2 * e + 2] else None for row in rows]
                left_out[name] = [row[e + 2 : 2 * e + 2] if row[2 * e + 3] else None for row in rows]
                if name in self._entropy:
                    not_logits[name] = [(row[2 * e + 2] + row[2 * e + 7], row[2 * e + 4], row[2 * e + 5],
                                         row[2 * e + 6]) for row in rows]
            offset += size
        token_entropy = self._entropy_entries(entropy, n, steps, refused, counted, not_logits)

        records = []
        for i, step in enumerate(steps):
            grad_norms: dict[str, float] = {}
            unread = {}
            if grad is not None and grad_seen[i]:
                if all_seen[i]:
                    grad_norms = dict(zip(names, norms[i]))
                else:
                    flags = seen_cols[i]
                    if 2 in flags:
                        unread = {name: GRADIENT_UNREAD for name, flag in zip(names, flags) if flag == 2}
                        flags = [flag == 1 for flag in flags]
                    grad_norms = dict(zip(compress(names, flags), compress(norms[i], flags)))
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "run_id": self.run.run_id,
                "rank": self.run.rank,
                "attempt": self.attempt,
                "step": step,
                "ts": stamps[i] if stamps is not None else None,
                "layers": (
                    dict(zip(
                        compress(self.layer_names, act_seen[i]),
                        map(dict, map(zip, repeat(STATS), compress(act[i], act_seen[i]))),
                    ))
                    if act is not None
                    else {}
                ),
                "grad_norm": (
                    math.sqrt(sum(map(mul, grad_norms.values(), grad_norms.values()))) if grad_norms and not unread else None
                ),
                "grad_norms": grad_norms,
            }
            if unread:
                record["grads_not_read"] = unread
            if self._no_layers_selected:
                record["layers_selected"] = 0
            if grad is not None and weight_seen[i]:
                rows = check_rows[i]
                record["weight_norms"] = {
                    name: row[2] for name, row in zip(names, rows)
                }
                if isinstance(weight_seen[i], dict):
                    record["optimizer_ownership"] = weight_seen[i]["ownership"]
                    record["weight_dtypes"] = weight_seen[i]["dtypes"]
                    not_read = weight_seen[i].get("not_read")
                    if not_read:
                        record["weights_not_read"] = not_read
                        for name in not_read:
                            del record["weight_norms"][name]
                if any(row[3] >= 0 for row in rows):
                    record["weights_unchanged"] = [
                        name for name, row in zip(names, rows) if row[3] > 0
                    ]
                    seen = weight_seen[i]
                    if isinstance(seen, dict) and len(seen["dtypes"]) > 1 and "sixteen" in seen:
                        record["weights_unchanged_16bit"] = [
                            name for index, (name, row) in enumerate(zip(names, rows))
                            if row[3] > 0 and index in seen["sixteen"]
                        ]
            if clips is not None and clip_seen[i]:
                record["clip_grad_norm"] = _norm_of_squares(float(clips[i][0]), float(clips[i][1]))
                if amps is not None and amps[i] and _CLIP_CALLS in amps[i]:
                    record["clip_calls"] = amps[i][_CLIP_CALLS]
                if amps is not None and amps[i] and amps[i].get(_CLIP_WHOLE):
                    record["clip_grad_norm_whole"] = True
            if lrs[i] is not None:
                record["lr"] = lrs[i]
            if amps is not None and amps[i] and _MICROBATCHES in amps[i]:
                record["microbatches"] = amps[i][_MICROBATCHES]
            if amps is not None and amps[i] and _MICROBATCHES_NOTED in amps[i]:
                record["microbatches_noted"] = amps[i][_MICROBATCHES_NOTED]
            if amps is not None and amps[i]:
                amp = amps[i]
                if "loss_contributions" in amp:
                    value = amp["loss_value"]
                    if isinstance(value, tuple):
                        batch, offset = value
                        value = batch.value(offset)
                    record["training_loss"] = {"name": amp["loss_name"], "value": value,
                                               "contributions": amp["loss_contributions"]}
                elif amp.get("training_loss_requested"):
                    record["training_loss_requested"] = True
                if "loss_weighting" in amp:
                    record["loss_weighting"] = _weighting_values(amp["loss_weighting"])
                if "resume_position" in amp:
                    record["resume_position"] = amp["resume_position"]
                for key in ("batch_plan", "batch_units"):
                    if key in amp:
                        record[key] = amp[key]
                by_scaler = "step_skipped" in amp and bool(amp["step_skipped"])
                by_caller = bool(amp.get(_CALLER_SKIPPED))
                flag, skipped_of = amp.get(_OPTIMIZER_SKIPPED), None
                if flag is None and _READER_ROWS in amp:
                    codes = [amp.get(f"{_READER_SKIPPED}{n}") for n in range(len(amp[_READER_ROWS]))]
                    not_applied = [code for code in codes if code != SKIP_APPLIED]
                    flag = next((code for code in not_applied if code != SKIP_SKIPPED),
                                not_applied[0] if not_applied else SKIP_APPLIED)
                    skipped_of = (len(not_applied), int(amp.get(_READER_OPTIMIZERS, len(codes))))
                by_optimizer = flag is not None and flag != SKIP_APPLIED
                if "step_skipped" in amp or _CALLER_SKIPPED in amp or flag is not None:
                    record["step_skipped"] = by_scaler or by_caller or by_optimizer
                if "grad_scale" in amp:
                    record["grad_scale"] = amp["grad_scale"]
                if by_scaler or by_caller or by_optimizer:
                    record["step_skipped_by"] = _skipped_by(by_scaler, by_caller)
                if by_optimizer and flag != SKIP_SKIPPED and not by_scaler:
                    why = amp.get(_FLAG_NOT_READ)
                    code = SKIP_NOT_FINITE if flag == SKIP_NOT_FINITE else SKIP_NEITHER
                    record["step_skipped_not_read"] = why if why is not None else _SKIP_FLAG_NOT_READ[code]
                if by_scaler and _SCALED_OPTIMIZERS in amp:
                    of, part = amp[_SCALED_OPTIMIZERS], round(float(amp[_SKIPPED_OPTIMIZERS]))
                    if 0 < part < of:
                        record["step_skipped_part"] = {"skipped": part, "of": of}
                elif by_optimizer and skipped_of is not None and 0 < skipped_of[0] < skipped_of[1]:
                    record["step_skipped_part"] = {"skipped": skipped_of[0], "of": skipped_of[1]}
                if (by_caller or by_optimizer) and not by_scaler and "step_skipped" in amp:
                    record["scaler_applied"] = True
                if flag is not None and "step_skipped" not in amp and _CALLER_SKIPPED not in amp:
                    record["step_skipped_from"] = "optimizer"
                if _FROZEN_META in amp:
                    record["frozen_weights"] = _frozen_record(amp)
            if self._diagnostic_context is not None and amps and amps[i] and "diagnostic_boundary" in amps[i]:
                record["diagnostic_context"] = _context.settled(self._diagnostic_context, amps[i]["diagnostic_boundary"], record)
                if self._numerical_context is not None:
                    check = weight_seen[i].get("trainability") if isinstance(weight_seen[i], dict) else None
                    record["numerical_context"] = _health.settled(
                        self._numerical_context, self.layer_names, act_seen[i] if act_seen is not None else (),
                        check, check_rows[i] if check else None, amps[i]["numerical_gradients"])
                    if unread:
                        record["numerical_context"]["post_complete"] = False
            if amps is not None and amps[i] and "integrity" in amps[i]:
                record["integrity"] = amps[i]["integrity"]
            if amps is not None and amps[i] and "expert_parameters" in amps[i]:
                record["expert_parameters"] = _experts.settle(amps[i]["expert_parameters"], record)
            if scalars is not None and scalars[i]:
                record["scalars"] = scalars[i]
            if "training_loss" in record and amps[i]["loss_log"]:
                note = record["training_loss"]
                logged = record.setdefault("scalars", {}).setdefault(note["name"], note["value"])
                if isinstance(logged, _LossBatch):
                    record["scalars"][note["name"]] = logged.value(0)
            if waits is not None and waits[i] is not None:
                record["data_wait"] = waits[i][0]
                if waits[i][1] is not None:
                    record["step_time"] = waits[i][1]
            if probes is not None and probes[i] is not None:
                _finish_attention(probes[i])
                record["probe"] = ({k: v for k, v in probes[i].items() if k != "replica_probe"}
                                   if "replica_probe" in probes[i] else probes[i])
            if data_rows is not None and data_rows[i] is not None:
                record["data"] = data_rows[i]
            if checkpoints is not None and checkpoints[i] is not None:
                record["checkpoint"] = checkpoints[i]
            if spread_rows is not None and spread_seen[i]:
                width = spread_seen[i]
                compared = {
                    name: [float(v) for v in row[:width]]
                    for name, row in zip(self.replica_names, spread_rows[i])
                    if not row[-1]
                }
                if compared:
                    record["replica_spread"] = compared
                    scope = scopes[i] if scopes is not None and i < len(scopes) else None
                    if scope is not None and launch is not None:
                        record["replica_spread_scope"] = {"launch": launch, "group": list(scope)}
            if obs_rows is not None and sig_rows is not None and obs_seen is not None and obs_seen[i]:
                record["replica"] = self._observation_record(obs_rows[i], sig_rows[i], obs_seen[i], launch)
            if probes is not None and probes[i] is not None and isinstance(probes[i].get("replica_probe"), dict):
                record["replica_probe"] = {"v": 1, "launch": launch, **probes[i]["replica_probe"]}
            step_moe = {name: rows[i] for name, rows in moe.items() if counted[name][i]}
            declared = {name: spec.top_k for name, spec in self._routers.items()
                        if name in step_moe or spec.counts is not None and name in counted}
            if declared:
                record["moe_top_k"] = declared
            if step_moe:
                record["moe"] = step_moe
                record["moe_stats"] = {
                    name: _router_stats(row_counts) for name, row_counts in step_moe.items()
                }
                step_unassigned = {name: rows[i] for name, rows in unassigned.items()
                                   if rows[i] is not None and name in step_moe}
                if step_unassigned:
                    record["moe_unassigned"] = step_unassigned
                step_left_out = {name: rows[i] for name, rows in left_out.items()
                                 if rows[i] is not None and name in step_moe}
                if step_left_out:
                    record["moe_left_out"] = step_left_out
            if block.passes is not None:
                record["passes"] = self._passes.record(block.passes[i], self._names.recorded)
            if token_entropy[i]:
                record["token_entropy"] = token_entropy[i]
            records.append(record)
        if announce and records:
            records[0]["moe_refused"] = dict(announce)
        entropy_said = {name: why for name, why in self._entropy_refused.items()
                        if name not in self._entropy_refused_written}
        if entropy_said and records:
            self._entropy_refused_written.update(entropy_said)
            records[0]["token_entropy_refused"] = entropy_said
        if moe_source and records:
            records[0]["moe_source"] = {name: dict(source) for name, source in moe_source.items()}
        if layers_not_read and records:
            records[0]["layers_not_read"] = dict(layers_not_read)
        if records and self._layers_named and not self._layers_named_written:
            self._layers_named_written = True
            records[0]["layers_named"] = list(self._layers_named)
        if records and self._slice_table is not None and self._slices_written != "confirmed":
            launch = self._launch_for_records()
            state = "confirmed" if self._launch_confirmed else "pending"
            if self._slices_written is None or state == "confirmed":
                self._slices_written = state
                records[0]["slices"] = {"v": 1, "launch": launch, **self._slice_table}
        if records and self._batch_plan is not None and self._batch_plan.world_size > 1:
            self._write_plan_launch(records)
        self._updates_tracker.finish_block(
            records,
            updates=updates,
            update_seen=update_seen,
            amps=amps,
            names=names,
            steps=steps,
            update_why=update_why,
        )
        if grad_why and records:
            records[0]["grads_not_read"] = {**grad_why, **records[0].get("grads_not_read", {})}
        for i, moved in self._moved_without_grad(names, steps, grad, grad_seen, weight_seen, seen_cols, check_rows).items():
            if "numerical_context" in records[i]:
                records[i]["numerical_context"]["post_complete"] = False
            if moved:
                records[i]["grads_not_read"] = {**records[i].get("grads_not_read", {}), **moved}
        if system and records:
            records[-1]["system"] = system
        if scalar_records:
            records.extend(scalar_records)
        return records


_MOST_INT_BITS = 14284
_TOO_MANY_DIGITS = 10**4300


def _mesh_is_the_jobs(mesh: Any) -> bool:
    """Whether a DeviceMesh holds as many ranks as the default process group, so a value placed `Replicate` on all of
    it is the same on every rank of the job; a pipeline stage's mesh, or any slice of a larger mesh, does not."""
    return torch.distributed.is_initialized() and mesh.size() == torch.distributed.get_world_size()


def _value_unread(tensor: torch.Tensor) -> str | None:
    """Why `session.log` cannot take a tensor, from its device and layout alone (no values read, so
    no sync, and the same under `torch.compile`), as `_grad_unread` judges a gradient; None when it
    can. A tensor on `meta` was taken before (BUG-03) and its transfer then raised at `close()`."""
    if tensor.device.type == "meta":
        return "the tensor is on meta, which holds no values"
    if tensor.is_nested:
        return "the tensor is a nested tensor"
    if tensor.layout != torch.strided:
        return f"the tensor is a {str(tensor.layout).removeprefix('torch.')} tensor, not a dense one"
    return None


@torch.compiler.assume_constant_result
def _say_complex_left_out(name: str, dtype: torch.dtype) -> None:
    """The warning for a one-element complex tensor that `_scalar_values` leaves out, made from its name and dtype:
    the tensor is not passed, so it is neither read nor formatted. Never raises (`_warn`).

    Marked as a constant result for `torch.compile`: while Dynamo traces a function that logs the tensor it calls
    this once, with the name and the dtype it knows, and compiles nothing for it, so the warning is given once per
    compilation and not on each call. Traced as an ordinary call, `warnings.warn` is a graph break in the caller's
    function, and with `python -W error` the function after the break then failed to compile (PyTorch 2.15,
    `InternalTorchDynamoError` from a warning of Dynamo's own about `.grad`). Run eagerly it warns on each call."""
    _warn(f"TensorQuill did not record the scalar {name!r}: it is a {str(dtype).removeprefix('torch.')} tensor, and "
          "a record holds real numbers. The other values of the call are recorded. Log its real and imaginary "
          "parts, or its magnitude, as values of their own.", stacklevel=4)


def _weak_or_strong(value: Any) -> Callable[[], Any]:
    """A weak reference to `value` where it takes one, else a callable that holds it."""
    try:
        return weakref.ref(value)
    except TypeError:
        return lambda: value


def _eager_only(hook: Callable[..., Any]) -> Callable[..., Any]:
    """`hook`, skipped while Dynamo traces: the global optimizer step pre-hook of an `auto_step=False` session returns
    at once inside a compiled function, which then compiles as with no session (review of 175e54e2: the disabled call
    added frames, 131 against 110 in its test; on Python 3.14 with PyTorch 2.15 any global step pre-hook, this one
    too, makes Dynamo run the optimizer's step wrapper eagerly, with the same graphs compiled: 75 frames looked at
    against 62 with no session, CPython 3.14.10, Dec 5, 2026). What is not learned then: what an optimizer holds whose step runs only
    inside compiled code (its ownership stays unknown unless given as `init(optimizers=...)`), and Megatron's sharded
    optimizer seen only there. `torch.compiler.is_compiling` is there from PyTorch 2.3."""
    compiling = getattr(torch.compiler, "is_compiling", None)

    def eager(optimizer: Any, args: Any, kwargs: Any) -> None:
        if compiling is not None and compiling():
            return None
        return hook(optimizer, args, kwargs)

    return eager



_ONE_DTYPES = frozenset((torch.float32, torch.bfloat16, torch.float16))


def _norm_values(tensor: torch.Tensor, buffer: torch.Tensor, host_wait: str) -> torch.Tensor | str | None:
    """Stored values for a norm, None for empty storage, or the reason a read would wait.

    COO may store no values even for a nonempty table. Inspect its payload size before
    coalescing, which reads the number of distinct indices back from an accelerator.
    """
    coo = tensor.layout == torch.sparse_coo
    if coo:
        values = tensor._values()
    elif tensor.layout != torch.strided and not tensor.is_nested:
        values = tensor.values()
    else:
        values = tensor
    if values.numel() == 0:
        return None
    if tensor.device.type != "cpu" and (buffer.device.type == "cpu" or (coo and not tensor.is_coalesced())):
        return host_wait
    return tensor.coalesce().values() if coo else values


def _device_index(key: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Build cached positions locally. torch.tensor(host_indices, device=...) waits for a copy."""
    if device.type == "cpu":
        return torch.tensor(key, dtype=torch.int64, device=device)
    if key and all(i == key[0] + j for j, i in enumerate(key)):
        return torch.arange(key[0], key[0] + len(key), device=device, dtype=torch.int64)
    positions = torch.arange(max(key, default=-1) + 1, device=device, dtype=torch.int64)
    return torch.stack([positions[i] for i in key]) if key else positions


def _grad_unread(grad: torch.Tensor) -> str | None:
    """Why a gradient is not read into `grad_norms`, from its device and layout alone (no values
    read, so no sync); None when it is read. As the weight check (`_record_weights`) and the drift
    check (`distributed._unread_reason`) leave out a parameter on `meta` or a nested one."""
    if grad.device.type == "meta":
        return "its gradient is on meta, which holds no values"
    if grad.is_nested:
        return "its gradient is a nested tensor"
    return None


def _use_pinned_flush(requested: bool, device: torch.device | None) -> bool:
    if requested is _OMITTED:
        return device is not None and device.type == "cuda"
    return requested


def _model_device(model: nn.Module, plan: _Plan) -> torch.device | None:
    """The device a session of `model` keeps its buffers on (`Session.device`), from the plan's trainable parameters
    or else every parameter, for the manifest's `hardware`. None when it cannot be read. Never raises."""
    try:
        return _buffers_device([p for _, p in (plan.params or model.named_parameters())])
    except Exception:  # noqa: BLE001
        return None


def _buffers_device(params: Sequence[torch.Tensor]) -> torch.device:
    """Where a session keeps its buffers: the device of the first trainable parameter that holds
    values, never `meta` (a parameter registered on the root module comes first in
    `named_parameters`, and one left on `meta` there would put every buffer on `meta`, which no
    flush can read). The CPU when none does: no trainable parameter, or all on `meta`. A model
    without a parameter on `meta` gets its first parameter's device, as before.

    Not covered (by reading, not run: no GPU): under FSDP's CPU offload the parameters are on the
    CPU while the blocks run on the GPU, so the buffers are on the CPU and every block's output is
    left out (`_output_unread`)."""
    return next((p.device for p in params if p.device.type != "meta"), torch.device("cpu"))


_optimizer_lock = threading.RLock()
_optimizer_hooks = _OptimizerHooks()


class _OptimizerSubscription:
    """Keep PyTorch's live hook dictionaries stable across overlapping sessions.

    PyTorch iterates those dictionaries directly. One pair occupies the first
    subscriber's position until the last leaves. A later external hook thus
    follows all subscribers, also for the gradient give-back check. Installing
    the first pair and removing the last still require that outside optimizers
    are not already iterating the global hooks.
    """

    def __init__(self, session):
        self.session = session
        hooks = _optimizer_hooks
        with _optimizer_lock:
            if not hooks.subscribers:
                hooks.before_hook = torch.compiler.disable(hooks.before)
                hooks.manual_hook = _eager_only(hooks.before_hook)
                hooks.after_hook = torch.compiler.disable(hooks.after)
                hooks.pre = register_optimizer_step_pre_hook(_noop_hook)
                try:
                    hooks.post = register_optimizer_step_post_hook(_noop_hook)
                except BaseException:
                    hooks.pre.remove()
                    raise
            self.id = hooks.pre.id
            hooks.subscribers += (self,)
            self._refresh()

    @staticmethod
    def _refresh():
        hooks = _optimizer_hooks
        live = [session for s in hooks.subscribers if (session := s.session) is not None]
        auto = any(s.auto_step for s in live)
        before = hooks.before_hook if auto else hooks.manual_hook if live else _noop_hook
        after = hooks.after_hook if auto else _noop_hook
        for handle, callback in ((hooks.pre, before), (hooks.post, after)):
            registered = handle.hooks_dict_ref()
            if registered is not None and handle.id in registered:
                registered[handle.id] = callback

    def silence(self):
        """Stop may run within an optimizer step. Never wait for a concurrent setup or teardown."""
        self.session = None
        if _optimizer_lock.acquire(blocking=False):
            try:
                if self in _optimizer_hooks.subscribers:
                    self._refresh()
            finally:
                _optimizer_lock.release()

    def remove(self):
        hooks = _optimizer_hooks
        with _optimizer_lock:
            if self not in hooks.subscribers:
                return
            self.session = None
            hooks.subscribers = tuple(s for s in hooks.subscribers if s is not self)
            if hooks.subscribers:
                self._refresh()
            else:
                hooks.pre.remove()
                hooks.post.remove()


def _torch_step(cls: type) -> bool:
    """Whether an optimizer of class `cls` steps with PyTorch's own `step` (`torch.optim`'s, inherited or not):
    such a step reads each parameter's `.grad` and leaves one whose `.grad` is None as it was. A class with a
    step of its own (`_own_step`) outside `torch.optim` may read the gradient from elsewhere."""
    for klass in cls.__mro__:
        if _own_step(klass):
            return klass.__module__.startswith("torch.optim.")
    return False


def _close_stream(sink: Any, end: Mapping[str, Any] | None = None) -> None:
    """Stop what `flight.attach` started (heartbeat and sender) without closing the sink it wraps,
    which is `init`'s to close (its default) or the caller's. `end` is the rank's end the stream
    sends at its close (`_tell_end`): a writer stuck at `close()` ends the stream here, and its end
    says so (`capture_stopped`, `close_timeout`)."""
    if end is not None:
        _tell_end(sink, end)
    heartbeat = getattr(sink, "heartbeat", None)
    if heartbeat is not None:
        heartbeat.close()
    sender = getattr(sink, "sender", None)
    if sender is not None:
        sender.close()


def _tell_end(sink: Any, end: Mapping[str, Any]) -> None:
    """Give the stream's sender the rank's end it sends at its own close (`flight.FlightSender.rank_end`,
    `WAVE_AS_CONTRACT.md` section 9), before the sink or the stream is closed. Nothing for a sink with no
    such sender. Never raises."""
    try:
        sender = getattr(sink, "sender", None)
        if sender is not None and isinstance(getattr(type(sender), "rank_end", None), property):
            sender.rank_end = end
    except Exception:  # noqa: BLE001  the stream then ends as it did before the end message
        pass


def _bounded(work: Callable[[], Any], seconds: float) -> None:
    """Run `work` on a daemon thread and wait `seconds` for it at most; on this thread when no thread
    can be started. Never raises: `work` is one that says its own failure."""
    try:
        thread = threading.Thread(target=work, name="tensorquill-close", daemon=True)
        thread.start()
    except Exception:  # noqa: BLE001  no thread to be had (an interpreter far into its exit): here, unbounded
        try:
            work()
        except Exception:  # noqa: BLE001
            pass
        return
    thread.join(seconds)


_open_sessions: "weakref.WeakSet[Session]" = weakref.WeakSet()
# Closed sessions whose probe runs on every rank of a model sharded across ranks, each with the finalizer that takes
# its optimizer hooks and scaler watch off when its model is collected: they stay after close so that the session
# goes on counting step ends and running the probe's pass (`Session.close`); a new session on the same model takes
# them off too (`_retire_counting_sessions`).
_counting_after_close: "dict[Session, weakref.finalize]" = {}
_exit_registered = False
_exit_lock = threading.Lock()


def _close_at_exit(session: Session) -> None:
    """Hold `session` (weakly) for the `atexit` close, registering that close the first time."""
    global _exit_registered
    with _exit_lock:
        _open_sessions.add(session)
        if not _exit_registered:
            from . import _flight_shutdown

            _flight_shutdown.install()
            atexit.register(_close_open_sessions)
            _exit_registered = True


def close_at_exit(session: Session, exception: BaseException | None, seconds: float | None = None) -> None:
    """An interpreter exit cannot confirm that a planned run finished normally."""
    session._exit_close = not session._closed
    session.close(_exception=exception, _seconds=seconds)


def _uncaught_exception() -> BaseException | None:
    """The exception the interpreter printed as uncaught, if it did (docs/adr/sdk-capture/atexit-close.md)."""
    found = getattr(sys, "last_exc", None)
    if found is None:
        found = getattr(sys, "last_value", None)
    return found if isinstance(found, BaseException) else None


def _retire_counting_sessions(model: Any) -> None:
    """Take off the optimizer hooks and scaler watch a closed session on `model` kept to go on counting its step ends:
    a new session on the model counts them from now on. Called first thing as a session is made, so it holds when
    making the new one raises. Never raises."""
    try:
        found = [s for s in list(_counting_after_close) if s._model is model]
    except Exception:  # noqa: BLE001
        return
    for session in found:
        _retire_counting_session(session)


def _retire_counting_session(session: Session) -> None:
    """Take off a closed session's optimizer hooks and scaler watch and stop holding it: a new session on its model
    took over, or the model was collected. Never raises."""
    finalizer = _counting_after_close.pop(session, None)
    for undo in (lambda: finalizer.detach() if finalizer is not None else None,
                 lambda: [handle.remove() for handle in session._optimizer_handles],
                 session._step_account.unwatch_scaler):
        try:
            undo()
        except Exception:  # noqa: BLE001
            pass


def _close_open_sessions() -> None:
    """The `atexit` close: every session still open and made by this process, newest first, all within
    `EXIT_CLOSE_SECONDS` together (each `close()` given what is left). An error is never raised; a
    `KeyboardInterrupt` (a second Ctrl-C while the exit waits) or `SystemExit` ends the close there and is
    raised on, so no later session is closed after it."""
    try:
        me = os.getpid()
        with _exit_lock:
            sessions = [s for s in list(_open_sessions)
                        if (not s._closed or s._close_owed or s._closer is not None) and s._pid == me]
        exception = _uncaught_exception()
        ends = time.monotonic() + EXIT_CLOSE_SECONDS
    except Exception:  # noqa: BLE001  nothing here may change how the interpreter exits
        return
    for session in sorted(sessions, key=lambda s: s.attempt, reverse=True):
        try:
            close_at_exit(session, exception, max(0.0, ends - time.monotonic()))
        except Exception:  # noqa: BLE001  one session's close is not another's
            pass


def _disabled_session(model: Any, run_id: Any, *, exchanged: bool = False, **given: Any) -> DisabledSession:
    """The session `init` returns with capture off. Its rank is the process group's when one is
    initialised, else the launcher's variables' (`tracker._placement`); its device is the model's first
    parameter's, or None. Never raises.

    Under a process group of several ranks it keeps its place in the run-ID exchange and does nothing else.
    On rank 0 it resolves the run ID and sets it in the group's store (`resolve_run`), as an enabled rank 0
    does, so a rank that captures beside it gets rank 0's ID at once, instead of waiting `RUN_ID_WAIT_SECONDS`
    for a rank 0 that never sets it and then writing under an ID of its own; a `run_id` `init` would refuse is
    taken as not given. On another rank it only counts the exchange (`tracker.pass_exchange`), reading nothing
    and waiting for nothing, since it needs no run ID: every rank's count of `init` calls stays the same, which
    the exchange's keys follow. The store's entries on rank 0 are all it writes: no file."""
    rank, device = 0, None
    try:
        dist = sys.modules.get("torch.distributed")
        if dist is not None and dist.is_available() and dist.is_initialized():
            rank = int(dist.get_rank())
            if exchanged:
                pass
            elif dist.get_world_size() > 1 and rank == 0:
                try:
                    run_id = _manifest.check_run_id(run_id)
                except (TypeError, ValueError):
                    run_id = None
                resolve_run(run_id)
            elif dist.get_world_size() > 1:
                _tracker_pass_exchange()
        else:
            rank = _placement().rank
    except Exception:  # noqa: BLE001  a session that records nothing never stops a run
        pass
    try:
        device = next(iter(model.parameters())).device
    except Exception:  # noqa: BLE001  a model with no parameters, or not a module
        pass
    if given.get("pinned_flush") is _OMITTED:
        del given["pinned_flush"]
    return DisabledSession(run=RunInfo(run_id=None, source="disabled", rank=rank), device=device, **given)


@torch.compiler.disable
@_manifest.at_the_caller
def init(
    model: nn.Module,
    *,
    run_id: str | None = None,
    project: str | None = None,
    name: str | None = None,
    group: str | None = None,
    tags: Sequence[str] | None = None,
    config: Mapping[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    every: int = 50,
    sink: Sink | None = None,
    capture: str | None = None,
    layers: LayerFilter | Sequence[str] | str | None = None,
    routers: Mapping[str, Router | int] | str | None = None,
    grads: bool | int | None = None,
    weights: bool | int | None = None,
    auto_step: bool = True,
    replica_group: Any = None,
    start_step: int = _OMITTED,  # type: ignore[assignment]
    resume_state: Mapping[str, Any] | RestoredProgress | None = _OMITTED,  # type: ignore[assignment]
    clip_norm: bool = True,
    clip_details: bool = False,
    replica_every: int = WEIGHT_EVERY,
    replica_projection: bool = True,
    heartbeat_seconds: float | None = 15.0,
    stack_seconds: float | None = 60.0,
    probe: Any = None,
    probe_every: int = PROBE_EVERY,
    probe_head: str | bool | None = None,
    replica_probe: bool = False,
    scaler: Any = None,
    replica_params: Any = None,
    endpoint: str | None = None,
    system: bool = False,
    data_wait: bool = False,
    updates: bool = False,
    ends_step: Any = None,
    optimizers: Any = None,
    mirror_scalars: bool = True,
    pinned_flush: bool = _OMITTED,  # type: ignore[assignment]
    compress: str | None = None,
    min_free_bytes: int | None = DEFAULT_MIN_FREE_BYTES,
    token_entropy: bool = False,
    passes: Passes | None = None,
    frozen_check: bool | str | Sequence[str] = False,
    frozen_samples: int = FROZEN_SAMPLES,
    enabled: bool | None = None,
    quiet: bool | None = None,
    role: str | None = None,
    expert_parameters: Any = None,
    diagnostics: dict[str, Any] | None = None,
    update_readers: Any = None,
    attention_readers: Any = None,
    gradient_readers: Any = None,
    tensor_readers: Any = None,
    dataset_readers: Any = None,
    checkpoint_readers: Any = None,
    router_readers: Any = None,
    batch_plan: Mapping[str, Any] | None = None,
    completed_updates: int | Literal["unknown"] | None = None,
) -> Session | DisabledSession:
    """Start capturing `model`. Call after `model.to(device)` and before the model's first compiled call.

    That is before `torch.compile(model)`, whose wrapper is refused, or, for a model or blocks compiled in
    place with `Module.compile()`, after that call and before the model is first called: PyTorch traces a
    module compiled in place at its first call, with the hooks it has then. Started after that call, a model
    compiled in place as a whole recorded no layer at all, and blocks compiled one by one recorded none of the
    layers inside them; only a hook on a block itself still ran (measured on the CPU on Dec 16, 2026, with
    PyTorch 2.6.0 and 2.15.0). Such a session warns once and names the layers it cannot read under
    `layers_not_read`, so the activation checks read unavailable (`Session._layers_not_read`).

    A model a closed session watched keeps that session's forward hooks. A new session with the same options
    (the same watched modules, routers, probe and device) takes them over and adds none, so a compiled model is
    not compiled again; one with other options takes them off and puts its own on, which a compiled model
    answers with one compilation (`_Hooks`).

    Called inside a function that `torch.compile` traces, it runs eagerly
    (`torch.compiler.disable`), and the model's calls after it are traced with its hooks.
    Nothing is changed when it raises: every option is checked first, and what was opened before
    a later step failed is closed again.

    A `TENSORQUILL_*` environment variable that no part of TensorQuill reads (`environment.KNOWN`) is said
    once a process in a warning, with the known name closest to it, whether or not capture is on.

    Args:
        run_id: the tracker's run ID. Defaults to MLFLOW_RUN_ID, the active MLflow run or
            the active W&B run, in that order, then torchrun's or SLURM's job ID, then a
            generated one. It is the run's identity: every file and every folder in a
            server's store is named by it, whatever the project. Under `torch.distributed`
            with several ranks, rank 0 resolves it, this argument included, and every rank
            takes rank 0's ID and where it came from through the process group's store (no
            collective, nothing on a GPU): a `run_id` given on rank 0 only is every rank's,
            and a rank given another one is warned and writes under rank 0's. So call `init`
            on every rank: a rank that has not heard from rank 0 within
            `tensorquill.tracker.RUN_ID_WAIT_SECONDS` (300 s, or the group's timeout if
            shorter) writes under an ID of its own, with a warning. It names the run's files
            in the output folder, so it may hold no `/`, `\\`, `:` or control character and may
            not be `.` or `..`, may hold no character UTF-8 cannot encode, and holds at most
            171 bytes in UTF-8 (`manifest.RUN_ID_MAX_BYTES`), so that every file named for it
            fits in 255; and the shared cleaner of private text (`manifest.sanitize_text`) must
            keep it as it is, so it has no credential's or private path's shape. A `run_id`
            given here that breaks a rule raises `ValueError`, which for the cleaner's rule names
            the shape and where it begins and never the ID; one from the environment, a tracker,
            a launcher or the Lightning callback's logger is made to fit with a warning: the
            cleaner's text, its mark written so a file may hold it, each such character replaced
            by `-`, a longer one cut to its first characters, and always `-` and 8 hex digits of
            the SHA-256 of the ID as given (`manifest.conform_run_id`).
            A `Path` (any `os.PathLike`) is taken by its text, and is that string everywhere;
            anything else that is not None or a string (`123`, `0`, `False`) raises `ValueError`.
            None or `""` means not given.
        project: the project the run is listed and compared under. Defaults to
            `TENSORQUILL_PROJECT`, then the tracker's (W&B's project, or
            `MLFLOW_EXPERIMENT_NAME`), then `uncategorized`. W&B's rule applies: at most 128
            characters and none of `/ \\ # ? % :`.
        name: a label for the run, which may repeat within a project. Defaults to
            `TENSORQUILL_RUN_NAME`, then the tracker's run name, then the run ID.
        group: an optional label shared by related runs. Defaults to W&B's group.
        tags: optional labels.
        config: an optional flat dictionary of hyperparameters, compared between runs by
            `python -m tensorquill compare`. Nothing is read from the tracker's config.
            These five go into the run manifest, `<run_id>.run.json` beside the `.jsonl`
            file, which rank 0 writes here (see `manifest.py`); each other rank writes its
            numerical settings beside its records instead, `<run_id>.rank<N>.settings.json`.
            The manifest also holds the hardware, read here once on the host (`manifest.hardware_block`: the
            device type the model is on, and for a model on CUDA or MPS its accelerator's name, the device count,
            each device's memory and the runtime's version; the CPU count, the operating system and the machine),
            reading nothing that initialises CUDA or waits on a device, and the run's `role`.
        provenance: optional plain dictionary of precomputed, public setup facts for this start.
            For example, {"source_revision": "ab23def", "dirty": True, "seed.loader": 0}.
            Nothing is scanned. Never supply secrets, paths or personal data. Rank zero records the
            declared facts separately from resolved capture settings and reader refusals. See
            `tensorquill.setup_provenance` for accepted keys, missing values and size limits.
        role: what this run's processes do, a short label: `"trainer"` by default; v0.2 is to scope its cross-rank
            checks by it (`"actor"`, `"critic"`, `"rollout"`). 1 to 64 characters, no control character and
            not only white space; another value raises `ValueError` here. Written to the run manifest as
            `role`; no environment variable sets it. A manifest written before it has no `role` key, which
            `manifest.role_of` reads as not recorded.
        every: steps kept on the device between transfers to the CPU, an integer of 1 or
            more: a bool, a float or a string raises `TypeError`, a number below 1 `ValueError`.
        capture: `"routers"` records MoE router load only: cheap enough to leave on
            (+0.02% to +0.78% on Granite on an RTX PRO 6000). `"full"` adds block
            activation statistics, gradient norms every step and a weight check every 50
            steps, for debugging (+4.15% on the same run). When left unset (`None`),
            `TENSORQUILL_CAPTURE` (`routers` or `full`) is read first; otherwise defaults to
            `"routers"` when `routers` are given (including `routers="auto"`) and `"full"`
            otherwise. `layers`, `grads` and `weights` override the mode's settings.
        sink: where records go. Defaults to a JSON Lines file under `TENSORQUILL_DIR` when set,
            or `tensorquill-out/` in the working folder otherwise.
            When that file or its folder cannot be made or opened at the start for a permission or a read-only
            file system, the same file name under `<tempfile.gettempdir()>/tensorquill-out/` (`sink.fallback_folder`),
            said once; every line and file that names the records file then names that one. When neither can
            be opened, nothing is raised: capture is stopped from the start with one warning. Any object
            with `write(records)` and `close()` methods; another (a path, say) is refused with ValueError. A
            `JsonlSink` given here is opened where its path says, with no fall back.
            An object of the script's own that writes a records file names that file by a `path`
            attribute: capture then clears the end marker and the stop notice beside it as the session
            opens and writes one of them as it closes or its capture stops, as for `JsonlSink`. Without
            `path` capture knows no file and clears and writes neither: a stop is told by its one warning
            alone, whose words about the stop notice hold only for a sink that names its file. A file an
            earlier session closed still reads closed until a record of this session reaches it, also
            when capture stops before that. Once one has, or in a file no session closed before, a stop
            and a clean close read the same in every reader: the readers of one rank and `runs` say the
            file is not known to have finished (the readers of one rank say it was written after the
            close where an earlier session closed it), and the readers of every rank (`--rank all`, the
            report of a folder, `compare`, the MCP server) take the rank as current, not stopped. Either
            way the rank is judged on its stored steps alone.
        endpoint: also stream the local file to a `tensorquill-server`, as `grpc://host:port`
            or `grpcs://host:port`. Defaults to `TENSORQUILL_ENDPOINT`; when neither is set
            no socket is opened. For custom/self-signed server certificates under `grpcs://`,
            set `TENSORQUILL_TLS_CA` to the PEM CA path. Needs `pip install pyarrow`.
            A second writer of the run's rank (one that found the rank's file held and writes
            `<run_id>.rank<N>.<pid>.jsonl`) streams nothing and says so once. So does a session the
            server would refuse: a rank of 100,000 or more, a world size over 100,000, or an
            attempt past Int64 (`flight.attach`). See `flight.py`.
        layers: which modules' outputs to summarize. In full capture, `"blocks"`: each repeated
            block, such as each transformer layer (the items of an outermost `ModuleList` or the
            values of an outermost `ModuleDict`, in the order they were registered, chosen at `init`:
            a container changed later is not seen), or, if the model has no repeated blocks, every
            module that holds parameters of its own while none of its submodules holds any (a leaf
            module with parameters, or a layer that carries an activation, a dropout or a quantizer
            holding no parameter). `"all"`: every such module, which costs several times more. A
            layer parametrized through `torch.nn.utils.parametrize` (weight norm, spectral norm, an
            orthogonal weight, a parametrization of one's own) counts the parameters under its
            `parametrizations` as its own and is now selected as the plain layer would be; before,
            it was not. Nothing inside `parametrizations` is selected. The prepared linear layer
            recognized by the shipped reader is also watched as a whole, including when its
            quantizer learns a scale. For other modules with parameterized children, give the
            parent's name to summarize its output. When full capture automatically selects no
            modules, each step records `layers_selected: 0` and evidence names the gap under
            `not_checked`. Under both choices, a model that is
            itself one such module (an `nn.Linear` alone) is summarized under its class name
            (`"Linear"`; `"ParametrizedLinear"` when parametrized). A model wrapped by the first
            `FullyShardedDataParallel` without `use_orig_params` keeps each wrapped unit's
            parameters on that unit, so under `"all"` and the fallback its innermost wrapped units
            are selected; before, a unit with submodules was not. Or module names, or a
            `(name, module) -> bool` filter; `()` for none.
        routers: MoE router module names mapped to their expert count or a `Router`. Or `"auto"`
            for a registered class matched exactly by its module and qualified name. Each entry
            specifies where to read the counts and how to interpret the router's output.
            Worked out here, before any hook, and logged once on the `tensorquill` logger
            at INFO. A class not in the registry finds no router: said once in a warning and under
            `moe_refused`, named by the class. A router the entry names that does not fit the model (a
            module missing, a configuration value absent, a class or a weight shape other than the
            entry's) is refused by name under `moe_refused`, as a hand-given router is. Nothing is
            guessed. `"auto"` keeps the router-only mode even when it finds no router: it records
            the refusal and warns that a hand-written `routers=` map is required instead of turning
            on full gradient and activation capture unasked. Without `"auto"`, nothing reads the
            registry.
        router_readers: a list or tuple of entries for automatic routers. None uses the shipped entries.
            Pass the result of `router_registry.register` to add a family, or () to disable them all.
        grads: True to record gradient norms every step, False or 0 to disable automatic
            gradient norm capture, or a positive integer N to record every Nth captured step.
        weights: check each parameter's norm after the optimizer step every N steps
            (True: every 50; an integer: every N; False or 0: never), so the detectors can
            tell when weights stopped changing. A check reads every weight once and also
            records that step's gradient norms; a parameter is reported after 3 checks in
            a row find its norm exactly unchanged. A record's `weights_unchanged` lists the
            parameters whose float64 norm at this check equals, exactly, their float64 norm
            at the previous check, both finite. An equal norm is necessary for an unchanged
            weight, not sufficient: two different weights can share a norm (rows swapped, a
            sign flipped, any rotation), so a listed parameter may have changed. A parameter
            the check did not compare is never listed: at the first check (and the first
            after a resume), one not read or read only in float32 (on Apple MPS), one with
            no elements, one whose norm is not finite, and one the previous check did not
            read. A parameter missing from the list was changed or was not compared; the
            list does not say which. With no parameter compared the record has no
            `weights_unchanged`; an empty list means some were compared and none had an
            equal norm. Gradient norms and weight checks cover the
            parameters that are trainable (`requires_grad`) when `init` runs, and one frozen
            then from the first step on which it is trainable (said once in a warning; the
            records before do not name it). Not in the router-only mode, whose hand
            `record_grads()` reads only the parameters trainable at `init`, with no warning for
            one unfrozen later (SDK-01). One added to the model or replaced after `init`
            is named once in a warning and not recorded. An optimizer that holds any of the
            model's parameters, frozen ones included, ends steps.
        auto_step: count optimizer steps with PyTorch's global optimizer hooks. With a
            `torch.amp.GradScaler`, pass it as `scaler=`: the step then ends at
            `scaler.update()`, so a step the scaler skipped is counted too. Pass False and call
            `session.step()` yourself when the hooks cannot see the step, as when a framework
            steps copies of the weights (DeepSpeed ZeRO, Megatron-LM).
        ends_step: with several optimizers on the model, the one whose step closes each
            iteration. A step then ends when that optimizer's step returns, and only then; every
            other optimizer's step since the last step ended belongs to the step it ends next (its
            update and what it changed are on that record), and nothing is read as a follower of the
            step before. An iteration in which another optimizer does not step has nothing of it on
            its record. Left out, the first optimizer to step leads and the others are read as
            stepping after it in each iteration, so one that steps before it has its update written
            one step early. Refused here when it is not a `torch.optim.Optimizer` holding at least
            one of the model's parameters, and with `scaler=` or `auto_step=False`, which end the
            step themselves. The learning rate recorded is this optimizer's.
        optimizers: with `auto_step=False` only, the optimizers (or other steppers with
            `param_groups`, a list of dicts with `"params"`) that step this model, so that which
            parameters an optimizer holds is known for one whose step fires no PyTorch optimizer hook.
            A `torch.optim.Optimizer` needs no listing: with `auto_step=False` the global optimizer
            hooks still see it step, and learn what it holds (they end no step and read nothing).
            Used only for `optimizer_ownership`, so a weight none of them holds that changes with no
            gradient (an EMA target) is not named under `grads_not_read`. Refused here when it is not
            a list or tuple of such objects each holding one of the model's parameters, and with
            automatic steps.
        replica_group: optional replication `ProcessGroup` (or precomputed spread tensor)
            for the cross-GPU parameter drift check. Each rank records its own observation of
            the replicated parameters on the scheduled steps (the `replica` key): no collective,
            no store and no wait for another rank, inside the step or at `init`. The comparison
            is made afterwards by a reader that has every rank's records (the all-ranks reader,
            the server), so the verdict comes after the records do. The group's global ranks are
            read once here; a group whose ranks cannot be read gets no observation, with a
            warning. `init` never raises for it.
        replica_every: observe every N steps (default 50). Each observation reads every
            compared weight in float64: its norm, its sum and a projection seeded by its name,
            which catches changes that keep the other two, such as swapped elements (a screen,
            not proof of equality), and an exact 64-bit signature of its bytes, shape and dtype
            (`fold64-v1`; different signatures prove a difference, equal ones do not prove
            equality). `session.record_replica_spread(group)` gathers a spread on demand: a
            collective every rank of the group must call, which can block.
        replica_projection: set False to skip the projection. On CPU it takes about seven
            times the norm and sum; GPU cost is not yet measured.
        heartbeat_seconds: with `endpoint=`, a thread of its own tells the server every this
            many seconds that the process is alive and in which phase (see
            `session.phase`), whether or not it is stepping, so the server can tell
            evaluation or a checkpoint from a hang. With or without `endpoint=`, a session whose
            sink has a records file also rewrites `<name>.beat.json` beside it this often, from
            a thread of its own (`tensorquill.beatfile`), so a reader of the folder alone can do
            the same. `None` turns both off.
        stack_seconds: when no step and no `session.tick()` has come for this many seconds,
            each heartbeat also carries where the process's Python threads are (thread names,
            cleaned of a private path or a credential, and file, line and function names, each
            file's whole path (its last 200 characters) as it is; no source text and no values),
            so a rank reported silent comes with the call it is stuck in. `None` turns it off.
        probe: a fixed batch to run through the model every `probe_every` steps, for
            activation histograms per block and attention statistics: a tensor (called as
            `model(batch)`), a mapping of keyword inputs (`model(**batch)`), or a callable
            `fn(model)`. It runs without the compiler, in eval mode and without gradients,
            right after the step's statistics are recorded, and restores each module's
            training flag and the random number generator state afterwards. On a model
            sharded by FSDP1 in any part it is off and said once. On a model FSDP2 alone shards
            across ranks every rank runs it at the same steps (every `probe_every`-th step
            this session ends), a rank whose capture stopped too, which records nothing: every
            FSDP2 unit is gathered before the probe's own code runs and held so for it, so the
            probe adds no collective whatever it does or raises, and the memory of the whole
            model is needed while it runs; `init` compares the ranks' probe options through
            the default process group's store, waiting at most `probe_ranks.WAIT_SECONDS`
            for every rank, and the probe is off on every rank, said once with the reason,
            when they differ or a rank's do not come. There the probe does not wait for
            optimizers that step after the lead, and the heartbeat says `probe` while it
            runs. On a model FSDP2 alone shards over a mesh of one rank, in a job whose
            default process group (where one is initialised) holds one rank, it runs, and every unit sharded before
            it is sharded again after it, except after a probe that raised: the root unit then
            keeps its gathered parameters until FSDP2 shards it again, at the next backward or
            a `state_dict()`, and nothing is said of them meanwhile. A unit that could not be
            sharded again is named under the probe record's `reshard_failed`.
        probe_every: steps between probe passes (default 1000).
        probe_head: the language-model head the probe reads output-logit numbers from
            (`head` in the probe record: norm, signed mean, log Z, and the gap between
            BF16 and FP32 logits on the same hidden states; numbers only, no incident).
            A module name, which must be a plain `nn.Linear`; by default the module
            `model.get_output_embeddings()` returns, if the model has that method, and
            otherwise the head is recorded as not read, with the reason. `False` turns it off.
        replica_probe: `True` compares what the ranks of `replica_group` compute (off by default). On each
            probe step every rank signs each watched block's whole output on the probe batch (`fold64-v1`,
            as a replicated weight is signed) and writes it under `replica_probe`, with the step's replica
            observation made whether or not it is due; the judge compares the ranks' records afterwards, so
            no collective is added. Needs `probe=` (the same batch on every rank) and `replica_group=`;
            without either it is said once and nothing is written. Where the probe is off (a model sharded
            by FSDP1, or whose ranks' probe options differ) it is not run, and the first record says why; on a
            model FSDP2 shards across ranks the ranks run one forward with the same gathered parameters, so it
            is not run there either, and each probe record says why under `replica_probe`. An incident
            is raised only where every compared rank ran its probe on the CPU: on a GPU the differences are kept as evidence and the check reads unavailable (bitwise equality
            across GPU ranks has not been measured), so such a run reads degraded. Under DDP a model with
            BatchNorm running statistics (or any buffer a training forward updates that DDP synchronises only at
            the next forward) cannot be compared: the ranks' buffers differ at the probe, the steps are not
            compared and nothing is raised; SyncBatchNorm, `track_running_stats=False`, LayerNorm or GroupNorm
            make it comparable. A model with a frozen parameter, or a `replica_params=` that leaves any out, is
            not compared either: the observation does not see them.
        scaler: the run's `torch.amp.GradScaler`. Each record then says whether the scaler
            skipped the optimizer step on Inf or NaN gradients (`step_skipped`) and the loss
            scale used (`grad_scale`), and with `auto_step` the step ends at
            `scaler.update()`, so skipped steps are counted too. A skipped step's record
            also says who reported it (`step_skipped_by`): `"scaler"`, or `"caller"` or
            `"both"` when `session.step(skipped=True)` said so, or `"optimizer"` when an optimizer's flag
            given as `session.step(skipped=t)` did on an update the scaler applied,
            and a caller's or an optimizer's skip that the scaler was seen to apply says
            `scaler_applied: true`. With several optimizers through
            the scaler, a step on which it skipped some and applied the others also says how many
            (`step_skipped_part`: `{"skipped": n, "of": m}`), read at the flush with the rest; so does a step on which
            the skip flags update readers handed over (`UpdateReader.skipped`, each covering its own optimizer's
            parameters) skipped some of the optimizers that stepped and not others, with no scaler's skip.
        replica_params: which parameters the cross-GPU drift check compares across
            `replica_group`: every trainable parameter by default, as under data
            parallelism. Under tensor parallelism only some weights, such as LayerNorm, are
            the same on every rank of the group; pass a `(name, param) -> bool` filter, or
            the parameters or their names. With Megatron, which marks sharded weights with
            `tensor_model_parallel`, that is
            `lambda name, p: not getattr(p, "tensor_model_parallel", False)`.
        resume_state: a successfully restored training checkpoint containing the session's state_dict()
            under "tensorquill", or RestoredProgress with independently verified next coordinates.
            Omit for fresh runs and warm starts. A requested resume with no reliable coordinate
            warns and disables capture. Saved progress wins over trainer and checkpoint counters.
        start_step: an explicit first step number, including zero, overrides restored progress. An integer of 0 or more, by the
            rule `session.log`'s `step=` follows: a bool (`True` is an `int` in Python), a float
            or a string raises `TypeError`, a negative integer `ValueError`. Left at 0 when the
            rank's records file already holds training steps of this run ID, it is warned of once,
            on rank 0, with the last step written there: at `init`, or with `auto_step=False` at
            the first `session.step()` or `session.record_step()` and only when that step is
            numbered 0 (no `step=`, or `step=0`). The records file never determines the next step. Only the last 1 MiB of a plain
            `JsonlSink`'s file is read; with a gzip file, another sink, a second writer's file or a
            file whose last 1 MiB holds no training step of this run nothing is said
            (`capture_files._numbering_found`).
        clip_norm: record the total gradient norm that `torch.nn.utils.clip_grad_norm_`
            returns for this model's parameters, as `clip_grad_norm`, in any capture mode.
            A call counts when any parameter it is given is one of the model's trainable
            ones. Only an L2 norm (`norm_type` 2, the default) is recorded: a call with
            another norm type contributes nothing to the total. Enough for
            gradient-spike detection. A step on which more than one such call ran also says
            how many (`clip_calls`): the total is right, but it was not made by one clipping
            factor, so it cannot be split by parameter. An absent key means one call, or a count
            that is not known: under `torch.compile` the calls are not counted.
            If a replacement clipping function takes a parameter source the watch cannot
            inspect safely, the source passes through unchanged and the total is withheld.
        clip_details: when True, keep up to 32 ordered clipping observations per step, in
            clipping, with an omitted count when known. An unobserved call marks
            incomplete="unobserved". If parameter ownership is unknown, the count is absent.
            The buffer holds at most 2,048 pending calls.
            When the buffer omits every call, up to 256 different pending counts and
            aggregate-presence flags share storage. Additional combinations keep
            incomplete="buffer" without a count until space is available.
            A training block reaches sink.write in batches of at most 64 records and
            128 clipping calls, preserving record order and the requested flush cadence.
            Watches eager norm and value clipping when clip_norm is on, including non-L2 calls. Also
            accepts record_grad_norm and record_clip_call. Compiled calls lack details.
            Parameter slots refer to session.param_names, when all are known and at most 64.
        system: at each flush, add the CUDA caching allocator's counters (allocated,
            reserved and peak bytes, allocation retries and OOMs; host-side, no sync) and
            the latest completed NVML reading to the block's last record as `system`.
            Where available, this includes the allocator backend, inactive split bytes
            for the native allocator, shared energy, memory clock and throttle counters.
            A worker reads temperature, SM clock, power, ECC counters, throttle reasons
            and Xid events (`pip install nvidia-ml-py`). It samples shared GPU busy time
            and memory activity together at most once a second per device. The writer
            never waits for a reading. The first CUDA flush requests one and a later
            flush attaches it once. Off by default. See `system.py`.
        data_wait: record the host time this thread spends in `next()` on PyTorch
            `DataLoader`s during training as `data_wait`, with `step_time`, on each step
            (`session.watch_loaders()`). The Hugging Face and Lightning callbacks turn it
            on. For other loaders wrap them: `session.time_data(loader)`.
        updates: record the size of the optimizer's update to each parameter on every step,
            as `update_rms`: the RMS of `lr * m_hat / (sqrt(v_hat) + eps)`, read from Adam's or
            AdamW's own state right after the step, with no copy of the weights (weight decay
            is not part of it). The `update_spike` rule reads it. Off by default: it reads
            every parameter's two moment tensors on every step, and that cost is not measured
            on a GPU. It also records the total gradient norm on every step, which the rule
            needs (per-parameter gradient norms, unless clipping was seen that step). Any
            other optimizer is not read, and the evidence says so (`not_checked`), unless it
            declares a reader (`tensorquill_updates()`) or one is given in `update_readers`.
        diagnostics: optional training summary declarations. Pass {} for observed coverage,
            or give budget, warmup, canary, factors and routers. See TRAINING_DIAGNOSTICS.md.
            Add integrity=True for training declarations and numerical_health={} for numerical summaries. See NUMERICAL_HEALTH.md.
        expert_parameters: opt in with "auto" for verified stacked experts and adapters, or a mapping
            from parameter names to ExpertParameter declarations. See expert_parameters() for observations.
        update_readers: opt-in: readers of the update size for optimizers other than
            Adam and AdamW, as a mapping from an optimizer, or an optimizer class, to a reader
            (`tensorquill.capture_updates`: what a reader gives, and the order an explicit
            reader, the optimizer's own `tensorquill_updates()` and Adam's reading are tried in).
            Needs `updates=True`; checked before anything is opened. Ignored when capture is off.
        gradient_readers: ordered reader classes. None uses the shipped fallback and an empty list
            disables it. Each class declares a unique name and takes the model at construction.
            When .grad is absent, read(parameter) returns a local dense floating tensor, None to
            pass or a reason string to refuse. See the SDK README for the optional begin_read hook.
        dataset_readers: ordered dataset reader classes for watched loaders. None selects the
            shipped reader. An empty list keeps only explicit metadata and plain dataset fields.
        checkpoint_readers: ordered classes for checkpoint files, data keys and state, layout statements
            and saved names. None selects the shipped readers. A list or tuple replaces them,
            including an empty list to disable recognition. Pass the same selection to
            load_manifest or checkpoint_manifest when taking a note before init.
        tensor_readers: converters for represented values of tensor subclasses. None selects the
            shipped readers, a list replaces them and an empty list disables conversions. Custom
            readers run only in eager capture. Unread values cannot establish a complete norm.
        attention_readers: ordered reader instances for the probe. None selects the shipped default.
            A list or tuple replaces it. Empty leaves only native scaled_dot_product_attention. A reader
            observes calls or switches modules for this pass and puts them back afterwards. A module
            a reader could not switch, or a call it could not compute as the model's own kernel, is named under
            the probe record's `attention_not_read`, and the evidence lists it under `not_checked`: the attention
            kinds stay checked, naming it, and read unavailable when no module was read or a reader could not list
            its modules. Needs `probe=`;
            checked before anything is opened. Ignored when capture is off.
        mirror_scalars: also record, as `session.log` would, the plain numbers this process logs
            through `wandb.log` / `wandb.Run.log` and `mlflow.log_metric` / `mlflow.log_metrics`,
            on the step `session.log` would give them (W&B's `step` and `commit` and MLflow's
            `step` are ignored), so incidents and `compare` have the loss and evaluation numbers beside them.
            Python `int` and `float` (not `bool`), NumPy scalars and 0-D tensors already on the CPU
            are taken; a tensor on a GPU is skipped unread (no sync), and images, tables, strings
            and lists are ignored. A key this session got from `session.log` in the same step
            (yours, or an integration's) is kept. The tracker's call, arguments, return value and
            errors are unchanged; the mirror never raises, reads no API key, calls no server and
            never reads `wandb.run.step`. Only a tracker already imported when `init` runs is
            wrapped (none is imported here): import `wandb` or `mlflow` first. `wandb.init()` may
            come before or after. A function bound before `init` (`from mlflow import log_metric`)
            and `MlflowClient` calls are not seen. The wrappers come off when the last session that
            mirrors closes or stops. See `mirror.py` and the README. `False` installs nothing.
        pinned_flush: defaults to True for CUDA capture buffers and False elsewhere. Pass False
            to use blocking copies. With pinned flushing, the ring is packed into one staging tensor
            on the device and copied into pinned host memory on the session's CUDA stream after an event on the
            current stream; the writer thread waits for the copy's event and makes every read of the
            values. The training thread makes no host read and calls no `torch.cuda.synchronize()`. The
            records are the same as with `False`. The manifest records the resolved switch
            (`pinned_flush`). Inspect `session.pinned_flush` for actual use.
            On a device that is not CUDA, or when pinned memory, the stream or a copy fails, the blocking
            copy is used for the rest of the session, said once in a warning; never an error in training.
            Two pinned buffers of one block each (about 0.3 MB for a 7B dense model at `every=50`, 1 MB
            for Mixtral 8x7B), and more while the writer is more than two blocks behind. Still read with
            a blocking copy: a logged tensor on a device other than the session's, and the probe.
        compress: `"gzip"` writes the default records file as `<run_id>.rank<N>.jsonl.gz`: gzip members
            joined end to end, one for each block the writer thread writes, each holding the same JSON lines
            as the plain file (an ordinary `.gz`: `zcat` and `gzip.open` read it, up to the first member a
            killed job left cut, where they stop with an error and the readers here go on). Compressed on the writer
            thread, never on the training thread. Defaults to `TENSORQUILL_COMPRESS`, and to None (the plain
            `.jsonl`) when neither is set. A rank whose file is already in the folder keeps that file's form,
            said once. Not taken with `sink=`, whose own file decides (`JsonlSink` writes the gzip form for a
            path ending in `.jsonl.gz`). Every reader here and `tensorquill-server --records` read both forms.
        min_free_bytes: the free space, in bytes, to leave on the filesystem that holds the records file
            (default 1 GiB). Looked at on the writer thread, once as it starts and then at most every 10 s;
            under it, capture stops for the rest of the session as when its sink fails (one warning,
            training goes on, the stop notice and the beat file say `disk_reserve`), and nothing is deleted.
            A look that fails is said once at INFO and stops nothing. None or 0: never looked at. It is not a
            promise that a checkpoint fits; for that, give the room the job's own files need.
        passes: a Passes declaration to separate a shared block's calls and compare their activation
            magnitudes and expert loads within each training forward. See pass_diagnostics.
        token_entropy: also record each router's mean token entropy over the step (`token_entropy`: the
            mean of `H = -sum_e p_e log p_e` in nats over the step's training tokens, and their number), which
            `routing_entropy_collapse` judges. Off by default: its cost under compile on a GPU (the 0.5%
            target) has not been measured. Computed inside the router's existing hook from one `logsumexp`
            of the logits, with no new hook and no sync. Read for a router whose hooked module's output is its
            logits (one given with no `indices=`, and `routers="auto"`'s `nn.Linear` gates), and for one given
            `logits=`, a function of its output that returns them (`routers="auto"` gives one to the Hugging Face
            router classes of transformers 5, which return their logits beside the chosen ids). A router read
            through `indices=` with no `logits=` is refused by name, with how to name a logits module by hand or
            give it `logits=`. Refused too are a router with fewer than two experts, one whose output turns out
            to hold expert ids or a routing map, one given `logits=` whose output held no usable logits,
            one whose output reads as probabilities, and one whose loads are not counted (with `routers="auto"`,
            one the registry refused, or the model's class when it found none). Each refusal is said once and
            written under `token_entropy_refused`, and the kind reads it as not checked. With no router named,
            `init` refuses `token_entropy=True` with a `ValueError`.
        frozen_check: also check that parameters expected to stay frozen keep their values (`frozen_weights` on
            each weight check's record, judged as `frozen_weights_changed`). Off by default. True watches every
            parameter that requires no gradient at `init`; a name or a list of `fnmatch` patterns watches those
            of them it matches. At each weight check (`weights=`'s cadence, every 50 steps when weight checks are
            off) it compares `frozen_samples` positions of each watched tensor bit for bit, and its float64 norm,
            with a baseline kept on the device (about 1.5 KB a tensor at 64 samples; no copy of a tensor), with no
            host read. A change is proven at the sampled positions only; one elsewhere is seen when it moves the
            norm. `Session.rebaseline_frozen(reason)` and `with session.frozen_change(reason):` declare an
            intended change (an adapter merge, a restore); `load_state_dict`, a dtype or device change, a
            replaced parameter and unfreezing take a new baseline by themselves. Sharded parameters (FSDP, DTensor)
            are refused, not gathered. `capture_frozen.py` has the method, its limits and its cost. Anything but
            True, False, a non-empty string or a list of them raises before anything changes.
        frozen_samples: the positions compared per watched tensor (default 64, from 1 to 4096; every element of a
            smaller tensor).
        batch_plan: what each update should hold, compared with what was trained as `batch_plan_mismatch`: a mapping
            with any of `microbatches`, `rows`, `examples` (for each update) and `updates` (in all), and `tail` and
            `scope`. `updates` counts **attempted** optimizer updates: one the loss scaler or the optimizer skipped
            counts too. `rows` and `examples` are this rank's; with `scope="job"` they are the whole job's, compared
            once every rank's records are read together. `tail` says what the loop does with the short last group of a
            pass and is needed when `microbatches` is above 1: `"flush"` steps on it, `"drop"` discards it, `"carry"`
            finishes it in the next pass. `start_step`, or the position in `resume_state`, is how many updates were
            done before this session, unless `completed_updates` says it. A key it does not know, a value of the wrong
            type, a count below 1 or a missing `tail` raises here, before anything is opened. Without it nothing is
            recorded for it. It is not filled in from a trainer's own settings. What a microbatch holds is noted by
            `Session.data` (`batch_units`) and `Session.watch_loader`; a loop that counts its microbatches and notes no
            data states their rows with `Session.record_batch_rows`. Ignored when capture is off.
        completed_updates: how many optimizer updates were attempted before this session, for the total of
            `batch_plan`, when that is not the number of the session's first step. A loop that calls its first update 1
            gives `start_step=1, completed_updates=0`, and one that resumes at step 4 after three updates gives
            `completed_updates=3`. Where nothing says how many there were, as where the saved step number also counts
            batches that were not trained on, give `"unknown"`: the total then reads as unavailable, unless the recorded
            updates alone are more than the plan has. Anything but that word and a whole number of 0 or more raises here,
            before anything is opened. Step numbers, saved progress and when probes run stay as they are. The total also
            reads as unavailable where the recorded steps do not bear the number out. No effect without a plan. Ignored
            when capture is off.
        enabled: False turns capture off for this session: `init` returns a `DisabledSession`, which has every
            public method and attribute of `Session` and does nothing, and it puts no hook on the model or the
            optimizers, makes no file or folder, starts no thread and opens no stream. Under a process group of
            several ranks it keeps its place in the run-ID exchange: on rank 0 it sets the run ID's entries in
            the group's store, so ranks that capture beside it get rank 0's run ID at once; on another rank it
            only counts the exchange, reading and waiting for nothing. Nothing else is written. No other option but `quiet` is checked then (a name
            `init` does not take still raises `TypeError`, and a `run_id` it would refuse is taken as not
            given). Not given (None), it is read from `TENSORQUILL_DISABLED`: a true value (`1`, `true`, `yes`,
            `on`) turns capture off, a false one or none leaves it on; an explicit True or False wins over the
            variable, as every argument here wins over its variable. `record_replica_spread(group)` is a
            collective on a capturing session and does nothing on a disabled one, so turn capture off on every
            rank of a replica group or on none of them. Anything but True, False or None raises `ValueError`.
        quiet: True leaves out the two lines a session says on standard error on rank 0: as it starts, the
            records file and the command that reads it (`python -m tensorquill <file>`), and as it closes, the
            file again and the command that serves the page (`python -m tensorquill serve --records <dir> --ui`;
            not at a close an exception made, so a traceback stays last); and, with capture off, the
            one line that says so. Warnings are not touched. Not given
            (None), it is read from `TENSORQUILL_QUIET` (true or false, as `TENSORQUILL_DISABLED` is); an explicit
            True or False wins. The lines go to standard error, never standard output, once a session each,
            and only on rank 0 (the rank `resolve_run` gives: the process group's, else the launcher's), so a
            job of many ranks says them once; rank 0's start line gives the world size and says each rank
            writes a file of its own. A sink with no records file (`MemorySink`) has no line. Nothing is said
            when standard error is missing, closed or broken. Anything but True, False or None raises
            `ValueError`.
    """
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError(f"enabled must be True, False or None, not {enabled!r}")
    _retire_counting_sessions(model)
    if quiet is not None and not isinstance(quiet, bool):
        raise ValueError(f"quiet must be True, False or None, not {quiet!r}")
    _environment.say_unknown()
    if not _environment.capture_on(enabled):
        session = _disabled_session(model, run_id, every=every, auto_step=auto_step, probe_every=probe_every,
                                    replica_every=replica_every, pinned_flush=pinned_flush, updates=updates)
        if session.run.rank == 0 and not _environment.quiet(quiet):
            why = "enabled=False" if enabled is False else f"{_environment.DISABLED_ENV} is set"
            _tell(f"TensorQuill: capture is off for this session ({why}): nothing is recorded.")
        return session
    if provenance is not None and _rank() != 0:
        provenance = None
    if provenance is not None:
        from . import setup_provenance

        provenance = setup_provenance.snapshot(provenance)
    _frozen_options(frozen_check, frozen_samples)
    plan_given = checked_plan(batch_plan)
    prefix_unknown = isinstance(completed_updates, str) and completed_updates == "unknown"
    if completed_updates is not None and not prefix_unknown:
        completed_updates = _explicit_step(completed_updates, 'completed_updates, unless "unknown",')
    if pinned_flush is not _OMITTED and not isinstance(pinned_flush, bool):
        raise ValueError(f"pinned_flush must be True or False, not {pinned_flush!r}")
    if not isinstance(clip_details, bool):
        raise ValueError("clip_details must be True or False")
    if isinstance(routers, str) and routers != "auto":
        raise ValueError(f'routers must be "auto", or a mapping of router module names to their expert count or a '
                         f"Router, not the string {routers!r}")
    if sink is not None and not (callable(getattr(sink, "write", None)) and callable(getattr(sink, "close", None))):
        raise ValueError(f"sink must have write(records) and close() methods, as tensorquill.JsonlSink and MemorySink "
                         f"have, not {type(sink).__name__}; to write to a file, pass sink=tensorquill.JsonlSink(path)")
    compress = _compress_form(compress, sink)
    min_free_bytes = _min_free_bytes(min_free_bytes)
    env_mode = _environment.capture_mode(capture, stacklevel=3) if capture is None else None
    if capture is not None:
        mode = capture
    elif env_mode is not None:
        if env_mode == "routers" and not routers:
            _warn(
                f"{_environment.CAPTURE_ENV}=routers needs routers=; falling back to capture=\"full\" for this "
                "model without routers.",
                stacklevel=2,
            )
            mode = "full"
        else:
            mode = env_mode
    else:
        mode = "routers" if routers else "full"
    if mode not in CAPTURE_MODES:
        raise ValueError(f"capture must be one of {sorted(CAPTURE_MODES)}, got {capture!r}")
    if mode == "routers" and not routers:
        raise ValueError('capture="routers" needs routers=; use capture="full" for a dense model')
    requested_grads, requested_weights = grads, weights
    defaults = CAPTURE_MODES[mode]
    layers = defaults["layers"] if layers is None else layers
    grads = defaults["grads"] if grads is None else grads
    weights = defaults["weights"] if weights is None else weights
    if project is not None:
        _manifest.resolve_project(project)
    if group is not None and not isinstance(group, str):
        raise ValueError(f"group must be a string, not {type(group).__name__}")
    if group is not None:
        group = str.__str__(group)
    _manifest.resolve_name(name, None)
    role = _manifest.resolve_role(role)
    run_id = _manifest.check_run_id(run_id)
    position = {}
    if resume_state is not _OMITTED:
        run_id, position = _resume_start(resume_state, start_step, run_id)
        if "next_step" in position:
            start_step = position["next_step"]
    elif start_step is _OMITTED:
        start_step = 0
    _manifest.check_metadata(tags, config)
    table = _TableOnUse(model, layers)
    plan = _plan_session(
        model, every=every, layers=layers, routers=routers, grads=grads, weights=weights,
        replica_every=replica_every, probe=probe, probe_every=probe_every, probe_head=probe_head,
        replica_params=replica_params, scaler=scaler, ends_step=ends_step, auto_step=auto_step,
        mirror_scalars=mirror_scalars, start_step=start_step, token_entropy=token_entropy, passes=passes,
        replica_probe=replica_probe, optimizers=optimizers, updates=updates, update_readers=update_readers,
        dataset_readers=dataset_readers, checkpoint_readers=checkpoint_readers,
        tensor_readers=tensor_readers,
        attention_readers=attention_readers, gradient_readers=gradient_readers, router_readers=router_readers,
        shown=table.recorded,
    )
    names = table.made()
    numerical_context = None
    integrity_enabled = False
    if type(diagnostics) is dict:
        diagnostics = diagnostics.copy()
        if "numerical_health" in diagnostics:
            numerical_context = _health.prepare(model, diagnostics.pop("numerical_health"))
        integrity_enabled = diagnostics.pop("integrity", False)
        if type(integrity_enabled) is not bool:
            raise ValueError("diagnostics.integrity must be a bool")
    diagnostic_context = _context.prepare(model, diagnostics) if diagnostics is not None else None
    expert_plan = _experts.ExpertCapture(model, expert_parameters, every) if expert_parameters is not None else None
    shared = _capture_run(run_id, position) if _group_across_ranks() else None
    if shared is not None and "_shared_step" in position:
        expected = position.pop("_shared_step")
        if run_id != shared.run_id and "saved_next_step" in position:
            # The shared identity supersedes the local one. Retain independent host counters.
            position.pop("saved_next_step")
            position["reason"] = "saved progress belongs to a different run"
            if position["source"] == "tensorquill":
                position.pop("next_step")
                for source in ("trainer", "checkpoint"):
                    if (key := source + "_next_step") in position:
                        position["source"], position["next_step"] = source, position[key]
                        start_step = position[key]
                        break
        if type(expected) is not int or position.get("next_step") != expected:
            position = {"reason": "resume does not match rank zero"}
    if position:
        if "next_step" not in position:
            if plan.probe_ranks:
                _probe_ranks.compare({"probe": False}, False)
            _warn(f"TensorQuill cannot verify the resume position ({position['reason']}). "
                  "Capture is off. Restore saved progress or give start_step explicitly.", stacklevel=2)
            session = _disabled_session(model, run_id, exchanged=shared is not None,
                                        every=every, auto_step=auto_step, probe_every=probe_every,
                                        replica_every=replica_every, pinned_flush=pinned_flush, updates=updates)
            return session
        if "reason" in position:
            _warn(f"TensorQuill: {position['reason']}. Using {position['source']} at {start_step}.", stacklevel=2)
    undo: list[Callable[[], Any]] = []
    try:
        run = shared or resolve_run(run_id)
        if position:
            plan = _replace(plan, resumed=True)
        fitted = _manifest.fit_run_id(run.run_id, run.source)
        if fitted != run.run_id:
            run = _replace(run, run_id=fitted)
        unwritable: tuple[str, BaseException] | None = None
        if sink is None:
            opened, message, error = _open_records_file(run, compress, undo)
            if opened is None:
                unwritable = (message or "", error or OSError("no records file"))
                sink = MemorySink()
            else:
                sink = opened
        second_writer = getattr(sink, "other_writer", None) is not None
        records_file = records_file_of(sink, say=True)
        restarts = _numbering_found(sink, run, start_step)
        _manifest.write_rank_settings(records_file, run.run_id, run.rank, undo,
                                      second_writer=second_writer)
        run_manifest = None
        release_manifest = None
        competing_manifest = False
        attempt = None
        if run.rank == 0 and not second_writer and not _shared_file(sink):
            redactions = {}
            if not isinstance(layers, str):
                for given, _ in plan.selected[:64]:
                    _manifest._metadata_text(given, redactions)
            labels = tracker_labels()
            device = _model_device(model, plan)
            run_manifest = _manifest.build_manifest(
                run_id=run.run_id, run_id_source=run.source,
                project=_manifest.resolve_project(project, labels.get("project"), counts=redactions),
                name=_manifest.resolve_name(name, run.run_id, labels.get("name"), counts=redactions),
                group=group or labels.get("group"), tags=tags, config=config, world_size=_world_size(),
                counts=redactions,
                pinned_flush=_use_pinned_flush(pinned_flush, device), role=role,
                hardware=_manifest.hardware_block(device, counts=redactions),
            )
            run_manifest["capture"] = {
                "mode": mode, "every": int(every),
                "layers": layers if isinstance(layers, str) else [names.recorded(name) for name, _ in plan.selected],
                "grads": plan.grad_every, "weights": plan.weight_every, "updates": updates,
                "system": system, "data_wait": data_wait, "auto_step": auto_step,
                "probe": plan.probe_fn is not None, "probe_every": probe_every,
                "replica": replica_group is not None, "replica_every": replica_every,
                "token_entropy": token_entropy, "frozen_check": _frozen_enabled(frozen_check),
                "pinned_flush_requested": "default" if pinned_flush is _OMITTED else pinned_flush,
                "pinned_flush_resolved": run_manifest["pinned_flush"],
            }
            if diagnostic_context is not None:
                run_manifest["capture"]["diagnostics"] = True
            if integrity_enabled:
                run_manifest["capture"]["integrity"] = True
            if numerical_context is not None:
                run_manifest["capture"]["numerical_health"] = True
            if expert_plan is not None:
                run_manifest["capture"]["expert_parameters"] = expert_plan.manifest
            if plan.passes is not None:
                run_manifest["capture"]["passes"] = declaration(plan.passes, names.recorded)
            if clip_details:
                run_manifest["capture"]["clip_details"] = True
            # The rank agreement is the last operation in Session construction, after setup is sent.
            if plan.probe_ranks and plan.probe_fn is not None:
                run_manifest["capture"].update(probe=None, probe_requested=True, probe_status="awaiting_rank_agreement")
            run_manifest["readers"] = plan.reader_names()
            run_manifest["capture"]["reader_overrides"] = [
                family for family, choices in (
                    ("gradient", gradient_readers), ("router", router_readers), ("dataset", dataset_readers),
                    ("checkpoint", checkpoint_readers), ("attention", attention_readers), ("update", update_readers),
                    ("tensor", tensor_readers),
                ) if choices is not None
            ]
            matches = {"tensor": list(known_tensor_readers(model, plan.tensor_readers))}
            if gradient_readers is None:
                matches["gradient"] = [r.name for r in plan.gradient_readers if r.selected and not r.failure]
            if plan.auto and plan.auto.entry:
                matches["router"] = [_router_registry._display_label(plan.auto.entry.family)]
            elif plan.auto:
                matches["router"] = list(plan.auto._matches)
            if checkpoint_readers is None:
                matches["checkpoint"] = plan.checkpoint_readers.selected
            if attention_readers is None:
                matches["attention"] = [r.name for r in plan.attention_readers if r.selected]
            run_manifest["capture"]["reader_matches"] = {k: v for k, v in matches.items() if v}
            if provenance is not None:
                attempt = _next_attempt()
                run_manifest["setup_provenance"] = setup_provenance.record(
                    provenance, attempt, run_manifest["capture"], plan, capture if capture is not None else env_mode,
                    requested_grads, requested_weights)
            run_manifest, _ = _manifest._fit_manifest(run_manifest)
            if run_manifest and records_file is not None and run.run_id:
                manifest_file = _manifest.local_manifest_path(records_file, run.run_id)
                release_manifest, competing_manifest = _claim_manifest(
                    manifest_file, warn_unavailable=provenance is not None)
                if release_manifest is not None:
                    undo.append(release_manifest)
                    undo.append(_restore_file(manifest_file))
                    run_manifest = _manifest._write_manifest(manifest_file, run_manifest) or run_manifest
                else:
                    run_manifest = None
                    if competing_manifest:
                        _warn("TensorQuill found another writer of this run manifest. "
                              "This session records locally without publishing setup or streaming.", stacklevel=2)
            if provenance is not None and run_manifest is not None:
                setup_provenance.warn(run_manifest)
        from .flight import attach

        given = sink
        if unwritable is None and not competing_manifest:
            sink = attach(
                sink, run.run_id, run.rank, endpoint, world_size=_world_size(), heartbeat_seconds=heartbeat_seconds,
                stack_seconds=stack_seconds, manifest=run_manifest,
                attempt=attempt if attempt is not None else _coming_attempt(),
            )
        if sink is not given:
            undo.append(lambda: _close_stream(sink))
        session = Session(
            model,
            run=run,
            every=every,
            sink=sink,
            layers=layers,
            routers=routers,
            _expert_plan=expert_plan,
            _diagnostic_context=diagnostic_context,
            _integrity_enabled=integrity_enabled,
            _numerical_context=numerical_context,
            grads=grads,
            weights=weights,
            auto_step=auto_step,
            replica_group=replica_group,
            start_step=start_step,
            clip_norm=clip_norm,
            clip_details=clip_details,
            replica_every=replica_every,
            replica_projection=replica_projection,
            probe=probe,
            probe_every=probe_every,
            probe_head=probe_head,
            replica_probe=replica_probe,
            scaler=scaler,
            replica_params=replica_params,
            system=system,
            data_wait=data_wait,
            updates=updates,
            ends_step=ends_step,
            optimizers=optimizers,
            mirror_scalars=mirror_scalars,
            pinned_flush=pinned_flush,
            min_free_bytes=min_free_bytes,
            token_entropy=token_entropy,
            passes=passes,
            frozen_check=frozen_check,
            frozen_samples=frozen_samples,
            _plan=plan,
            _full_capture=mode == "full",
            _beat_seconds=heartbeat_seconds,
            _names_given=names,
            _attempt=attempt,
        )
        said = names.news()
        if said:
            _warn(said, stacklevel=2)
    except BaseException:
        _undo(undo)
        raise
    session._release_manifest = release_manifest
    session.manifest = run_manifest
    if plan_given is not None:
        session._batch_plan = SessionPlan(
            plan_given, world_size=_world_size(), known=None if completed_updates is None else not prefix_unknown,
            completed=session.next_step if completed_updates is None else 0 if prefix_unknown else completed_updates)
    if position:
        session._resume_position = position
        try:
            if isinstance(resume_state, RestoredProgress):
                if resume_state.folder is not None:
                    session.checkpoint_files(resume_state.folder, event="load", record_folder=resume_state.record_folder)
            elif isinstance(resume_state, Mapping):
                session.checkpoint(resume_state, event="load")
                if "load" not in session._pending_checkpoint:
                    _warn("TensorQuill could not record the restored checkpoint.", stacklevel=2)
        except Exception:
            _warn("TensorQuill could not record the restored checkpoint.", stacklevel=2)
    if unwritable is not None:
        session._stop(unwritable[1], reason="sink_error", said=unwritable[0])
    if records_file is not None and run.rank == 0 and not _environment.quiet(quiet):
        try:
            starting, session._closing_line = _records_lines(records_file, run.run_id, _world_size())
        except Exception:  # noqa: BLE001  a line for the reader never stops a run
            starting = None
        if starting is not None:
            _tell(starting)
    if restarts is not None:
        if session.auto_step:
            _warn(_numbering_restarts(*restarts), stacklevel=2)
        else:
            session._restart_held = restarts
    return session
