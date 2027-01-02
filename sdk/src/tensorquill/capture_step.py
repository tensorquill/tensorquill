"""Per-session step ownership, boundary state machine, closure/scaler/follower hooks, and commit/rollback."""

from __future__ import annotations

import contextlib
import numbers
import operator
import os
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch

from . import evidence_loss as _ev_loss
from .data import DataStep, optimizer_entries, optimizer_step_value
from .capture_updates import (
    _NO_OPTIMIZER_WHY, _READER_OPTIMIZERS, _READER_ROWS, _READER_SKIPPED, _UPDATE_ROWS, _UPDATE_SKIPPED, SKIP_APPLIED,
    SKIP_NEITHER, SKIP_NOT_FINITE, SKIP_SKIPPED, UPDATES_HOOKS_OFF, UPDATES_NO_OPTIMIZER, _ReaderFlag,
)
from .capture_stats import _restore_versions, _short
from .capture_options import _counted_step, _explicit_step


def _weighting_term(previous, count, loss, declaration):
    """Save only the caller's scalars. The writer materializes them after the update commits."""
    def refused(reason):
        return {"state": "not_checked", "reason": reason}

    if previous and "reason" in previous:
        return previous
    if declaration is None:
        return None if previous is None else refused(_ev_loss.WINDOW)
    if count and previous is None:
        return refused(_ev_loss.WINDOW)
    try:
        if not isinstance(declaration, Mapping):
            return refused(_ev_loss.SCOPE)
        objective, reduction = declaration.get("objective"), declaration.get("rank_reduction")
        if (type(objective) is not str or objective not in _ev_loss.OBJECTIVES
                or type(reduction) is not str or reduction not in _ev_loss.REDUCTIONS):
            return refused(_ev_loss.SCOPE)
        precision = declaration.get("precision")
        if type(precision) is not str or precision not in _ev_loss.PRECISIONS:
            return refused(_ev_loss.PRECISION)
        meta = dict(objective=objective, rank_reduction=reduction, precision=precision)
        if reduction != "local":
            size, window = declaration.get("world_size"), declaration.get("window_id")
            if (type(size) is not int or not 2 <= size < 2**53 or type(window) is not str
                    or not window.strip() or not window.encode("utf-8")):
                return refused(_ev_loss.RANKS)
            meta.update(world_size=size, window_id=window)
        if previous and any(previous.get(key) != value for key, value in meta.items()):
            return refused(_ev_loss.WINDOW)
        dtypes = (torch.float64,) if precision == "float64" else (torch.float32, torch.float64)
        if type(loss) is torch.Tensor and loss.dtype not in dtypes:
            return refused(_ev_loss.PRECISION)
        term = {}
        for key in ("loss_sum", "target_count"):
            value = declaration[key]
            if type(value) is torch.Tensor:
                if value.layout != torch.strided or value.is_nested or value.is_meta or value.numel() != 1:
                    return refused(_ev_loss.INVALID)
                if key == "loss_sum" and value.dtype not in dtypes:
                    return refused(_ev_loss.PRECISION)
                if key == "target_count" and value.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                    return refused(_ev_loss.INVALID)
                value = value.detach().reshape(()).clone()
            elif type(value) is int:
                if key == "target_count" and value < 0:
                    return refused(_ev_loss.INVALID)
                if key == "target_count" and value >= 2**53:
                    return refused(_ev_loss.RANGE)
                if key == "loss_sum":
                    value = float(value)
            elif key == "target_count" or type(value) is not float:
                return refused(_ev_loss.INVALID)
            term[key] = value
        return {**meta, "terms": [*(previous["terms"] if previous else []), term]}
    except OverflowError:
        return refused(_ev_loss.RANGE)
    except Exception:
        return refused(_ev_loss.INVALID)


def _weighting_values(note):
    if not note:
        return {"state": "not_checked", "reason": _ev_loss.INVALID}
    if "reason" in note:
        return note
    try:
        return {**note, "terms": [
            {k: v[0].value(v[1]) if isinstance(v, tuple) else v for k, v in term.items()}
            for term in note["terms"]]}
    except Exception:
        return {"state": "not_checked", "reason": _ev_loss.INVALID}


FOREIGN_STEPS_WARNING = 10
#: The longest a step's end waits for a close() or flush() on another thread to be done with the ring, and the longest
#: any thread waits for the few lines another runs under the ring's lock (`_StepAccount.take_ring`).
STEP_END_WAIT_SECONDS = 10.0
_CALLER_SKIPPED = "caller_skipped"
_OPTIMIZER_SKIPPED = "optimizer_skipped"
_FLAG_NOT_READ = "flag_not_read"
_CLIP_CALLS = "clip_calls"
_CLIP_WHOLE = "clip_grad_norm_whole"
_MICROBATCHES = "microbatches"
_MICROBATCHES_NOTED = "microbatches_noted"
_SKIPPED_OPTIMIZERS = "scaler_skipped_optimizers"
_SCALED_OPTIMIZERS = "scaler_optimizers"

_UNSET = object()
_REAL_TIME = time
_DYNAMO_DIR = str(Path(torch._dynamo.__file__).parent)
_is_dynamo_compiling = torch.compiler.is_dynamo_compiling
_CHECKPOINT_STATE = "torch.distributed.checkpoint.state_dict"
_NAMED_OPTIMIZER = "torch.distributed.optim.named_optimizer"
_INITIALISERS = {(_CHECKPOINT_STATE, "_init_optim_state"), (_NAMED_OPTIMIZER, "init_state")}


class _OptimizerHooks:
    """One PyTorch hook pair, observing an immutable snapshot per iteration."""

    subscribers: tuple[Any, ...] = ()

    def before(self, optimizer, args, kwargs):
        changed = None
        for subscriber in self.subscribers:
            session = subscriber.session
            if session is None:
                continue
            if session.auto_step:
                result = session._step_account.before_optimizer_step(optimizer, args, kwargs)
                if result is not None:
                    args, kwargs = changed = result
            else:
                session._learn_owner(optimizer, args, kwargs)
        return changed

    def after(self, optimizer, args, kwargs):
        for subscriber in self.subscribers:
            session = subscriber.session
            if session is not None and session.auto_step and session._step_account.step_depth:
                session._step_account.after_optimizer_step(optimizer, args, kwargs)


def _caller_frame(depth: int) -> Any:
    """The caller's frame, skipping compiler and shared optimizer dispatch wrappers."""
    frame = sys._getframe(depth + 1)
    while frame is not None and (frame.f_code.co_filename.startswith(_DYNAMO_DIR)
                                 or frame.f_code is _OptimizerHooks.before.__code__
                                 or frame.f_code is _OptimizerHooks.after.__code__):
        frame = frame.f_back
    return frame


def _check_skipped(skipped: Any) -> None:
    """Refuse a `skipped` that is not True, False, None or a 0-d tensor, from its type and dimensions alone: no value
    of a tensor is read."""
    if skipped is None or isinstance(skipped, bool):
        return
    if isinstance(skipped, torch.Tensor):
        if skipped.ndim == 0:
            return
        raise TypeError(f"skipped must be True, False or None, or a 0-d tensor, not a tensor of {skipped.ndim} dimensions")
    raise TypeError(f"skipped must be True, False or None, or a 0-d tensor, not {type(skipped).__name__}")


def _flag_unread(flag: torch.Tensor) -> str | None:
    """Why a 0-d `skipped` tensor cannot be kept for the flush, from its device and layout alone (no value read, so
    no wait for the device), as `log` judges a value; None when it can. Such a flag was taken before: one on `meta`
    then failed as the block was moved off the device and one that is sparse failed as it was kept, and either
    stopped capture for the session and lost the steps of the block with it."""
    if flag.device.type == "meta":
        return "the tensor is on meta, which holds no values"
    if flag.is_nested:
        return "the tensor is a nested tensor"
    if flag.layout != torch.strided:
        return f"the tensor is a {str(flag.layout).removeprefix('torch.')} tensor, not a dense one"
    return None


def _kept_skip_flag(flag: torch.Tensor) -> torch.Tensor:
    """An optimizer's skip flag as the step keeps it until the flush: a new float32 0-d tensor on the flag's own
    device, made with device work alone (no sync, nothing moved), so a flag the optimizer overwrites in place later
    leaves it as it was. It holds SKIP_SKIPPED for a flag of 1 (the update was skipped), SKIP_APPLIED for 0,
    SKIP_NOT_FINITE for a NaN or an infinity and SKIP_NEITHER for any other value; a bool tensor is read as 0 or 1.
    Small whole numbers, so they come through the flush's stacking with any other value of the step whatever dtype
    that is stacked to. A flag that holds no values to read (`_flag_unread`: an update reader's on `meta`, say) is
    kept as SKIP_NEITHER on the CPU, so its update is never read as applied and the flush has nothing to fail on."""
    if _flag_unread(flag) is not None:
        return torch.tensor(SKIP_NEITHER)
    value = flag.detach()
    code = torch.where(torch.isfinite(value), SKIP_NEITHER, SKIP_NOT_FINITE).float()
    code = torch.where(value == 1, SKIP_SKIPPED, code)
    return torch.where(value == 0, SKIP_APPLIED, code)


_SKIP_FLAG_NOT_READ = {
    SKIP_NOT_FINITE: "the optimizer's skip flag was not finite at the flush, so whether its update was applied is not"
                     " known; it is read as skipped",
    SKIP_NEITHER: "the optimizer's skip flag was neither 0 nor 1 at the flush, so whether its update was applied is"
                  " not known; it is read as skipped",
}


def _check_microbatches(microbatches: Any) -> int | None:
    """`microbatches` as an int, or None: refuse a bool, a tensor (whose value would need a read of the device) or
    anything without `__index__` with `TypeError`, and a negative count with `ValueError`."""
    if microbatches is None:
        return None
    if isinstance(microbatches, (bool, torch.Tensor)) or not hasattr(type(microbatches), "__index__"):
        raise TypeError(f"microbatches must be a whole number of 0 or more, not {type(microbatches).__name__}")
    count = operator.index(microbatches)
    if count < 0:
        raise ValueError(f"microbatches must be a whole number of 0 or more, not {count}")
    return count


def _skipped_by(by_scaler: bool, by_caller: bool) -> str:
    """The record's `step_skipped_by` for a skipped step: `both` for the scaler and a caller's bool, `scaler`,
    `caller`, else `optimizer` (a flag of 1, or one that could not be read). On a step the scaler skipped the
    optimizer's flag is not read: GradScaler (`step` and `_maybe_opt_step`, read in PyTorch 2.15.0 and 2.11.0) calls
    the optimizer's `step()` only when it found no Inf or NaN, so its flag is the previous update's, unless the
    optimizer sets `_step_supports_amp_scaling`, when it is stepped every time with the scaler's `found_inf` and its
    flag cannot tell a skip of its own from the scaler's."""
    if by_scaler:
        return "both" if by_caller else "scaler"
    return "caller" if by_caller else "optimizer"


def _initialising_state(frame: Any, limit: int = 8) -> bool:
    """Whether the optimizer step whose wrapper runs at `frame` was called by one of PyTorch's two functions that
    step an optimizer only to initialise its state. That call is not a training step. They are
    `_init_optim_state` in `torch.distributed.checkpoint.state_dict`, called before every read and load of an
    optimizer's state, which steps once with zero gradients it set itself and every `lr` at 0, and
    `_NamedOptimizer.init_state` in `torch.distributed.optim.named_optimizer`, which steps once with zero gradients
    it set itself and the rates as they are (the same text in PyTorch 2.6.0 and 2.15.0). Each is recognised by the
    module and function name of a caller's frame, within `limit` frames, which leaves room for a scheduler's or a
    subclass's wrapper of `step` (`init_state` is two frames above the inner optimizer's step wrapper, three under
    a scheduler's): no rate, gradient or sync is read, and nothing is imported. A library that steps an optimizer
    the same way from a function of its own is not recognised, and its call is counted as a step."""
    if _CHECKPOINT_STATE not in sys.modules and _NAMED_OPTIMIZER not in sys.modules:
        return False
    while frame is not None and limit > 0:
        if (frame.f_globals.get("__name__"), frame.f_code.co_name) in _INITIALISERS:
            return True
        frame, limit = frame.f_back, limit - 1
    return False


def _frame_key(frame: Any, optimizer: Any) -> tuple[int, Any, Any]:
    """What a session keeps of the optimizer step it is in (`outer_frame`), to tell a step taken inside it:
    the step wrapper's frame by its `id` and code, and a weak reference to the stepping optimizer (None for one
    that cannot be referred to weakly), never the frame or the optimizer."""
    try:
        ref = weakref.ref(optimizer)
    except TypeError:
        ref = None
    return id(frame), frame.f_code, ref


def _on_stack(key: tuple[int, Any, Any] | None, start: Any, limit: int = 64) -> bool:
    """Whether the step `key` names (`_frame_key`) is still in progress on the stack at `start` or a caller
    of it, within `limit` frames. Never raises."""
    if key is None:
        return False
    ident, code, ref = key
    while start is not None and limit > 0:
        if id(start) == ident and start.f_code is code:
            return ref is not None and _steps_optimizer(start, ref())
        start, limit = start.f_back, limit - 1
    return False


def _steps_optimizer(frame: Any, optimizer: Any) -> bool:
    """Whether `frame`, a frame of PyTorch's optimizer step wrapper, is the step of `optimizer` (not None): its
    local `self`, or the first of its `args`. False when neither can be read."""
    if optimizer is None:
        return False
    try:
        local = frame.f_locals
        stepping = local.get("self", _UNSET)
        if stepping is _UNSET:
            args = local.get("args")
            stepping = args[0] if isinstance(args, tuple) and args else None
        return stepping is optimizer
    except Exception:  # noqa: BLE001
        return False


def _group_sizes(optimizer: Any) -> tuple[int, ...]:
    """How many parameters each of `optimizer`'s groups holds."""
    groups = optimizer.param_groups
    if len(groups) == 1:
        return (len(groups[0]["params"]),)
    return tuple(len(group["params"]) for group in groups)


class _ScalerWatch:
    """The `update` wrapper TensorQuill installs on one `GradScaler`, and its state: the sessions that watch the
    scaler, in the order they began, and what `scaler.update` was before."""

    __slots__ = ("sessions", "original", "had_attribute", "wrapper", "__weakref__")

    def __init__(self, original: Callable[..., Any], had_attribute: bool) -> None:
        self.sessions: list[Any] = []
        self.original = original
        self.had_attribute = had_attribute
        self.wrapper: Callable[..., Any] | None = None


def _scaler_watch(scaler: Any) -> _ScalerWatch | None:
    """The TensorQuill wrapper that is `scaler.update` now, if one is."""
    watch = getattr(vars(scaler).get("update"), "_tensorquill_watch", None)
    return watch if isinstance(watch, _ScalerWatch) else None


def _install_scaler_watch(scaler: Any) -> _ScalerWatch:
    had_attribute = "update" in vars(scaler)
    watch = _ScalerWatch(scaler.update, had_attribute)

    def update(*args: Any, **kwargs: Any) -> Any:
        sessions = list(watch.sessions)
        ends = [session._step_account.scaler_before_update(scaler) for session in sessions]
        out = watch.original(*args, **kwargs)
        try:
            for session, end in zip(sessions, ends):
                session._step_account.scaler_after_update(end)
        except BaseException:
            for session in sessions:
                session._step_account.take_back_step()
            raise
        return out

    update = torch.compiler.disable(update)
    update._tensorquill_watch = watch  # type: ignore[attr-defined]
    watch.wrapper = update
    scaler.update = update
    return watch


_CLOSURE_READER: list[Callable[..., Any]] = []


def _closure_reader() -> Callable[..., Any]:
    """`_StepAccount.read_in_closure` kept from `torch.compile`, made once a process at the first step taken
    with a closure and called with the account as its first argument."""
    if not _CLOSURE_READER:
        _CLOSURE_READER.append(torch.compiler.disable(_StepAccount.read_in_closure))
    return _CLOSURE_READER[0]


_ON_A_DEVICE: Any = object()


def _given_rates(lr: Any) -> Any:
    """`Session.step`'s `lr=` as a list of floats on the host, or `_ON_A_DEVICE` when any value is a device tensor."""
    if lr is None:
        return None
    if isinstance(lr, torch.Tensor) and lr.device.type != "cpu":
        return _ON_A_DEVICE
    if isinstance(lr, numbers.Real) or getattr(lr, "ndim", None) == 0:
        return [float(lr)]
    values = list(lr)
    if any(isinstance(v, torch.Tensor) and v.device.type != "cpu" for v in values):
        return _ON_A_DEVICE
    return [float(v) for v in values]


def _optimizer_snapshot(optimizer: Any, before: int) -> dict[str, Any]:
    """One optimizer's state around the step after a load."""
    step = optimizer_step_value(optimizer)
    params = [p for group in optimizer.param_groups for p in group.get("params", ())]
    return {
        "entries_before": before,
        "entries_after": optimizer_entries(optimizer),
        "step_after": step if isinstance(step, torch.Tensor) or (
            isinstance(step, (int, float)) and not isinstance(step, bool)
        ) else None,
        "lr": _learning_rates(optimizer),
        "params": len(params),
        "sizes": [int(p.numel()) for p in params[:64]],
    }


def _learning_rates(optimizer: Any) -> list[float] | None:
    rates = []
    for group in optimizer.param_groups:
        lr = group.get("lr")
        if isinstance(lr, torch.Tensor):
            if lr.device.type != "cpu":
                return None
            lr = lr.item()
        if lr is None:
            return None
        rates.append(float(lr))
    return rates


NOT_A_STEP_PHASE = "not_a_step"
_KEPT_BUFFERS = ("_grad", "_clip", "_update", "_spread")
_KEPT_FLAGS = ("_grads_recorded", "_grads_partial", "_read_all", "_by_hand", "_clip_recorded", "_clip_unread",
               "_clip_calls", "_numerical_clip", "_numerical_refusal",
               "_clip_step_calls", "_clip_whole", "_clip_compiled", "_update_recorded", "_updates_handed", "_reader_skipped", "_optimizers_stepped", "_spread_recorded", "_spread_scope",
               "_pending_data_wait")


class NotAStep:
    """What `Session.not_a_step()` returns: the open marker, ended by `end()` or at the end of a `with` block.
    One made inert (for a closed or stopped session, or while another marker is open) does nothing.

    At its start it keeps what the step in progress holds (`_begin`): a copy on the device of the hooks' buffers and
    of the gradient, total-norm, update-size and spread sums, the host flags that say which of them were read, the
    data note (set aside, so `data()` inside starts a new one) and the held forwards' counts. At its end it puts them
    all back (`_put_back`), so nothing gathered in between reaches a record."""

    __slots__ = ("_session", "_phase", "_hooked", "_others", "_flags", "_read_now", "_held", "_data_step")

    def __init__(self, session: Any = None) -> None:
        self._session = session

    def __enter__(self) -> "NotAStep":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.end()

    def _begin(self) -> None:
        s = self._session
        with torch.no_grad():
            self._hooked = [(b, b.clone()) for b in (s._act, *s._counts_list, *s._entropy_list) if b.numel() > 0]
            self._others = []
            for name in _KEPT_BUFFERS:
                buf = getattr(s, name, None)
                if isinstance(buf, torch.Tensor) and buf.numel() > 0:
                    self._others.append((name, buf, buf.clone()))
        self._flags = {name: getattr(s, name) for name in _KEPT_FLAGS}
        self._read_now = set(s._read_now)
        self._held = [held.n for held in s._held_forwards]
        self._data_step, s._data_step = s._data_step, None
        self._phase = s._phase
        if s._phase == "train":
            s.set_phase(NOT_A_STEP_PHASE)

    def end(self) -> None:
        """End the marker: the step in progress holds again what it held at its start, and the phase is what it was.
        A second call, or one on an inert marker, does nothing. Never raises: an error of its own stops capture with
        one warning."""
        s, self._session = self._session, None
        if s is None:
            return
        if s._not_a_step is self:
            s._not_a_step = None
        try:
            self._put_back(s)
        except Exception as error:  # noqa: BLE001  never into training
            if not s._closed and not s._stopped:
                s._stop(error, f"ending session.not_a_step() raised {_short(error)}")
        finally:
            if s._phase == NOT_A_STEP_PHASE:
                s.set_phase(self._phase)

    @torch.no_grad()
    def _put_back(self, s: Any) -> None:
        hooked = [b for b, _ in self._hooked]
        versions = [b._version for b in hooked]
        for buf, kept in self._hooked:
            buf.copy_(kept)
        if hooked:
            _restore_versions(hooked, versions)
        s._cut_clip_sum()
        for name, buf, kept in self._others:
            current = getattr(s, name)
            if current is not buf:
                current.zero_()
            current[: kept.shape[0]].copy_(kept)
        for name, value in self._flags.items():
            setattr(s, name, value)
        s._read_now.clear()
        s._read_now.update(self._read_now)
        for held, n in zip(s._held_forwards, self._held):
            held.n = n
        s._data_step = self._data_step

    def cut_by_step(self, step: int, warn: Callable[..., None], stacklevel: int) -> None:
        """A step ended while the marker was open: end it first, with one warning, so the step's record holds only
        what was gathered before it opened."""
        self.end()
        warn(
            f"TensorQuill: step {step} ended inside session.not_a_step(), which was still open; the marker is ended "
            "there, and nothing that ran inside it is on that step's record (its layer statistics, router counts, "
            "data notes and the gradients read inside it are left out). End the marker before the step's own "
            "forwards.",
            stacklevel=stacklevel,
        )


class _StepAccount:
    """Single owner of a session's step boundaries, optimizer leadership, closure/scaler/follower hooks,
    step commit, and signal-safe step rollback."""

    def __init__(
        self,
        session: Any,
        *,
        auto_step: bool,
        scaler: Any,
        ends_step: Any,
        warn_fn: Callable[..., None],
        from_signal_fn: Callable[[BaseException], bool],
        capture_ns: Mapping[str, Any] | None = None,
    ) -> None:
        self._session_ref = weakref.ref(session)
        self.auto_step = auto_step
        self.scaler = scaler
        self.commit_on_update = scaler is not None and auto_step
        if not auto_step:
            self.mode = "manual"
        elif scaler is not None:
            self.mode = "scaler_update"
        elif ends_step is not None:
            self.mode = "explicit_ender"
        else:
            self.mode = "lead_with_followers"
        self.ends_step: weakref.ref[Any] | None = weakref.ref(ends_step) if ends_step is not None else None
        self.ends_step_waiting = 0
        self.scaler_watch_of: _ScalerWatch | None = None

        self.lead: weakref.ref[Any] | None = None
        self.leading = True
        self.since_lead: weakref.WeakSet[Any] = weakref.WeakSet()
        self.others_at_lead: tuple[weakref.ReferenceType[Any], ...] = ()
        self.lead_mark: tuple[Any, Any, int | None] | None = None
        self.lead_mark_of: Callable[[], Any] = lambda: None
        self.shares_lead: weakref.WeakKeyDictionary[Any, tuple[Any, bool]] = weakref.WeakKeyDictionary()
        self.followers = False
        self.newest_stepped: frozenset[int] = frozenset()
        self.grads_cut = False
        self.recheck = False
        self.probe_owed = False

        self.grads_after_step = False
        self.in_closure: dict[str, Any] | None = None
        self.parked_scratch: torch.Tensor | None = None
        self.stepped = False
        self.observed_pre = False
        self.factor_scales = None
        self.foreign_stepped = False
        self.weight_check_owed = False
        self.step_depth = 0
        self.update_pending = False
        self.outer_frame: tuple[int, Any, Any] | None = None
        self.closure_running = False
        self.raised_dropped = False

        self.consumed_verdicts: set[int] = set()
        self.consumed_now: set[int] = set()
        self.given_back: set[int] = set()
        self.skip_found: dict[int, tuple[list[torch.Tensor], torch.device, frozenset[int]]] = {}
        self.microbatches: int | str | None = None  # a str is "unknown" (`Session.record_microbatches`)
        self.pending_lr: list[float] | None = None
        self.pending_amp: dict[str, Any] = {}

        # Both end with what the next weight check compares with: the last norms, and which were not read exactly.
        self.commit_cut: tuple[int, int, int, bool, int, int, tuple[Any, Any]] | None = None
        self.commit_abandoned: tuple[int, int, tuple[Any, Any]] | None = None
        # A step's end, close() and flush() on different threads take turns with the ring (`take_ring`).
        self.end_lock = threading.Condition(threading.RLock())
        self.end_owner: int | None = None
        self.end_frame: Any = None
        self.closing_wrapper: Any = None
        self.close_asked: tuple[BaseException | None, float | None] | None = None
        self.flush_asked = False
        self.ring_timeout: TimeoutError | None = None
        self.late_kept: tuple[int, dict[str, Any] | None] | None = None
        self.late_spares: dict[str, torch.Tensor] = {}

        self._warn = warn_fn
        # The `Session.step()` and `record_step()` calls now above this account on the stack: each adds one frame.
        self.wrapped = 0
        self._from_signal_handler = from_signal_fn
        self._capture_ns = capture_ns

    @property
    def session(self) -> Any:
        return self._session_ref()

    def before_optimizer_step(self, optimizer: Any, args: Any, kwargs: Any) -> tuple[Any, Any] | None:
        try:
            s = self.session
            if s._closed and not s._probe_ranks:
                return
            wrapper = _caller_frame(1)
            if _initialising_state(wrapper):
                return
            if not s._owns(optimizer):
                # A scaler can step copies of the model's parameters. Other
                # optimizers in the same process do not witness this update.
                if self.commit_on_update and id(optimizer) in getattr(self.scaler, "_per_optimizer_states", {}):
                    self.foreign_stepped = True
                s._note_shards(optimizer)
                if not s._stopped and not s._closed:
                    s._note_foreign_step(optimizer)
                return
            if self.step_depth and _on_stack(self.outer_frame, wrapper.f_back):
                self.step_depth += 1
                return
            if self.step_depth and not s._by_hand:
                s._grads_recorded = s._grads_partial = s._read_all = False
                s._read_now.clear()
            if self.step_depth and not self.raised_dropped:
                self.drop_stated()
            self.raised_dropped = False
            self.step_depth, self.outer_frame = 1, _frame_key(wrapper, optimizer)
            self.in_closure = None
            lead = self.lead() if self.lead is not None else None
            if self.ends_step is not None:
                ender = self.ends_step()
                if ender is not None and optimizer is ender:
                    if lead is not ender:
                        self.lead, lead = weakref.ref(ender), ender
                elif lead is None and self.ends_step_waiting >= 0 and not s._stopped and not s._closed:
                    self.ends_step_waiting += 1
                    if self.ends_step_waiting == FOREIGN_STEPS_WARNING:
                        self.ends_step_waiting = -1
                        self._warn(
                            f"TensorQuill has recorded no steps: {FOREIGN_STEPS_WARNING} steps of optimizers that hold "
                            "this model's parameters ran, and the optimizer passed as ends_step= has not stepped. A "
                            "step ends only when that optimizer's step returns; nothing is recorded until it does.",
                            stacklevel=2,
                        )
                self.leading = ender is not None and optimizer is ender
            elif lead is None:
                self.lead, lead = weakref.ref(optimizer), optimizer
            elif optimizer is not lead and self.takes_lead(optimizer, lead):
                self.lead, lead = weakref.ref(optimizer), optimizer
                self.followers = False
            if self.ends_step is None:
                self.leading = optimizer is lead
            if self.leading or self.ends_step is not None:
                self.update_pending = True
            if self.leading:
                try:
                    self.others_at_lead = tuple(weakref.ref(o) for o in self.since_lead)
                except Exception:  # noqa: BLE001
                    self.others_at_lead = ()
                self.since_lead.clear()
                if self.ends_step is None and not self.commit_on_update:
                    s._updates_tracker.clear_owners()
            else:
                try:
                    self.since_lead.add(optimizer)
                except TypeError:
                    pass
            if s._stopped or s._closed or self.ring_timeout is not None:
                return
            if self.leading and s._frozen and (s.updates or s._grads_wanted()):
                s._take_unfrozen()
            if self.leading and self.probe_owed:
                self.run_owed_probe()
            if self.leading and s._snapshot_due:
                s._snapshot_before = optimizer_entries(optimizer)
            if s._each_snapshot is not None:
                if self.leading:
                    s._each_lead_steps += 1
                    if s._each_lead_steps > 1:
                        s._each_snapshot = None
                if s._each_snapshot is not None and id(optimizer) not in s._each_snapshot:
                    s._each_snapshot[id(optimizer)] = optimizer_entries(optimizer)
            closure = kwargs.get("closure", args[1] if len(args) > 1 else None)
            self.grads_after_step = callable(closure)
            if self.leading and s._integrity is not None:
                reliable = not (self.grads_after_step or s._not_a_step is not None or s._may_give_back(optimizer)
                                or self.followers or self.others_at_lead)
                s._integrity.before(optimizer, reliable)
            if self.leading and s._experts is not None:
                reliable = not (self.grads_after_step or s._not_a_step is not None or s._may_give_back(optimizer))
                s._experts.before(optimizer, reliable, "grad_scaler" in kwargs)
            if s._updates_tracker.pre_readers and s.updates:
                if self.grads_after_step:
                    s._updates_tracker.invalidate_before(optimizer)
                else:
                    s._updates_tracker.before_step(optimizer, s._next_step)
            if self.leading and not self.grads_after_step and not s._grads_recorded and s._grads_wanted():
                s._read_lead_grads(optimizer)
                if s._diagnostic_context is not None:
                    self.observed_pre = ("grad_scaler" not in kwargs and vars(optimizer).get("grad_scale") is None
                                         and not self.followers and not s._may_give_back(optimizer))
                    if self.observed_pre and s._read_factor_scales is not None:
                        self.factor_scales = s._read_factor_scales()
            elif not self.leading and not self.grads_after_step:
                s._read_own_grads(optimizer)
            elif self.grads_after_step:
                return self.wrap_closure(optimizer, closure, args, kwargs)
        except Exception as error:  # noqa: BLE001  never into the user's optimizer.step() (AUDIT A-14)
            if self._from_signal_handler(error):
                raise
            s._stop(error, f"its hook before an optimizer's step raised {_short(error)}")

    def drop_stated(self) -> None:
        """Drop the count and the rows stated for a step that raised: it made no update."""
        self.microbatches = None
        self.observed_pre = False
        self.factor_scales = None
        if self.session._integrity is not None:
            self.session._integrity.clear()
        if self.session._batch_plan is not None:
            self.session._batch_plan.stated = []

    def drop_raised(self) -> None:
        """Before a count or rows are stated: drop those of a step that raised, which left its key and is no longer on
        the stack. Once for each such step, so what is stated since for the next one stays. While the step's closure
        runs the stack is not read: in a compiled step Dynamo warns of `sys._getframe`, and a count may be stated on
        another thread."""
        if not self.closure_running and not self.raised_dropped and not _on_stack(
                self.outer_frame, sys._getframe(1), sys.getrecursionlimit()):
            self.drop_stated()
            self.raised_dropped = True

    def wrap_closure(self, optimizer: Any, closure: Callable[..., Any], args: Any, kwargs: Any) -> tuple[Any, Any]:
        """Replace `closure` in the step's arguments so gradients are read each time the closure returns."""
        state: dict[str, Any] = {"optimizer": id(optimizer), "leading": self.leading, "read": False, "parked": None}
        self.in_closure = state
        read = _closure_reader()

        def closure_then_read(*given: Any, **named: Any) -> Any:
            try:
                self.closure_running = True
                out = closure(*given, **named)
            finally:
                self.closure_running = False
            if self.in_closure is state:
                read(self, optimizer, state)
            return out

        if callable(kwargs.get("closure")):
            return args, {**kwargs, "closure": closure_then_read}
        return (args[0], closure_then_read, *args[2:]), kwargs

    @torch.no_grad()
    def read_in_closure(self, optimizer: Any, state: dict[str, Any]) -> None:
        """Read gradients when a step's closure returns, before the optimizer modifies `.grad` in place."""
        try:
            s = self.session
            if s._closed or s._stopped or self.in_closure is not state:
                return
            if s._updates_tracker.pre_readers and s.updates:
                if state.get("evaluated"):
                    s._updates_tracker.invalidate_before(optimizer)
                else:
                    state["evaluated"] = True
                    s._updates_tracker.before_step(optimizer, s._next_step)
            if state["leading"]:
                if s._by_hand or not s._grads_wanted():
                    return
                if not state["read"] and (s._grads_partial or s._grads_recorded):
                    state["prior"] = s._grad[:, :2].clone()
                if "prior" in state and state["read"]:
                    s._grad[:, :2].copy_(state["prior"])
                elif state["read"]:
                    indices = s._lead_reads(optimizer)
                    if indices is None:
                        s._grad[:, :2].zero_()
                    elif indices:
                        s._grad[:, :2].index_fill_(0, s._index(tuple(indices)), 0.0)
                s._read_lead_grads(optimizer)
                state["read"] = True
                return
            if not (s._grads_wanted() or (s._steps and s._ring_grad_seen and s._ring_grad_seen[-1])):
                return
            indices = s._held_entry(optimizer)[1]
            if not indices:
                return
            n = len(s._params)
            index = s._held_index(optimizer)
            parked = self.parked_scratch
            if parked is None or parked.shape[0] != n or parked.device != s._grad.device:
                parked = self.parked_scratch = torch.zeros(n, 2, dtype=s._grad.dtype, device=s._grad.device)
            elif len(indices) == n:
                parked.zero_()
            else:
                parked.index_fill_(0, index if index is not None else s._index(tuple(indices)), 0.0)
            s._read_grads(indices, parked, index)
            state["parked"] = indices
            state["read"] = True
        except Exception as error:  # noqa: BLE001  never into the user's optimizer.step() (AUDIT A-14)
            if self._from_signal_handler(error):
                raise
            s._stop(error, f"its read of the gradients in an optimizer's closure raised {_short(error)}")

    def parked_for(self, optimizer: Any) -> tuple[tuple[int, ...], torch.Tensor] | None:
        """Positions and scratch tensor from `read_in_closure`, or None."""
        s = self.session
        state, self.in_closure = self.in_closure, None
        if state is None or state["optimizer"] != id(optimizer) or state["parked"] is None:
            return None
        parked = self.parked_scratch
        if parked is None or parked.shape[0] != len(s._params) or s._held_entry(optimizer)[1] != state["parked"]:
            return None
        return state["parked"], parked

    def after_optimizer_step(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        """After every optimizer step (`auto_step`). Handles follower merges, lead transition, and rollback."""
        try:
            s = self.session
            ticks = s._step_ends
            if (s._closed and not s._probe_ranks) or _initialising_state(_caller_frame(1)) or not s._owns(optimizer):
                return
            if self.step_depth > 1:
                self.step_depth -= 1
                return
            if not self.take_ring():
                self.step_depth, self.outer_frame = 0, None
                self.stepped = True
                if self.leading and not self.commit_on_update:
                    self.end_unrecorded(ticks)
                return
            if s._closed and not s._probe_ranks:
                return
            self.step_depth, self.outer_frame = 0, None
            parked = self.parked_for(optimizer)
            self.stepped = True
            if (
                not self.leading and self.ends_step is None
                and callable(kwargs.get("closure", args[1] if len(args) > 1 else None))
            ):
                lead = self.lead() if self.lead is not None else None
                if lead is not None and self.backward_since_lead() and self.shares_with_lead(optimizer, lead):
                    self.lead, self.leading, self.followers = weakref.ref(optimizer), True, False
                    self.since_lead.clear()
            if self.leading:
                self.mark_lead_grad(optimizer)
            if s._stopped or s._closed:
                if self.leading and not self.commit_on_update:
                    self.end_unrecorded(ticks, None)
                return
            if self.leading and s._experts is not None:
                s._experts.after(optimizer)
            follows = not self.leading and not self.commit_on_update and bool(s._steps) and self.ends_step is None
            if follows:
                closure = callable(kwargs.get("closure", args[1] if len(args) > 1 else None))
                self.late_kept = (threading.get_ident(), self.keep_late(optimizer, closure))
            if not self.leading and callable(kwargs.get("closure", args[1] if len(args) > 1 else None)):
                s._read_own_grads(optimizer, parked)
            if s.updates:
                stepped_with = callable(kwargs.get("closure", args[1] if len(args) > 1 else None))
                if follows and not s._update_recorded:
                    self.read_late_updates(optimizer, closure=stepped_with)
                    self.take_late_reader_skipped(optimizer)
                else:
                    if s._updates_tracker.read_step(optimizer, s._update, s._next_step, closure=stepped_with):
                        s._update_recorded = True
                    self.take_reader_skipped(optimizer)
            if follows:
                self.follow()
                s._observe_again(optimizer)
            if s._each_snapshot is not None and isinstance(s._each_snapshot.get(id(optimizer)), int):
                taken = _optimizer_snapshot(optimizer, s._each_snapshot[id(optimizer)])
                s._each_snapshot[id(optimizer)] = None
                if "load" in s._pending_checkpoint or not s._steps or not s._ring_checkpoint:
                    s._pending_checkpoint.setdefault("optimizers", []).append(taken)
                else:
                    row = s._ring_checkpoint[-1] or {}
                    s._ring_checkpoint[-1] = {**row, "optimizers": [*row.get("optimizers", ()), taken]}
            self.late_kept = None
            if not self.leading:
                return
            if self.grads_after_step and not s._grads_recorded and s._grads_wanted():
                s._read_lead_grads(optimizer, parked)
            if s._snapshot_due and s._snapshot_before is not None:
                s._snapshot_due = False
                s._pending_checkpoint["optimizer"] = {
                    "entries_before": s._snapshot_before,
                    "entries_after": optimizer_entries(optimizer),
                    "step_after": optimizer_step_value(optimizer),
                }
            self.pending_lr = _learning_rates(optimizer)
            if s._integrity is not None:
                s._integrity.after(optimizer, self.pending_lr)
            if not self.commit_on_update:
                self.commit(None)
        except BaseException as error:
            if not self.take_ring():
                if self.leading and not self.commit_on_update:
                    self.end_unrecorded(self.session._step_ends)
                if not isinstance(error, Exception) or self._from_signal_handler(error):
                    raise
                return
            late, self.late_kept = self.late_kept, None
            if late is not None and late[1] is not None:
                self.put_late_back(late[1])
            elif late is not None and s._closed and isinstance(error, Exception) and not self._from_signal_handler(error):
                return
            self.take_back_step()
            if not isinstance(error, Exception) or self._from_signal_handler(error):
                raise
            s._stop(error, f"its hook after an optimizer's step raised {_short(error)}")
            if self.leading and not self.commit_on_update:
                self.end_unrecorded(ticks)
        finally:
            try:
                self.give_ring(optimizer_step=True)
            except BaseException:
                self.give_ring(optimizer_step=True)
                raise

    def keep_late(self, optimizer: Any, closure: bool) -> dict[str, Any]:
        """Snapshot the device rows and host state a follower may modify on the already-ended step."""
        s = self.session
        last, newest = len(s._steps) - 1, s._newest_row()
        roles: list[tuple[str, torch.Tensor]] = []
        if (s.updates and not s._update_recorded and s._ring_update is not None
                and s._ring_update.numel()):
            roles.append(("update", s._ring_update[last]))
        if s._ring_grad is not None and s._ring_grad.numel():
            if self.recheck:
                roles.append(("grad", s._ring_grad[last]))
            if closure and not (self.recheck and newest == last):
                roles.append(("gradread", s._ring_grad[newest]))
        obs_seen = s._ring_obs_seen[-1] if s._ring_obs_seen else None
        if isinstance(obs_seen, dict) and s._ring_obs is not None and s._ring_obs_sig is not None:
            roles.extend((("obs", s._ring_obs[newest]), ("obs_sig", s._ring_obs_sig[newest])))
        spares = self.late_spares
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for role, view in roles:
            spare = spares.get(role)
            if spare is None or spare.shape != view.shape or spare.dtype != view.dtype or spare.device != view.device:
                spare = spares[role] = torch.empty_like(view)
            pairs.append((view, spare))
        if pairs:
            torch._foreach_copy_([spare for _, spare in pairs], [view for view, _ in pairs])
        each = s._each_snapshot
        return {
            "rows": pairs,
            "followers": self.followers, "probe_owed": self.probe_owed, "prev_weight": s._prev_weight,
            "not_exact": s.__dict__.get("_weights_not_exact"), "dtypes": s._weight_dtypes,
            "sixteen": s._weight_16bit,
            "update_seen": s._ring_update_seen[-1] if s._ring_update_seen else None,
            "weight_seen": s._ring_weight_seen[-1] if s._ring_weight_seen else None,
            "obs_seen": obs_seen,
            "checkpoint": s._ring_checkpoint[-1] if s._ring_checkpoint else None,
            "amp": s._ring_amp[-1] if s._ring_amp else None, "stepped": self.newest_stepped,
            "snapshot": (optimizer, each.get(id(optimizer))) if each is not None and id(optimizer) in each else None,
            "dirty": set(s._held["dirty"]) if s._held is not None else None,
        }

    def put_late_back(self, kept: dict[str, Any]) -> None:
        """Restore the step's record as `keep_late` found it after an exception during follower writes."""
        s = self.session
        try:
            pairs = kept["rows"]
            if pairs:
                torch._foreach_copy_([view for view, _ in pairs], [spare for _, spare in pairs])
            self.followers, self.probe_owed, s._prev_weight = (
                kept["followers"], kept["probe_owed"], kept["prev_weight"],
            )
            if kept["not_exact"] is not None:
                s._weights_not_exact = kept["not_exact"]
            s._weight_dtypes, s._weight_16bit = kept["dtypes"], kept["sixteen"]
            self.newest_stepped = kept["stepped"]
            for name, key in (("_ring_update_seen", "update_seen"), ("_ring_weight_seen", "weight_seen"),
                              ("_ring_obs_seen", "obs_seen"), ("_ring_checkpoint", "checkpoint"), ("_ring_amp", "amp")):
                rows = getattr(s, name)
                if rows:
                    rows[-1] = kept[key]
            if kept["snapshot"] is not None and s._each_snapshot is not None:
                optimizer, value = kept["snapshot"]
                s._each_snapshot[id(optimizer)] = value
            if kept["dirty"] is not None and s._held is not None:
                s._held["dirty"] = kept["dirty"]
        except Exception as error:  # noqa: BLE001  the training's own exception is what goes on
            self._warn(
                f"TensorQuill could not put a step's record back as it was before a later optimizer's step wrote on "
                f"it ({_short(error)}); that record may hold part of what that optimizer's step adds.",
                stacklevel=3,
            )

    def takes_lead(self, optimizer: Any, lead: Any) -> bool:
        """Whether `optimizer`, which is not the lead, replaces it from this step on."""
        try:
            again = optimizer in self.since_lead
        except TypeError:
            again = False
        if not (again or self.backward_since_lead()):
            return False
        return self.shares_with_lead(optimizer, lead)

    def mark_lead_grad(self, optimizer: Any) -> None:
        """Record one owned parameter's `.grad` identity and version after the lead's step."""
        s = self.session
        try:
            chosen = self.lead_mark[0]() if self.lead_mark is not None else None
            if chosen is None or chosen.grad is None or self.lead_mark_of() is not optimizer:
                chosen = next(
                    (
                        p for group in optimizer.param_groups for p in group["params"]
                        if id(p) in s._model_param_ids and p.grad is not None
                    ),
                    None,
                )
                if chosen is None:
                    self.lead_mark = None
                    return
                self.lead_mark_of = weakref.ref(optimizer)
            grad = chosen.grad
            self.lead_mark = (weakref.ref(chosen), weakref.ref(grad), grad._version)
        except Exception:  # noqa: BLE001
            self.lead_mark = None

    def backward_since_lead(self) -> bool:
        """Whether the gradient marked at the lead's last step has changed since."""
        mark = self.lead_mark
        if mark is None:
            return False
        try:
            param, was, version = mark[0](), mark[1], mark[2]
            if param is None:
                return False
            grad = param.grad
            if was is None:
                return grad is not None
            if grad is None or grad is not was():
                return True
            return grad._version != version
        except Exception:  # noqa: BLE001
            return False

    def shares_with_lead(self, optimizer: Any, lead: Any) -> bool:
        """Whether `optimizer` holds a parameter `lead` holds, cached by parameter-group sizes."""
        key = (id(lead), _group_sizes(lead), _group_sizes(optimizer))
        try:
            found = self.shares_lead.get(optimizer)
        except TypeError:
            found = None
        if found is not None and found[0] == key:
            return found[1]
        held = {id(p) for group in lead.param_groups for p in group["params"]}
        shared = any(id(p) in held for group in optimizer.param_groups for p in group["params"])
        try:
            self.shares_lead[optimizer] = (key, shared)
        except TypeError:
            pass
        return shared

    @torch.no_grad()
    def read_late_updates(self, optimizer: Any, *, closure: bool = False) -> None:
        """Read updates for an optimizer that stepped after the lead ended the step, merged into the newest ring row."""
        s = self.session
        if s._updates_tracker.read_late(
            optimizer,
            s._update,
            s._ring_update[len(s._steps) - 1],
            s._next_step,
            seen_before=bool(s._ring_update_seen[-1]),
            closure=closure,
        ):
            s._ring_update_seen[-1] = True
            s._mark_held("update")

    @torch.no_grad()
    def follow(self) -> None:
        """After an optimizer that stepped later than the lead in the same iteration."""
        s = self.session
        first = not self.followers
        self.followers = True
        if self.recheck:
            s._prev_weight = None if s._weights_before is None else s._weights_before.clone()
            if s._not_exact_before is not None:
                s._weights_not_exact = s._not_exact_before
            not_read = s._record_weights()
            s._grad_ring()[len(s._steps) - 1, :, 2:].copy_(s._grad[:, 2:])
            s._grad[:, 2:].zero_()
            s._mark_held("grad")
            s._ring_weight_seen[-1] = s._weight_seen_now(not_read)
        if first and s._probe_fn is not None and not s._probe_ranks and s._ring_probe[-1] is not None:
            self.probe_owed = True

    def follows(self, optimizer: Any) -> bool:
        """Whether `optimizer` steps after the lead ended the step."""
        s = self.session
        lead = self.lead() if self.lead is not None else None
        return (
            lead is not None and optimizer is not lead and s.auto_step and not self.commit_on_update
            and self.ends_step is None and bool(s._steps) and not s._closed and not s._stopped and s._owns(optimizer)
        )

    def run_owed_probe(self) -> None:
        """Run the newest step's owed probe, preserving hooked device buffers and versions."""
        s = self.session
        self.probe_owed = False
        if not s._steps:
            return
        buffers = [b for b in (s._act, *s._counts_list, *s._entropy_list) if b.numel() > 0]
        versions = [b._version for b in buffers]
        kept = [b.clone() for b in buffers]
        try:
            s._ring_probe[-1] = s._probe()
        finally:
            with torch.no_grad():
                for buf, value in zip(buffers, kept):
                    buf.copy_(value)
            _restore_versions(buffers, versions)

    def watch_scaler(self, scaler: Any) -> None:
        """Have `scaler.update()` end this session's steps via a shared wrapper per scaler."""
        watch = _scaler_watch(scaler)
        if watch is None:
            watch = _install_scaler_watch(scaler)
        watch.sessions.append(self.session)
        self.scaler_watch_of = watch

    def unwatch_scaler(self) -> None:
        """Leave the scaler's shared wrapper, restoring the original attribute when no session remains."""
        scaler = self.scaler
        watch = self.scaler_watch_of
        self.scaler_watch_of = None
        if watch is None:
            return
        if self.session in watch.sessions:
            watch.sessions.remove(self.session)
        if watch.sessions:
            return
        if vars(scaler).get("update") is watch.wrapper:
            if watch.had_attribute:
                scaler.update = watch.original
            else:
                del scaler.update

    def scaler_before_update(self, scaler: Any) -> bool:
        """Before `scaler.update()`: whether this update ends a step for the session."""
        s = self.session
        if s._closed and not s._probe_ranks:
            return False
        if not s._stopped and not s._closed and self.ring_timeout is None:
            try:
                ends = self.record_scaler(scaler) or self.stepped
                if ends and self.commit_on_update and (s._grads_wanted() or s._grads_partial):
                    s._read_rest()
                return ends
            except BaseException as error:
                if not isinstance(error, Exception) or self._from_signal_handler(error):
                    raise
                s._stop(error, f"its hook before the scaler's update raised {_short(error)}")
        return self.stepped or any(
            state.get("found_inf_per_device") for state in getattr(scaler, "_per_optimizer_states", {}).values()
        )

    def scaler_after_update(self, ends: bool) -> None:
        try:
            if not self.take_ring():
                if ends and self.commit_on_update:
                    self.end_unrecorded(self.session._step_ends)
                return
            s = self.session
            ticks = s._step_ends
            self.consumed_verdicts.clear()
            self.given_back.clear()
            try:
                if ends and self.commit_on_update and (s._stopped or s._closed):
                    self.end_unrecorded(ticks, None)
                    return
                if ends and self.commit_on_update and not s._closed:
                    if self.pending_lr is None and self.lead is not None and self.lead() is not None:
                        self.pending_lr = _learning_rates(self.lead())
                    self.commit(None)
            except BaseException as error:
                self.take_back_step()
                if not isinstance(error, Exception) or self._from_signal_handler(error):
                    raise
                s._stop(error, f"its hook after the scaler's update raised {_short(error)}")
                if ends and self.commit_on_update:
                    self.end_unrecorded(ticks)
        finally:
            try:
                self.give_ring()
            except BaseException:
                self.give_ring()
                raise

    def record_scaler(self, scaler: Any, *, manual: bool = False) -> bool:
        """Read device verdicts once per optimizer, at the first boundary following `scaler.step()`."""
        scale = getattr(scaler, "_scale", None)
        if scale is None:
            return False
        states = scaler._per_optimizer_states
        if manual or self.consumed_verdicts or self.given_back:
            states = {
                key: state for key, state in states.items()
                if key not in self.consumed_verdicts
                and (manual or key not in self.given_back)
                and (not manual or getattr(state.get("stage"), "name", None) == "STEPPED")
            }
        found = [f for state in states.values() for f in state["found_inf_per_device"].values()]
        if not found:
            return False
        skipped = torch.stack([f.to(scale.device).reshape(()) for f in found]).sum() > 0
        self.pending_amp = {"step_skipped": skipped.float(), "grad_scale": scale.detach().clone()}
        verdicts = [
            list(state["found_inf_per_device"].values()) for state in states.values()
            if state["found_inf_per_device"]
        ]
        if len(verdicts) > 1:
            per_optimizer = torch.stack([
                torch.stack([f.to(scale.device).reshape(()) for f in fs]).sum() > 0 for fs in verdicts
            ])
            self.pending_amp[_SKIPPED_OPTIMIZERS] = per_optimizer.sum().float()
            self.pending_amp[_SCALED_OPTIMIZERS] = len(verdicts)
        self.note_skipped_updates(states, scale.device)
        if manual:
            self.consumed_now = set(states)
            self.consumed_verdicts.update(states)
            self.given_back -= self.consumed_now
        return True

    def note_skipped_updates(self, states: Mapping[int, Any], device: torch.device) -> None:
        """Capture per-optimizer scaler skip verdicts on-device alongside the parameter rows they wrote."""
        s = self.session
        rows_by = s._updates_tracker.rows_by
        if s.updates and not self.commit_on_update:
            self.skip_found = {
                key: (found, device, frozenset(rows_by.get(key, ())))
                for key, state in states.items()
                if (found := list(state["found_inf_per_device"].values()))
            }
        if not rows_by:
            return
        rows, n = [], 0
        for key, state in states.items():
            written = rows_by.get(key)
            found = list(state["found_inf_per_device"].values())
            if not written or not found:
                continue
            verdict = torch.stack([f.to(device).reshape(()) for f in found]).sum() > 0
            self.pending_amp[f"{_UPDATE_SKIPPED}{n}"] = verdict.float()
            rows.append(tuple(sorted(written)))
            n += 1
        if rows:
            self.pending_amp[_UPDATE_ROWS] = rows

    def note_read_after_update(self) -> None:
        """Attach rows written via `record_updates` after `scaler.update()` to the verdicts saved there."""
        s = self.session
        found_by, self.skip_found = self.skip_found, {}
        rows_by = s._updates_tracker.rows_by
        rows = list(self.pending_amp.get(_UPDATE_ROWS, ()))
        added: dict[str, Any] = {}
        for key, (found, device, noted) in found_by.items():
            written = rows_by.get(key)
            if not written or written <= noted:
                continue
            verdict = torch.stack([f.to(device).reshape(()) for f in found]).sum() > 0
            added[f"{_UPDATE_SKIPPED}{len(rows)}"] = verdict.float()
            rows.append(tuple(sorted(written - noted)))
        if added:
            self.pending_amp = {**self.pending_amp, **added, _UPDATE_ROWS: rows}

    def manual_step(
        self,
        step: int | None = None,
        lr: float | Sequence[float] | None = None,
        skipped: bool | torch.Tensor | None = None,
        microbatches: int | None = None,
        skip_flag_not_read: str | None = None,
    ) -> None:
        """End one optimizer step manually (`auto_step=False`). The gradients are not read when `record_step` has just
        ended an open `not_a_step()` marker (`grads_cut`): they are what ran inside it."""
        with self.ring_held() as held:
            if not held:
                if not self.session.auto_step:
                    self.end_unrecorded(self.session._step_ends)
                return
            s = self.session
            cut, self.grads_cut = self.grads_cut, False
            if s._closed_call("step()"):
                if not s.auto_step and (s._probe_ranks or not s._closed):
                    self.end_unrecorded(s._step_ends, _counted_step(step))
                return
            if s.auto_step:
                raise RuntimeError("step() is called automatically; pass auto_step=False to call it yourself")
            _check_skipped(skipped)
            if skip_flag_not_read is not None:
                if not isinstance(skip_flag_not_read, str):
                    raise TypeError(f"skip_flag_not_read must be a str or None, not {type(skip_flag_not_read).__name__}")
                if skipped is not None:
                    raise ValueError("pass skipped= or skip_flag_not_read=, not both")
            if isinstance(skipped, torch.Tensor):
                unread = _flag_unread(skipped)
                if unread is not None:
                    skipped, skip_flag_not_read = None, (
                        f"the skipped= flag given to the step call could not be read ({unread}), so whether the "
                        "update was applied is not known; it is read as skipped")
            microbatches = _check_microbatches(microbatches)
            if step is not None:
                step = _explicit_step(step, "session.step(step=...): step")
            rates = _given_rates(lr)
            if rates is _ON_A_DEVICE:
                rates = None
                s._say_lr_on_device(stacklevel=4)
            if s._restart_held is not None:
                s._say_numbering(step, stacklevel=4)
            ticks = s._step_ends
            try:
                if not s._grads_recorded and not cut and s._should_record_grads():
                    s.record_grads()
                if rates is not None:
                    self.pending_lr = rates
                if self.scaler is not None:
                    self.consumed_now = set()
                    self.record_scaler(self.scaler, manual=True)
                if isinstance(skipped, torch.Tensor):
                    self.commit(step, optimizer_skipped=_kept_skip_flag(skipped), microbatches=microbatches)
                else:
                    self.commit(step, caller_skipped=skipped, microbatches=microbatches, flag_not_read=skip_flag_not_read)
            except BaseException as error:
                self.take_back_step(self.wrapped)
                if not isinstance(error, Exception) or self._from_signal_handler(error):
                    raise
                s._stop(error, f"session.step() raised {_short(error)}")
                self.end_unrecorded(ticks)

    def manual_record_step(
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
        """Record norm, scalars, learning rate, and step boundary in one call (`auto_step=False`)."""
        s = self.session
        if s._closed_call("record_step()"):
            if not s.auto_step and (s._probe_ranks or not s._closed):
                self.end_unrecorded(s._step_ends, _counted_step(step))
            return
        if s.auto_step:
            raise RuntimeError("record_step() is for auto_step=False; pass auto_step=False to call it yourself")
        if update_successful is not None and skipped is not None:
            raise ValueError("pass update_successful= or skipped=, not both")
        if update_successful is not None:
            if not isinstance(update_successful, bool):
                raise TypeError(f"update_successful must be True, False or None, not {type(update_successful).__name__}")
            skipped_val: bool | torch.Tensor | None = not update_successful
        else:
            _check_skipped(skipped)
            skipped_val = skipped
        _check_microbatches(microbatches)
        if step is not None:
            step = _explicit_step(step, "session.record_step(step=...): step")
        if grad_norm is not None and not isinstance(grad_norm, torch.Tensor):
            grad_norm = float(grad_norm)
        to_log: dict[str, Any] = dict(scalars) if scalars is not None else {}
        if loss is not None and loss_name:
            to_log[loss_name] = loss.detach() if isinstance(loss, torch.Tensor) else loss
        converted = s._scalar_values(to_log) if to_log else {}
        rates = _given_rates(lr)
        if rates is _ON_A_DEVICE:
            rates = None
            s._say_lr_on_device(stacklevel=4)
        if s._restart_held is not None:
            s._say_numbering(step, stacklevel=4)
        try:
            if s._not_a_step is not None:
                s._not_a_step.cut_by_step(s._next_step if step is None else step, self._warn, 3 + self.wrapped)
                self.grads_cut = True
            if grad_norm is not None:
                s.record_grad_norm(grad_norm)
            if converted:
                if _is_dynamo_compiling():
                    if s._evaluating.on:
                        s._log_late(converted)
                    else:
                        s._pending_scalars.update(converted)
                else:
                    s._write_scalars(converted)
            s.step(step=step, lr=rates, skipped=skipped_val, microbatches=microbatches)
        except BaseException:
            self.grads_cut = False
            self.take_back_step(self.wrapped)
            raise

    def take_reader_skipped(self, optimizer: Any) -> None:
        """Count `optimizer` among the optimizers of the step in progress, and keep the skip flag an update reader handed
        over for the update it just read (`UpdateReader.skipped`), with the rows of the parameters that optimizer holds,
        as a step call's `skipped=` tensor is kept (`_kept_skip_flag`): device work alone, no read. Each optimizer's
        flag covers its own rows at the flush."""
        s = self.session
        taken, s._updates_tracker.reader_skipped = s._updates_tracker.reader_skipped, None
        s._optimizers_stepped = s._optimizers_stepped | {id(optimizer)}
        if taken is not None:
            flag, rows = taken
            kept = tuple(entry for entry in s._reader_skipped or () if entry.rows != rows)
            s._reader_skipped = (*kept, _ReaderFlag(rows, _kept_skip_flag(flag)))

    def take_late_reader_skipped(self, optimizer: Any) -> None:
        """`take_reader_skipped` for an optimizer that stepped after the lead ended the step: counted among that step's
        optimizers, its flag added to the step's row (`_ring_amp`), which is marked changed for a step already handed
        to the writer (`_mark_held`). Nothing is added to a step that carries no reader's flag and gets none."""
        s = self.session
        taken, s._updates_tracker.reader_skipped = s._updates_tracker.reader_skipped, None
        self.newest_stepped = self.newest_stepped | {id(optimizer)}
        row = s._ring_amp[-1] if s._ring_amp else None
        if row is None or _CALLER_SKIPPED in row or _OPTIMIZER_SKIPPED in row:
            return
        rows = row.get(_READER_ROWS, ())
        if taken is None and not rows:
            return
        added: dict[str, Any] = {}
        if taken is not None:
            added[f"{_READER_SKIPPED}{len(rows)}"] = _kept_skip_flag(taken[0])
            rows = (*rows, taken[1])
        s._ring_amp[-1] = {**row, **added, _READER_ROWS: rows,
                           _READER_OPTIMIZERS: max(len(self.newest_stepped), len(rows))}
        s._mark_held("amp")

    def count_end(self) -> int:
        """Count one step end and give the count before it. The one place a session's step ends are counted, whatever
        ended the step: a committed step (`commit`), and every step end whose record is not written
        (`end_unrecorded`). On a model sharded across ranks the probe's steps follow from this count alone
        (`Session._cadence_probe`), so a way of ending a step that does not come here puts this rank's probe out of
        step with its peers'. Never taken back."""
        s = self.session
        # Expire open clip markers without guarding a compiled caller on the step number.
        if s._clip_expiry is not None:
            s._clip_calls, s._clip_expiry = s._clip_expiry, None
        s._step_ends += 1
        return s._step_ends - 1

    def end_unrecorded(self, ticks: int, step: Any = _UNSET) -> None:
        """A step end whose record is not written: a stopped or closed session's, or one that raised. Counted unless
        it was since the count read `ticks`; given `step` (None for the next), the session's count of steps moves on
        as a stopped session's does (`Session._count_stopped`); and the probe's pass is run if it is due and was not
        (`Session._probe_unrecorded`)."""
        s = self.session
        if s._step_ends == ticks:
            self.count_end()
        if step is not _UNSET and (self.ring_timeout is None or s._stopped):
            s._count_stopped(step)
        s._probe_unrecorded()

    @torch.no_grad()
    def commit(self, step: int | None, caller_skipped: bool | None = None,
               optimizer_skipped: torch.Tensor | None = None, microbatches: int | None = None,
               flag_not_read: str | None = None) -> None:
        """Append the completed step into the on-device ring and update commit counters."""
        s = self.session
        if s._not_a_step is not None:
            s._not_a_step.cut_by_step(s._next_step if step is None else step, self._warn, 4 + self.wrapped)
        readers, s._reader_skipped = s._reader_skipped, None
        self.newest_stepped, s._optimizers_stepped = s._optimizers_stepped, frozenset()
        s._cut_clip_sum()
        ticks = self.count_end()
        if s._said_later:
            s._say_later()
        if s._error is not None and not s._stopped:
            s._stop(s._error)
        for held in s._held_forwards:
            held.n = 0
        if s._stopped:
            self.end_unrecorded(ticks, step)
            return
        if self.commit_abandoned is not None:
            self.mend_abandoned()
        s._take_traced_late()
        if s._launch_read is None or s._launch_parked:
            s._start_launch_read()
        current = s._next_step if step is None else step
        if self.probe_owed:
            self.run_owed_probe()
        if s._held is not None:
            try:
                s._hand_over(s._release_held)
            except Exception as error:  # noqa: BLE001
                if self._from_signal_handler(error):
                    raise
                if s._queue_ended:
                    self.end_unrecorded(ticks)
                    return
                s._stop(error, f"moving a block of steps off the device raised {_short(error)}", reason="flush_error")
            if s._stopped:
                self.end_unrecorded(ticks, step)
                return
        if len(s._steps) >= s.every:
            s._flush(hold_newest=False)
            if s._stopped:
                self.end_unrecorded(ticks, step)
                return
        s._say_router_problems(stacklevel=4 + self.wrapped)
        me = threading.get_ident()
        baseline = s._prev_weight, getattr(s, "_weights_not_exact", frozenset())
        self.commit_cut = (len(s._steps), current, s._steps_committed, s._probe_off_written, me, s._suggested_step(),
                           baseline)
        row = len(s._steps)
        cut = self.commit_cut
        if cut is not None and cut[0] != row:
            self.commit_cut = (row, *cut[1:])
        observed = None
        compare_due = s._compare and s._cadence_probe()
        due = (current + 1) % s.replica_every == 0 or compare_due
        if s._replica_group is not None and s._replica_params and due:
            if isinstance(s._replica_group, torch.Tensor):
                if not s._spread_recorded:
                    s.record_replica_spread(s._replica_group)
            elif s._obs_group is not None:
                observed = s._observe_replicas(row)
        if s._diagnostic_context is not None:
            if s._numerical_context is not None:
                self.pending_amp["numerical_gradients"] = s._numerical_gradients(ticks)
            if s._integrity is not None:
                self.pending_amp["integrity"] = s._integrity.take()
            self.pending_amp["diagnostic_boundary"] = (self.stepped, self.observed_pre and not self.followers,
                                                       self.factor_scales)
            self.observed_pre = False
        self.factor_scales = None
        skipped = self.commit_on_update and not self.stepped and not self.foreign_stepped
        self.stepped = self.foreign_stepped = False
        check_due = s._should_check_weights() or self.weight_check_owed
        if s._grads_partial:
            s._grads_recorded = True
        weights_checked = check_due and s._grads_recorded and bool(s._params) and not skipped
        if weights_checked:
            self.weight_check_owed = False
            s._weights_before = None if s._prev_weight is None else s._prev_weight.clone()
            s._not_exact_before = getattr(s, "_weights_not_exact", None)
            not_read = s._record_weights()
        elif check_due and skipped:
            self.weight_check_owed = True
        self.recheck = weights_checked
        has_act = s._act.numel() > 0
        hooked = ([s._act] if has_act else []) + s._counts_list + s._entropy_list
        hooked_versions = [buf._version for buf in hooked]
        if has_act and s._grads_recorded:
            torch._foreach_copy_((s._ring_act[row], s._grad_ring()[row]), (s._act, s._grad))
            torch._foreach_zero_((s._act, s._grad))
        elif has_act:
            s._ring_act[row].copy_(s._act)
            s._act.zero_()
        elif s._grads_recorded:
            s._grad_ring()[row].copy_(s._grad)
            s._grad.zero_()
        s._ring_grad_seen.append(s._grads_recorded)
        s._ring_weight_seen.append(s._weight_seen_now(not_read) if weights_checked else False)
        if s._clip_unread is not None:
            unread, s._clip_unread = s._clip_unread, None
            s._clip_recorded = False
            s._clip.zero_()
            if not s._clip_unread_said:
                s._clip_unread_said = True
                self._warn(
                    f"TensorQuill did not record a total gradient norm (from clip_grad_norm_ or record_grad_norm): "
                    f"{unread}, so the step it was given in has no clip_grad_norm. Said once per session.",
                    stacklevel=4 + self.wrapped,
                )
        if s._clip_recorded:
            s._ring_clip[row].copy_(s._clip)
            s._clip.zero_()
        if s._clip_step_calls > 1 and s._clip_recorded:
            self.pending_amp = {**self.pending_amp, _CLIP_CALLS: s._clip_step_calls}
        if s._clip_whole and s._clip_recorded:
            self.pending_amp = {**self.pending_amp, _CLIP_WHOLE: True}
        if s._clip_details is not None:
            s._ring_clip_seen.append(s._clip_details.seal(s._clip_compiled, s._clip_recorded))
            s._clip_details = s._clip_details.next_step()
        else:
            s._ring_clip_seen.append(s._clip_recorded)
        s._clip_compiled = False
        s._clip_step_calls = 0
        s._clip_whole = None
        s._clip_recorded = False
        if s.updates:
            no_optimizer = False
            if s._update_recorded:
                s._ring_update[row].copy_(s._update)
                s._update.zero_()
            elif not s.auto_step:
                if s._updates_handed is None:
                    s._updates_tracker.note_no_optimizer(
                        UPDATES_HOOKS_OFF,
                        "the optimizer hooks are off, so call session.record_updates(optimizer) after each optimizer.step()",
                    )
                elif s._updates_handed == "unheld":
                    s._updates_tracker.note_no_optimizer(UPDATES_NO_OPTIMIZER, _NO_OPTIMIZER_WHY)
            elif self.lead is None:
                no_optimizer = True
            s._ring_no_optimizer.append(no_optimizer)
            s._ring_update_seen.append(s._update_recorded)
            s._update_recorded = False
            s._updates_handed = None
            if self.skip_found:
                self.note_read_after_update()
            s._updates_tracker.on_commit(
                auto_step=s.auto_step,
                commit_on_update=self.commit_on_update,
                ends_step=self.ends_step,
            )
        if s._spread_recorded and s._spread is not None and s._ring_spread is not None:
            s._ring_spread[row].copy_(s._spread)
            s._spread.zero_()
        s._ring_spread_seen.append(s._spread_recorded)
        s._ring_scope.append(s._spread_scope if s._spread_recorded else None)
        s._spread_scope = None
        s._ring_obs_seen.append(observed)
        if s._counts_list:
            torch._foreach_copy_(
                [ring[row] for ring in s._ring_counts_list], s._counts_list
            )
            torch._foreach_zero_(s._counts_list)
        if s._entropy_list:
            torch._foreach_copy_([ring[row] for ring in s._ring_entropy_list], s._entropy_list)
            torch._foreach_zero_(s._entropy_list)
        if hooked:
            _restore_versions(hooked, hooked_versions)
        s._grads_recorded = s._grads_partial = s._read_all = False
        s._newest_by_hand, s._by_hand = s._by_hand, False
        s._read_now.clear()
        s._spread_recorded = 0
        probe_due = s._cadence_probe()
        s._steps.append(current)
        s._ring_probe.append(None)
        if s._probe_off is not None and not s._probe_off_written:
            s._probe_off_written = True
            s._ring_probe[-1] = {
                "not_run": s._probe_off,
                **({"replica_probe": s._compare_not_run()} if s._compare_off is not None else {}),
            }
        s._ring_lr.append(self.pending_lr)
        clock = time if (time is not _REAL_TIME or self._capture_ns is None) else self._capture_ns["time"]
        s._ring_ts.append(clock.time())
        self.pending_lr = None
        if s._frozen_watch is not None:
            self.pending_amp = s._frozen_watch.step_end(s._steps_committed + 1, current, self.pending_amp)
        if caller_skipped is not None:
            self.pending_amp = {**self.pending_amp, _CALLER_SKIPPED: caller_skipped}
        if optimizer_skipped is not None:
            self.pending_amp = {**self.pending_amp, _OPTIMIZER_SKIPPED: optimizer_skipped}
        elif readers and caller_skipped is None and flag_not_read is None:
            self.pending_amp = {
                **self.pending_amp, **{f"{_READER_SKIPPED}{n}": reader.flag for n, reader in enumerate(readers)},
                _READER_ROWS: tuple(reader.rows for reader in readers),
                _READER_OPTIMIZERS: max(len(self.newest_stepped), len(readers)),
            }
        if flag_not_read is not None:
            self.pending_amp = {**self.pending_amp, _OPTIMIZER_SKIPPED: SKIP_NEITHER, _FLAG_NOT_READ: flag_not_read}
        if s.auto_step:
            microbatches, self.microbatches = self.microbatches, None
        counted = s._data_step.trained if s._data_step is not None else 0
        unknown = microbatches == "unknown"
        if unknown:
            microbatches = None
            if counted:
                self.pending_amp = {**self.pending_amp, _MICROBATCHES_NOTED: counted}
        elif microbatches is not None or counted:
            self.pending_amp = {**self.pending_amp, _MICROBATCHES: counted if microbatches is None else microbatches}
            if microbatches is not None and counted and counted != microbatches:
                self.pending_amp[_MICROBATCHES_NOTED] = counted
        if s._resume_position is not None and not s._steps_committed:
            self.pending_amp["resume_position"] = s._resume_position
        if s._batch_plan is not None:
            elsewhere = s._batch_plan.drawn_elsewhere()
            # In a session that notes its data, a step without a note reads as empty. Rows stated for it with no count
            # say that it was not, so they are kept, and no `microbatches` with them. Where the count is not known,
            # `microbatches_noted` alone says that it was not, also as 0.
            uncounted = s._batch_plan.stated if microbatches is None and s._data_step is not None else []
            stated = s._batch_plan.take_stated(microbatches) or uncounted
            groups = s._data_step.groups if counted else stated
            self.pending_amp = {**self.pending_amp, **s._batch_plan.step(
                None if elsewhere or unknown else groups, current, not s._steps_committed)}
            if microbatches is None and (elsewhere or unknown and s._data_step is not None):
                self.pending_amp.pop(_MICROBATCHES, None)
                self.pending_amp[_MICROBATCHES_NOTED] = counted
        if s._training_loss is not None:
            name, value, count, log = s._training_loss
            self.pending_amp.update(loss_name=name, loss_value=value, loss_contributions=count, loss_log=log)
        elif s._loss_invalid:
            self.pending_amp["training_loss_requested"] = True
        if s._loss_weighting is not None:
            self.pending_amp["loss_weighting"] = s._loss_weighting
        s._loss_weighting = None
        s._training_loss, s._loss_invalid = None, False
        if s._experts is not None:
            self.pending_amp["expert_parameters"] = s._experts.take()
        s._ring_amp.append(self.pending_amp)
        if s._data_timing:
            clock = time.perf_counter()
            last, s._last_step_clock = s._last_step_clock, clock
            paused, s._paused_seconds, s._pause_began = s._paused_seconds, 0.0, None
            s._ring_wait.append((s._pending_data_wait, None if last is None else max(clock - last - paused, 0.0)))
            s._pending_data_wait = 0.0
        else:
            s._ring_wait.append(None)
        self.pending_amp = {}
        if s._data_step is not None:
            s._ring_data.append(s._data_step.snapshot())
            s._data_step = DataStep()
        else:
            s._ring_data.append(None)
        s._ring_checkpoint.append(s._pending_checkpoint or None)
        s._pending_checkpoint = {}
        s._next_step = current + 1
        s._commit_scalars()
        s._load_waiting = None
        if self.close_asked_here():
            self.take_back_step(1 + self.wrapped)
            self._warn(
                f"TensorQuill took step {current} back: close() was called on another thread while that step's end "
                "was being written, so its record is not written; the session is closed when the step's end is over.",
                stacklevel=4 + self.wrapped,
            )
            self.end_unrecorded(ticks)
            return
        self.commit_cut, self.consumed_now = None, set()
        if self.commit_abandoned is not None:
            self.mend_abandoned()
            self.end_unrecorded(ticks)
            return
        self.update_pending = False
        if s._phase != "train":
            s.set_phase("train")
        if probe_due:
            if self.followers and not s._probe_ranks:
                self.probe_owed = True
            else:
                s._ring_probe[-1] = s._probe()
        if len(s._steps) == s.every:
            s._flush(hold_newest=True)

    def _reset_on_take_back(self) -> None:
        """Step-account fields reset inside `Session._take_back_locked` under the scalars lock."""
        self.in_closure = None
        self.skip_found = {}
        self.observed_pre = False
        self.factor_scales = None
        self.session._updates_tracker.on_take_back()
        if self.session._integrity is not None:
            self.session._integrity.clear()
        if self.session._experts is not None:
            self.session._experts.clear()
        given = self.consumed_now & self.consumed_verdicts
        self.consumed_verdicts -= given
        self.given_back |= given
        self.consumed_now = set()
        self.stepped = self.foreign_stepped = False
        self.microbatches = None
        self.pending_lr, self.pending_amp = None, {}
        self.session._loss_weighting = None
        self.session._training_loss, self.session._loss_invalid = None, False

    def take_back_step(self, frames: int = 0) -> None:
        """Roll back an interrupted step end so the next step ended takes its number and holds only its own values.
        `frames` is `wrapped` when a manual step calls this, so its warnings name the caller's line."""
        s = self.session
        lost = s._take_back_locked(self._reset_on_take_back)
        if s._data_step is not None:
            s._data_step = DataStep()
        if s._batch_plan is not None:
            s._batch_plan.take_back(s._next_step)
        s._pending_data_wait, s._paused_seconds, s._last_step_clock = 0.0, 0.0, None
        failed = []
        try:
            hooked = [buf for buf in [s._act, *s._counts_list, *s._entropy_list]
                      if buf is not None and buf.numel() > 0]
            versions = [buf._version for buf in hooked]
            others = [getattr(s, name, None) for name in ("_grad", "_clip", "_update", "_spread")]
        except Exception as error:  # noqa: BLE001  the training's own exception is what goes on
            hooked, versions, others = [], [], []
            failed.append(error)
        for buf in hooked + others:
            if isinstance(buf, torch.Tensor) and buf.numel() > 0:
                try:
                    buf.zero_()
                except Exception as error:  # noqa: BLE001
                    failed.append(error)
        if hooked:
            _restore_versions(hooked, versions)
        if failed:
            self._warn(
                f"TensorQuill could not clear a buffer of the step it took back ({_short(failed[0])}); the next "
                "step's activation statistics or router counts may include that step's.",
                stacklevel=3 + frames,
            )
        if lost:
            shown = ", ".join(n if n.startswith("the checkpoint") else repr(n) for n in lost[:5]) + (
                f" and {len(lost) - 5} more" if len(lost) > 5 else "")
            self._warn(
                f"TensorQuill left out {shown}, logged for step "
                f"{s._next_step}: an exception raised during that step's end (as a signal handler's) cut it short, "
                "so its record is not written and the next step ended takes its number.",
                stacklevel=3 + frames,
            )

    def take_ring(self, ask: str | None = None, exception: BaseException | None = None,
                  seconds: float | None = None) -> bool:
        """Take the session's ring (its rows, the step being committed, the hand-over to the writer) for this thread,
        or leave this call to the thread that holds it. False: do not touch the ring. The calling frame holds it, set
        in the same line as the owner, when this call took it; that frame's `give_ring` (in its `finally`, so a cut
        anywhere in it is taken back first) gives it back, any other frame's does nothing.

        A step's end (`ask` None: `after_optimizer_step`, `scaler_after_update`, `manual_step`) waits for a close()
        or flush() under way on another thread, at most `STEP_END_WAIT_SECONDS`. Past that it gets False and
        the holder stops capture after queuing the completed records. A `close()` or `flush()` (`ask` "close" or
        "flush") that finds another thread holding the ring leaves its request for that thread to make when it
        gives the ring back and returns at once, so a thread that the holder joins is never left waiting. A close
        left so marks the session closed with its close owed, as an undone close is (`closed` reads True, every
        public call does nothing, the exit close still runs it), unless a close is already under way or done. A
        call on the thread that holds the ring (a signal handler's, or the one `give_ring` makes) goes on without
        taking it, through `entered_inside_step_end` as before; in a process forked from the session's maker
        nothing is held. Host work alone; every wait is bounded."""
        s = self.session
        if s is None or os.getpid() != s._pid:
            return True
        me = threading.get_ident()
        lock = self.end_lock
        if not lock.acquire(timeout=STEP_END_WAIT_SECONDS):
            self.ask_holder(ask, exception, seconds)
            return False
        try:
            if self.end_owner not in (None, me) and ask is None and self.ring_timeout is None:
                lock.wait_for(lambda: self.end_owner is None, STEP_END_WAIT_SECONDS)
            if self.end_owner == me:
                return True
            if self.end_owner is None:
                self.end_owner, self.end_frame = me, sys._getframe(1)
                return True
            self.ask_holder(ask, exception, seconds)
            return False
        finally:
            lock.release()

    @contextlib.contextmanager
    def ring_held(self) -> Iterator[bool]:
        """`take_ring` for a whole step end, given back as it is left (after the step end's own handler)."""
        try:
            yield self.take_ring()
        finally:
            try:
                self.give_ring()
            except BaseException:
                self.give_ring()
                raise

    def ask_holder(self, ask: str | None, exception: BaseException | None, seconds: float | None) -> None:
        if ask is None:
            if self.ring_timeout is None:
                self.ring_timeout = TimeoutError(
                    f"a close() or flush() on another thread held the ring for more than {STEP_END_WAIT_SECONDS:g} s")
            return
        if ask == "flush":
            self.flush_asked = True
            return
        s = self.session
        if s._closed and not s._close_owed:
            return
        self.close_asked = (exception, seconds)
        s._closed, s._close_owed = True, True

    def give_ring(self, *, flushing: bool = False, optimizer_step: bool = False) -> None:
        """Give the ring back (`take_ring`), then make the close or flush another thread left to this one: a close
        when one was asked (its flush covers a flush asked too), else a flush unless this was itself a flush.
        A caller retries an interrupted release before propagating the exception. Also when an exception is passing
        through, after the step end's own handler has taken a cut step back. Nothing unless the calling frame took
        it."""
        s = self.session
        if s is None or os.getpid() != s._pid or self.end_frame is not sys._getframe(1):
            return
        lock = self.end_lock
        got = lock.acquire(timeout=STEP_END_WAIT_SECONDS)
        try:
            if self.ring_timeout is not None and not s._stopped:
                # Only the holder can stop capture: _stop clears the ring and ends the writer.
                if got:
                    lock.release()
                try:
                    s._stop(self.ring_timeout, reason="flush_error")
                finally:
                    got = lock.acquire(timeout=STEP_END_WAIT_SECONDS)
        finally:
            self.end_owner, self.end_frame, close, self.close_asked, flush, self.flush_asked = (
                None, None, self.close_asked, None, self.flush_asked, False)
            if got:
                try:
                    lock.notify_all()
                finally:
                    lock.release()
        if close is not None:
            if optimizer_step:
                self.closing_wrapper = _caller_frame(2).f_code
            s._close_after_step(*close)
        elif flush and not flushing:
            s.flush()

    def close_asked_here(self) -> bool:
        """Whether a close on another thread waits for this thread's step end (`take_ring`)."""
        return self.close_asked is not None and self.end_owner == threading.get_ident()

    def entered_inside_step_end(self, what: str) -> tuple[bool, tuple[int, int, tuple[Any, Any]] | None]:
        """Handle re-entrant `flush()` or `close()` called on the training thread mid-commit, hand-over, or follower."""
        s = self.session
        me = threading.get_ident()
        late = self.late_kept
        if late is not None and late[0] == me and late[1] is not None:
            if what == "flush()":
                return True, None
            self.late_kept = (me, None)
            self.put_late_back(late[1])
        cut = self.commit_cut
        if cut is not None and cut[4] == me:
            current, committed, baseline = cut[1], cut[2], cut[6]
            self.take_back_step()
            self._warn(
                f"TensorQuill took step {current} back: {what} was called (from a signal handler) while that step's "
                "end was being written, so its record is not written and the next step ended takes its number.",
                stacklevel=4,
            )
            return False, (current, committed, baseline)
        running = s._hand_over_saved
        if running is not None and running[0] == me:
            if what == "flush()":
                return True, None
            s._hand_over_saved = None
            s._set_back_unless_put(running[1], running[2])
        return False, None

    def mend_abandoned(self) -> None:
        """Discard partial ring entries written after a re-entrant `flush()`/`close()` took the step back."""
        s = self.session
        current, committed, baseline = self.commit_abandoned  # type: ignore[misc]
        self.commit_abandoned = None
        s._mend_abandoned_ring(current, committed, baseline)

    def clear_on_stop(self) -> None:
        self.probe_owed = False

    def clear_on_close(self) -> None:
        self.in_closure = None
