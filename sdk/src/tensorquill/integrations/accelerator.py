"""Hugging Face Accelerate: record the loss and the clipping norm of a custom loop.

    session = tensorquill.init(model, scaler=accelerator.scaler)
    tensorquill.integrations.accelerator.watch_accelerator(session)

Accelerate is imported only by this module, so the core SDK keeps no dependency on it.
"""

from __future__ import annotations

import inspect
import operator
from collections.abc import Mapping
from contextlib import contextmanager
from functools import wraps
from threading import RLock, get_ident
from types import GeneratorType
from typing import Any

import accelerate
import torch
from accelerate import Accelerator

from ..capture import Session
from ..capture_phases import from_signal_handler
from ..capture_options import RestoredProgress
from ._progress import read_progress, save_progress
from ..disabled import DisabledSession
from ..tracker import warn_safely

_ordinary_clip = getattr(Accelerator, "clip_grad_norm_", None)
_ordinary_backward = Accelerator.backward
_registry_lock = RLock()

_active: list["Watch"] = []
_patches: dict[str, tuple[Any, Any]] = {}


class Watch:
    """What `watch_accelerator` returns. `close()` stops watching; closing the session
    does too."""

    def __init__(self, session: Session, loss_name: str | None, checkpoints: bool = True) -> None:
        self.session = session
        self.loss_name = loss_name
        self.checkpoints = checkpoints
        self._metrics = self._record_folder = False
        self._accelerator: Any = None
        self._count_microbatches = False
        self._count_step = -1
        self._backward_total = 0
        self._ambiguous = False
        self._unreadable_sources: set[str] = set()
        self._restore_close: Any = None
        self._loss: Any = None
        self._loss_step = -1
        self._owner_thread = get_ident()
        self._trainer_active: bool | None = None
        self._trainer_clip_step: int | None = None
        self._trainer_limit: float | None = None
        self._unidentified: int | None = None
        self._timed_loaders = False
        self._missing_clip: Any = None

    def close(self) -> None:
        if self in _live() and self._loss_step == self.session.next_step:
            self._discard_group()
        with _registry_lock:
            if self in _active:
                _active.remove(self)
            self._accelerator = None
            self._loss = None
            if self._restore_close is not None and not any(w.session is self.session for w in _active):
                self._restore_close()
            self._restore_close = None
        if self._missing_clip is not None:
            self._missing_clip.record(None)
            self._missing_clip = None
        if self._timed_loaders:
            self._timed_loaders = False
            self.session.unwatch_loaders()
        _restore_if_unused()

    def _training_here(self) -> bool:
        return (self.session.current_phase == "train" and self._owner_thread == get_ident()
                and self._trainer_active is not False)

    def _discard_group(self) -> None:
        self._unidentified = None
        if self.loss_name is not None:
            try:
                self.session.record_training_loss(None)
            except Exception:
                _warn_observers([self], "loss")
        self._backward_total = 0
        self._loss = None
        if self._count_microbatches:
            try:
                self.session.record_microbatches(None)
            except Exception:
                _warn_observers([self], "interrupted accumulation")

    def _add_loss(self, loss: Any, accumulation_steps: int, step: int, *, logged: bool = False) -> None:
        """Count `loss` once its `Accelerator.backward` has returned; `step` is the session's step
        when that backward began."""
        if self.loss_name is None or not isinstance(loss, torch.Tensor) or loss.numel() != 1:
            return
        if self.session.closed:
            return
        loss = loss.detach().reshape(())
        if accumulation_steps != 1:
            loss = loss / accumulation_steps
        first = self._loss is None or step != self._loss_step
        mixed = not first and self._loss.device != loss.device
        self._loss, self._loss_step = (loss, step) if first else (self._loss + loss, step)
        if logged and not mixed:
            return
        if self.session.next_step == step:
            self.session.log({self.loss_name: self._loss})
        else:
            self.session.log_after_step({self.loss_name: loss}, add=True)


def watch_accelerator(
    session: Session, *, loss_name: str | None = "train/loss", checkpoints: bool = True, data_wait: bool = True,
    accelerator: Accelerator | None = None, count_microbatches: bool = False, metrics: bool = False,
    record_folder: bool = False,
) -> Watch:
    """Record what goes through any `Accelerator` for `session`'s model, until the session
    or the returned `Watch` is closed.

    Bind `accelerator=` when several loops run. With `count_microbatches=True`, each successful
    backward must represent one microbatch, with the optimizer called outside backward and no
    discarded gradients. Otherwise leave counting off and supply the loop's own observations.

    With `metrics=True`, successful main-process logs need a step supplied by the caller.
    With `record_folder=True`, resolved checkpoint locations go on the records. Both require
    an explicit Accelerator. An ambiguous source leaves those facts out.

    - **Clipping.** A returned L2 norm contributes once to `clip_grad_norm` when
      the observed parameters include a trainable one from the session. Pass a
      list, tuple or ordinary model parameter generator. A bare tensor can be
      iterated into rows, so only a watched torch call can supply its norm.
      With `clip_details=True`, non-L2 calls are visible too. A public torch
      operation keeps its own evidence. The adapter return alone shows a norm
      without establishing a scaling factor or a change to the stored gradients.
      Missing hooks, opaque parameter sources and compiled paths can leave
      incomplete coverage.
    - **Loss.** The loss passed to `accelerator.backward` is logged as `loss_name` for
      each optimizer step: the mean over gradient-accumulation microbatches. It stays a
      tensor on the device, with no sync. `loss_name=None` turns this off. A loss counts
      once its `backward` returns: one whose `backward` raises is not added to the step.
      Every loss passed to `backward` counts, so with two models trained through
      Accelerate in one process, turn it off and call `session.log` yourself.
    - **Checkpoints.** After a confirmed ordinary main-process save or resolved load, what
      the folder holds (for a load with no folder, the newest automatically named checkpoint Accelerate loaded) is recorded from its file names (`session.checkpoint_files`), so a resume
      that left a component out is reported (`resume_incomplete`); at a load the model's tensors
      are also compared, from the folder's `.safetensors` headers alone (no tensor is read, and
      a folder with no such file is not compared). `checkpoints=False` turns
      this off (the `Trainer` callback records its own checkpoint folders).
    - **Data wait.** The host time spent fetching batches from the `DataLoader` inside
      each prepared `DataLoaderShard` is recorded as `data_wait`
      (`session.watch_loaders()`, see `tensorquill.datawait`). The timer stops before
      Accelerate moves the batch to the device. `data_wait=False` turns it off. Closing
      the watch turns it off again, unless the session was already watching its loaders.

    It wraps `Accelerator.clip_grad_norm_`, `backward`, `save_state` and `load_state` for the
    process, plus `accumulate` for loss or counts and `log` for opted-in metrics. It restores
    the methods when the last watch closes. A caller that kept one of those
    bound methods still reaches Accelerate's own method after the last watch closes. Call it before or after `accelerator.prepare`.
    Given a `DisabledSession` (capture off), it wraps nothing and returns a `Watch` whose `close()` does nothing.
    """
    watch = Watch(session, loss_name, checkpoints)
    if isinstance(session, DisabledSession):
        return watch
    watch._accelerator = accelerator
    watch._count_microbatches = accelerator is not None and count_microbatches is True
    watch._metrics = accelerator is not None and metrics is True
    watch._record_folder = accelerator is not None and record_folder is True
    if accelerator is None and (count_microbatches or metrics or record_folder):
        warn_safely("TensorQuill needs accelerator= for the requested observations.")
    with _registry_lock:
        for existing in _live():
            if existing.session is session and existing._accelerator is accelerator:
                return existing
        if not _patches:
            if callable(getattr(Accelerator, "clip_grad_norm_", None)):
                _patch("clip_grad_norm_", _clip_grad_norm)
            _patch("backward", _backward)
            _patch("save_state", _save_state)
            _patch("load_state", _load_state)
        if (watch._count_microbatches or loss_name is not None) and "accumulate" not in _patches:
            _patch("accumulate", _accumulate)
        if watch._metrics and "log" not in _patches:
            _patch("log", _log)
        clip = _patches.get("clip_grad_norm_")
        if clip is None or (accelerator is not None and
                            inspect.getattr_static(accelerator, "clip_grad_norm_", None) is not clip[1]):
            watch._missing_clip = session.before_clip(None, algorithm="norm")
        owner = next((w for w in _active if w.session is session), None)
        if owner is None:
            _watch_close(session, watch)
        else:
            watch._restore_close = owner._restore_close
        _active.append(watch)
    if data_wait:
        watch._timed_loaders = session.watch_loaders()
    return watch


def _watch_close(session: Session, watch: Watch) -> None:
    close = session.close
    had_close = "close" in vars(session)

    def close_and_unwatch(*args: Any, **kwargs: Any) -> None:
        try:
            close(*args, **kwargs)
        finally:
            with _registry_lock:
                watches = [w for w in _active if w.session is session]
            for current in watches:
                current.close()

    def restore() -> None:
        if vars(session).get("close") is close_and_unwatch:
            if had_close:
                session.close = close  # type: ignore[method-assign]
            else:
                vars(session).pop("close", None)

    watch._restore_close = restore
    session.close = close_and_unwatch  # type: ignore[method-assign]


def _live() -> list[Watch]:
    with _registry_lock:
        return [w for w in _active if not w.session.closed]


def _owners(accelerator: Any, *, backward: bool = False) -> list[Watch]:
    live = _live()
    bound = [w for w in live if w._accelerator is accelerator]
    candidates = bound or [w for w in live if w._accelerator is None]
    if len(candidates) <= 1:
        return candidates
    if backward:
        for watch in candidates:
            if watch._training_here():
                watch._discard_group()
                watch._unidentified = watch.session.next_step
    if not any(w._ambiguous for w in candidates):
        for watch in candidates:
            watch._ambiguous = True
        warn_safely("TensorQuill omitted ambiguous Accelerate observations from overlapping watches.")
    return []


def _patch(name: str, hook: Any) -> None:
    original = getattr(Accelerator, name)

    @wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        patch = _patches.get(name)
        if patch is None or patch[1] is not wrapped:
            return original(self, *args, **kwargs)
        return hook(original, self, *args, **kwargs)

    _patches[name] = (original, wrapped)
    setattr(Accelerator, name, wrapped)


def _restore_if_unused() -> None:
    with _registry_lock:
        if not _live():
            for name, (original, wrapped) in _patches.items():
                if getattr(Accelerator, name) is wrapped:
                    setattr(Accelerator, name, original)
            _patches.clear()


class _ClipIterable:
    """Let Accelerate or torch request the original iterator and its length hint in order."""

    def __init__(self, source, observe):
        self.source = source
        self.observe = observe

    def __iter__(self):
        return self.observe(iter(self.source))

    def __length_hint__(self):
        return operator.length_hint(self.source)


def _clip_grad_norm(original: Any, self: Any, parameters: Any, *args: Any, **kwargs: Any) -> Any:
    if torch.compiler.is_compiling():
        for watch in _active:
            if watch._accelerator is None or watch._accelerator is self:
                watch.session.before_clip(None, algorithm="norm")
        return original(self, parameters, *args, **kwargs)
    bare = isinstance(parameters, torch.Tensor)
    sessions = {}
    trainers = {}
    for watch in _live():
        if watch._accelerator is None or watch._accelerator is self:
            sessions[watch.session] = watch.session.next_step
            if watch._trainer_active is False and watch._owner_thread == get_ident():
                trainers[watch.session] = watch
    if not sessions:
        return original(self, parameters, *args, **kwargs)
    ordinary = original is _ordinary_clip
    order = args[1] if len(args) > 1 else kwargs.get("norm_type", 2.0)
    limit = args[0] if args else kwargs.get("max_norm")
    markers = []

    def begin(items, seen=None):
        for session, step in sessions.items():
            try:
                if not session.closed and session.next_step == step:
                    observed = seen[id(session)] if seen is not None else items
                    marker = session.before_clip(
                        observed, norm_type=order, limit=limit, algorithm="norm" if ordinary else "custom",
                        source="accelerate" if ordinary else None, source_version=accelerate.__version__)
                    markers.append((marker, trainers.get(session), step))
            except Exception as error:
                if from_signal_handler(error):
                    raise
                continue

    def observed(params):
        seen = {id(session): session.clip_parameters() for session in sessions}
        empty = True
        while True:
            try:
                param = next(params)
            except StopIteration:
                break
            empty = False
            for group in seen.values():
                group.add(param)
            yield param
        begin((), None if empty else seen)

    if bare or type(parameters) in (tuple, list):
        begin(parameters)
    elif type(parameters) is GeneratorType:
        parameters = observed(parameters)
    elif ordinary:
        parameters = _ClipIterable(parameters, observed)
    norm = None
    failed = True
    try:
        norm = original(self, parameters, *args, **kwargs)
        failed = False
        return norm
    finally:
        if not markers:
            begin(None, {id(session): session.clip_parameters() for session in sessions})
        sessions.clear()
        trainers.clear()
        for marker, trainer, step in markers:
            try:
                marker.record(None if bare else norm, failed=failed)
                if (trainer is not None and ordinary and not bare and not failed and norm is not None
                        and marker.covers_tracked_parameters and trainer.session.current_phase == "train"
                        and type(order) in (int, float) and order == 2
                        and type(limit) in (int, float) and limit == trainer._trainer_limit):
                    trainer._trainer_clip_step = step
            except Exception as error:
                if from_signal_handler(error):
                    raise
                continue
        _restore_if_unused()


@contextmanager
def _accumulate(original: Any, self: Any, *args: Any, **kwargs: Any) -> Any:
    """An interrupted commit rolls the step number back. Discard this abandoned window too."""
    watched = [w for w in _owners(self) if w._training_here()]
    try:
        with original(self, *args, **kwargs) as value:
            yield value
    except BaseException:
        for watch in watched:
            watch._discard_group()
        raise


def _backward(original: Any, self: Any, loss: Any, **kwargs: Any) -> Any:
    watched = [(watch, watch.session.next_step) for watch in _owners(self, backward=True)
               if watch._training_here()]
    contribution = None
    if watched and watched[0][0].loss_name is not None:
        try:
            divisor = self.gradient_accumulation_steps
            if (original is _ordinary_backward and type(loss) is torch.Tensor
                    and loss.is_floating_point() and loss.layout == torch.strided
                    and not loss.is_nested and not loss.is_meta and loss.numel() == 1
                    and type(divisor) is int and divisor > 0
                    and self.distributed_type not in ("DEEPSPEED", "MEGATRON_LM")
                    and not (kwargs.get("learning_rate") is not None and self.has_lomo_optimizer)):
                contribution = loss.detach() / divisor
        except Exception:
            _warn_observers([watched[0][0]], "loss")
    try:
        result = original(self, loss, **kwargs)
    except BaseException:
        for watch, _ in watched:
            watch._discard_group()
        _restore_if_unused()
        raise
    for watch, step in watched:
        if watch not in _owners(self, backward=True):
            continue
        logged = False
        if watch.loss_name is not None and watch.session.next_step == step:
            try:
                if contribution is None:
                    watch._unidentified = step
                    watch.session.record_training_loss(None)
                elif watch._unidentified != step:
                    watch.session.record_training_loss(contribution, loss_name=watch.loss_name, log=True)
                    logged = True
            except Exception:
                watch._discard_group()
                watch._unidentified = step
                _warn_observers([watch], "loss")
        try:
            if (watch._count_microbatches and step == watch.session.next_step
                    and self.distributed_type not in ("DEEPSPEED", "MEGATRON_LM")):
                watch._backward_total = watch._backward_total + 1 if step == watch._count_step else 1
                watch._count_step = step
                watch.session.record_microbatches(watch._backward_total)
            unscaled = kwargs.get("scale_wrt_gas") is False and self.distributed_type == "DEEPSPEED"
            watch._add_loss(loss, 1 if unscaled else self.gradient_accumulation_steps, step, logged=logged)
        except Exception as error:
            watch.session.stop(error)
    _restore_if_unused()
    return result


def _warn_observers(watched: list[Watch], source: str) -> None:
    for watch in watched:
        if source not in watch._unreadable_sources and watch in _live():
            watch._unreadable_sources.add(source)
            warn_safely(f"TensorQuill could not record an Accelerate {source} observation.")


def _log(original: Any, self: Any, values: Any, *args: Any, **kwargs: Any) -> Any:
    step = args[0] if args else kwargs.get("step")
    watched = [w for w in _owners(self) if w._metrics]
    result = original(self, values, *args, **kwargs)
    if not watched or type(step) is not int or step < 0:
        return result
    try:
        if self.is_main_process is not True or not isinstance(values, Mapping):
            return result
        metrics: dict[str, Any] = {}
        for key, value in values.items():
            if type(key) is not str or not key:
                continue
            if type(value) is float or (type(value) is int and -(2**63) <= value < 2**63):
                metrics[key] = value
            elif (type(value) is torch.Tensor and value.layout == torch.strided and not value.is_nested
                  and not value.is_meta and not value.is_quantized and not value.is_complex()
                  and value.dtype != torch.bool and value.numel() == 1):
                metrics[key] = value
        for watch in watched:
            if metrics and watch in _live():
                try:
                    watch.session.log(metrics, step=step)
                except (TypeError, ValueError, RuntimeError):
                    # Public log validates the whole dictionary before appending its row.
                    for name, value in metrics.items():
                        try:
                            watch.session.log({name: value}, step=step)
                        except Exception:
                            _warn_observers([watch], "metric")
    except Exception:
        _warn_observers(watched, "log")
    return result


def _note_folder(watched: list[Watch], folder: Any, event: str) -> None:
    for watch in watched:
        if watch in _live() and watch.checkpoints and folder is not None:
            try:
                watch.session.checkpoint_files(folder, event=event, record_folder=watch._record_folder)
            except Exception:  # noqa: BLE001 - a manifest never fails a save or a load
                _warn_observers([watch], event)


def _save_state(original: Any, self: Any, output_dir: Any = None, *args: Any, **kwargs: Any) -> Any:
    watched = [w for w in _owners(self) if w.checkpoints]
    state = {}
    if watched and watched[0]._accelerator is self:
        try:
            state = watched[0].session.state_dict()
        except Exception:
            _warn_observers(watched, "save")
    location = original(self, output_dir, *args, **kwargs)
    try:
        if self.is_main_process is True and self.distributed_type not in ("DEEPSPEED", "FSDP", "MEGATRON_LM"):
            if state and location is not None and watched[0] in _live():
                save_progress(location, state, "optimizer.bin")
            _note_folder(watched, location, "save")
    except Exception:
        _warn_observers(watched, "save")
    _restore_if_unused()
    return location


@contextmanager
def _selected_folder(accelerator: Accelerator, watched: list[Watch]):
    """Observe only this thread's load. Ambiguous or missing selections give no folder."""
    owner = get_ident()
    selected = []

    def observe(models, folder):
        if get_ident() == owner:
            selected.append(folder)

    try:
        handle = accelerator.register_load_state_pre_hook(observe)
    except Exception:
        if watched:
            _warn_observers(watched, "load hook")
        handle = None
    try:
        yield selected
    finally:
        if handle is not None:
            try:
                handle.remove()
            except Exception:
                if watched:
                    _warn_observers(watched, "load hook cleanup")
                else:
                    warn_safely("TensorQuill could not release the load observer.")


def load_accelerator_state(accelerator: Accelerator, input_dir: Any = None, *, record_folder: bool = False,
                           **kwargs: Any) -> RestoredProgress:
    """Load prepared training objects once, before init, and return its resume_state argument."""
    with _selected_folder(accelerator, []) as selected:
        accelerator.load_state(input_dir, **kwargs)
    folder = selected[0] if len(selected) == 1 else None
    state = read_progress(folder, "optimizer.bin") if folder is not None else None
    return RestoredProgress(state, folder=folder, record_folder=record_folder is True)


def _load_state(original: Any, self: Any, input_dir: Any = None, *args: Any, **kwargs: Any) -> Any:
    """Accelerate's `load_state`, then the folder it loaded recorded as a load. The folder is the one Accelerate's
    own load-state pre-hook is handed (`register_load_state_pre_hook`, removed again after the call), so a load with
    no folder records the newest automatically named checkpoint Accelerate picked, and a folder given as `~/...`
    the expanded one it read (both read in Accelerate 1.0.0 and 1.16.0). Without a resolution, omit the note."""
    watched = [w for w in _owners(self) if w.checkpoints]
    if not watched:
        return original(self, input_dir, *args, **kwargs)
    with _selected_folder(self, watched) as selected:
        result = original(self, input_dir, *args, **kwargs)
    if len(selected) == 1:
        _note_folder(watched, selected[0], "load")
    _restore_if_unused()
    return result
