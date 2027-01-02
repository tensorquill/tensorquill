"""Hugging Face `Trainer` callback: `Trainer(..., callbacks=[TensorQuillCallback(...)])`.

Transformers and Accelerate are imported only by this module, so the core SDK keeps no
dependency on them. `SFTTrainer` and the other TRL trainers subclass `Trainer` and take
the same callback.
"""

from __future__ import annotations

import atexit
import inspect
import math
import os
import sys
import weakref
from collections.abc import Callable, Mapping, Sized
from pathlib import Path
from typing import Any, Literal

from transformers import TrainerCallback
from transformers.trainer_callback import CallbackHandler

from .. import environment, router_registry as _router_registry
from .accelerator import Watch, watch_accelerator
from ._progress import read_progress, save_progress
from ..capture_options import RestoredProgress
from ..readers import inkling
from ..capture import Session, close_at_exit, init
from ..data import (
    batch_token_stats,
    dataset_info,
    sampler_info,
    tap_sampler,
)
from ..disabled import DisabledSession
from ..resume_config import build_config
from ..tracker import warn_safely
from ..reply_endings import reply_endings_for


# Trainer can prepare a fresh wrapper around the same already-traced model on a second train().
_compiled_models: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()


def _global_step(state: Any) -> int | None:
    try:
        value = state.global_step
        return value if type(value) is int and 0 <= value < 2**63 else None
    except Exception:
        return None


class TensorQuillCallback(TrainerCallback):
    """Start TensorQuill when training starts and stop it when training ends.

    - **Model.** `Trainer` compiles the model (`torch_compile=True`) before any callback
      runs, but the compiled forward is traced on its first call, so hooks added in
      `on_train_begin` are part of it.
    - **Run ID.** `Trainer` starts the W&B or MLflow run on the main process only. `init`
      reads it there and shares it, with where it came from, with every rank through the
      process group's store (no collective, nothing on a GPU), so every rank writes under one
      run. A `run_id=` given to the callback goes to `init` as it is: with several ranks,
      rank 0's wins.
    - **Steps** use an explicit `start_step=`, then compatible progress in the
      restored checkpoint folder, then the restored `state.global_step`.
    - **Mixed precision.** Accelerate's `GradScaler`, when it has one, is passed as
      `scaler=`, so steps the scaler skips are counted and marked.
    - **Clipping and loss.** `Trainer` clips and back-propagates through its
      `Accelerator`, and gives callbacks neither value. While a session is open the
      callback watches the `Accelerator`
      (`tensorquill.integrations.accelerator.watch_accelerator`) to
      record the gradient norm before clipping and the loss, as `loss_name`, for each
      optimizer step. The loss sums the contributions to backward across accumulated
      microbatches. Trainer 4.47 can scale its reported loss separately. Both measurements
      stay on the device without a sync. `loss_name=None` turns the loss off.
    - **Data wait.** The host time spent fetching each step's batches from the `DataLoader`
      under Accelerate's `DataLoaderShard`, before the batch is moved to the device, is
      recorded as `data_wait` (`tensorquill.datawait`). `data_wait=False` turns it off.
    - **Evaluations** are a pause (the "eval" phase): their loader time is not training's
      `data_wait`, and what is logged during them is on the step they followed. With several
      evaluation datasets (`eval_dataset={"a": ..., "b": ...}`) that holds for all of them: the
      pause ends at the last one's `on_evaluate`. `eval_on_start`'s evaluation, before any step,
      is the pause `"baseline"`: its loader time is not step 0's either.
    - **Logs.** With `metrics=True`, publish the Trainer's interval logs and evaluations
      as scalar rows on their confirmed session steps. The default keeps evaluations on the
      preceding step where possible. An evaluation at the same step as the initial baseline
      gets a later row if the two share metric names.
    - **Checkpoints.** Record the resolved resume argument when available. A save needs
      both an observed state write and its matching save notification. No path is guessed.
      Use `record_folder=True` to include the folder on the record.
      With `resume_config=True` (off by default) each save writes the effective configuration
      (`trainer_config`) to a sidecar in its folder and a resume compares the folder's with the one
      in force after the Trainer loaded the optimizer and scheduler (`resume_config_mismatch`).

    - **A `train()` that raises.** `Trainer` has no event for it (it calls `on_train_end`
      only at the end of a finished loop), so the session stays open after the raise: the
      newest step is still held and the file has no end marker. It is closed by the first of
      `callback.close()`, the next `train()` and the end of the process (an `atexit` hook that
      is there only while a session is open). Each of these closes it as raised, since
      `on_train_end` was not reached: the end marker's `outcome` is `"raised"`, with the
      exception's type when it can be told for this `train()` (one being handled where
      `close()` is called, as in `except:` or `finally:`, or the uncaught one the process ends
      with) and `TrainEndNotReached` otherwise. Nothing is raised into the program and the
      exception is not touched; in a process that goes on (a notebook, a caught
      `KeyboardInterrupt`), call `callback.close()` to close it at once.
    - **A `close()` made on purpose while training runs** (from another callback, from
      `compute_loss`, or from another thread while `train()` is under way) is a clean close:
      the end marker's `outcome` is `"closed"`, and the steps after it are not recorded. A
      `close()` is taken as made during training when the `train()` that opened the session is
      still running on one of the process's threads; when that cannot be read, it is closed
      as raised, as above.

    - **Reply terminators.** `reply_endings=` (a `tensorquill.reply_endings.ReplyEndings`, opt-in) counts, in each
      microbatch the `Trainer` trains on, the assistant replies whose terminator is or is not a loss target
      (`reply_terminator_masked`). The batches hold `input_ids`, `attention_mask` and `labels` (TRL's collator drops
      its masks), so the replies are found by `reply_start=` (the template's assistant header) or `sequence_end=True`.

    Other keyword arguments go to `tensorquill.init`, for example `routers=`, `capture=`
    or `probe=`.
    """

    _batch_reader: Callable | None = None

    def __init__(
        self,
        *,
        loss_name: str | None = "train/loss",
        batch_stats: bool = False,
        batch_refs: bool = False,
        shift_labels: bool | None = None,
        ignore_index: int = -100,
        pad_token_id: int | None = None,
        dataset_revision: str | None = None,
        dataset_name: str | None = None,
        ids: Callable[[Any], Any] | None = None,
        resume_config: bool = False,
        record_folder: bool = False,
        metrics: bool = False,
        reply_endings: Any = None,
        **init_kwargs: Any,
    ) -> None:
        self.loss_name = loss_name
        self.reply_endings = reply_endings
        self.batch_stats = bool(batch_stats)
        self.batch_refs = bool(batch_refs)
        self.shift_labels = shift_labels
        self.ignore_index = int(ignore_index)
        self.pad_token_id = pad_token_id
        self.dataset_revision = dataset_revision
        self.dataset_name = dataset_name
        self.ids = ids
        self.init_kwargs = init_kwargs
        self.resume_config = resume_config is True
        self.record_folder = record_folder is True
        self.metrics = metrics is True
        self._owner_state: Any = None
        self._copies = 1
        self._deliveries: dict[str, int] = {}
        self._initial_global: int | None = None
        self._completed: int | None = None
        self.session: Session | None = None
        self._watch: Watch | None = None
        self._expects_clip = False
        self._batch_watch: _TrainerBatchWatch | None = None
        self._training: tuple[int, Any] | None = None
        self._trainer: Any = None
        self._pid: int | None = None
        self._restore_save: Callable[[], None] | None = None
        self._saved: tuple[int, Any, int, Path, dict[str, Any]] | None = None
        self._restore_step: Callable[[], None] | None = None
        self._count_step: int | None = None
        self._count: int | Literal["unknown"] = 0
        self._first_step: int | None = None
        self._baseline_keys: set[str] = set()
        self._unreadable: set[str] = set()

    def on_train_begin(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Any = None,
        optimizer: Any = None,
        train_dataloader: Any = None,
        **_: Any,
    ) -> None:
        frame, trainer, given, resume_state = _training_frame(self)
        # A fresh train() replaces TrainerState and can reuse the exact frame id of an interrupted one.
        if (self.session is not None and (self._owner_state is state or trainer is not self._trainer)
                and self._train_running()):
            if self._owner_state is not state:
                warn_safely("TensorQuill callback is already recording another Trainer. Use one callback per trainer.")
            return
        self._close()
        self._owner_state = state
        kwargs = dict(self.init_kwargs)
        try:
            scaler = getattr(optimizer, "scaler", None)
        except Exception:
            warn_safely("TensorQuill could not read the prepared optimizer scaler.")
            scaler = None
        if scaler is not None:
            kwargs.setdefault("scaler", scaler)
        initial = _global_step(state)
        if initial is None and "start_step" not in kwargs:
            warn_safely("TensorQuill could not read the Trainer starting step. Training continues without capture.")
            return
        restoring = isinstance(given, (str, os.PathLike))
        if restoring and environment.capture_on(kwargs.get("enabled")):
            saved = read_progress(given, "trainer_state.json", "optimizer.pt")
            kwargs["resume_state"] = RestoredProgress(saved, trainer_next_step=initial)
        else:
            kwargs.setdefault("start_step", initial)
        kwargs.setdefault("data_wait", True)
        if self.metrics:
            kwargs.setdefault("mirror_scalars", False)
        if "routers" not in kwargs and model is not None and environment.capture_on(kwargs.get("enabled")):
            if _router_registry.is_registered(model, router_readers=kwargs.get("router_readers")):
                kwargs["routers"] = "auto"
            elif kwargs.get("router_readers") is None and inkling.has_router(model):
                kwargs["routers"] = "auto"
                if environment.capture_mode(kwargs.get("capture")) is None:
                    kwargs["capture"] = "full"
        self._training, self._trainer = frame, trainer
        try:
            base = getattr(self._trainer, "model", model)
            if base is not None and _compiled_models.get(id(base)) is base:
                warn_safely("TensorQuill will not add hooks to a reused compiled model. Use a fresh model for capture.")
                self._close()
                return
            if getattr(args, "torch_compile", False) is True:
                _compiled_models[id(base)] = base
        except Exception:
            pass
        self.session = init(model, **kwargs)
        if isinstance(self.session, DisabledSession):
            return
        self._first_step = self.session.next_step
        self._initial_global = initial
        try:
            accelerator = getattr(self._trainer, "accelerator", None)
        except Exception:
            accelerator = None
        self._watch = watch_accelerator(self.session, accelerator=accelerator, loss_name=self.loss_name,
                                        checkpoints=False, data_wait=False)
        self._watch._trainer_active = False
        self._expects_clip = False
        if kwargs.get("clip_details") is True:
            try:
                from transformers import __version__
                # From 5.3 Trainer also measures the norm when clipping is disabled.
                limit = args.max_grad_norm
                if type(limit) in (int, float) and limit > 0:
                    self._watch._trainer_limit = limit
                elif tuple(map(int, __version__.split(".")[:2])) >= (5, 3):
                    self._watch._trainer_limit = math.inf
                self._expects_clip = self._watch._trainer_limit is not None
            except Exception:
                self._expects_clip = True
        try:
            self._copies = max(1, sum(cb is self for cb in self._trainer.callback_handler.callbacks))
        except Exception:
            self._copies = 1
        if ((self.batch_stats or self.batch_refs or self.reply_endings is not None
             or kwargs.get("batch_plan") is not None) and self._trainer is not None):
            start_epoch, skip_batches = _resume_position(args, state, given, resume_state)
            self._batch_watch = _TrainerBatchWatch(
                self.session,
                self._trainer,
                train_dataloader=train_dataloader,
                model=model,
                batch_stats=self.batch_stats,
                batch_refs=self.batch_refs,
                shift_labels=self.shift_labels,
                ignore_index=self.ignore_index,
                pad_token_id=self.pad_token_id,
                dataset_revision=self.dataset_revision,
                dataset_name=self.dataset_name,
                ids=self.ids,
                start_epoch=start_epoch,
                skip_batches=skip_batches,
                reply_endings=self.reply_endings,
                batch_plan=kwargs.get("batch_plan") is not None,
                batch_reader=self._batch_reader,
            )
        if self._trainer is not None:
            try:
                self._watch_training_steps(self._trainer, self.session)
            except Exception:
                warn_safely("TensorQuill could not observe Trainer training_step.")
            try:
                self._watch_saves(self._trainer, state, self.session)
            except Exception:
                self._warn_unreadable("checkpoint writer")
        self._pid = os.getpid()
        atexit.register(self._at_exit)
        if restoring:
            try:
                folder = os.fsdecode(given)
                self.session.checkpoint_files(folder, event="load", record_folder=self.record_folder, **_config_given(
                    self.resume_config, args, state, optimizer, _.get("lr_scheduler"), model))
            except Exception:
                warn_safely("TensorQuill could not record the Trainer load. Training continues.")
        if self._requested(args, "eval_on_start"):
            self.session.set_phase(_BASELINE)

    def _watch_training_steps(self, trainer: Any, session: Session) -> None:
        from transformers import Trainer

        original = trainer.training_step
        had_override = "training_step" in vars(trainer)
        standard = getattr(original, "__func__", None) is Trainer.training_step

        def training_step(*args: Any, **kwargs: Any) -> Any:
            if self.session is not session:
                return original(*args, **kwargs)
            step = session.next_step
            missed = False
            if self._batch_watch is not None:
                try:
                    self._batch_watch._on_training_step(args[1] if len(args) > 1 else kwargs["inputs"])
                except Exception:
                    missed = True
            watch = self._watch
            if watch is not None:
                watch._trainer_clip_step = None
                watch._trainer_active = True
            try:
                result = original(*args, **kwargs)
            except BaseException:
                if watch is not None:
                    watch._discard_group()
                raise
            finally:
                if watch is not None:
                    watch._trainer_active = False
            if (standard or missed) and self.session is session and session.next_step == step:
                # Only Trainer's own method proves one microbatch per call. An override's
                # surviving notes cannot count the update once any observation failed.
                if standard:
                    previous = self._count if self._count_step == step and self._count != "unknown" else 0
                    self._count = previous + 1
                else:
                    self._count = "unknown"
                self._count_step = step
            return result

        def restore() -> None:
            if vars(trainer).get("training_step") is training_step:
                if had_override:
                    trainer.training_step = original
                else:
                    del trainer.training_step

        trainer.training_step = training_step
        self._restore_step = restore

    def _accept(self, state: Any, event: str) -> bool:
        if self._owner_state is not None and state is not None and self._owner_state is not state:
            return False
        if self._copies == 1:
            return True
        # CallbackHandler iterates the same list for each dispatch. The values can be identical
        # on two real calls, so count registrations instead of comparing the payloads.
        position = self._deliveries.get(event, 0)
        self._deliveries[event] = (position + 1) % self._copies
        return position == 0

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not self._accept(state, "pre_optimizer_step"):
            return
        session = self.session
        if (self._expects_clip and session is not None and self._watch is not None
                and self._watch._trainer_clip_step != session.next_step):
            session.before_clip(None, algorithm="norm").record(None)
        if session is not None and self._count_step == session.next_step:
            try:
                session.record_microbatches(self._count)
            except Exception as error:
                session.stop(error)
            self._count_step = None

    def _warn_unreadable(self, source: str) -> None:
        if source not in self._unreadable:
            self._unreadable.add(source)
            warn_safely(f"TensorQuill could not read Trainer {source}. Training continues.")

    def _requested(self, control: Any, name: str) -> bool:
        try:
            return getattr(control, name, False) is True
        except Exception:
            self._warn_unreadable("control")
            return False

    def _expect_pause(self, control: Any) -> None:
        if self.session is None:
            return
        if self._requested(control, "should_evaluate"):
            self.session.set_phase("eval")
        elif self._requested(control, "should_save"):
            self.session.set_phase("checkpoint")

    def on_epoch_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not self._accept(state, "epoch_begin"):
            return
        if self._batch_watch is not None:
            self._batch_watch.on_epoch_begin()

    def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not self._accept(state, "step_end"):
            return
        self._completed = None
        if self.metrics and self.session is not None and self._first_step is not None:
            try:
                g, start = _global_step(state), self._initial_global
                if type(g) is int and type(start) is int and g > start:
                    if self._first_step + (g - start) == self.session.next_step:
                        self._completed = g
            except Exception:
                self._warn_unreadable("step")
        self._expect_pause(control)

    def _metric_step(self, state: Any) -> int | None:
        g = _global_step(state)
        if (g is None or g != self._completed or self._initial_global is None
                or self._first_step is None or self.session is None):
            return None
        next_step = self._first_step + (g - self._initial_global)
        return next_step - 1 if self.session.next_step == next_step else None

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any) -> None:
        if not self._accept(state, "log"):
            return
        if self.session is None or self._completed is None or not isinstance(logs, Mapping):
            return
        try:
            step = self._metric_step(state)
            if (step is None or "train_loss" in logs
                    or any(type(k) is str and k.startswith(("eval_", "test_")) for k in logs)):
                return
            values = {"trainer/" + key: value for key, value in logs.items()
                      if type(key) is str and key and key not in ("epoch", "num_input_tokens_seen", "total_flos")
                      and not key.endswith(_BOOKKEEPING) and (type(value) is float
                                                             or type(value) is int and -(2**63) <= value < 2**63)}
            if values:
                self.session.log(values, step=step)
        except Exception:
            self._warn_unreadable("logs")

    def on_epoch_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not self._accept(state, "epoch_end"):
            return
        if self._batch_watch is not None:
            self._batch_watch.on_epoch_end()
        self._expect_pause(control)

    def on_prediction_step(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not self._accept(state, "prediction_step"):
            return
        if self.session is not None:
            self.session.tick()

    def on_step_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not self._accept(state, "step_begin"):
            return
        self._saved = self._completed = None
        if (self.session is not None and not isinstance(self.session, DisabledSession)
                and self.session.current_phase in ("eval", "checkpoint", _BASELINE)):
            self.session.set_phase("train")

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: Any = None, **_: Any) -> None:
        if not self._accept(state, "evaluate"):
            return
        if self.session is None or isinstance(self.session, DisabledSession):
            return
        paused = self.session.current_phase
        try:
            values = _evaluation_scalars(metrics)
            if values:
                if self.session.current_phase != "eval":
                    self.session.set_phase("eval")
                first = self._first_step
                if paused == _BASELINE and self.session.next_step == first:
                    self._baseline_keys.update(values)
                # A scalar-only baseline outranks a buffered value on the same step. Keep both in sequence.
                if self.metrics:
                    if paused == _BASELINE and first is not None and self.session.next_step == first:
                        self.session.log(values, step=first)
                    else:
                        step = self._metric_step(state)
                        if step is not None:
                            self.session.log(values, step=step)
                elif first is not None and self.session.next_step == first + 1 and self._baseline_keys.intersection(values):
                    self.session.log(values, step=first)
                else:
                    self.session.log_after_step(values)
        except Exception:  # noqa: BLE001  nothing here may stop the Trainer
            self._warn_unreadable("evaluation")
        if _more_datasets_follow(self._trainer, metrics):
            self.session.set_phase(paused if paused != "train" else "eval")
            return
        self.session.set_phase("checkpoint" if self._requested(control, "should_save") else "train")

    def _save_dispatch(self, writer: Any, trainer: Any) -> Any:
        return writer.f_back

    def _confirmed_save(self) -> None:
        """An integration can report a verified writer separately from the checkpoint contents."""

    def _watch_saves(self, trainer: Any, state: Any, session: Session) -> None:
        # The state writer knows the trial directory. Only the matching on_save proves the
        # rest of the checkpoint succeeded. Never keep the writer's frame or its tensors.
        if "save_to_json" in vars(state):
            return
        original = state.save_to_json

        def save(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            if self.session is session:
                writer = caller = None
                try:
                    writer = sys._getframe(1)
                    caller = self._save_dispatch(writer, trainer)
                    if (writer.f_code.co_name == "_save_checkpoint" and writer.f_locals.get("self") is trainer
                            and caller is not None and caller.f_code.co_name == "_maybe_log_save_evaluate"
                            and caller.f_locals.get("self") is trainer):
                        path = args[0] if args else kwargs["json_path"]
                        text = os.fsdecode(path)
                        step = _global_step(state)
                        if step is not None and "://" not in "".join(text.split()):
                            self._saved = id(caller), state, step, Path(text).parent, session.state_dict()
                except Exception:
                    self._saved = None
                    self._warn_unreadable("checkpoint destination")
                finally:
                    del writer, caller
            return result

        def restore() -> None:
            if vars(state).get("save_to_json") is save:
                del state.save_to_json

        state.save_to_json = save
        self._restore_save = restore

    def on_save(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not self._accept(state, "save"):
            return
        if self.session is not None:
            self.session.set_phase("train")
            saved, self._saved = self._saved, None
            if saved is None:
                return
            try:
                frame, trainer, _given, _resume = _training_frame(self)
                if (frame[0] == saved[0] and trainer is self._trainer and state is saved[1]
                        and _global_step(state) == saved[2]):
                    self._confirmed_save()
                    if not getattr(args, "save_only_model", False):
                        save_progress(saved[3], saved[4], "trainer_state.json", "optimizer.pt")
                    self.session.checkpoint_files(saved[3], event="save", record_folder=self.record_folder, **_config_given(
                        self.resume_config, args, state, _.get("optimizer"), _.get("lr_scheduler"), _.get("model")))
            except Exception:
                self._warn_unreadable("checkpoint save")

    def on_train_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        if not self._accept(state, "train_end"):
            return
        self._training = None
        try:
            if (self.session is not None and not isinstance(self.session, DisabledSession)
                    and self._requested(args, "load_best_model_at_end")):
                best = getattr(state, "best_model_checkpoint", None)
                if type(best) is str and best:
                    self.session.checkpoint_files(best, event="load", record_folder=self.record_folder)
        except Exception:
            self._warn_unreadable("best model")
        finally:
            self._close()

    def close(self) -> None:
        """Write what was captured and stop. Safe to call twice; never raises.

        Called while the `train()` that opened the session is still running (on any thread), it
        is a close made on purpose: a clean close, `outcome: "closed"`. Called after that
        `train()` stopped without reaching `on_train_end` (so it raised), it closes the session
        as raised: the end marker names the exception being handled where `close()` is called,
        or the uncaught one the process ends with, when that exception came out of this
        `train()`, and `TrainEndNotReached` otherwise."""
        self._close(on_purpose=self.session is not None and self._train_running())

    def _close(self, on_purpose: bool = False, *, at_exit: bool = False) -> None:
        """`close()`, from the callback's own events and the exit hook too, which are never a close
        made on purpose during training (`on_purpose`): the next `train()`'s `on_train_begin`
        closes the one before, and at exit no `train()` is left running."""
        raised = self.session is not None and self._training is not None and not on_purpose
        exception = self._stopped_by() if raised else None
        self._training = self._trainer = self._owner_state = None
        self._copies = 1
        self._deliveries.clear()
        self._count_step = None
        self._saved = None
        if self._restore_save is not None:
            restore, self._restore_save = self._restore_save, None
            try:
                restore()
            except Exception:
                pass
        if self._restore_step is not None:
            restore, self._restore_step = self._restore_step, None
            try:
                restore()
            except Exception:
                pass
        self._initial_global = self._completed = None
        self._first_step = None
        self._baseline_keys.clear()
        self._unreadable.clear()
        if self._pid is not None:
            self._pid = None
            try:
                atexit.unregister(self._at_exit)
            except Exception:  # noqa: BLE001  nothing here may stop the program
                pass
        if self._batch_watch is not None:
            batch_watch, self._batch_watch = self._batch_watch, None
            batch_watch.close()
        if self._watch is not None:
            watch, self._watch = self._watch, None
            watch.close()
        if self.session is not None:
            session, self.session = self.session, None
            if at_exit and isinstance(session, Session):
                close_at_exit(session, exception)
            else:
                session.close(_exception=exception)

    def _at_exit(self) -> None:
        """The process ends with a session open: its `train()` raised and nothing closed it."""
        if self._pid != os.getpid():
            return
        try:
            self._close(at_exit=True)
        except BaseException:  # noqa: BLE001  a second Ctrl-C during the close: the exit goes on
            pass

    def _train_running(self) -> bool:
        """Whether the `train()` that opened the session is still running, on this thread or
        another: its frame (`_training`) is on a thread's stack, with the same `self`. False when
        the frame could not be read, or on any error."""
        training = self._training
        if training is None or training[1] is None:
            return False
        frame = None
        try:
            frames = [inspect.currentframe(), *sys._current_frames().values()]
            for frame in frames:
                while frame is not None:
                    if (id(frame) == training[0] and frame.f_code is training[1]
                            and (self._trainer is None or frame.f_locals.get("self") is self._trainer)):
                        return True
                    frame = frame.f_back
        except Exception:  # noqa: BLE001  not known: closed as raised, never stops the program
            return False
        finally:
            del frame
            frames = None
        return False

    def _stopped_by(self) -> BaseException:
        """The exception that ended this `train()`, if one can be told, else `TrainEndNotReached`.

        One is named only if its traceback passes through the frame that called
        `on_train_begin` (`_training`): the one being handled where `close()` is called
        (`sys.exc_info()`, set in `except:` and `finally:`), then the last uncaught one
        (`sys.last_exc`, `sys.last_value` before Python 3.12: set by the interpreter for the
        exception a script ends with, and by IPython for the last one it showed). With each, the
        exceptions it was raised from or during are looked at too. A `train()` called again
        after a caught raise has a frame of its own, so an older exception is not named."""
        try:
            seen: set[int] = set()
            for candidate in (sys.exc_info()[1], getattr(sys, "last_exc", None), getattr(sys, "last_value", None)):
                while isinstance(candidate, BaseException) and id(candidate) not in seen:
                    seen.add(id(candidate))
                    if _passed_through(candidate, self._training):
                        return candidate
                    candidate = candidate.__cause__ or candidate.__context__
        except Exception:  # noqa: BLE001  nothing here may stop the program
            pass
        return TrainEndNotReached("train() did not reach on_train_end, and what stopped it is not known here")


class TrainEndNotReached(Exception):
    """The type an end marker names when a `TensorQuillCallback` session was closed after its
    `train()` stopped before `on_train_end`, and the exception that stopped it could not be
    told (it was caught and is no longer being handled, or the process ended by `sys.exit()`).
    It is never raised: it says the run ended by a raise of an unknown type, not a clean end."""


_BASELINE = "baseline"

_UNKNOWN_FRAME: tuple[int, Any] = (0, None)


def _training_frame(callback: TensorQuillCallback) -> tuple[tuple[int, Any], Any, Any, dict[str, Any]]:
    """The frame that called `on_train_begin` through the `Trainer`'s `CallbackHandler`
    (`Trainer._inner_training_loop`, or what called the callback directly), as (id, code),
    or `_UNKNOWN_FRAME`; that frame's `self` (the `Trainer`), or None; its
    `resume_from_checkpoint`, or None; and its resume position (`epochs_trained`,
    `steps_trained_in_current_epoch`) when present.

    The last two come from `Trainer._inner_training_loop`: `train()` resolves
    `resume_from_checkpoint=True` to the newest checkpoint under `output_dir` and computes
    `(epochs_trained, steps_trained_in_current_epoch)` before `on_train_begin`, and nothing the
    callbacks are given holds them directly. A loop with no such locals gives None / `{}`. The
    frame itself is not kept, so its other locals are not held after a raise."""
    handler = CallbackHandler.call_event.__code__.co_filename
    frame = inspect.currentframe()
    try:
        while frame is not None and (
            frame.f_code.co_filename == handler or frame.f_locals.get("self") is callback
            or frame.f_code is _training_frame.__code__
        ):
            frame = frame.f_back
        if frame is None:
            return _UNKNOWN_FRAME, None, None, {}
        local = frame.f_locals
        resume_state = {
            "epochs_trained": local.get("epochs_trained"),
            "steps_trained_in_current_epoch": local.get("steps_trained_in_current_epoch"),
        }
        return (id(frame), frame.f_code), local.get("self"), local.get("resume_from_checkpoint"), resume_state
    except Exception:  # noqa: BLE001  without it, an exception is not named: TrainEndNotReached
        return _UNKNOWN_FRAME, None, None, {}
    finally:
        del frame


def _pos_int(value: Any) -> int:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _resume_position(args: Any, state: Any, given: Any, resume_state: Mapping[str, Any]) -> tuple[int, int]:
    """`(start_epoch, skip_batches)` for the first epoch of this `train()` call, matching
    `Trainer._init_training_state` and `Trainer._run_epoch` on checkpoint resume."""
    epochs_trained = resume_state.get("epochs_trained")
    if isinstance(epochs_trained, int) and not isinstance(epochs_trained, bool) and epochs_trained >= 0:
        start_epoch = epochs_trained
    else:
        resumed = given is not None or _pos_int(getattr(state, "global_step", None)) > 0
        raw_epoch = getattr(state, "epoch", None) if resumed else None
        if (
            isinstance(raw_epoch, (int, float))
            and not isinstance(raw_epoch, bool)
            and math.isfinite(raw_epoch)
            and raw_epoch >= 0
        ):
            start_epoch = int(math.floor(raw_epoch))
        else:
            start_epoch = 0
    ignore_skip = bool(getattr(args, "ignore_data_skip", False))
    steps_trained = _pos_int(resume_state.get("steps_trained_in_current_epoch"))
    skip_batches = steps_trained if (given is not None and not ignore_skip and steps_trained > 0) else 0
    return start_epoch, skip_batches


def _passed_through(exception: BaseException, training: tuple[int, Any] | None) -> bool:
    """Whether `exception`'s traceback passes through the frame `training` names."""
    if training is None or training[1] is None:
        return False
    tb = exception.__traceback__
    while tb is not None:
        if id(tb.tb_frame) == training[0] and tb.tb_frame.f_code is training[1]:
            return True
        tb = tb.tb_next
    return False


_BOOKKEEPING = ("_runtime", "_samples_per_second", "_steps_per_second", "_tokens_per_second",
                "_model_preparation_time")


def _evaluation_scalars(metrics: Any) -> dict[str, int | float]:
    """The numbers among the metrics `Trainer.evaluate` gives `on_evaluate`, under the names the
    `Trainer`'s own loggers use (`rewrite_logs` in `transformers/integrations/integration_utils.py`:
    `eval_x` as `eval/x`, `test_x` as `test/x`, anything else as `train/x`), so a value a W&B logger
    also logs is the same key. Left out: the bookkeeping (`epoch`, run times, rates), `bool`, and
    anything that is not an `int` or a `float` (the `Trainer` has already turned tensors and NumPy
    values into Python numbers)."""
    if not isinstance(metrics, Mapping):
        return {}
    out: dict[str, int | float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key or key == "epoch" or key.endswith(_BOOKKEEPING):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if isinstance(value, int) and not -(2**63) <= value < 2**63:
            continue
        if key.startswith("eval_"):
            name = "eval/" + key[len("eval_"):]
        elif key.startswith("test_"):
            name = "test/" + key[len("test_"):]
        else:
            name = "train/" + key
        out[name] = value
    return out


def _more_datasets_follow(trainer: Any, metrics: Any) -> bool:
    """Whether the evaluation `metrics` (what `on_evaluate` was given) end is one of several datasets
    of `trainer.eval_dataset` with another still to be evaluated. `Trainer.evaluate` loops over a
    dictionary in its order, naming each one's metrics `eval_<name>_...`, and always with
    `eval_<name>_runtime` (`speed_metrics`). The `Trainer` is the one the callback holds from
    `on_train_begin`; with none, or anything not so, False: the evaluation is taken to be over."""
    try:
        datasets = getattr(trainer, "eval_dataset", None)
        if not isinstance(datasets, Mapping) or len(datasets) < 2 or not isinstance(metrics, Mapping):
            return False
        names = [str(name) for name in datasets]
        for key in metrics:
            if isinstance(key, str) and key.startswith("eval_") and key.endswith("_runtime"):
                name = key[len("eval_"):-len("_runtime")]
                if name in names:
                    return names.index(name) < len(names) - 1
        return False
    except Exception:  # noqa: BLE001  nothing here may stop the Trainer
        return False


def _trainer_shift_labels(trainer: Any, model: Any, explicit: bool | None) -> bool:
    """Match the model / Hugging Face `Trainer`'s actual loss target alignment.

    Checks `is_encoder_decoder` (unshifted), `trainer._loss_shifts_labels`, and the model's
    resolved `loss_function` (`ForCausalLMLoss`, which catches causal LMs like `GPT2LMHeadModel`
    whose `loss_type` is `None` so `Trainer._loss_shifts_labels` reads False even though
    `forward()` falls back to `ForCausalLMLoss`)."""
    if explicit is not None:
        return bool(explicit)
    target = model
    if hasattr(target, "module"):
        target = target.module
    if hasattr(target, "_orig_mod"):
        target = target._orig_mod
    if hasattr(target, "get_base_model") and hasattr(target, "peft_config"):
        try:
            target = target.get_base_model()
        except Exception:  # noqa: BLE001
            pass
    config = getattr(target, "config", None)
    if getattr(config, "is_encoder_decoder", False):
        return False
    if getattr(trainer, "_loss_shifts_labels", None) is True:
        return True
    loss_fn = getattr(target, "loss_function", None)
    loss_fn_name = getattr(loss_fn, "__name__", None)
    if isinstance(loss_fn_name, str):
        return loss_fn_name == "ForCausalLMLoss"
    loss_type = getattr(target, "loss_type", None)
    if isinstance(loss_type, str):
        return "CausalLM" in loss_type
    name = type(target).__name__
    return "CausalLM" in name or "LMHead" in name


def _trainer_pad_token_id(trainer: Any, model: Any, explicit: int | None) -> int | None:
    if explicit is not None:
        return explicit
    for holder in (
        getattr(trainer, "processing_class", None),
        getattr(trainer, "tokenizer", None),
        getattr(model, "config", None),
    ):
        pad = getattr(holder, "pad_token_id", None)
        if isinstance(pad, int) and not isinstance(pad, bool):
            return pad
    return None


def _unwrap_batch_sampler(loader: Any) -> Any:
    """Find the batch sampler (or sampler) that yields per-batch sample indices for a plain
    `DataLoader` or an Accelerate `DataLoaderShard`."""
    if loader is None:
        return None
    base = getattr(loader, "base_dataloader", None)
    target_loader = base if base is not None else loader
    if getattr(target_loader, "in_order", True) is False:
        return None
    bs = getattr(target_loader, "batch_sampler", None)
    return bs if bs is not None else getattr(target_loader, "sampler", None)


def _parts(batch: Any) -> list[Any]:
    """A batch and the values it holds."""
    values = batch.values() if isinstance(batch, Mapping) else batch if isinstance(batch, (list, tuple)) else ()
    return [part for part in (batch, *values) if part is not None]


def _weak_parts(batch: Any) -> list[Callable[[], Any]]:
    """Weak references that tell a batch from any other object: one to each value it holds that takes one, as a tensor
    does, or, where none does, one to the batch. A batch that others were joined into holds other tensors."""
    refs: list[Callable[[], Any]] = []
    for part in (*_parts(batch)[1:], batch):
        if part is batch and refs:
            break
        try:
            refs.append(weakref.ref(part))
        except TypeError:
            continue
    return refs


def _holds_all(held: Mapping[str, Any], batch: Any) -> bool:
    """Whether a batch holds everything that a drawn one is told by."""
    parts = _parts(batch)
    return all(any(ref() is part for part in parts) for ref in held["parts"])


def _payload(batch: Any) -> list[Callable[[], Any]]:
    """What a drawn batch is still told by once a column was taken out of it, such as one of sample ids that the model
    has no argument for: its tokens and labels or, with no tokens, everything that is left in it."""
    if isinstance(batch, Mapping) and "input_ids" in batch:
        batch = [batch[key] for key in ("input_ids", "labels") if key in batch]
    return _weak_parts(batch)


def _drawn_with(held: Mapping[str, Any], payload: list[Callable[[], Any]]) -> bool:
    """Whether a batch was drawn with everything in `payload`."""
    return bool(payload) and all(any(ref() is part() for ref in held["parts"]) for part in payload)


def _is_fetched(held: Mapping[str, Any], inputs: Any) -> bool:
    """Whether `inputs` is the object that was drawn, or that a fetch gave for it. Its address alone does not say so,
    since an object made after that one was freed can have the same address: what that one was told by must all be in
    `inputs` or, where a column was taken out, the tokens and labels in `inputs` must be those it was drawn with. Only
    an object that nothing refers to weakly, such as a number, is told by its address."""
    if held["id"] != id(inputs):
        return False
    if not held["parts"]:
        return not _weak_parts(inputs)
    return _holds_all(held, inputs) or _drawn_with(held, _payload(inputs))


class _WatchedIterator:
    """A pass's iterator as `get_batch_samples` is given it: the iterator's own batches, each told to the watch as it is
    drawn, and its end. The list that an override returns shows neither: it can join, drop or hold back what it drew.

    An override can refer weakly to it to tell a new pass, so the watch keeps it between fetches. `_link` gives the
    loader's iterator, and is weak for that time unless something else holds this: the watch then keeps neither the
    iterator nor its workers past the pass, and one that an override holds goes on giving batches."""

    def __init__(self, iterator: Any, observer: Callable[[], _TrainerBatchWatch | None]) -> None:
        self._link: Callable[[], Any] = lambda: iterator
        self._observer = observer

    @property
    def _loader_iterator(self) -> Any:
        return self._link()

    def __iter__(self) -> _WatchedIterator:
        return self

    def __next__(self) -> Any:
        watch = self._observer()
        if watch is None or watch._draws() is not self:  # the watch closed, or is on another pass
            return next(self._loader_iterator)
        try:
            batch = next(self._loader_iterator)
        except StopIteration:
            watch._ran_out = True
            raise
        except BaseException:
            watch._on_draw(None)  # an override can go on after it, and a loader that failed can then say it ran out
            raise
        watch._on_draw(batch)
        return batch

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader_iterator, name)


class _SizedWatchedIterator(_WatchedIterator):
    """The same for an iterator that has a length, as a plain `DataLoader`'s has and a generator has not. `len` and
    `isinstance(..., Sized)` ask the class, so `__getattr__` cannot answer them."""

    def __len__(self) -> int:
        return len(self._loader_iterator)


class _TrainerBatchWatch:
    """Opt-in batch and loss-mask attribution for Hugging Face `Trainer` / TRL `SFTTrainer`.

    Hooks `trainer.get_batch_samples` (keeping what each prefetched/accumulated microbatch was drawn
    with, in exact yield order, accounting for `DataLoaderShard.skip_batches`) and
    receives inputs from the callback at `trainer.training_step` (noting each microbatch into `session.data(...)` at the exact
    optimizer step that executes it). A trained batch has the indices and the place of a drawn one
    only when it is what the fetch gave for that draw. Any other, such as one joined from several, is noted
    by what it holds, and its pass is not said to have ended. Everything is restored on `close()`,
    and errors never propagate into training.
    """

    def __init__(
        self,
        session: Session,
        trainer: Any,
        *,
        train_dataloader: Any,
        model: Any,
        batch_stats: bool,
        batch_refs: bool,
        shift_labels: bool | None,
        ignore_index: int,
        pad_token_id: int | None,
        dataset_revision: str | None,
        dataset_name: str | None,
        ids: Callable[[Any], Any] | None,
        start_epoch: int = 0,
        skip_batches: int = 0,
        reply_endings: Any = None,
        batch_plan: bool = False,
        batch_reader: Callable | None = None,
    ) -> None:
        self._batch_reader = batch_reader
        self._session = session
        self._trainer = trainer
        self._reply_endings = reply_endings
        self._loader = train_dataloader
        self._batch_stats = batch_stats
        self._batch_refs = batch_refs
        self._shift_labels = _trainer_shift_labels(trainer, model, shift_labels)
        self._ignore_index = ignore_index
        self._pad_token_id = _trainer_pad_token_id(trainer, model, pad_token_id)
        self._ids = ids
        self._ids_failed = False
        try:
            ds = None
            for owner, key in ((trainer, "train_dataset"), (train_dataloader, "dataset")):
                try:
                    ds = getattr(owner, key)
                except AttributeError:
                    if inspect.getattr_static(owner, key, None) is not None:
                        raise
                if ds is not None:
                    break
        except Exception as error:
            ds = None
            warn_safely(f"TensorQuill dataset access failed: {type(error).__name__[:100]}")
        self._dataset = dataset_info(ds, revision=dataset_revision, name=dataset_name, session=session)
        base_loader = getattr(train_dataloader, "base_dataloader", None)
        if base_loader is None:
            base_loader = train_dataloader
        self._sampler, self._shuffle, self._data_rank = (
            sampler_info(base_loader) if base_loader is not None else (None, None, None)
        )
        self._start_epoch = start_epoch if isinstance(start_epoch, int) and not isinstance(start_epoch, bool) and start_epoch >= 0 else 0
        self._first_epoch = True
        self._resume_skip = _pos_int(skip_batches)
        self._epoch = -1
        self._batch_index = 0
        # The microbatches drawn and not trained yet, in the order drawn. No batch is kept alive by it.
        self._pending: list[dict[str, Any]] = []
        self._fetches = 0
        # The iterator the last fetch was given, held weakly: only what is drawn through it is this pass's.
        self._draws: Callable[[], Any] = lambda: None
        self._between_fetches: _WatchedIterator | None = None  # the same one between fetches
        self._ran_out = False
        # Whether each microbatch drawn from this pass was trained or still waits, and each one trained was drawn.
        self._paired = True
        self._pass_of: Callable[[], Any] | None = None
        self._pass_sampler_epoch: Any = None
        self._planned = batch_plan
        self._pass: Any = None

        self._sampler_target: Any = None
        self._tap: Any = None
        if ids is None and train_dataloader is not None:
            target = _unwrap_batch_sampler(train_dataloader)
            if target is not None:
                self._tap = tap_sampler(target)
                if self._tap is not None:
                    self._sampler_target = target

        self._had_gbs = "get_batch_samples" in trainer.__dict__
        self._orig_gbs = trainer.__dict__.get("get_batch_samples")
        self._bound_gbs = getattr(trainer, "get_batch_samples", None)
        if callable(self._bound_gbs):
            orig_gbs = self._bound_gbs
            observer = weakref.ref(self)

            def let_go(link: Any) -> None:
                watch = observer()
                if watch is not None and watch._between_fetches is not None and watch._between_fetches._link is link:
                    watch._between_fetches = None

            def wrapped_get_batch_samples(epoch_iterator: Any, num_batches: Any, *a: Any, **kw: Any) -> Any:
                watch = observer()
                if watch is None or watch._trainer is None:
                    return orig_gbs(epoch_iterator, num_batches, *a, **kw)
                try:
                    watch._on_fetch(epoch_iterator)
                except Exception:  # noqa: BLE001
                    pass
                draws, watch._between_fetches = watch._draws(), None  # the same object for as long as the loader's iterator is
                if draws is None or draws._loader_iterator is not epoch_iterator:
                    watched = _SizedWatchedIterator if isinstance(epoch_iterator, Sized) else _WatchedIterator
                    draws = watched(epoch_iterator, observer)
                    watch._draws = weakref.ref(draws)
                draws._link = lambda: epoch_iterator
                result = orig_gbs(draws, num_batches, *a, **kw)
                alone = object()  # held by its name here and by nothing else
                held = sys.getrefcount(draws) > sys.getrefcount(alone)
                watch._between_fetches = draws
                if not held:
                    try:
                        draws._link = weakref.ref(epoch_iterator, let_go)
                    except TypeError:  # it takes no weak reference
                        pass
                try:
                    if isinstance(result, tuple) and len(result) >= 1 and isinstance(result[0], (list, tuple)):
                        if watch._trainer is not None:
                            watch._on_batch_samples(result[0])
                except Exception:  # noqa: BLE001
                    pass
                return result

            self._wrapped_fetch = wrapped_get_batch_samples
            trainer.get_batch_samples = wrapped_get_batch_samples

    def on_epoch_begin(self) -> None:
        self._pass_of = self._pass_sampler_epoch = None
        if self._first_epoch:
            self._first_epoch = False
            self._epoch = self._start_epoch
            resume_skip = self._resume_skip
            self._resume_skip = 0
        else:
            self._epoch += 1
            resume_skip = 0
        self._pending, self._paired = [], True
        loader_skip = _pos_int(getattr(self._loader, "skip_batches", 0))
        sampler_skip = _pos_int(getattr(self._sampler_target, "skip_batches", 0))
        effective_skip = resume_skip if resume_skip > 0 else max(loader_skip, sampler_skip)
        self._batch_index = effective_skip
        if self._tap is not None:
            self._tap.skip_batches(resume_skip if resume_skip > 0 else (loader_skip if sampler_skip == 0 else 0))

    def on_epoch_end(self) -> None:
        """Stop keeping an iterator that something else holds too: that alone says how long it lives past its pass."""
        if self._between_fetches is not None and not isinstance(self._between_fetches._link, weakref.ref):
            self._between_fetches = None

    def _on_fetch(self, epoch_iterator: Any) -> None:
        """Before a fetch from a pass not seen yet, take the sampler's epoch: the one the pass is drawn with. Read at
        the fetch it would be the next pass's at a pass's last fetch, since Accelerate's `SeedableRandomSampler` (1.16)
        sets its epoch one on as its pass ends and `DataLoaderShard` reads a batch ahead; the Trainer (5.23) sets the
        loader's epoch before it makes the pass's iterator, so nothing is drawn yet here. A pass is told by its
        iterator, held weakly."""
        while isinstance(epoch_iterator, _WatchedIterator):  # another callback's
            epoch_iterator = epoch_iterator._loader_iterator
        if self._epoch < 0:
            self.on_epoch_begin()
        self._fetches += 1
        if self._pass_of is not None and self._pass_of() is epoch_iterator:
            # A batch of an earlier fetch that is gone, or can no longer be told from another, was left out. One that a
            # column was taken out of still waits.
            waiting = [held for held in self._pending
                       if held["id"] is not None and any(ref() is not None for ref in held["parts"])][-512:]
            self._paired = self._paired and len(waiting) == len(self._pending)
            self._pending = waiting
            return
        self._pass_sampler_epoch = None
        self._pending, self._paired, self._ran_out = [], True, False
        if self._planned:
            self._pass = self._session.loader_pass(self._loader)
        try:
            self._pass_of = weakref.ref(epoch_iterator)
        except TypeError:
            self._pass_of = lambda: epoch_iterator
        self._pass_sampler_epoch = getattr(self._sampler, "epoch", None) if self._sampler is not None else None

    def _read_ids(self, batch: Any) -> Any:
        """The caller's `ids` of a batch. None without one, or where it raises: the batch is still counted."""
        if self._ids is None:
            return None
        try:
            return self._ids(batch)
        except Exception as error:  # noqa: BLE001
            if not self._ids_failed:
                self._ids_failed = True
                warn_safely(f"TensorQuill could not read a batch's ids: {type(error).__name__[:100]}. Such a batch is "
                            "recorded without them. This is said once.")
            return None

    def _on_draw(self, batch: Any) -> None:
        """Keep what a microbatch was drawn with until it is trained. Each draw takes the sampler's next indices and the
        next place in the pass, whatever becomes of the batch. None stands for one that the loader failed to give."""
        try:
            indices = self._tap.pop_indices() if self._tap is not None else None
            place, self._batch_index = self._batch_index, self._batch_index + 1
            payload, alike = _payload(batch), False
            for held in self._pending:
                if held["id"] != id(batch):
                    if _drawn_with(held, payload):
                        held["alike"] = alike = True
                elif held["alike"] or not _holds_all(held, batch):
                    held["id"] = None  # that batch was let go, and this one was made at its address
            self._pending.append({
                "id": id(batch),
                "parts": _weak_parts(batch),
                "alike": alike,  # with the tokens and labels of another draw: only its address tells it from that one
                "read": False,  # whether `ids` was asked for it
                "fetch": self._fetches,
                "indices": indices,
                "batch_index": place,
                "epoch": self._epoch,
                "sampler_epoch": self._pass_sampler_epoch,
            })
        except Exception:  # noqa: BLE001
            self._paired = False

    def _on_batch_samples(self, batch_samples: list[Any] | tuple[Any, ...]) -> None:
        """After a fetch: find what it gave for each batch it drew, and read the `ids` of those. A batch joined from
        several stands for none of them. The pass ended if its loader ran out and no batch it drew is left untrained."""
        drawn = [held for held in self._pending if held["fetch"] == self._fetches]
        given: list[dict[str, Any]] = []
        for batch in batch_samples:
            for held in [held for held in self._pending if _is_fetched(held, batch)]:
                # A copy of one batch can have the address of another that was let go. Where the two were drawn with the
                # same tokens, a draw that first comes after a later one is taken for such a copy.
                if (held["alike"] and given and held["batch_index"] < given[-1]["batch_index"]
                        and not any(held is one for one in given)):
                    held["id"] = None
                else:
                    given.append(held)
        if len(drawn) == len(batch_samples):
            for held, batch in zip(drawn, batch_samples):
                # A copy with all that was drawn here. Another batch given in its place does not take its draw, nor does
                # a copy where the drawn batch is given too, or where another draw has the same tokens.
                if (held["parts"] and not held["alike"] and not any(held is one for one in given)
                        and _holds_all(held, batch)):
                    held.update(id=id(batch), parts=_weak_parts(batch))
        if [held["id"] for held in drawn] != [id(batch) for batch in batch_samples]:
            for held in drawn:
                if not held["parts"]:  # one that an override made can have the address of one it let go
                    held["id"] = None
        if self._ids is not None:
            for batch in {id(batch): batch for batch in batch_samples}.values():
                own = [held for held in self._pending if not held["read"] and _is_fetched(held, batch)]
                indices = self._read_ids(batch) if own else None
                for held in own:  # `ids` can take a value out of the batch it reads, and so is asked once for a draw
                    held.update(indices=indices, parts=_weak_parts(batch), read=True)
        if self._ran_out and self._paired and not self._pending and self._pass is not None:
            self._pass.exhausted()

    def _on_training_step(self, inputs: Any) -> None:
        found = [held for held in self._pending if _is_fetched(held, inputs)]
        # An object that one fetch drew several times is trained in that order. Where two fetches drew it, which draw
        # this is cannot be told.
        meta = found[0] if len({held["fetch"] for held in found}) == 1 else None
        self._pending = [held for held in self._pending if held is not meta]
        # Not paired until it is noted: reading its counts can raise.
        paired, self._paired = self._paired and meta is not None, False
        indices = meta["indices"] if meta is not None else self._read_ids(inputs)
        bidx = meta["batch_index"] if meta is not None else None
        epoch = meta["epoch"] if meta is not None else (self._epoch if self._epoch >= 0 else 0)
        # The sampler's epoch is read here only for a loop that fetches nothing through `get_batch_samples`.
        sampler_epoch = (
            meta["sampler_epoch"] if meta is not None
            else getattr(self._sampler, "epoch", None) if self._pass_of is None else None
        )
        stats = None
        if self._batch_stats:
            stats = batch_token_stats(
                inputs,
                shift_labels=self._shift_labels,
                ignore_index=self._ignore_index,
                pad_token_id=self._pad_token_id if self._batch_reader is None else None,
                defer_device=True,
            )
        reply = (reply_endings_for(inputs, self._reply_endings, pad_token_id=self._pad_token_id)
                 if self._reply_endings is not None else None)
        note, seen = self._session.data, {}
        if self._pass is not None:
            # A pass with a microbatch that was not trained, or not fetched, is not said to end. None leaves it to the
            # place in the pass.
            end = (self._ran_out or None) if paired and not self._pending else False
            note, seen = self._pass.data, {"inputs": inputs, "batch_units": {"pass_end": end}}
        if self._batch_reader is not None:
            stats, examples, packed = self._batch_reader(self._trainer, inputs, stats)
            seen.setdefault("batch_units", {})["examples"] = examples
            if packed is not None:
                seen.update(batch=inputs, packed=packed, shift_labels=self._shift_labels, ignore_index=self._ignore_index)
        note(
            indices,
            epoch=epoch,
            sampler_epoch=sampler_epoch,
            shuffle=self._shuffle,
            data_rank=self._data_rank,
            token_stats=stats,
            batch_ref=self._batch_refs,
            batch_index=bidx,
            dataset=self._dataset,
            reply_counts=reply,
            **seen,
        )
        self._paired = paired

    def close(self) -> None:
        trainer = self._trainer
        if trainer is not None:
            if callable(self._bound_gbs) and vars(trainer).get("get_batch_samples") is self._wrapped_fetch:
                if self._had_gbs:
                    trainer.get_batch_samples = self._orig_gbs
                else:
                    trainer.__dict__.pop("get_batch_samples", None)
            self._trainer = None
        if self._tap is not None:
            self._tap.close()
            self._sampler_target = None
        self._pass_of = None
        self._draws = lambda: None
        self._between_fetches = None
        self._pending.clear()


_TRAINER_DEFAULTS = {"grad_accum": "gradient_accumulation_steps", "micro_batch_size": "per_device_train_batch_size",
                     "max_grad_norm": "max_grad_norm", "scheduler": "lr_scheduler_type", "warmup_steps": "warmup_steps"}


def trainer_config(args: Any, state: Any, *, optimizer: Any = None, lr_scheduler: Any = None,
                   model: Any = None) -> dict[str, Any]:
    """The effective configuration of a `Trainer` for `resume_config=` (`resume_config.build_config`): the
    optimizer's family and each group's hyperparameters, its configured learning rate (`initial_lr`, restored by
    `load_state_dict` at a resume) and the model's dtype, read from the live objects; the scheduler policy
    (`lr_scheduler_type`, since the Trainer's schedules are all `LambdaLR`), its warm-up steps
    (`get_warmup_steps`) and total steps (`state.max_steps`), the accumulation, the batch per device and per
    process (`train_batch_size`, which counts the GPUs of a `DataParallel` process), the number of processes, the
    clipping norm, the mixed precision (`bf16`, `fp16`) and, for a TRL config, `max_length` (or `max_seq_length`)
    and `packing`, from the arguments. `learning_rate` of the arguments is the requested rate: one the effective rate
    does not match is listed under `overridden`. Fields set to the arguments' own defaults are listed under
    `defaults`. Logging, saving and evaluation intervals, paths, hub and tracker settings, seeds and trial IDs are
    not read: they change no step of the training, or are private."""
    settings: dict[str, Any] = {}

    def put(field: str, read: Callable[[], Any]) -> None:
        try:
            value = read()
        except Exception:  # noqa: BLE001
            return
        if value is not None:
            settings[field] = value

    put("scheduler", lambda: getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type))
    steps = _pos_int(getattr(state, "max_steps", None))
    if steps > 0:
        settings["total_steps"] = steps
        put("warmup_steps", lambda: args.get_warmup_steps(steps))
    put("grad_accum", lambda: args.gradient_accumulation_steps)
    put("micro_batch_size", lambda: args.per_device_train_batch_size)
    put("process_batch_size", lambda: args.train_batch_size)
    put("data_parallel_size", lambda: args.world_size)
    put("max_grad_norm", lambda: args.max_grad_norm)
    put("precision", lambda: "bf16-mixed" if args.bf16 is True else "fp16-mixed" if args.fp16 is True else "fp32")
    for name in ("max_length", "max_seq_length"):
        length = getattr(args, name, None)
        if isinstance(length, int) and not isinstance(length, bool):
            settings["seq_length"] = length
            break
    if isinstance(getattr(args, "packing", None), bool):
        settings["packing"] = args.packing
    snapshot = build_config(optimizer, lr_scheduler, model, {"learning_rate": getattr(args, "learning_rate", None)},
                            settings)
    for field in settings:
        if snapshot["sources"].get(field) == "given":
            snapshot["sources"][field] = "trainer"
    try:
        import dataclasses

        defaults = {f.name: f.default for f in dataclasses.fields(args)}
        same = [field for field, name in _TRAINER_DEFAULTS.items() if field in snapshot["fields"]
                and name in defaults and getattr(args, name, None) == defaults[name]]
    except Exception:  # noqa: BLE001
        same = []
    if same:
        snapshot["defaults"] = same
    return snapshot


def _config_given(enabled: bool, args: Any, state: Any, optimizer: Any, lr_scheduler: Any,
                  model: Any) -> dict[str, Any]:
    """`checkpoint_files`' `resume_config=` keyword for `TensorQuillCallback`: `trainer_config` when enabled, else
    nothing. Never raises: a configuration that cannot be read is an empty one."""
    if not enabled:
        return {}
    try:
        return {"resume_config": trainer_config(args, state, optimizer=optimizer, lr_scheduler=lr_scheduler,
                                                model=model)}
    except Exception:  # noqa: BLE001
        return {"resume_config": {}}
