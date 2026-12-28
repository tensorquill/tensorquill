"""PyTorch Lightning callback: `Trainer(callbacks=[TensorQuillCallback(...)])`.

Lightning is imported only by this module, so the core SDK keeps no dependency on it.
"""

from __future__ import annotations

import inspect
import sys
import weakref
from collections import UserDict
from functools import wraps
from pathlib import Path
from typing import Any

import lightning.pytorch as L
from lightning.pytorch.plugins.io import TorchCheckpointIO
from lightning.pytorch.plugins.precision import MixedPrecision, Precision
import torch

from .. import environment, router_registry as _router_registry
from ..capture import Session, init
from ..capture_options import RestoredProgress
from ..disabled import DisabledSession
from ..tracker import brief_error, warn_safely


_NON_SCALAR = object()
_UNREADABLE = object()
_compiled_models: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()


class _Metrics(L.loggers.Logger):
    """Receive the same finalized scalar dictionary as the fit's existing loggers."""

    name, version = "tensorquill", ""

    def __init__(self, session: Session) -> None:
        super().__init__()
        self.session = session
        self.start: int | None = None
        self.completed: int | None = None
        self.publish = False

    def log_hyperparams(self, params: Any, *args: Any, **kwargs: Any) -> None:
        pass

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if not self.publish or self.completed is None:
            return
        try:
            values = {"trainer/" + key: value for key, value in metrics.items()
                      if type(key) is str and key and key != "epoch"
                      and (type(value) is float or type(value) is int and -(2**63) <= value < 2**63)}
            if values and self.session.next_step == self.completed + 1:
                self.session.log(values, step=self.completed)
        except Exception:
            pass


class _ObservedStep:
    """A strategy's `training_step` during a fit, which first reads the batch it is given. Every start hook has run by
    then, the module's and the strategy's too, and the step has not changed the batch yet."""

    def __init__(self, callback: TensorQuillCallback, strategy: Any) -> None:
        self.callback: TensorQuillCallback | None = callback
        self.strategy, self.original = strategy, strategy.training_step
        self.replaced = vars(strategy).get("training_step")
        strategy.training_step = self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.callback is not None and self.callback._in_batch:
            self.callback._batch = _input_ids(args[0] if args else None)
        return self.original(*args, **kwargs)

    def release(self) -> None:
        """Another callback of the fit may have put its own over this one. The last of them to close takes off both."""
        self.callback, held = None, vars(self.strategy)
        while isinstance(top := held.get("training_step"), _ObservedStep) and top.callback is None:
            if top.replaced is None:
                del held["training_step"]
            else:
                held["training_step"] = top.replaced


def _during_fit(hook: Any) -> Any:
    """A nested trainer with the same callback cannot close or contribute to the active fit."""
    @wraps(hook)
    def owned(self: TensorQuillCallback, trainer: L.Trainer, *args: Any, **kwargs: Any) -> None:
        if self._fit_trainer is None or self._fit_trainer is trainer:
            if self._copies > 1:
                index = self._deliveries.get(hook.__name__, 0)
                self._deliveries[hook.__name__] = (index + 1) % self._copies
                if index:
                    return
            hook(self, trainer, *args, **kwargs)

    return owned


class TensorQuillCallback(L.Callback):
    """Start TensorQuill when fitting starts and stop it when fitting ends.

    - **Run ID.** `MLFlowLogger` creates its run through `MlflowClient` on rank 0 only, so
      `mlflow.active_run()` is empty and the other ranks know nothing of it. The callback
      reads the run ID from the trainer's logger (`MLFlowLogger.run_id`, `WandbLogger`'s run)
      on rank 0 and passes it to `init`, which shares rank 0's run ID with every rank through
      the process group's store, so every rank writes under the tracker's run. The logger's ID
      is a tracker's: one that cannot name a file, or that the shared cleaner would change, is
      made to fit with a warning (`manifest.fit_run_id`), never refused. A `run_id=` given to the
      callback wins over the logger's and is checked as `init` checks it; with several ranks,
      rank 0's wins.
    - **Steps** use an explicit `start_step=`, then saved callback progress,
      then a verified single-optimizer checkpoint counter.
      Strategies that restore after setup (FSDP, DeepSpeed and model parallel) start
      capture after restoration, at sanity check start or, without that pass, at train start.
      Callback state preserves the session's numbering for multiple optimizers.
      Older multi-optimizer checkpoints need an explicit `start_step`.
    - **Mixed precision.** With `precision="16-mixed"`, the plugin's `GradScaler` is passed
      as `scaler=`, so steps the scaler skips are counted and marked. Lightning gives
      `on_before_backward` the loss after the scaler multiplied it; the loss recorded is
      divided by that scale again, so it is the loss, as without a scaler.
    - **Loss.** The loss Lightning back-propagates is logged as `loss_name` for each
      optimizer step, summed over gradient-accumulation microbatches (Lightning has
      already divided each by `accumulate_grad_batches`, so the sum is their mean). It
      stays a tensor on the device, with no sync. If any backward loss has more or fewer
      than one element, that optimizer's whole contribution is omitted with one warning
      per fit. `loss_name=None` turns this off. A fit
      that raises after a backward and before its optimizer step leaves that loss out; the
      next fit through the same callback starts with none. With
      several optimizers (manual optimization; Lightning allows no other), TensorQuill
      normally counts one step per lead optimizer update and adds follower losses to it.
      With a scaler, each scaler update ends a separate step.
    - **Logs and saves.** With `metrics=True`, receive finalized logs from a trainer with
      logging enabled. With `record_folder=True`, include the parent of a known checkpoint
      file on synchronous saves and fit restores.
    - **Data wait.** The host time spent in `next()` on the training `DataLoader`, which
      Lightning calls before it moves the batch to the device, is recorded as `data_wait`
      (`tensorquill.datawait`). `data_wait=False` turns it off.

    Other keyword arguments go to `tensorquill.init`, for example `routers=`, `capture=`
    or `probe=`.
    """

    def __init__(self, *, loss_name: str | None = "train/loss", record_folder: bool = False,
                 metrics: bool = False, **init_kwargs: Any) -> None:
        self._fit_trainer: L.Trainer | None = None
        self._copies = 1
        self._deliveries: dict[str, int] = {}
        self.metrics = metrics is True
        self._metrics: _Metrics | None = None
        self._loggers: Any = None
        self.record_folder = record_folder is True
        self.loss_name = loss_name
        self.init_kwargs = init_kwargs
        self.session: Session | None = None
        self._loss: Any = None
        self._loss_warned = False
        self._count_batches = False
        self._awaiting_backward = False
        self._candidate: torch.Tensor | None = None
        self._identify_loss = False
        self._backwards: int | None = 0  # None when a batch's backward ran again: the update's batches are not known.
        self._in_batch = False
        self._count_rows = False
        self._batch: dict[str, Any] | None = None  # The batch started, until its backward. Read as its step begins.
        self._observed: _ObservedStep | None = None
        self._rows_step: int | None = None  # The step the newest rows were recorded for.
        self._sanity: Any = None
        self._missing_clip: Any = None
        self._saving: tuple[Any, Any] | None = None
        self._loaded: dict[str, Any] | None = None
        self._loaded_step: int | None = None
        self._restoring = False
        self._progress: dict[str, Any] | None = None
        self._finished: dict[str, Any] = {}
        self._progress_owner: int | None = None

    # Keep the inherited callback identity when Lightning checks duplicate registrations.
    # This same object can be registered twice, but owns just one progress snapshot.
    @wraps(L.Callback.state_dict)
    def state_dict(self) -> dict[str, Any]:
        try:
            # Lightning supplies no trainer argument to state_dict. A reused callback
            # may still be on another trainer's list when that trainer saves.
            caller = sys._getframe(1)
            if caller.f_code.co_name == "_call_callbacks_state_dict":
                if id(caller.f_locals.get("trainer")) != self._progress_owner:
                    return {}
            progress = self.session.state_dict() if self.session is not None else self._finished
            return {**super().state_dict(), **progress}
        except Exception:
            warn_safely("TensorQuill could not take a checkpoint progress snapshot.")
            return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._restoring and self.session is None:
            self._progress = state_dict

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        if self._fit_trainer is not None and self._fit_trainer is not trainer:
            warn_safely("TensorQuill callback is already recording another fit. Use one callback per trainer.")
            return
        self._progress, self._finished, self._restoring = None, {}, False
        if stage == "fit":
            self._fit_trainer = trainer
            self._progress_owner = id(trainer)
            self._deliveries.clear()
            try:
                self._copies = max(1, sum(cb is self for cb in getattr(trainer, "callbacks", ())))
            except Exception:
                self._copies = 1
        # Setup precedes both restoration orders, including a fit after a tuner's temporary restore.
        self._loaded, self._loaded_step = None, 0

    @_during_fit
    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Starts capture here unless the strategy restores the checkpoint after setup (FSDP, DeepSpeed, model
        parallel: `restore_checkpoint_after_setup`). Those have yet to call `on_load_checkpoint`, so starting now
        would number a resume from zero and miss the load. Start them before sanity validation or training."""
        if self.session is not None:
            return
        strategy = getattr(trainer, "strategy", None)
        if not getattr(strategy, "restore_checkpoint_after_setup", False):
            self._start(trainer, pl_module)

    @_during_fit
    def on_sanity_check_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.session is None:
            self._start(trainer, pl_module)
        if self.session is not None and self._sanity is None:
            self._sanity = self.session.not_a_step()

    @_during_fit
    def on_sanity_check_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._end_sanity()

    def _end_sanity(self) -> None:
        if self._sanity is not None:
            marker, self._sanity = self._sanity, None
            marker.end()

    @_during_fit
    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._end_sanity()
        if self.session is None:
            self._start(trainer, pl_module)

        if self.metrics and self._metrics is None and self.session is not None and not isinstance(self.session, DisabledSession):
            try:
                loggers = trainer.loggers
                if loggers:
                    observer = _Metrics(self.session)
                    loggers.append(observer)
                    self._loggers, self._metrics = loggers, observer
            except Exception:
                warn_safely("TensorQuill could not observe Lightning logs. Training continues.")

    def _start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        kwargs = dict(self.init_kwargs)
        if kwargs.get("run_id") is None and self._progress is None and trainer.is_global_zero:
            from ..manifest import fit_run_id

            kwargs["run_id"] = fit_run_id(_logger_run_id(trainer), "logger", stacklevel=3)
        try:
            scaler = getattr(trainer.precision_plugin, "scaler", None)
        except Exception:
            warn_safely("TensorQuill could not read the Lightning scaler.")
            scaler = None
        if scaler is not None:
            kwargs.setdefault("scaler", scaler)
        if self._restoring:
            try:
                single = len(trainer.optimizers) == 1
            except Exception:
                single = self._fit_trainer is None and self._loaded is not None
            kwargs["resume_state"] = RestoredProgress(
                self._progress, checkpoint_next_step=self._loaded_step if single else None)
        else:
            kwargs.setdefault("start_step", trainer.global_step)
        self._restoring, self._progress = False, None
        kwargs.setdefault("data_wait", True)
        if self.metrics:
            kwargs.setdefault("mirror_scalars", False)
        target: Any = pl_module
        if (("routers" not in kwargs or kwargs.get("routers") == "auto")
                and environment.capture_on(kwargs.get("enabled"))):
            matched = _find_registered_module(pl_module, kwargs.get("router_readers"))
            if matched is not None:
                target = matched
                kwargs["routers"] = "auto"
        self._loss = None
        # Lightning's from_compiled returns the original module and marks its compiled methods.
        if _compiled_models.get(id(pl_module)) is pl_module:
            warn_safely("TensorQuill will not add hooks to a reused compiled model. Use a fresh model for capture.")
            kwargs["enabled"] = False
        else:
            try:
                if getattr(pl_module, "_compiler_ctx", None) is not None:
                    _compiled_models[id(pl_module)] = pl_module
            except Exception:
                warn_safely("TensorQuill cannot check the Lightning compiler context. Training continues without capture.")
                kwargs["enabled"] = False
        self.session = init(target, **kwargs)
        if isinstance(self.session, DisabledSession):
            self._loaded, self._loaded_step = None, 0
            return
        try:
            self._count_batches = (pl_module.automatic_optimization is True and len(trainer.optimizers) == 1
                                   and trainer.strategy.handles_gradient_accumulation is False
                                   and not isinstance(trainer.optimizers[0], torch.optim.LBFGS))
        except Exception:
            self._count_batches = False
        try:
            # `training_step(self, dataloader_iter)` is given an iterator, and no batch to read.
            self._count_rows = (self._count_batches and (kwargs.get("batch_plan") or {}).get("rows") is not None
                                and "dataloader_iter" not in inspect.signature(pl_module.training_step).parameters)
        except Exception:
            self._count_rows = False
        if self._count_rows:
            try:
                self._observed = _ObservedStep(self, trainer.strategy)
            except Exception:
                self._count_rows = False
                warn_safely("TensorQuill could not observe Lightning training steps. Their batches' rows are unknown.")
        try:
            self._identify_loss = (self.loss_name is not None and len(trainer.optimizers) == 1
                                   and not isinstance(trainer.optimizers[0], torch.optim.LBFGS)
                                   and type(trainer.precision_plugin) in (Precision, MixedPrecision))
        except Exception:
            self._identify_loss = False
        if kwargs.get("clip_details") is True:
            try:
                limit = trainer.gradient_clip_val
                precision = type(trainer.precision_plugin)
                unknown = (type(pl_module).configure_gradient_clipping is not L.LightningModule.configure_gradient_clipping
                           or type(pl_module).clip_gradients is not L.LightningModule.clip_gradients
                           or precision.clip_gradients not in (Precision.clip_gradients, MixedPrecision.clip_gradients)
                           or type(limit) in (float, int) and limit > 0 and precision not in (Precision, MixedPrecision))
            except Exception:
                unknown = True
            if unknown:
                self._missing_clip = self.session.before_clip(None, algorithm="custom")
        self._watch_saves(trainer)
        if self._loaded is not None:
            loaded, self._loaded, self._loaded_step = self._loaded, None, 0
            folder = None
            if self.record_folder:
                try:
                    strategy = trainer.strategy
                    if (type(strategy).load_checkpoint is L.strategies.Strategy.load_checkpoint
                            and "load_checkpoint" not in vars(strategy) and type(strategy.checkpoint_io) is TorchCheckpointIO):
                        folder = _parent(trainer.ckpt_path)
                except Exception:
                    pass
            self.session.checkpoint_manifest(loaded, event="load", folder=folder)

    @_during_fit
    def on_train_batch_start(self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int) -> None:
        if self._awaiting_backward:
            self._loss, self._backwards, self._awaiting_backward = None, 0, False
            self._identify(None)
        self._in_batch = True
        # Its rows are unknown until `training_step` is given it, as the start hooks after this one may change it.
        self._batch = {"given": batch} if self._count_rows else None
        if self._metrics is not None:
            self._metrics.start = self._metrics.session.next_step
            self._metrics.publish = False

    @_during_fit
    def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any,
                           batch: Any, batch_idx: int) -> None:
        self._in_batch = False
        self._batch = None
        logger = self._metrics
        if logger is not None and logger.start is not None:
            if logger.session.next_step == logger.start + 1:
                logger.completed = logger.start
                logger.publish = True
            else:
                logger.completed = None
            logger.start = None

    @_during_fit
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._batch = None  # A batch that cancelled its epoch has no `on_train_batch_end`.

    @_during_fit
    def on_before_zero_grad(self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any) -> None:
        rows_step, self._rows_step = self._rows_step, None
        if rows_step is not None and self.session is not None:
            try:
                if self.session.next_step == rows_step:
                    # That step never ended, as in a cancelled epoch. Its rows go with the gradients cleared here.
                    self.session.record_microbatches(None)
            except Exception:
                warn_safely("TensorQuill could not drop the rows of batches whose gradients were cleared.")
        self._backwards = 0
        self._loss = None
        self._awaiting_backward = False
        self._identify(None)

    def _identify(self, value: torch.Tensor | None) -> None:
        self._candidate = None
        if self._identify_loss and self.session is not None:
            try:
                self.session.record_training_loss(value, loss_name=self.loss_name)
            except Exception:
                warn_safely("TensorQuill could not record this backward's training loss.")

    @_during_fit
    def on_after_backward(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._awaiting_backward and self._in_batch:
            self._identify(self._candidate)
        self._awaiting_backward = False
        if self._count_batches and self._in_batch:
            if self._backwards is not None:
                self._backwards += 1
            self._in_batch = False
            if self._count_rows and self.session is not None:
                batch, self._batch = self._batch, None
                try:
                    self._rows_step = self.session.next_step
                    self.session.record_batch_rows(batch=batch)
                except Exception:
                    warn_safely("TensorQuill could not record the rows of a trained batch.")

    @_during_fit
    def on_before_backward(self, trainer: L.Trainer, pl_module: L.LightningModule, loss: Any) -> None:
        again, self._awaiting_backward = self._awaiting_backward, True
        if again or not self._in_batch:
            # The closure ran again for this batch, and the gradients may have been cleared in between.
            self._backwards = None
        if self.session is not None and self.loss_name is not None and not isinstance(self.session, DisabledSession):
            if again and self._in_batch:
                self._loss = None
                self._identify(None)
            try:
                if loss.numel() != 1:
                    self._loss = _NON_SCALAR
                    return
                if self._loss is _NON_SCALAR or self._loss is _UNREADABLE:
                    return
                loss = _unscaled(trainer, loss.detach()).reshape(())
                self._loss = loss if self._loss is None else self._loss + loss
                if self._identify_loss and self._in_batch:
                    self._candidate = loss.clone()
            except Exception:
                self._loss = _UNREADABLE

    @_during_fit
    def on_before_optimizer_step(self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any) -> None:
        try:
            if self._awaiting_backward:
                self._identify(None)
            if self.session is not None and self._count_batches:
                # None has the session count notes, and a closure that ran again may have noted its batch each time.
                self.session.record_microbatches("unknown" if self._backwards is None else self._backwards or None)
                self._backwards = 0
            if self._loss is _UNREADABLE:
                self._loss = None
            if self.session is not None and self._loss is not None and self.loss_name is not None:
                if self._loss is _NON_SCALAR:
                    if not self._loss_warned:
                        self._loss_warned = True
                        warn_safely(
                            f"TensorQuill omitted an optimizer's contribution to {self.loss_name} because a backward "
                            "loss did not have exactly one element. Only optimizers with scalar losses contribute."
                        )
                elif self.session.is_follower(optimizer):
                    self.session.log_after_step({self.loss_name: self._loss}, add=True)
                else:
                    self.session.log({self.loss_name: self._loss})
                self._loss = None
        except Exception as error:
            if self.session is not None:
                self.session.stop(error)

    @_during_fit
    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.session is not None and not isinstance(self.session, DisabledSession):
            if self._metrics is not None:
                self._metrics.publish = False
            self._outer_phase = self.session.current_phase
            self.session.set_phase("eval")

    @_during_fit
    def on_validation_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, *args: Any, **kwargs: Any) -> None:
        if self.session is not None:
            self.session.tick()

    @_during_fit
    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._metrics is not None:
            self._metrics.publish = self._sanity is None

    @_during_fit
    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.session is not None:
            self.session.set_phase(getattr(self, "_outer_phase", "train"))

    def _watch_saves(self, trainer: L.Trainer) -> None:
        """Only the synchronous writer has both the final mapping and a confirmed save."""
        try:
            strategy = trainer.strategy
            if type(strategy).save_checkpoint is not L.strategies.Strategy.save_checkpoint:
                return
            if not trainer.is_global_zero or "save_checkpoint" in vars(strategy):
                return
            original = strategy.save_checkpoint
            session = self.session

            def save(checkpoint: Any, filepath: Any, *args: Any, **kwargs: Any) -> None:
                original(checkpoint, filepath, *args, **kwargs)
                try:
                    if session is self.session and session is not None and type(strategy.checkpoint_io) is TorchCheckpointIO:
                        session.checkpoint(checkpoint, event="save", path=filepath,
                                           folder=_parent(filepath) if self.record_folder else None)
                except Exception:
                    warn_safely("TensorQuill could not record the Lightning save. Training continues.")

            strategy.save_checkpoint = save  # type: ignore[method-assign]
            self._saving = strategy, save
        except Exception:
            warn_safely("TensorQuill could not observe Lightning checkpoint saves. Training continues.")

    @_during_fit
    def on_load_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict[str, Any]) -> None:
        from ..data import load_manifest

        try:
            if getattr(getattr(trainer, "state", None), "fn", "fit") != "fit":
                return
        except Exception:
            return
        if not environment.capture_on(self.init_kwargs.get("enabled")):
            return
        self._restoring, self._progress = True, None
        try:
            self._loaded = load_manifest(checkpoint, pl_module, model_state=checkpoint.get("state_dict"),
                                         checkpoint_readers=self.init_kwargs.get("checkpoint_readers"))
        except Exception as error:  # noqa: BLE001  nothing here may stop the fit
            self._loaded = None
            warn_safely(f"TensorQuillCallback could not take the note of the checkpoint loaded ({brief_error(error)}), so the load "
                 "is not recorded")
        try:
            step = checkpoint.get("global_step")
        except Exception:
            step = None
        self._loaded_step = step if type(step) is int and 0 <= step < 2**63 else None

    @_during_fit
    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._close()

    @_during_fit
    def on_exception(self, trainer: L.Trainer, pl_module: L.LightningModule, exception: BaseException) -> None:
        self._close(exception)

    def _close(self, exception: BaseException | None = None) -> None:
        """Closes the session and lets go of a checkpoint load still pending: a checkpoint already complete or a
        restore that failed can end the fit before `on_train_start`, and the load must not reach a later fit."""
        self._end_sanity()
        self._finished = self.state_dict() if self.session is not None and exception is None else {}
        self._progress, self._restoring = None, False
        self._fit_trainer = None
        if self._metrics is not None:
            logger, self._metrics = self._metrics, None
            logger.publish = False
            try:
                for i, item in enumerate(self._loggers):
                    if item is logger:
                        del self._loggers[i]
                        break
            except Exception:
                pass
            self._loggers = None
        if self._missing_clip is not None:
            self._missing_clip.record(None)
            self._missing_clip = None
        if self._saving is not None:
            (strategy, save), self._saving = self._saving, None
            try:
                if vars(strategy).get("save_checkpoint") is save:
                    vars(strategy).pop("save_checkpoint", None)
            except Exception:
                warn_safely("TensorQuill could not release the Lightning save observer.")
        if self._observed is not None:
            observed, self._observed = self._observed, None
            try:
                observed.release()
            except Exception:
                warn_safely("TensorQuill could not release the Lightning step observer.")
        self._loss = None
        self._backwards = 0
        self._candidate, self._identify_loss = None, False
        self._in_batch = self._count_batches = self._count_rows = self._awaiting_backward = False
        self._batch = self._rows_step = None
        self._loss_warned = False
        self._loaded, self._loaded_step = None, 0
        if self.session is not None:
            session, self.session = self.session, None
            session.close(_exception=exception)


def _input_ids(batch: Any) -> dict[str, Any] | None:
    """The `input_ids` a batch gives now, kept apart from later changes to the batch and to their shape.

    Only a `dict` with the standard look-up or a `UserDict` is asked, and only for a key it holds, as a `defaultdict`
    would make a missing one. A `UserDict` subclass answers by its own look-up. If that refuses the key, what it holds
    inside is not read instead. Any other batch is not asked. Its rows are unknown, and so are those of a batch that
    raises."""
    try:
        held = vars(batch).get("data") if isinstance(batch, UserDict) else batch
        if (issubclass(type(held), dict) and type(held).__getitem__ is dict.__getitem__
                and dict.__contains__(held, "input_ids")):
            ids = batch["input_ids"]
            # The detached tensor shares the tokens and keeps its shape when a step changes the batch's own in place.
            # The batch's own stays beside it, so that what the callback holds can be told by identity.
            return {"input_ids": ids.detach() if isinstance(ids, torch.Tensor) else ids, "given": ids}
    except Exception:
        pass
    return None


def _parent(path: Any) -> Path | None:
    """Only the standard local single-file format has a known parent directory."""
    if isinstance(path, (str, Path)) and path and "://" not in str(path):
        return Path(path).parent
    return None


def _find_registered_module(root: Any, router_readers: Any = None) -> Any | None:
    """Find the unique top-level module in `root` (or `root` itself) whose class is in
    TensorQuill's router registry. A `LightningModule` is always a user subclass storing the
    model as a child (usually `pl_module.model`), so walking `named_children()` finds that
    child without descending past a matched parent (e.g. `MixtralModel` inside
    `MixtralForCausalLM`), and returns None when zero or more than one distinct registered
    model is present."""
    if _router_registry.is_registered(root, router_readers=router_readers):
        return root
    found: list[Any] = []
    seen: set[int] = {id(root)}

    def walk(module: Any) -> None:
        children = getattr(module, "named_children", None)
        if not callable(children):
            return
        for _, child in children():
            if child is None or id(child) in seen:
                continue
            seen.add(id(child))
            if _router_registry.is_registered(child, router_readers=router_readers):
                found.append(child)
                continue
            walk(child)

    walk(root)
    if len(found) > 1:
        descendants: set[int] = set()
        for candidate in found:
            mods = getattr(candidate, "modules", None)
            if callable(mods):
                for m in mods():
                    if m is not candidate:
                        descendants.add(id(m))
        found = [candidate for candidate in found if id(candidate) not in descendants]
    return found[0] if len(found) == 1 else None


def _unscaled(trainer: L.Trainer, loss: Any) -> Any:
    """The loss before the precision plugin's `GradScaler` multiplied it.

    Under `precision="16-mixed"` Lightning's `MixedPrecision.pre_backward` scales the loss and then
    calls `on_before_backward` with the scaled one. The scaler's scale changes only in its `update()`,
    after the optimizer step, so the scale this loss was multiplied by is the scaler's now. It is
    read as `scaler.scale(1.0)`, a tensor on the loss's device, so nothing is synced; a disabled
    scaler returns the 1.0 itself. The default scale is a power of two, so the division is exact.
    With no scaler (full precision, `"bf16-mixed"`, a plugin that scales inside its own backward)
    the loss is as given."""
    scaler = getattr(trainer.precision_plugin, "scaler", None)
    if scaler is None or not isinstance(loss, torch.Tensor):
        return loss
    scale = scaler.scale(torch.ones((), dtype=torch.float32, device=loss.device))
    return (loss / scale).reshape(loss.shape)


def _logger_run_id(trainer: L.Trainer) -> str | None:
    """The tracker run of the trainer's first logger that has one: MLflow or W&B.

    Never raises. It runs on rank 0 before `init` shares rank 0's run ID, so a raise here would
    leave the other ranks without it: a logger whose `run_id` or `version` raises (`MLFlowLogger`
    creates its run on first use, `WandbLogger.version` may start W&B) is passed over with one
    warning, and the next logger is read. With none left, `init` resolves the ID by its order
    (a tracker's run, the launcher's job ID or a generated one) and shares it."""
    try:
        loggers = list(trainer.loggers)
    except Exception as error:  # noqa: BLE001  nothing here may stop the fit
        warn_safely(
            f"TensorQuillCallback could not list the trainer's loggers ({brief_error(error)}), {_PASSED_OVER}",
            stacklevel=3,
        )
        return None
    for logger in loggers:
        # Read the actual class name without calling a logger metaclass.
        name = str.__str__(type.__dict__["__name__"].__get__(type(logger)))
        try:
            run_id = getattr(logger, "run_id", None)
            if run_id:
                return str(run_id)
            if name == "WandbLogger" and logger.version:
                return str(logger.version)
        except Exception as error:  # noqa: BLE001  nothing here may stop the fit
            from ..manifest import sanitize_text

            warn_safely(
                f"TensorQuillCallback could not read the run ID of the trainer's logger {sanitize_text(name)[:200]} "
                f"({brief_error(error)}), {_PASSED_OVER}",
                stacklevel=3,
            )
    return None


_PASSED_OVER = (
    "so it is passed over: the run ID is the next logger's, or else what tensorquill.init resolves (a tracker's "
    "run, the launcher's job ID or a generated one), shared with every rank. Pass run_id= to name the run."
)
