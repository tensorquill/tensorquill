"""OLMo-core callback: `trainer.add_callback("tensorquill", TensorQuillCallback(...))` on a built trainer.

OLMo-core is imported only by this module, so the core SDK keeps no dependency on it. It was read and tested
against OLMo-core 2.6.0 (`READ_AGAINST`) on Dec 16, 2026, on the CPU of an arm64 Mac (macOS) with Python 3.12 and
PyTorch 2.11.0; not on a GPU.
"""

from __future__ import annotations

import functools
import inspect
import re
import sys
import threading
import time
from numbers import Integral
from typing import Any, Callable, ClassVar, NamedTuple, Sequence

import torch
from olmo_core.train.callbacks import Callback, EvaluatorCallback

try:
    from olmo_core.utils import cuda_sync_debug_mode
except ImportError:  # an OLMo-core without it: CUDA's sync-debug mode is left as it is
    from contextlib import nullcontext as cuda_sync_debug_mode  # type: ignore[assignment]
try:
    from olmo_core.optim import SkipStepAdamW
except ImportError:  # an OLMo-core without it: no reader is registered for it
    SkipStepAdamW = None
try:
    from olmo_core.train.checkpoint import Checkpointer
except ImportError:  # an OLMo-core without it: a save's step is the newest step ended when it is recorded
    Checkpointer = None

from ..capture import init
from ..capture_options import RestoredProgress
from ..readers.olmo_core import SkipStepAdamWReader
from ..tracker import brief_error, warn_safely

READ_AGAINST = "2.6.0"
LEFT_OUT = ("throughput/device/TPS", "throughput/device/TPS (actual avg)", "throughput/device/MFU",
            "throughput/device/MFU (actual avg)")

_METHODS = ("pre_train", "pre_epoch", "pre_step", "pre_optim_step", "post_train_batch", "on_error", "close")
_INIT_OPTIONS = frozenset(name for name in inspect.signature(init).parameters if name != "model")
_SET_BY_THE_CALLBACK = {"auto_step": ("False", "the callback ends each update itself, numbered with OLMo-core's global_step"),
         "mirror_scalars": ("False", "the callback forwards OLMo-core's metrics on the steps they belong to, and the "
                                     "mirror would record W&B's copy of them again on the step in progress")}
_TOTAL_NORM = "optim/total grad norm"
_REPORT_SECONDS = 10.0
_REDUCED_UNMARKED = (_TOTAL_NORM, "optim/step skipped", "train/CE loss", "train/PPL")


def _saved_step(trainer: Any, path: Any) -> int | None:
    """The step in a checkpoint folder's name as OLMo-core's checkpointer names it (`step<N>` in 2.6.0), or None."""
    pattern = getattr(type(getattr(trainer, "checkpointer", None)), "CHECKPOINT_DIR", None) or (
        Checkpointer.CHECKPOINT_DIR if Checkpointer is not None else None)
    if not isinstance(pattern, str) or "{step}" not in pattern:
        return None
    location = str(path)
    uri = re.match(r"(?:[a-zA-Z][a-zA-Z0-9+.-]*:)?//", location)
    if uri:
        # A signature may contain slashes or its own step-like suffix. Avoid caching signed URLs.
        location = re.split(r"[?#]", location, maxsplit=1)[0].partition("//")[2].partition("/")[2]
    name = location.rstrip("/").rsplit("/", 1)[-1]
    if uri:
        name = name.partition(";")[0]
    found = re.fullmatch(re.escape(pattern).replace(re.escape("{step}"), r"(\d+)"), name)
    return int(found.group(1)) if found else None


def _splits_its_batch(train_batch: Any) -> bool:
    """Whether `train_batch` is OLMo-core's own `TransformerTrainModule.train_batch`, whose split `_rows_of` repeats."""
    try:
        from olmo_core.train.train_module.transformer.train_module import TransformerTrainModule
    except ImportError:  # an OLMo-core without it: no split is known
        return False
    return getattr(train_batch, "__func__", None) is TransformerTrainModule.train_batch


class _SaveReport:
    def __init__(self) -> None:
        self.path: Any = None
        self.owner = threading.get_ident()
        self.done = threading.Event()
        self.recording_step: int | None = None
        self.before_first = False
        self.expired = False

    def watch(self, future: Any) -> None:
        """A queued callback runs after the trainer's report loop. An inline callback on a future
        already finished proves only the write, so wait for the report unless the write failed."""
        registering = True

        def finished(write: Any) -> None:
            if (not registering or threading.get_ident() != self.owner
                    or write.cancelled() or write.exception() is not None):
                self.done.set()

        try:
            future.add_done_callback(finished)
        except Exception:  # no usable future
            self.done.set()
        registering = False


class TensorQuillCallback(Callback):
    """Record an OLMo-core training run with TensorQuill, through the same calls a plain PyTorch loop makes.

    Add it to the trainer once it is built, `trainer.add_callback("tensorquill", TensorQuillCallback())`, not to the
    `TrainerConfig`: a callback in the config enters the config that OLMo-core saves with the run, which an
    experiment that compares configs at a resume would then refuse. `metrics=` is the callback's own; every other
    keyword argument is one of `tensorquill.init`'s (`run_id=`, `every=`, `capture=`, ...), passed on unchanged,
    and a name `init` does not take raises `TypeError`. The callback sets `auto_step=False` and
    `mirror_scalars=False` itself and refuses either given as anything else, by name, and turns system readings
    on (`system=True`) unless `system=False` is given.

    - **Start.** Capture starts in `pre_train`, after OLMo-core has loaded any checkpoint and before its dry-run
      batch, the model's first call; the next update defaults to the trainer's `global_step` plus one. The priority (100)
      is above every OLMo-core callback's (evaluators 0, the checkpointer 1, the model merger 2), so the hooks are
      on before an evaluator's `eval_on_startup` forward. A fit that fails while it loads its checkpoint, before
      `pre_train`, opens no session.
    - **Dry run.** OLMo-core's dry-run batch, a forward and backward on random token ids between `pre_train` and
      the first epoch, is the model's first call, so on a compiled model the hooks are traced in it; it is no step.
      `pre_train` opens `session.not_a_step()` after `init` and the first `pre_epoch` ends it, so nothing of the
      dry run (an `eval_on_startup` evaluation's forwards included) reaches the first record. A fit that ends before
      any epoch (an error in the dry run, or nothing left to train) ends it when the session closes. Its metrics are
      not forwarded either: each metric recorded on the training thread inside the train module's
      `train_batch(..., dry_run=True)` (OLMo-core 2.6.0's "train/masked labels (%)", or any name a train module or
      model records there) is left out on the step it was recorded on, 0 or a resumed attempt's loaded step. Every
      other value of that step is forwarded: the duration of the save before training or of the load, an
      `eval_on_startup` evaluation, another callback's values, one recorded on another thread meanwhile (an
      asynchronous save completing). OLMo-core and the other callbacks are still handed them. A value recorded on
      that step under one of those names before or after the dry run is left out with it. Each name is read from the
      call as OLMo-core's `Trainer.record_metric(name, value, reduce_type, namespace, ...)` takes it, the name first or
      `name=` and the namespace fourth or `namespace=`, whatever is in that method's place (a subclass's, another
      tool's `(*args, **kwargs)` pass-through); a value whose name is given otherwise cannot be told apart, is
      forwarded, and is said once.
    - **Steps.** One record per optimizer update (`auto_step=False`), numbered with OLMo-core's `global_step`, which
      counts from 1, with the learning rate of every parameter group as the group holds it after OLMo-core's
      scheduler set it. A step OLMo-core skips on purpose (`steps_to_skip`), which runs no batch and no update,
      has no record. Each record says how many microbatches its update covered (`microbatches`), worked out as
      OLMo-core's `split_batch` splits the batch, from its shape and `rank_microbatch_size` as they stand when
      `train_batch` is called, after every callback's `pre_step`. Only the `train_batch` of OLMo-core's own
      `TransformerTrainModule` is known to split so, and only a call that returned counts: with another `train_batch`,
      or when it is called again in the step after it returned, the record has no count.
    - **Batch plan.** With `batch_plan=`, the callback counts the optimizer updates attempted and saves the count with
      the trainer's state, for `completed_updates` at a restore. OLMo-core's `global_step` is not that count: it numbers
      a step skipped on purpose too, and the trainer's state does not say which were. After a restore past step 0 with
      no saved count (the fit that saved it had no plan, or no callback), the count is unknown: `init` is given
      `completed_updates="unknown"`, the plan's total cannot be verified, said once, and no count is saved from then on.
      Each update's microbatches and rows are still judged. Give `completed_updates=` to state the count. A known count
      is still saved after capture stops. For a plan with `rows`, each microbatch's rows are given to
      `session.record_batch_rows`: the rows the model was trained on, after any callback reshaped the batch, not the
      loader's examples.
    - **Gradients.** Each parameter's gradient norm is read in `pre_optim_step`, where OLMo-core's gradients are
      accumulated over the update's microbatches and not yet clipped. The total norm before clipping is the one
      OLMo-core computed for its clipping, read in `post_train_batch` from the trainer's metric
      "optim/total grad norm" and given to `record_grad_norm` as the device tensor it is, for any optimizer; the
      callback runs before the checkpointer, which clears the step's metrics when it saves. With no
      `max_grad_norm` OLMo-core computes no total, and the records have no `clip_grad_norm`. Under FSDP2 the
      per-parameter norms are each rank's slice and the total is the whole model's, as OLMo-core reduces it: it is
      given with `whole=True`, so each rank's record marks it the job's value (`clip_grad_norm_whole`).
    - **Skip flag.** An optimizer whose `step_skipped` is a tensor (SkipStepAdamW's, `1 - factor` on the device)
      gives it to `session.step(skipped=...)` at each update, so an update it skipped reads skipped by the optimizer
      (`step_skipped_by: "optimizer"`) and every other one applied, as OLMo-core's own "optim/step skipped" says.
      It is read at the flush, never here. An optimizer without such an attribute gives nothing. A `step_skipped`
      tensor that is not 0-d is not given: the step call is told why instead (`skip_flag_not_read`), so each update
      reads skipped by the optimizer with that reason and the evidence lists it as not checked; capture goes on.
    - **Update sizes.** With `updates=True`, the sizes of each update (`update_rms`) are read after the optimizer's step,
      before OLMo-core clears the gradients, by an optimizer step post-hook that calls `session.record_updates`.
      SkipStepAdamW is read by `readers.olmo_core.SkipStepAdamWReader`, registered for it under any `update_readers`
      given (a reader given for SkipStepAdamW wins); an update it skipped has no size. Another optimizer on OLMo-core's
      skip-step base (SkipStepLion) is named as not read.
    - **No host read.** Device values are passed on as tensors; the callback makes no `.item()`, `.cpu()` or
      `bool()` of one.
    - **Sync-debug mode.** After its first metrics collection OLMo-core sets CUDA's sync-debug mode to "warn" for
      the process. CUDA flushes use pinned transfers by default. A disabled or failed pinned transfer
      can still block, so calls that can flush (`step` and the closing calls) run inside OLMo-core's own
      `cuda_sync_debug_mode(0)`, also under `python -W error`.
    - **End.** A clean fit closes the session in `close`, which writes the end file; a fit that raises closes it in
      `on_error` with the exception, so the end file says it raised. Not so when the last asynchronous checkpoint
      write fails: OLMo-core 2.6.0 raises that error in its `post_train`, outside the handling that calls the
      callbacks' `on_error` and `close`, so neither runs, the session is closed only by TensorQuill's close at the
      interpreter's exit, and a caller that catches the error and goes on finds an end file that says the session
      closed. The save that failed is on no record, and nothing says so.
    - **Never raises.** Every method keeps its own errors from training, also under `python -W error`: an error
      before capture starts (or a method this callback needs that OLMo-core's `Callback` lacks, in a version other
      than the one read) leaves capture off with one warning; one after stops capture (`Session.stop`) with one
      warning, and the session is still closed at the end of the fit, which leaves a stop notice beside the
      records file in place of the end file. After a stop each update is still ended with `session.step`, the
      one in which the error came too, so the stopped session goes on counting its steps, as a plain loop that
      goes on calling `step()` after `stop()` does. Training goes on unchanged either way.
    - **Once per trainer.** The first TensorQuill callback in the trainer's order records; another one, or the
      same one added under a second name, records nothing, said once.
    - **Metrics.** The metrics OLMo-core hands its callbacks' `log_metrics(step, metrics)` (every
      `metrics_collect_interval` updates, at a checkpoint save and at the end; on OLMo-core's bookkeeping thread
      when it runs one) are logged with `session.log(values, step=step)`: scalar rows on the step OLMo-core names,
      never a step, the losses, evaluators' values and other callbacks' metrics alike; the dry run's are left out
      (above). A metric OLMo-core reduced across ranks before handing it over is logged with `whole=True`, so its
      row says it is the job's value: one recorded with a reduce type, and those 2.6.0 reduces before it records
      them with none (read in its source):
      the total norm (`optim/total grad norm`), the loss under a skip-step optimizer (`train/CE loss`, all-reduced
      first), the perplexity worked out from the reduced loss (`train/PPL`), the skip flag worked out from both
      (`optim/step skipped`), and the values OLMo-core's own `EvaluatorCallback.perform_eval` records for each
      evaluator (`<prefix>/<evaluator name>/...`), which its `Evaluator` base asks `compute_metrics()` to return
      reduced (`LMEvaluator`'s mean is all-reduced). Any other row is unmarked, which says nothing of where its
      value came from: a callback's own metric, the evaluation time, the learning rates, and what a subclass that
      overrides `perform_eval` records.
      `loss_name=` names the independent sum differentiated by the stock train module.
      Pass None to omit that observation. This does not affect the reduced CE and Z metrics.
      `metrics=` narrows forwarding to a list of exact names and of prefixes ending with "/" (`["train/CE loss",
      "eval/"]`); `metrics=False` forwards nothing. OLMo-core's tokens per second and MFU (`LEFT_OUT`, the
      speed monitor's names in 2.6.0) are never forwarded, so that the throughput and MFU on TensorQuill's
      records are computed from its own. A value `log` refuses (text, None, an integer past its digit limit) is
      left out alone and said once by name; NaN and the infinities are kept, as `log` keeps them, and `log` sets
      no limit on a name's length or on how many names there are. The tracker mirror is off, since it would record
      OLMo-core's W&B values again on the step in progress. Any other error turns forwarding off for the rest of
      the run with one warning; capture goes on. Tested Dec 17, 2026 on the CPU of an arm64 Mac with Python 3.12
      and PyTorch 2.11.0, and on two CPU ranks with OLMo-core's bookkeeping on its own thread.
    - **Evaluations.** Each evaluator on OLMo-core's `EvaluatorCallback` base runs its `perform_eval` (at start-up,
      every `eval_interval` updates, at the finish) inside `session.phase("eval")`, back to the phase it
      interrupted after it, also when it raises; the train module's `eval_batch` ticks the session once a batch (`session.tick()`). An
      evaluation run by another callback is not marked.
    - **Checkpoints.** Each save and load OLMo-core reports (`post_checkpoint_saved`, `post_checkpoint_loaded`) is
      recorded with `session.checkpoint_files(folder, event=..., after_step=n)`, a save on the
      step in its folder's name, also one completed on another thread; a load made before capture started is
      recorded when it starts. Pass `record_folder=True` to include the folder.
      TensorQuill reads nothing in an OLMo-core folder and claims no component of it.
      Tested Dec 17, 2026 on the CPU of an arm64 Mac with Python 3.12 and PyTorch 2.11.0, saves synchronous and
      asynchronous.
    """

    priority: ClassVar[int] = 100

    def __init__(self, *, metrics: bool | Sequence[str] = True, loss_name: str | None = "train/loss",
                 record_folder: bool = False, **init_kwargs: Any) -> None:
        if not isinstance(metrics, bool):
            metrics = [metrics] if isinstance(metrics, str) else list(metrics)
            if not all(isinstance(entry, str) and entry for entry in metrics):
                raise TypeError("metrics= takes True, False or a list of metric names and prefixes (each ending with /)")
        unknown = sorted(set(init_kwargs) - _INIT_OPTIONS)
        if unknown:
            raise TypeError(f"TensorQuillCallback takes metrics=, record_folder= and tensorquill.init's options; {', '.join(unknown)} "
                            "is none of them")
        for name, (value, why) in _SET_BY_THE_CALLBACK.items():
            if name in init_kwargs and init_kwargs[name] is not False:
                raise ValueError(f"TensorQuillCallback sets {name}={value} itself ({why}); "
                                 f"{name}={init_kwargs[name]!r} is refused")
        self.metrics = metrics
        self.record_folder = record_folder is True
        self.loss_name = loss_name
        self._loss_count = 0
        self._loss_step: int | None = None
        self._restore_forward: Callable[[], None] | None = None
        self._refused: set[str] = set()
        self.init_kwargs = init_kwargs
        self.session: Any = None
        self._loaded: list[str] = []
        self._progress: dict[str, Any] | None = None
        self._offset = 0
        self._said_checkpoint = False
        self._last_metrics: Any = None
        self._copies = 1
        self._reported: dict[tuple[int, str], int] = {}
        self._off = False
        self._started = False
        self._grads_at: int | None = None
        self._stepped_at: int | None = None
        self._dry_run: Any = None
        self._dry_run_metrics: _DryRunMetrics | None = None
        self._split: tuple[int, list[int] | None] | None = None
        self._raised_at: int | None = None
        self._undo: list[Callable[[], None]] = []
        self._reports: list[_SaveReport] = []
        self._report_lock = threading.Lock()
        self._starting: _SaveReport | None = None
        self._skipped: set[int] = set()
        self._skipped_before: int | None = None
        self._attempted: Any = None
        self._evaluated: tuple[str, ...] = ()

    def state_dict(self) -> dict[str, Any]:
        """Freeze progress when trainer state is taken, even for an asynchronous save. With a batch plan it also holds how
        many optimizer updates were attempted (`completed_updates`), where that is known: OLMo-core's own counter does
        not say it. On a skipped step, which has no record, and after capture stopped, it holds that count alone. Within
        a step it holds none: whether the optimizer will be called is not known yet."""
        try:
            if self.session is not None and not self.session.closed:
                state = {} if self._off else self.session.state_dict()
                step = self.trainer.global_step
                counted: dict[str, Any] = {}
                if self._skipped_before is not None and (step == self._stepped_at or step in self._skipped):
                    counted["completed_updates"] = (
                        step - self._skipped_before - sum(at <= step for at in self._skipped))
                if state and state["next_step"] == step + 1 + self._offset:
                    return {**state, **counted}
                return counted
        except Exception:
            warn_safely("TensorQuill could not snapshot OLMo-core progress.")
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not self._started:
            state = dict(state_dict) if isinstance(state_dict, dict) else {}
            self._attempted = state.pop("completed_updates", None)
            self._progress = state or None

    def pre_train(self) -> None:
        if self._started or self._off:
            if not self._off and self.session is not None and self.session.closed:
                self._off = True
                warn_safely("TensorQuill's OLMo-core callback has already closed. It cannot record another fit "
                            "on this trainer. Training continues without capture.")
            return
        self._started = True
        self._guarded("pre_train", self._start)

    def _start(self) -> None:
        missing = [name for name in _METHODS if not callable(getattr(Callback, name, None))]
        if missing:
            self._off = True
            warn_safely(f"TensorQuill's OLMo-core callback was read against OLMo-core {READ_AGAINST}, and the Callback class "
                 f"(running {_version()}) has no {', '.join(missing)}, so capture is off for this run; training "
                 "goes on unchanged.", stacklevel=4)
            return
        ours = [cb for cb in self.trainer.callbacks.values() if isinstance(cb, TensorQuillCallback)]
        if ours[0] is not self:
            self._off = True
            warn_safely("TensorQuill: this trainer has more than one TensorQuill callback; the first in its order "
                 "records and this one records nothing.", stacklevel=4)
            return
        self._copies = sum(cb is self for cb in ours)
        if self._copies > 1:
            warn_safely("TensorQuill: the same TensorQuill callback was added to this trainer under more than one name; "
                 "it records once.", stacklevel=4)
        kwargs = {**self.init_kwargs, "auto_step": False, "mirror_scalars": False}
        kwargs.setdefault("system", True)
        completed = self.trainer.global_step
        if self._loaded:
            restored = (type(completed) is int and completed >= 0
                        and getattr(self.trainer, "load_trainer_state", None) is not False
                        and (completed > 0 or self._progress is not None
                             or getattr(self.trainer, "load_trainer_state", None) is True))
            kwargs["resume_state"] = RestoredProgress(self._progress if restored else None,
                                                      trainer_next_step=completed + 1 if restored else None)
        else:
            kwargs.setdefault("start_step", completed + 1)
        planned, stated = kwargs.get("batch_plan") is not None, kwargs.get("completed_updates")
        if planned and stated is None:
            kwargs["completed_updates"] = self._attempted_before(completed)
        self._progress = None
        if kwargs.get("updates") and SkipStepAdamW is not None:
            kwargs["update_readers"] = {SkipStepAdamW: SkipStepAdamWReader(), **dict(kwargs.get("update_readers") or {})}
        self.session = init(self.trainer.train_module.model, **kwargs)
        if self.session.next_step is None:
            self._loaded = []
            return
        self._first_step = self.session.next_step
        self._offset = self._first_step - (completed + 1)
        if planned and not isinstance(kwargs["completed_updates"], str):  # `init` takes no text but "unknown"
            self._skipped_before = completed - int(kwargs["completed_updates"])
            self._stepped_at = completed  # the count holds here, before this fit's first step
        elif planned and stated is None:
            warn_safely(f"TensorQuill: OLMo-core restored step {completed} with no saved count of the optimizer updates "
                 "attempted before it (its own counter includes steps skipped on purpose), so a batch plan's total of "
                 "updates cannot be verified. Give completed_updates= to state the count; capture goes on.", stacklevel=4)
        if self.session.updates:
            self._undo.append(self.trainer.train_module.optim.register_step_post_hook(self._read_updates).remove)
        for folder in self._loaded:
            self._checkpoint(folder, "load")
        self._loaded = []
        for callback in self.trainer.callbacks.values():
            if isinstance(callback, EvaluatorCallback) and "perform_eval" not in vars(callback):
                self._put(callback, "perform_eval", self._evaluating(callback.perform_eval))
        module = self.trainer.train_module
        if "eval_batch" not in vars(module):
            self._put(module, "eval_batch", self._ticking(module.eval_batch))
        if self.loss_name is not None:
            self._observe_backward_inputs(module)
        self._put(module, "train_batch", self._leaving_out_the_dry_run(module.train_batch))
        self._watch_async_saves()

        self._dry_run = self.session.not_a_step()

    def _attempted_before(self, completed: int) -> int | str:
        """How many optimizer updates were attempted up to OLMo-core's step `completed`, for `init`'s
        `completed_updates`: the count saved with the checkpoint, or 0 before the first step. "unknown" when neither
        says it, or what was saved is no count: OLMo-core numbers a step it skips on purpose and calls no optimizer in
        it, and this trainer's `steps_to_skip` is not the schedule of the fits before it."""
        saved = self._attempted
        if saved is None:
            return 0 if completed == 0 else "unknown"
        if isinstance(saved, Integral) and not isinstance(saved, bool) and 0 <= saved < 2**63:
            return int(saved)
        return "unknown"

    def pre_epoch(self) -> None:
        """End the marker `pre_train` opened around OLMo-core's dry-run batch: the first epoch starts after it."""
        if self._dry_run is not None:
            dry_run, self._dry_run = self._dry_run, None
            self._guarded("pre_epoch", dry_run.end)

    def pre_step(self, batch: Any) -> None:
        """Forget the last step's split and loss. A callback that runs after this one may still change `batch` or the
        token budget, so the split is worked out when `train_batch` is called."""
        self._split = None
        if self.session is not None and not self._off and self._restore_forward is not None:
            self._discard_loss()

    def _rows_of(self, batch: Any) -> list[int] | None:
        """The rows of each microbatch OLMo-core 2.6.0's `split_batch` makes of `batch`, worked out from its shape and
        the token budget as they stand now, or None when they do not say it."""
        try:
            rows, length = batch["input_ids"].shape
            each = self.trainer.train_module.rank_microbatch_size // length
            return [min(each, rows - first) for first in range(0, rows, each)] or None
        except Exception:  # noqa: BLE001  a split not worked out is left unknown
            return None

    def _rows_at(self, step: int) -> list[int] | None:
        """The rows of each microbatch update `step` was trained on, or None when that is not known."""
        return self._split[1] if self._split is not None and self._split[0] == step else None

    def _put(self, thing: Any, name: str, wrapper: Callable[..., Any]) -> None:
        """Set `wrapper` as `thing.name` until the fit ends (`_close`). Then what `thing` itself held there is put back,
        or nothing where `name` was its class's. A wrapper put over this one since is left in place."""
        held, before = name in vars(thing), vars(thing).get(name)

        def undo() -> None:
            if vars(thing).get(name) is wrapper:
                if held:
                    setattr(thing, name, before)
                else:
                    delattr(thing, name)

        setattr(thing, name, wrapper)
        self._undo.append(undo)

    def _evaluating(self, perform: Callable[..., Any]) -> Callable[..., Any]:
        """An evaluator's `perform_eval`, run inside `session.phase("eval")`, which goes back to the phase it
        interrupted after it, also when it raises: "train", or "not_a_step" for an evaluation at start-up, which
        OLMo-core runs before its dry-run batch. What it raises goes on to OLMo-core unchanged."""

        callback = getattr(perform, "__self__", None)
        own = type(callback).perform_eval is EvaluatorCallback.perform_eval

        @functools.wraps(perform)
        def perform_eval(*args: Any, **kwargs: Any) -> Any:
            if own:
                self._evaluating_names(callback, args[0] if args else kwargs.get("prefix", "eval"))
            marked = self._marked("eval")
            try:
                return perform(*args, **kwargs)
            finally:
                if marked is not None:
                    self._guarded("perform_eval", lambda: marked.__exit__(None, None, None))

        return perform_eval

    def _evaluating_names(self, callback: Any, prefix: Any) -> None:
        """Keep the names OLMo-core's own `perform_eval` records its evaluators' values under,
        `<prefix>/<evaluator>/`, which `log_metrics` marks the job's."""
        try:
            names = tuple(f"{prefix}/{evaluator.name}/" for evaluator in callback.evaluators)
        except Exception:  # noqa: BLE001  a name not worked out is a value left unmarked
            return
        self._evaluated = tuple(dict.fromkeys(self._evaluated + names))

    def _ticking(self, evaluate: Callable[..., Any]) -> Callable[..., Any]:
        """The train module's `eval_batch`, which ticks the session before each batch (`Session.tick`, a count)."""

        @functools.wraps(evaluate)
        def eval_batch(*args: Any, **kwargs: Any) -> Any:
            if self.session is not None and not self._off:
                self._guarded("eval_batch", self.session.tick)
            return evaluate(*args, **kwargs)

        return eval_batch

    def _discard_loss(self) -> None:
        self._loss_step, self._loss_count = None, 0
        self._guarded("discarding loss", lambda: self.session.record_training_loss(None))

    def _observe_backward_inputs(self, module: Any) -> None:
        """Only the stock train_batch unpacks this second result and differentiates it."""
        try:
            from olmo_core.train.train_module.transformer.train_module import TransformerTrainModule

            if (not isinstance(module, TransformerTrainModule) or "model_forward" in vars(module)
                    or getattr(module.train_batch, "__func__", None) is not TransformerTrainModule.train_batch):
                return
            original = module.model_forward
            caller = TransformerTrainModule.train_batch.__code__
            owner = threading.get_ident()

            @functools.wraps(original)
            def forward(*args: Any, **kwargs: Any) -> Any:
                result = original(*args, **kwargs)
                if self._loss_step is not None and threading.get_ident() == owner:
                    try:
                        if sys._getframe(1).f_code is caller:
                            self.session.record_training_loss(result[1], loss_name=self.loss_name)
                            self._loss_count += 1
                    except Exception:
                        self._discard_loss()
                return result

            def restore() -> None:
                if vars(module).get("model_forward") is forward:
                    del module.model_forward

            module.model_forward = forward
            self._restore_forward = restore
        except Exception:
            warn_safely("TensorQuill could not observe the OLMo-core training loss.")

    def _has_gradients(self) -> bool:
        """Whether a parameter of the optimizer holds a gradient. Asked only after a call that raised in this step. One
        zeroed in place counts as held: telling it from a real one would read the device."""
        try:
            return any(p.grad is not None for group in self.trainer.train_module.optim.param_groups
                       for p in group["params"])
        except Exception:  # noqa: BLE001  gradients that cannot be looked at may be there
            return True

    def _leaving_out_the_dry_run(self, train_batch: Callable[..., Any]) -> Callable[..., Any]:
        """The train module's `train_batch`, which, called with `dry_run=True` (OLMo-core's dry-run batch), notes the
        metrics recorded while it runs (`_noting`). Called for a step, OLMo-core's own has its split kept once it
        returned (`_split`); a call that raised keeps none, nor does one made on top of an earlier call's gradients.
        What `train_batch` raises goes on to OLMo-core unchanged."""
        stock = _splits_its_batch(train_batch)

        @functools.wraps(train_batch)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if self.session.closed:  # the fit has ended, and a wrapper put over this one still calls it
                return train_batch(*args, **kwargs)
            dry_run = kwargs["dry_run"] if "dry_run" in kwargs else len(args) > 1 and args[1]
            done = self._noting() if dry_run and self.session is not None else None
            step, rows = self.trainer.global_step, None
            # After a call in this step that returned, or one that raised and left gradients, the update holds more than
            # this call trains, so its split is not known.
            if not dry_run and stock and not self._off and self._split is None and not (
                    self._raised_at == step and self._has_gradients()):
                rows = self._rows_of(args[0] if args else kwargs.get("batch"))
            observing = rows is not None and self._restore_forward is not None
            if observing:
                self._loss_step = step
            try:
                result = train_batch(*args, **kwargs)
            except BaseException:
                if not dry_run:
                    self._split, self._raised_at = None, step
                if self._loss_step is not None:
                    self._discard_loss()
                raise
            finally:
                if done is not None:
                    done()
            if not dry_run:
                self._split = step, rows
            return result

        return wrapped

    def _noting(self) -> Callable[[], None] | None:
        """Put a pass-through on the trainer's `record_metric` that notes the name of each metric recorded on this
        thread, and return what takes it off again and keeps the names, with the step they were recorded on, for
        `log_metrics` to leave out. Values recorded on another thread meanwhile (an asynchronous save completing)
        are not noted. A name `_recorded_name` cannot read is not noted and is said once when the dry run ends. Any
        error here turns forwarding off, said once, and never reaches OLMo-core."""
        what = "tell the metrics of OLMo-core's dry-run batch apart"
        try:
            trainer, names, unread, thread = self.trainer, set(), [0], threading.get_ident()
            recorded = trainer.record_metric
            own = vars(trainer).get("record_metric")

            def record_metric(*given: Any, **named: Any) -> Any:
                result = recorded(*given, **named)
                if threading.get_ident() == thread:
                    try:
                        name = _recorded_name(given, named)
                        if name is None:
                            unread[0] += 1
                        else:
                            names.add(name)
                    except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
                        self._forward_none(error, what)
                return result

            trainer.record_metric = record_metric
        except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
            self._forward_none(error, what)
            return None

        def done() -> None:
            try:
                if own is None:
                    vars(trainer).pop("record_metric", None)
                else:
                    trainer.record_metric = own
                self._dry_run_metrics = _DryRunMetrics(trainer.global_step, frozenset(names))
                if unread[0] and self.metrics is not False:
                    warn_safely(f"TensorQuill's OLMo-core callback could not read the name of {unread[0]} metric(s) recorded "
                         "in OLMo-core's dry-run batch (given neither first nor as name= to the trainer's "
                         "record_metric), so they are not left out of the forwarded values of step "
                         f"{trainer.global_step}; forwarding goes on.", stacklevel=4)
            except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
                self._forward_none(error, what)

        return done

    def _marked(self, phase: str) -> Any:
        """`session.phase(phase)` entered, or None while capture is off or when entering it raised, which stops
        capture."""
        if self.session is None or self._off:
            return None
        marked = self.session.phase(phase)
        try:
            marked.__enter__()
        except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
            self._stop(error)
            return None
        return marked

    def post_checkpoint_saved(self, path: Any) -> None:
        """Record the save OLMo-core made at `path`, on the step in its folder's name (`step<N>`): on the training
        thread for a synchronous save, on the thread that completed it for an asynchronous one, whose record the
        session places on that step. Never raises and never stops capture, on either thread."""
        if self.session is not None:
            self._checkpoint(path, "save")

    def post_checkpoint_loaded(self, path: Any) -> None:
        """Record the load of `path`. OLMo-core loads before `pre_train`, when no session exists yet: the load is then
        recorded once capture starts, on the first step after it."""
        if self.session is None:
            if not self._off:
                self._loaded.append(path)
            return
        self._checkpoint(path, "load")

    def _checkpoint(self, path: Any, event: str) -> None:
        """Record a save or a load of `path` with the step in its folder's name (none when the name holds none, as a
        `CHECKPOINT_DIR` without "{step}" names it): a save on that step, a load with it as `saved_after_step`. Nothing it raises reaches OLMo-core, on any thread: said once.

        OLMo-core reports a save or load to each of its callbacks in turn, on one thread; added under `n` names, this
        callback hears each report `n` times in a row there, and records the first of each `n` on that thread. Added
        once, it records every report, the same folder loaded again included. A save the callback stopped waiting for
        at the close (`_await_reports`) has been said, and its report is not handed to the session."""
        if self._copies > 1:
            key = (threading.get_ident(), event)
            heard = self._reported.get(key, 0)
            self._reported[key] = heard + 1
            if heard % self._copies:
                return
        report = None
        try:
            step = self._save_step(path) if event == "save" else _saved_step(self.trainer, path)
            if event == "save" and (self._starting is not None or self._reports):
                newest = self.session.next_step - 1 if step is None else step
                with self._report_lock:
                    # The trainer returns the same path object it reports. Another save may name the same folder.
                    report = next((item for item in self._reports if item.path is path and not item.done.is_set()
                                   and item.recording_step is None), None)
                    starting = self._starting
                    if report is None and starting is not None and starting.path is None:
                        report = starting
                        report.path = path
                    if report is not None:
                        if report.expired:
                            return
                        report.recording_step = newest
                        report.before_first = step is None and newest < self._first_step
                if (report is not None and step is None and newest >= self._first_step
                        and threading.get_ident() != report.owner):
                    step = newest
            self.session.checkpoint_files(path, event=event, after_step=step, record_folder=self.record_folder)
        except Exception as error:  # noqa: BLE001  nothing here may reach OLMo-core, on any thread
            if not self._said_checkpoint:
                self._said_checkpoint = True
                warn_safely(f"TensorQuill's OLMo-core callback could not record a checkpoint {event} ({brief_error(error)}); "
                     "capture goes on.", stacklevel=3)
        finally:
            if report is not None:
                report.done.set()

    def _save_step(self, path: Any) -> int | None:
        """The step a save of `path` is recorded after: the step in its folder's name in the session's numbering, or
        None for a name that holds none, which the session reads as its newest step."""
        step = _saved_step(self.trainer, path)
        return None if step is None else max(0, step + self._offset)

    def _read_updates(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        """After each step of the trainer's optimizer, before OLMo-core clears the gradients, read the sizes of the
        update just applied (`record_updates`), as a plain loop calls it right after `optimizer.step()`."""
        if self.session is not None:
            self._guarded("record_updates", lambda: self.session.record_updates(optimizer))

    def pre_optim_step(self) -> None:
        if self.session is None:
            return
        step = self.trainer.global_step
        if self._grads_at != step:
            if self._restore_forward is not None and (self._loss_step != step
                                                      or len(self._rows_at(step) or ()) != self._loss_count):
                self._discard_loss()
            self._grads_at = step
            if not self._off:
                self._guarded("pre_optim_step", self.session.record_grads)

    def post_train_batch(self) -> None:
        if self.session is None:
            return
        step = self.trainer.global_step
        if self._grads_at != step:  # skipped on purpose: OLMo-core called no optimizer
            self._skipped.add(step)
        elif self._stepped_at != step:
            self._loss_step = None
            self._stepped_at = step
            self._guarded("post_train_batch", lambda: self._step(step))

    def _step(self, step: int) -> None:
        """End the update `step` on the session, with its total norm and rates while capture is on. After capture
        stopped, or when reading them raises (which stops it), the update is still ended: a stopped session goes on
        counting its step ends, which keep its probe at its peers' steps on a model sharded across ranks."""
        rates = skipped = unread = None
        rows = self._rows_at(step)
        if not self._off:
            try:
                if rows is not None and (self.init_kwargs.get("batch_plan") or {}).get("rows") is not None:
                    for count in rows:
                        self.session.record_batch_rows(rows=count)
                norm = self.trainer.get_metric(_TOTAL_NORM)
                if norm is not None:
                    self.session.record_grad_norm(norm, whole=True)
                optim = self.trainer.train_module.optim
                rates = [group["lr"] for group in optim.param_groups]
                flag = getattr(optim, "step_skipped", None)
                if isinstance(flag, torch.Tensor):
                    if flag.dim() == 0:
                        skipped = flag
                    else:
                        unread = (f"the optimizer's step_skipped is a tensor of shape {tuple(flag.shape)}, not 0-d, so "
                                  "whether its update was applied is not known; it is read as skipped")
            except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
                self._stop(error)
        with cuda_sync_debug_mode(0):
            self.session.step(step=step + self._offset, lr=rates, skipped=skipped,
                              microbatches=None if rows is None else len(rows), skip_flag_not_read=unread)

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        """Forward the metrics OLMo-core hands over for `step` as scalar rows on that step (`session.log(values,
        step=step)`), those it reduced across ranks marked the job's (`whole=True`). Runs on OLMo-core's bookkeeping
        thread under a process group with a CPU backend; never raises there and never stops capture. The same
        dictionary handed again at once, as OLMo-core does to a callback added under two names, is forwarded once."""
        if self.session is None or metrics is self._last_metrics:
            return
        self._last_metrics = metrics
        try:
            reduced = getattr(self.trainer, "_metrics_reduce_type", None) or {}
            dry_run = self._dry_run_metrics
            left_out = dry_run.names if dry_run is not None and dry_run.step == step else ()
            kept = {name: value for name, value in metrics.items() if self._forwards(name) and name not in left_out}
            whole = {name: value for name, value in kept.items() if reduced.get(name) is not None
                     or name in _REDUCED_UNMARKED or name.startswith(self._evaluated)}
            own = {name: value for name, value in kept.items() if name not in whole}
            for values, mark in ((whole, True), (own, False)):
                if values:
                    self._log(max(0, step + self._offset), values, mark)
        except Exception as error:  # noqa: BLE001  nothing here may reach OLMo-core's thread
            self._forward_none(error, f"forward the metrics of step {step}")

    def _forward_none(self, error: BaseException, what: str) -> None:
        """Turn forwarding off for the rest of the run, said once; capture goes on."""
        if self.metrics is not False:
            self.metrics = False
            warn_safely(f"TensorQuill's OLMo-core callback could not {what} ({brief_error(error)}), so it forwards none from here "
                 "on; capture goes on.", stacklevel=4)

    def _log(self, step: int, values: dict[str, Any], whole: bool) -> None:
        """One `log` call for the values; when `log` refuses one of them (it refuses the whole call), one call a value,
        each refused value left out and said once by name."""
        try:
            self.session.log(values, step=step, whole=whole)
            return
        except (TypeError, ValueError):
            pass
        for name, value in values.items():
            try:
                self.session.log({name: value}, step=step, whole=whole)
            except (TypeError, ValueError) as error:
                if name not in self._refused:
                    self._refused.add(name)
                    warn_safely(f"TensorQuill: OLMo-core's metric {name[:200]!r} is not forwarded: {brief_error(error)}.",
                         stacklevel=4)

    def _forwards(self, name: str) -> bool:
        if name in LEFT_OUT or self.metrics is False:
            return False
        return self.metrics is True or any(name == entry or (entry.endswith("/") and name.startswith(entry))
                                           for entry in self.metrics)

    def on_error(self, exc: BaseException) -> None:
        self._close("on_error", lambda: self.session.__exit__(type(exc), exc, exc.__traceback__))

    def close(self) -> None:
        self._close("close", lambda: self.session.close())

    def _watch_async_saves(self) -> None:
        """A worker may report even before the save returns its path and future. Keep one
        provisional receipt during that call and publish it before registering the done callback.
        A save without a usable future or one that raises adds nothing to the wait."""
        trainer = self.trainer
        save = getattr(trainer, "save_checkpoint_async", None)
        if not callable(save):
            return

        @functools.wraps(save)
        def save_checkpoint_async(*args: Any, **kwargs: Any) -> Any:
            report = self._starting = _SaveReport()
            try:
                given = save(*args, **kwargs)
                try:
                    path, future = given
                except Exception:  # no path and future
                    return given
                with self._report_lock:
                    if report.path is not None and report.path is not path:
                        report = _SaveReport()
                    report.path = path
                    self._reports = [item for item in self._reports if not item.done.is_set()] + [report]
            finally:
                self._starting = None
            report.watch(future)
            return given

        self._put(trainer, "save_checkpoint_async", save_checkpoint_async)

    def _await_reports(self, outstanding: list[_SaveReport]) -> None:
        """Allow one bound for all reports. At expiry refuse untouched saves and distinguish calls
        still inside checkpoint_files: the session may already have taken one before the call returns.
        Neither recording nor a warning holds the lock that decides which reports can still start."""
        deadline = time.monotonic() + _REPORT_SECONDS
        for report in outstanding:
            report.done.wait(max(0.0, deadline - time.monotonic()))
        missed, recording = [], []
        before_first = 0
        with self._report_lock:
            for report in outstanding:
                if not report.done.is_set():
                    if report.before_first:
                        before_first += 1
                    elif report.recording_step is not None:
                        recording.append(report.recording_step)
                    else:
                        report.expired = True
                        missed.append(report.path)
        if missed:
            saves = self._save_names([self.session.next_step - 1 if step is None else step
                                      for step in map(self._save_step, missed)])
            verb = "it is" if len(missed) == 1 else "they are"
            warn_safely(f"TensorQuill's OLMo-core callback waited {_REPORT_SECONDS:g} s at the end of training for "
                        f"OLMo-core to report its {saves}; {verb} not on the records.", stacklevel=4)
        if recording or before_first:
            names = [self._save_names(recording, asynchronous=False)] if recording else []
            if before_first:
                # The first update may finish before the session reads the implicit step.
                count = "save" if before_first == 1 else f"{before_first} saves"
                names.append(f"{count} reported before step {self._first_step}")
            saves = " and the ".join(names)
            warn_safely(f"TensorQuill's OLMo-core callback waited {_REPORT_SECONDS:g} s at the end of training. "
                        f"Recording the {saves} was still in progress at the deadline. Check the run for the result.",
                        stacklevel=4)

    @staticmethod
    def _save_names(at: list[int], *, asynchronous: bool = True) -> str:
        steps = list(dict.fromkeys(at))
        count = f"{len(at)} " if len(at) != len(steps) else ""
        kind = "asynchronous checkpoint " if asynchronous else ""
        saves = "save" if len(at) == 1 else "saves"
        where = (f"step {steps[0]}" if len(steps) == 1 else
                 f"steps {', '.join(map(str, steps[:-1]))} and {steps[-1]}")
        return f"{count}{kind}{saves} of {where}"

    def _close(self, where: str, call: Callable[[], Any]) -> None:
        if self.session is not None:
            outstanding = [report for report in self._reports if not report.expired and not report.done.is_set()]
            if outstanding:
                self._guarded("waiting for its asynchronous saves", lambda: self._await_reports(outstanding))
            self._reports = [report for report in self._reports if report.expired and not report.done.is_set()]
            if self._restore_forward is not None:
                restore, self._restore_forward = self._restore_forward, None
                self._guarded("restoring model_forward", restore)
            while self._undo:
                self._guarded("taking its wrappers off", self._undo.pop())

            def run() -> None:
                with cuda_sync_debug_mode(0):
                    call()

            self._guarded(where, run)

    def _guarded(self, where: str, call: Callable[[], Any]) -> None:
        """Run `call`; an `Exception` it raises never reaches training. Before capture starts it leaves capture off
        with one warning; after, it stops capture (`_stop`)."""
        try:
            call()
        except Exception as error:  # noqa: BLE001  nothing here may stop the trainer
            if self.session is None:
                self._off = True
                warn_safely(f"TensorQuill's OLMo-core callback could not start capture in {where} ({brief_error(error)}; read "
                     f"against OLMo-core {READ_AGAINST}, running {_version()}), so capture is off for this run; "
                     "training goes on unchanged.", stacklevel=4)
                return
            self._stop(error)

    def _stop(self, error: BaseException) -> None:
        """Stop capture (`Session.stop`, which says so once); the session stays, to be stepped and closed."""
        self._off = True
        try:
            self.session.stop(error)
        except Exception:  # noqa: BLE001
            pass


class _DryRunMetrics(NamedTuple):
    """The names of the metrics OLMo-core's dry-run batch recorded, and the step it recorded them on."""

    step: int
    names: frozenset[str]


def _recorded_name(args: Any, kwargs: Any) -> str | None:
    """The name a call of the trainer's `record_metric` records a value under, read from the call's arguments as
    OLMo-core 2.6.0's `Trainer.record_metric(name, value, reduce_type, namespace, ...)` takes them, whatever is in
    its place (a subclass's method, another tool's `(*args, **kwargs)` pass-through): the name first or `name=`,
    the namespace fourth or `namespace=`, joined as OLMo-core joins them, `<namespace>/<name>` with one slash
    between. None when the name is not text there or the namespace is neither None nor text."""
    name = kwargs["name"] if "name" in kwargs else args[0] if args else None
    namespace = kwargs["namespace"] if "namespace" in kwargs else args[3] if len(args) > 3 else None
    if not isinstance(name, str) or not (namespace is None or isinstance(namespace, str)):
        return None
    return name if namespace is None else f"{namespace.rstrip('/')}/{name.lstrip('/')}"


def _version() -> str:
    try:
        from olmo_core.version import VERSION

        return f"OLMo-core {VERSION}"
    except Exception:  # noqa: BLE001
        return "an OLMo-core whose version could not be read"
