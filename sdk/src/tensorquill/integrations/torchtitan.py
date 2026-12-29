"""Observe the standard dense TorchTitan 0.4.0 training engine."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
import sys

import tensorquill as tq


def build_trainer(trainer_config, *, record_folder=False, **init_kwargs):
    """Build a standard Trainer with capture starting after its startup load, before first use."""
    import torchtitan
    from torchtitan.components.checkpointer.dcp import AsyncMode, CheckpointManager
    from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer
    from torchtitan.components.optim.optim import GradientClipper
    from torchtitan.components.optim.optimizer import AdamW
    from torchtitan.models.llama3.model import Llama3Model
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.tools import filesystem
    from torchtitan.trainer import Trainer
    from torchtitan.training_engine import TrainingEngine

    session = None
    hook = None
    optimizing = False
    started = closed = False
    bindings = []
    warned = set()

    def unsupported(engine):
        config = engine.config
        if torchtitan.__version__ != "0.4.0":
            return "the engine lifecycle was verified only against TorchTitan 0.4.0"
        allowed = {"run_id", "project", "name", "group", "tags", "config", "provenance", "role", "every", "sink", "layers",
                   "grads", "weights", "updates", "system", "probe", "probe_every", "endpoint", "heartbeat_seconds",
                   "stack_seconds", "compress", "min_free_bytes", "enabled", "quiet", "batch_plan"}
        if extra := init_kwargs.keys() - allowed:
            return f"unsupported option {min(extra)} for engine-owned capture"
        if type(engine.model_config) is not Llama3Model.Config or engine.has_quantization:
            return "only dense Llama 3 without quantization has verified training boundaries"
        for name in ("tensor", "pipeline", "context", "expert"):
            if getattr(config.parallelism, f"{name}_parallel_degree") != 1:
                return f"{name} parallelism changes the single-part training boundary"
        if len(engine.model_parts) != 1:
            return "capture requires one model part per rank"
        if config.parallelism.data_parallel_replicate_degree != 1:
            return "replication changes the verified FSDP2 reduction path"
        if config.parallelism.data_parallel_shard_degree == 1 or (
            engine.device.type != "cpu" and not engine.parallelism_context.dp_shard_enabled
        ):
            return "the accelerator path requires FSDP2 sharding"
        if config.training.dtype != "float32" or config.training.mixed_precision_param != "bfloat16":
            return "only BF16 mixed precision with FP32 master weights is verified"
        if config.training.mixed_precision_reduce != "float32":
            return "only FP32 reductions are verified"
        if type(engine.optim.lr_schedulers) is not LRSchedulersContainer:
            return "a custom scheduler can change the observed learning rate"
        if not config.training.disable_cuda_graphs or config.optim.enable_cuda_graph:
            return "CUDA graphs can replay work outside the observed eager boundaries"
        if config.sdc_replayer is not None or config.training.enable_cpu_offload:
            return "SDC replay or CPU offload changes when training evidence is available"
        if len(engine.optim.optimizers) != 1 or type(next(iter(engine.optim.optimizers))) is not AdamW:
            return "only one standard AdamW supplies the supported update and learning rate"
        if type(engine.optim.gradient_clipper) is not GradientClipper:
            return "a custom clipper cannot certify the global pre-clip norm"

    def warn_once(source, message):
        if source not in warned:
            warned.add(source)
            tq.warn_safely(f"TensorQuill: TorchTitan {message}")

    def observe(source, call, *args, critical=False, **kwargs):
        try:
            return call(*args, **kwargs)
        except Exception as error:
            if source not in warned:
                detail = type(error).__name__
                if source == "startup" and type(error) in (TypeError, ValueError) and all(
                    type(arg) is str for arg in error.args
                ):
                    detail = tq.brief_error(error)
                warn_once(source, f"{source} failed ({detail}).")
            if critical:
                observe("stop", session.stop, RuntimeError(f"TorchTitan {source} observation failed"))

    @contextmanager
    def pause(phase):
        stack = ExitStack()

        previous = observe(phase, getattr, session, "current_phase")
        observe(phase, lambda: stack.enter_context(session.phase(phase)))
        if phase == "eval":
            observe("validation marker", lambda: stack.enter_context(session.not_a_step()))
        try:
            yield
        finally:
            observe(phase, stack.close)
            # A heartbeat notification can fail after the phase changed but before context entry.
            if previous is not None and observe(phase, getattr, session, "current_phase") != previous:
                observe(phase, session.set_phase, previous)

    def bind(owner, name, wrapper):
        bindings.append((owner, name, wrapper))
        setattr(owner, name, wrapper)

    def unbind(owner, name, wrapper):
        if getattr(owner, name) is wrapper:
            delattr(owner, name)

    def observe_trainer():
        metrics = trainer.metrics_processor
        train_log = metrics.log
        eval_log = metrics.log_validation

        def log(step, global_avg_loss, global_max_loss, *args, **kwargs):
            result = train_log(step, global_avg_loss, global_max_loss, *args, **kwargs)
            observe("metrics", forward, step, {"loss_metrics/global_avg_loss": global_avg_loss,
                           "loss_metrics/global_max_loss": global_max_loss})
            return result

        def log_validation(loss, step, *args, **kwargs):
            result = eval_log(loss, step, *args, **kwargs)
            observe("validation metrics", forward, step, {"validation_metrics/loss": loss})
            return result

        def forward(step, values):
            if not closed:
                session.log(values, step=step, whole=True)

        bind(metrics, "log", log)
        bind(metrics, "log_validation", log_validation)
        if trainer.config.validator is not None:
            validate = trainer.validator.validate

            def evaluating(*args, **kwargs):
                if closed:
                    return validate(*args, **kwargs)
                with pause("eval"):
                    return validate(*args, **kwargs)

            bind(trainer.validator, "validate", evaluating)

    def updated(optimizer, args, kwargs):
        if optimizing:
            observe("updates", session.record_updates, optimizer)

    def host_count(batch, field):
        value = getattr(batch, field)
        if value.device.type != "cpu":
            raise ValueError("expected a host count")
        return int(value[0] if field == "routing_token_counts" else value)

    def data(batch):
        slots = batch.input.numel()
        real = observe("routing token counts", host_count, batch, "routing_token_counts")
        targets = observe("loss token counts", host_count, batch, "loss_token_counts")
        if real is None and targets == 0:
            # Without a padding count this could be all padding, not an empty training mask.
            targets = None
        # A folded batch is one line of tokens. Its rows, examples and pass end are not observed, so none are given.
        session.data(input_tokens=slots, pad_tokens=None if real is None else slots - real, loss_tokens=targets)

    def folder_for(manager, selector):
        if type(selector) is int and selector >= 0:
            return filesystem.join(manager.folder, f"step-{selector}")
        raise ValueError("TorchTitan did not expose the selected load folder")

    def checkpoint(manager, event, position, selector=None):
        note = {"components": {}, "contents": {"state": "unavailable", "why": "layout"}}
        if event == "load":
            note["saved_after_step"] = position
        else:
            selector = position
        folder = observe("checkpoint folder", folder_for, manager, selector) if record_folder is True else None
        session.checkpoint_manifest(note, event=event, folder=folder)

    def end_step(step, applied, groups):
        try:
            session.step(step=step, lr=applied, microbatches=groups)
        except Exception:
            session.stop(RuntimeError("TorchTitan step observation failed"))
            # Stopped ranks still count ends for sharded probes. Never replay an advanced boundary.
            if session.next_step == step:
                session.record_step(step=step)

    def rates(optimizers):
        values = [g["lr"] for opt in optimizers for g in opt.param_groups]
        if any(type(rate) not in (float, int) for rate in values):
            raise ValueError("expected host learning rates")
        return values

    class _Engine(TrainingEngine):
        pending = False
        ready = False

        def load_state_dict(self, state_dict):
            super().load_state_dict(state_dict)
            self.restored = True

        def load_checkpoint(self):
            nonlocal started
            first = not started and not closed
            started = True
            self.restored = False
            selector = getattr(self.config.checkpointer, "load_step", None)
            loaded = super().load_checkpoint()
            if first:
                observe("startup", self._start_capture, loaded, selector)
            elif session is not None and not closed:
                observe("stop", session.stop, RuntimeError("TorchTitan reloaded an active model"))
            return loaded

        def _start_capture(self, loaded, selector):
            nonlocal session, hook
            if init_kwargs.get("enabled") is False:
                tq.init(self.model_parts[0], enabled=False, run_id=init_kwargs.get("run_id"))
                return
            if reason := unsupported(self):
                tq.warn_safely(f"TensorQuill: {reason}. TorchTitan capture is off.")
                return
            start = 1
            if loaded is not False:
                manager = self.checkpointer
                if (loaded is not True or not self.restored or type(manager) is not CheckpointManager
                        or manager.exclude_from_loading
                        or manager.states.get("train_state") is not self
                        or manager.states.get("dataloader") is not trainer.dataloader
                        or manager.states.get("optimizer") is not self.optim.optimizers
                        or manager.states.get("lr_scheduler") is not self.optim.lr_schedulers
                        or getattr(manager.states.get("model"), "model", None) is not self.model_parts):
                    tq.warn_safely("TensorQuill: no confirmed full restore of TorchTitan training state. Capture is off.")
                    return
                completed = self.num_completed_steps
                if type(completed) is not int or not 0 <= completed < 2**63 - 1:
                    tq.warn_safely("TensorQuill: invalid restored num_completed_steps. TorchTitan capture is off.")
                    return
                start = completed + 1
            if init_kwargs.get("batch_plan") is not None:
                # The engine numbers its first update 1, so the updates done before a step are its number less one.
                init_kwargs["completed_updates"] = start - 1
            session = tq.init(self.model_parts[0], auto_step=False, start_step=start, clip_norm=False,
                              mirror_scalars=False, optimizers=list(self.optim.optimizers),
                              pinned_flush=self.device.type == "cuda", **init_kwargs)
            if isinstance(session, tq.DisabledSession):
                session = None
                return
            if init_kwargs.get("probe") is not None and isinstance(self.loss_fn, ChunkedLossWrapper):
                tq.warn_safely("TensorQuill: the decoder returns hidden states. "
                               "lm_head is called by chunked loss outside the decoder probe. "
                               "Output logits, log Z and the BF16/FP32 logit gap are unavailable.")
            if loaded:
                observe("load", checkpoint, self.checkpointer, "load", start - 1, selector)
            observe("trainer observers", observe_trainer)
            if session.updates:
                optimizer = next(iter(self.optim.optimizers))
                hook = observe("update hook", optimizer.register_step_post_hook, updated)

        def forward_backward(self, *, microbatch_groups, **kwargs):
            nonlocal started
            if not started:
                started = True
                tq.warn_safely("TensorQuill: TorchTitan forward before startup load. Cannot attach after first use.")
            if session is not None and self.pending:
                observe("stop", session.stop, RuntimeError("TorchTitan repeated an unfinished training group"))
            self.pending, self.ready = True, False
            result = super().forward_backward(microbatch_groups=microbatch_groups, **kwargs)
            self.ready = True
            if session is not None and not closed:
                for group in microbatch_groups:
                    observe("token counts", data, group[0], critical=True)
            return result

        def optim_step(self):
            nonlocal optimizing
            if session is None or closed:
                return super().optim_step()
            if not self.ready:
                observe("stop", session.stop, RuntimeError("TorchTitan optimization has no matching backward"))
            self.ready = False
            observe("gradients", session.record_grads, critical=True)
            applied = observe("learning rate", rates, self.optim.optimizers)
            optimizing = True
            try:
                norm = super().optim_step()
            finally:
                optimizing = False
            self.pending = False
            expected = observe("next step", getattr, session, "next_step")
            if type(self.num_completed_steps) is not int or self.num_completed_steps != expected:
                observe("stop", session.stop, RuntimeError("TorchTitan did not advance exactly one step"))
            observe("pre-clip norm", session.record_grad_norm, norm, whole=True)
            observe("backward loss", session.log, {"train/loss": self.loss})
            observe("step", end_step, self.num_completed_steps, applied, self.num_accumulation_steps, critical=True)
            return norm

        def save_checkpoint(self, *, last_step=False):
            if session is None or closed:
                return super().save_checkpoint(last_step=last_step)
            with pause("checkpoint"):
                saved = super().save_checkpoint(last_step=last_step)
            if saved is True and type(self.checkpointer) is CheckpointManager:
                if last_step and self.checkpointer.last_save_in_hf:
                    warn_once("HF export", "HF export is outside native DCP capture.")
                elif last_step or self.checkpointer.async_mode == AsyncMode.DISABLED:
                    observe("save", checkpoint, self.checkpointer, "save", self.num_completed_steps)
                else:
                    warn_once("async save", "async save accepted, completion is unknown.")
            return saved

        def close(self):
            nonlocal closed
            if closed:
                return
            closed = True
            if session is not None:
                if hook is not None:
                    observe("optimizer cleanup", hook.remove)
                for owner, name, wrapper in bindings:
                    observe("observer cleanup", unbind, owner, name, wrapper)
                bindings.clear()
                observe("close", session.__exit__, *sys.exc_info())
            super().close()

    class _Trainer(Trainer):
        engine_cls = _Engine

    trainer = _Trainer(replace(trainer_config))
    return trainer
