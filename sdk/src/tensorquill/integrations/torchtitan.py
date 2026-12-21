"""Observe the standard dense TorchTitan 0.4.0 training engine."""

from dataclasses import replace

import tensorquill as tq


def build_trainer(trainer_config, *, record_folder=False, **init_kwargs):
    """Build a standard Trainer with capture starting after its startup load, before first use."""
    from torchtitan.components.checkpointer.dcp import AsyncMode, CheckpointManager
    from torchtitan.components.loss import ChunkedLossWrapper
    from torchtitan.tools import filesystem
    from torchtitan.trainer import Trainer
    from torchtitan.training_engine import TrainingEngine

    session = None
    hook = None
    optimizing = False

    bindings = []

    def bind(owner, name, wrapper):
        bindings.append((owner, name, wrapper))
        setattr(owner, name, wrapper)

    def observe_trainer():
        metrics = trainer.metrics_processor
        train_log = metrics.log
        eval_log = metrics.log_validation

        def log(step, global_avg_loss, global_max_loss, *args, **kwargs):
            result = train_log(step, global_avg_loss, global_max_loss, *args, **kwargs)
            forward(step, {"loss_metrics/global_avg_loss": global_avg_loss,
                           "loss_metrics/global_max_loss": global_max_loss})
            return result

        def log_validation(loss, step, *args, **kwargs):
            result = eval_log(loss, step, *args, **kwargs)
            forward(step, {"validation_metrics/loss": loss})
            return result

        def forward(step, values):
            session.log(values, step=step, whole=True)

        bind(metrics, "log", log)
        bind(metrics, "log_validation", log_validation)
        if trainer.config.validator is not None:
            validate = trainer.validator.validate

            def evaluating(*args, **kwargs):
                with session.phase("eval"), session.not_a_step():
                    return validate(*args, **kwargs)

            bind(trainer.validator, "validate", evaluating)

    def updated(optimizer, args, kwargs):
        if optimizing:
            session.record_updates(optimizer)

    def checkpoint(manager, event, position):
        note = {"components": {}, "contents": {"state": "unavailable", "why": "layout"}}
        if event == "load":
            note["saved_after_step"] = position
            position = trainer_config.checkpointer.load_step
        folder = None
        if record_folder:
            if position >= 0:
                folder = filesystem.join(manager.folder, f"step-{position}")
            else:
                tq.warn_safely("TensorQuill: TorchTitan did not expose the selected load folder.")
        session.checkpoint_manifest(note, event=event, folder=folder)

    class _Engine(TrainingEngine):
        def load_state_dict(self, state_dict):
            super().load_state_dict(state_dict)
            self.restored = True

        def load_checkpoint(self):
            nonlocal session, hook
            self.restored = False
            loaded = super().load_checkpoint()
            start = 1
            if loaded:
                manager = self.checkpointer
                if (not self.restored or type(manager) is not CheckpointManager or manager.exclude_from_loading
                        or not {"model", "optimizer", "lr_scheduler", "train_state", "dataloader"} <= manager.states.keys()):
                    tq.warn_safely("TensorQuill: no confirmed full restore of TorchTitan training state. Capture is off.")
                    return loaded
                start = self.num_completed_steps + 1
            session = tq.init(self.model_parts[0], auto_step=False, start_step=start, clip_norm=False,
                              mirror_scalars=False, optimizers=list(self.optim.optimizers),
                              pinned_flush=self.device.type == "cuda", **init_kwargs)
            if isinstance(session, tq.DisabledSession):
                session = None
                return loaded
            if init_kwargs.get("probe") is not None and isinstance(self.loss_fn, ChunkedLossWrapper):
                tq.warn_safely("TensorQuill: lm_head is called by chunked loss outside the decoder probe. "
                               "Output logits, log Z and the BF16/FP32 logit gap are unavailable.")
            observe_trainer()
            if session.updates:
                hook = next(iter(self.optim.optimizers)).register_step_post_hook(updated)
            if loaded:
                checkpoint(self.checkpointer, "load", start - 1)
            return loaded

        def forward_backward(self, *, microbatch_groups, **kwargs):
            result = super().forward_backward(microbatch_groups=microbatch_groups, **kwargs)
            if session is not None:
                for (batch,) in microbatch_groups:
                    slots = batch.input.numel()
                    session.data(input_tokens=slots, pad_tokens=slots - int(batch.routing_token_counts[0]),
                                 loss_tokens=int(batch.loss_token_counts))
            return result

        def optim_step(self):
            if session is None:
                return super().optim_step()
            session.record_grads()
            rates = [g["lr"] for opt in self.optim.optimizers for g in opt.param_groups]
            nonlocal optimizing
            optimizing = True
            try:
                norm = super().optim_step()
            finally:
                optimizing = False
            session.record_grad_norm(norm, whole=True)
            session.log({"train/loss": self.loss})
            session.step(step=self.num_completed_steps, lr=rates, microbatches=self.num_accumulation_steps)
            return norm

        def save_checkpoint(self, *, last_step=False):
            if session is None:
                return super().save_checkpoint(last_step=last_step)
            with session.phase("checkpoint"):
                saved = super().save_checkpoint(last_step=last_step)
            if saved is True and type(self.checkpointer) is CheckpointManager:
                if last_step and self.checkpointer.last_save_in_hf:
                    tq.warn_safely("TensorQuill: the HF export is outside native TorchTitan DCP capture.")
                elif last_step or self.checkpointer.async_mode == AsyncMode.DISABLED:
                    checkpoint(self.checkpointer, "save", self.num_completed_steps)
                else:
                    tq.warn_safely("TensorQuill: TorchTitan async save accepted, completion is unknown.")
            return saved

        def close(self):
            if session is not None:
                if hook is not None:
                    hook.remove()
                for owner, name, wrapper in bindings:
                    if getattr(owner, name) is wrapper:
                        delattr(owner, name)
                bindings.clear()
                session.close()
            super().close()

    class _Trainer(Trainer):
        engine_cls = _Engine

    trainer = _Trainer(replace(trainer_config))
    return trainer
