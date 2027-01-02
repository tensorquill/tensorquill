"""Opt in after creating the trainer. Loading this module does not import Unsloth."""

from contextlib import contextmanager

from .. import environment
from ..capture_phases import from_signal_handler
from ..readers import unsloth
from ..tracker import warn_safely


_owners = {}


@contextmanager
def monitor(trainer, **options):
    """Attach the Trainer callback for the duration of the user's existing training call.

    Pass TensorQuillCallback options. The yielded dictionary describes the attachment and
    observed stack. An attachment does not establish optimized operation dispatch.
    """
    status = {"attached": False}
    callback = None
    owner = object()
    try:
        try:
            callback = _prepare(trainer, options, owner, status)
            if callback is not None:
                trainer.add_callback(callback)
                status["attached"] = True
        except Exception as error:
            if from_signal_handler(error):
                raise
            if callback is not None:
                _detach(trainer, callback)
                callback = None
            status["reason"] = "attachment_failed"
            warn_safely("TensorQuill could not attach to the trainer. Training continues.")
        yield status
    finally:
        try:
            if callback is not None:
                _detach(trainer, callback)
        finally:
            if _owners.get(id(trainer)) is owner:
                del _owners[id(trainer)]


def _cleanup(action, warning):
    """Retry interrupted, idempotent cleanup once before propagating the job interruption."""
    try:
        action()
    except BaseException as error:
        if isinstance(error, Exception) and not from_signal_handler(error):
            warn_safely(warning)
            return
        try:
            action()
        except Exception as retry:
            if from_signal_handler(retry):
                raise
            warn_safely(warning)
        raise


def _detach(trainer, callback):
    def remove():
        callbacks = trainer.callback_handler.callbacks
        for index, registered in enumerate(callbacks):
            if registered is callback:
                del callbacks[index]
                break

    try:
        _cleanup(callback.close, "TensorQuill could not close capture.")
    finally:
        _cleanup(remove, "TensorQuill could not remove its callback.")


def _prepare(trainer, options, owner, status):
    if not environment.capture_on(options.get("enabled")):
        status["reason"] = "disabled"
        return None
    status.update(unsloth.observations(trainer))
    if status["trainer"] == "unsupported":
        status["reason"] = "unsupported_trainer"
        warn_safely("TensorQuill needs a TRL SFTTrainer for Unsloth monitoring.")
        return None
    if status["save_configured"] == "asynchronous":
        status["reason"] = "async_checkpoint"
        warn_safely("TensorQuill did not attach because a checkpoint reader can change asynchronous saves.")
        return None
    from .huggingface import TensorQuillCallback

    if (_owners.setdefault(id(trainer), owner) is not owner
            or any(isinstance(cb, TensorQuillCallback) for cb in trainer.callback_handler.callbacks)):
        status["reason"] = "already_attached"
        warn_safely("TensorQuill is already attached to this trainer.")
        return None
    if status["import_order"] == "conflict":
        warn_safely("Unsloth reported a late import. Restart and import unsloth before TRL, Transformers and PEFT.")

    class SFTCallback(TensorQuillCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            try:
                status["save_observed"] = "unknown"
                declared = options.get("diagnostics", {})
                if isinstance(declared, dict):
                    facts = dict(declared)
                    budget = getattr(state, "max_steps", None)
                    if type(budget) is int and 0 < budget < 2**53:
                        facts.setdefault("budget", budget)
                    self.init_kwargs["diagnostics"] = facts
                super().on_train_begin(args, state, control, **kwargs)
            except Exception as error:
                if from_signal_handler(error):
                    raise
                _cleanup(self.close, "TensorQuill could not close capture.")
                warn_safely("TensorQuill could not start SFT capture. Training continues.")

        _batch_reader = staticmethod(unsloth.training_batch)

        def _save_dispatch(self, writer, trainer):
            from transformers import Trainer

            wrapper = writer.f_back
            if (writer.f_code is not Trainer._save_checkpoint.__code__ or wrapper is None
                    or wrapper.f_code is not type(trainer)._save_checkpoint.__code__
                    or wrapper.f_locals.get("self") is not trainer):
                return None
            caller = wrapper.f_back
            if caller is not None and caller.f_code is Trainer._maybe_log_save_evaluate.__code__:
                return caller
            return None

        def _confirmed_save(self):
            status["save_observed"] = "synchronous"
            if self.session.next_step > 0:
                self.session.log({"unsloth/save_synchronous": 1}, step=self.session.next_step - 1)

    config = dict(options.get("config") or {})
    config.setdefault("tensorquill_unsloth", {k: v for k, v in status.items() if k != "attached"})
    options["config"] = config
    return SFTCallback(**{"batch_stats": True, "batch_plan": {}, "shift_labels": True,
                          "metrics": True, "clip_details": True, **options})
