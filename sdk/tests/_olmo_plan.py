"""OLMo-core fits for the batch-plan tests: batches that change after TensorQuill's callback has seen them, faults
planted around the train module, and a witness of what was trained that reads nothing TensorQuill records."""

from __future__ import annotations

import functools

import torch
from olmo_core.train.callbacks import Callback, EvaluatorCallback
from olmo_core.train.callbacks.sequence_length_scheduler import SequenceLengthSchedulerCallback
from olmo_core.train.train_module import TransformerTrainModule

from tensorquill.integrations.olmo_core import TensorQuillCallback

from _integration_training import capture


class Planted(RuntimeError):
    pass


class Witness:
    """The rows of every training forward begun, by OLMo-core's step, the step of every call of `optim_step`, and how
    many backward passes made the gradients that call was given (`held`)."""

    def __init__(self, trainer):
        self.rows, self.attempts, self.held = {}, [], []
        module, passes = trainer.train_module, []
        optim_step, zero_grads = module.optim_step, module.zero_grads

        def forward(model, args):
            if model.training and torch.is_grad_enabled():
                self.rows.setdefault(trainer.global_step, []).append(args[0].shape[0])

        def attempt():
            self.attempts.append(trainer.global_step)
            self.held.append(len(passes))
            optim_step()

        def cleared():
            passes.clear()
            zero_grads()

        module.model.register_forward_pre_hook(forward)
        next(module.model.parameters()).register_hook(lambda grad: passes.append(1))
        module.optim_step, module.zero_grads = attempt, cleared


class Cut(SequenceLengthSchedulerCallback):
    """OLMo-core's scheduler cuts the rows of steps 1, 2 and 3 to 4, 8 and 12 tokens, and the token budget becomes
    `each` rows of that length."""

    def __init__(self, each=2):
        super().__init__(min_sequence_length=4, warmup_steps=4, truncate=True, keep_multiple_of=4)
        self.each = each

    def pre_step(self, batch):
        super().pre_step(batch)
        self.trainer.train_module.rank_microbatch_size = self.each * batch["input_ids"].shape[1]


def melt():
    """OLMo-core's scheduler as it stands: at steps 1 to 4, five rows of 16 tokens become 20, 10, 10 and 5 rows, and the
    token budget changes with them."""
    return SequenceLengthSchedulerCallback(min_sequence_length=4, warmup_steps=4)


class Fail(Callback):
    """The second forward of step `at` raises, once. A guard put around `train_batch` after TensorQuill's wrapper clears
    the gradients and trains the batch again (`then="retried"`) or goes on without it (`"given-up"`), or trains it again
    on top of the failed call's gradients (`"kept"`). `"fails"` has no guard."""

    def __init__(self, at, then):
        self.at, self.then, self.forwards = at, then, 0

    def pre_train(self):
        module = self.trainer.train_module
        train_batch = module.train_batch

        def fail(model, args):
            if self.step == self.at:
                self.forwards += 1
                if self.forwards == 2:
                    raise Planted("planted")

        def guarded(batch, dry_run=False):
            try:
                train_batch(batch, dry_run=dry_run)
            except Planted:
                if self.then != "kept":
                    module.zero_grads()
                if self.then != "given-up":
                    train_batch(batch, dry_run=dry_run)

        module.model.register_forward_pre_hook(fail)
        if self.then != "fails":
            module.train_batch = guarded


class Twice(Callback):
    """A guard put around `train_batch` after TensorQuill's wrapper trains the batch of step `at` again once it
    returned, on top of the first call's gradients."""

    def __init__(self, at):
        self.at = at

    def pre_train(self):
        module = self.trainer.train_module
        train_batch = module.train_batch

        def twice(batch, dry_run=False):
            train_batch(batch, dry_run=dry_run)
            if self.step == self.at:
                train_batch(batch, dry_run=dry_run)

        module.train_batch = twice


class Own(Callback):
    """A user's own `train_batch` and `eval_batch`, each calling the one it found, put on the train module once and left
    there: `before` TensorQuill's callback starts, or `after` it has put its own there."""

    def __init__(self, when):
        self.priority = TensorQuillCallback.priority + (1 if when == "before" else -1)
        self.put = {}

    def pre_train(self):
        module = self.trainer.train_module
        if not self.put:
            self.put = {name: functools.partial(getattr(module, name)) for name in ("train_batch", "eval_batch")}
            vars(module).update(self.put)


class Phases(EvaluatorCallback):
    """An evaluator that only notes, by step, the phase of the session recording then."""

    def __init__(self):
        super().__init__(eval_interval=1)
        self.phases = {}

    def perform_eval(self, prefix="eval"):
        self.phases[self.step] = self.trainer.callbacks["tensorquill"].session.current_phase


class Bypass(Callback):
    """Takes what was put over the train module's own `train_batch` off for step `at`, and puts it back after it."""

    def __init__(self, at):
        self.at = at

    def pre_step(self, batch):
        if self.step == self.at:
            self.held = vars(self.trainer.train_module).pop("train_batch")

    def post_train_batch(self):
        if self.step == self.at:
            self.trainer.train_module.train_batch = self.held


class WholeBatch(TransformerTrainModule):
    """A train module with a `train_batch` of its own: one microbatch of the whole batch, whatever the budget says."""

    def train_batch(self, batch, dry_run=False):
        budget, self.rank_microbatch_size = self.rank_microbatch_size, batch["input_ids"].numel()
        try:
            super().train_batch(batch, dry_run=dry_run)
        finally:
            self.rank_microbatch_size = budget


def planned(trainer, path, plan, *later, **options):
    """Add TensorQuill's callback and the `later` ones, which run after it, to a built trainer. Returns its witness."""
    checkpointer = trainer.callbacks["checkpointer"]
    checkpointer.pre_train_checkpoint = checkpointer.save_async = False
    for callback in later:
        trainer.add_callback(type(callback).__name__, callback)
    trainer.add_callback("tensorquill", TensorQuillCallback(batch_plan=plan, **capture(path), **options))
    return Witness(trainer)
