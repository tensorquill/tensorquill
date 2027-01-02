# Writing an integration for another framework

TensorQuill ships integrations for the Hugging Face Trainer, PyTorch Lightning, Accelerate, OLMo-core and TorchTitan. A framework it has no module for is integrated the same way they are: by making, at the framework's own moments, the public calls a plain PyTorch loop makes. Nothing in an integration is private to it. This page shows how, with a small stand-in trainer in place of a real framework, and how to prove the result. Every call it names is a row of the capability table in [README.md](README.md#what-the-training-integrations-record).

<!-- invisible-code-block: python
import os

import torch
from torch import nn

torch.manual_seed(0)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(4))

    def forward(self, x):
        for block in self.blocks:
            x = torch.relu(block(x))
        return x.pow(2).mean()


def fresh():
    torch.manual_seed(0)
    model = Model()
    return model, torch.optim.SGD(model.parameters(), lr=0.1), [torch.randn(4, 8) for _ in range(3)]


model, optimizer, loader = fresh()
os.environ.pop("TENSORQUILL_DIR", None)
-->

## The plain loop is the reference

What your integration records is what this loop records. Each comment names the moment of a trainer where the call belongs:

```python
import tensorquill

session = tensorquill.init(model, run_id="plain")  # training begins: after any restore, before the first forward
for batch in loader:
    loss = model(batch)
    optimizer.zero_grad()
    loss.backward()
    session.log({"train/loss": loss})               # after backward, before the optimizer step ends the step
    optimizer.step()                                # TensorQuill counts the step here
session.close()                                     # training ends, also when it raised
```

The moments, and the call for each:

- **Training begins**, after the framework has restored any checkpoint and before the model's first compiled call: `tensorquill.init(model, ...)`. Pass `resume_state=` with the progress the checkpoint saved (`session.state_dict()` under a key of your checkpoint), or `start_step=` when the framework gives the next step's number itself.
- **A step ends**: with the default `auto_step=True` the optimizer's own step ends it. A framework that steps an optimizer TensorQuill cannot see, or numbers its steps itself, passes `auto_step=False` and calls `session.step(step=n, lr=rates)` once per update.
- **Values of the step**: `session.log(values)` before the step ends; `session.log(values, step=n)` for a value reported later for a past step.
- **Not training**: `with session.phase("eval"):` around evaluation, and `session.not_a_step()` around a pass that must not count.
- **A checkpoint**: `session.checkpoint(state)` at a save, `session.checkpoint(state, event="load")` at a load. Nothing is recorded unless your integration calls it, and its folder only when you pass `folder=`: omit it to keep the location private, as the shipped integrations do unless their user passes `record_folder=True`.
- **Training ends**: `session.close()`, in a `finally` block, so that a training error is never covered by one of TensorQuill's.

Where the framework keeps something elsewhere than PyTorch does (a gradient in its own buffer, routers TensorQuill does not know, its own checkpoint layout), write a reader and pass it to `init` using `tensor_readers=`, `gradient_readers=`, `router_readers=`, `checkpoint_readers=`, `attention_readers=`, `update_readers=` or `dataset_readers=`. A reader holds what is particular to the library; the integration only makes the calls.

### Reused modules, expert weights and saved scores

Forward [pass selection](SHARED_PASSES.md) at setup. Call the root model once per training forward and let module hooks observe each block invocation. Checkpoint replay and diagnostic calls must stay out of those counts. Only declare a fused bypass when a separate observed module proves it. A missing projection call alone has several possible causes.

For [expert measurements](EXPERT_PARAMETERS.md), preserve explicit router and weight mappings. Verify the local expert order independently of token counts. Let the session observe the real optimizer call. A manual step alone cannot establish a before-and-after weight change. Compare the plain and integrated rows by rank, attempt, step and expert ID, including a skipped update.

For [saved evaluations](EVALUATIONS.md), keep the save event and its completion receipt separate. Parse summaries outside the training loop. Offer each score with `session.record_evaluation` outside compiled code. Only supply a mapping when you know which save the evaluator used. Test a late score after rollback against the plain loop, including the case where the step repeats and the save is unknown.

## An integration

Here `Trainer` stands for your framework: it owns the loop and calls its hooks. The integration is the `TensorQuillHooks` class. `fresh()` stands for building the model, optimizer and data again from the same seed.

```python
import tensorquill


class TensorQuillHooks:
    """Each hook makes the call a plain loop makes at the same moment of a step."""

    def __init__(self, **init_kwargs):
        self.init_kwargs, self.session = init_kwargs, None

    def train_begins(self, trainer):            # after any restore, before the first forward
        self.session = tensorquill.init(trainer.model, **self.init_kwargs)

    def before_optimizer_step(self, trainer, loss):
        try:
            self.session.log({"train/loss": self.read_loss(trainer, loss)})
        except Exception as error:              # your own code failed: stop capture, never training
            self.session.stop(error)

    def read_loss(self, trainer, loss):
        return loss

    def cannot_read(self, what):
        tensorquill.warn_safely(f"TensorQuill: {what} is not read by this integration")

    def train_ends(self, trainer):
        self.session.close()


class Trainer:
    """A stand-in for any framework's trainer: it owns the loop and calls the hooks."""

    def __init__(self, model, optimizer, loader, hooks):
        self.model, self.optimizer, self.loader, self.hooks = model, optimizer, loader, hooks

    def fit(self):
        self.hooks.train_begins(self)
        try:
            for batch in self.loader:
                loss = self.model(batch)
                self.optimizer.zero_grad()
                loss.backward()
                self.hooks.before_optimizer_step(self, loss)
                self.optimizer.step()
        finally:
            self.hooks.train_ends(self)


model, optimizer, loader = fresh()
hooks = TensorQuillHooks(run_id="integrated")
Trainer(model, optimizer, loader, hooks).fit()
hooks.cannot_read("the gradient scaler")
```

**Warn through `tensorquill.warn_safely`, never a plain `warnings.warn`.** Under `python -W error` a plain warning is raised as an exception, inside the training loop that called your hook, and stops training over something that only had to be said. `warn_safely` warns normally and, where warnings are errors, logs the message on the `tensorquill` logger instead. For the same reason a hook catches an error of its own code and hands it to `session.stop(error)`: capture stops with one warning and training goes on.

## When a hook's own code fails

If reading the loss raises, the hook stops capture and the training finishes:

```python
class Failing(TensorQuillHooks):
    def read_loss(self, trainer, loss):
        raise KeyError("loss")


model, optimizer, loader = fresh()
hooks = Failing(run_id="failing")
Trainer(model, optimizer, loader, hooks).fit()
assert hooks.session.closed  # training ran to its end; the records file reads capture_stopped
```

## Prove it

Two tests hold an integration:

- **A twin test.** Run the same model, data and seed once through your integration and once through the plain loop above, and compare the records: every step, its number and its values must be the same. `tensorquill.load_records` reads both:

```python
model, optimizer, loader = fresh()
session = tensorquill.init(model, run_id="twin")
for batch in loader:
    loss = model(batch)
    optimizer.zero_grad()
    loss.backward()
    session.log({"train/loss": loss})
    optimizer.step()
session.close()

folder = "tensorquill-out"  # where init writes when TENSORQUILL_DIR names no other folder


def steps(run_id):
    return [(r["step"], r["scalars"]["train/loss"]) for r in tensorquill.load_records(f"{folder}/{run_id}.rank0.jsonl")]

assert steps("integrated") == steps("twin")
```

- **A private-name test.** Read your integration's source and fail on any name of `tensorquill` that is not public (a name that starts with `_`, or a module or option the capability table does not list). An integration that reads a private name breaks when TensorQuill changes it.

Run both under `python -W error`, so a warning that would escape into training fails the test. PyTorch's own modules can warn too: PyTorch 2.11 warns that `torch.jit.script_method` is deprecated the first time a model compiled with its default backend is called, which stops a script under `-W error` at its first step. Let such a warning through by its message (`` -W "ignore:`torch.jit.script_method` is deprecated:DeprecationWarning" ``), never all warnings of a kind, so that one of your integration's still fails the test.
