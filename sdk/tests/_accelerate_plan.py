"""Accelerate loops under a declared batch plan, each with its plain twin. Run one pair per process."""

import sys
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader

import tensorquill
from _integration_training import Model, capture, examples, optimizer

PLAN = {"microbatches": 2, "tail": "flush", "rows": 4, "updates": 3}
PACKED = (3, 1, 2, 2, 4, 1, 1, 2, 3)  # original examples packed into each of the nine rows
BY_HAND = ("packed", "counted")  # cases whose loader the session does not watch


class After(BatchSampler):
    """The index batches after the first `start`. It has no `sampler`, like Accelerate's SkipBatchSampler."""

    def __init__(self, batch_sampler, start):
        self.batch_sampler, self.start = batch_sampler, start

    def __iter__(self):
        return islice(self.batch_sampler, self.start, None)

    def __len__(self):
        return len(self.batch_sampler) - self.start


def batches():
    return DataLoader([{**row, "examples": count} for row, count in zip(examples(), PACKED)], batch_size=2)


def plan(case):
    return {**PLAN, "examples": 8} if case == "packed" else PLAN


def scaler():
    """The first update's gradients overflow float32 at this scale. The skip lowers it to 128, which fits."""
    return torch.amp.GradScaler("cpu", init_scale=2.**127, backoff_factor=2.**-120)


def units(packed, end):
    return {"rows": len(packed), "examples": int(packed.sum()), "pass_end": end}


def leaves_after(case, save):
    """The microbatch at which a loop steps and leaves its pass early. None for a whole pass."""
    return 1 if save else 2 if case == "stopped" else None


def accelerate(path, case, *, save=None, load=None):
    """One pass of an Accelerate loop, or its part before a save or after a load."""
    from accelerate import Accelerator
    from tensorquill.integrations.accelerator import load_accelerator_state, watch_accelerator

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    if case == "scaled":
        accelerator.scaler = scaler()  # before prepare, which hands it to the optimizer
    model = Model()
    model, optim, loader = accelerator.prepare(model, optimizer(model), batches())
    options = dict(batch_plan=plan(case), scaler=accelerator.scaler, **capture(path))
    if load:
        options["resume_state"] = load_accelerator_state(accelerator, str(load), record_folder=True)
        loader = accelerator.skip_first_batches(loader, 2)
    last, skipped = leaves_after(case, save), []
    with tensorquill.init(model, **options) as session:
        watch_accelerator(session, accelerator=accelerator, count_microbatches=True, record_folder=True)
        start = session.next_step
        if case == "prefetched":
            # The planted fault. Under Accelerate's loader a batch is noted when it is read ahead, not when trained.
            loader.base_dataloader = session.watch_loader(loader.base_dataloader)
        elif case not in BY_HAND:
            loader = session.watch_loader(loader)
        for index, batch in enumerate(loader):
            packed = batch.pop("examples")
            if case == "packed":
                session.data(epoch=0, batch_units=units(packed, accelerator.gradient_state.end_of_dataloader))
            with accelerator.accumulate(model):
                if index == last:
                    accelerator.sync_gradients = True
                accelerator.backward(model(**batch)["loss"])
                if accelerator.sync_gradients and accelerator.scaler is None:
                    accelerator.clip_grad_norm_(model.parameters(), 0.05)
                optim.step()
                if accelerator.sync_gradients:
                    skipped.append(accelerator.optimizer_step_was_skipped)
                optim.zero_grad()
            assert session.next_step == start + len(skipped)  # a microbatch without a sync ends no update
            if index == last:
                if save:
                    accelerator.save_state(str(save))
                break
    assert skipped == [case == "scaled", False, False][:len(skipped)]  # Accelerate's own account of the overflow


def plain_loop(path, case, *, save=None, load=None, state=None):
    """The same in plain PyTorch. It steps after every second microbatch and at the last one it trains."""
    model = Model()
    optim = optimizer(model)
    loader = batches()
    amp = scaler() if case == "scaled" else None
    options = dict(batch_plan=plan(case), scaler=amp, data_wait=True, **capture(path))
    if load:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(load / "model.safetensors"))
        optim.load_state_dict(torch.load(load / "optimizer.bin", weights_only=True))
        options["resume_state"] = tensorquill.RestoredProgress(state, folder=load, record_folder=True)
        loader = DataLoader(loader.dataset, batch_sampler=After(loader.batch_sampler, 2))
    last = leaves_after(case, save)
    with tensorquill.init(model, **options) as session:
        if case not in BY_HAND:
            loader = session.watch_loader(loader)
        for index, batch in enumerate(loader):
            packed = batch.pop("examples")
            end = index + 1 == len(loader)
            if case == "packed":
                session.data(epoch=0, batch_units=units(packed, end))
            loss = model(**batch)["loss"] / 2
            (loss if amp is None else amp.scale(loss)).backward()
            session.record_training_loss(loss, log=True)
            session.record_microbatches(index % 2 + 1)
            if index % 2 == 1 or end or index == last:
                if amp is None:
                    nn.utils.clip_grad_norm_(model.parameters(), 0.05)
                    optim.step()
                else:
                    amp.step(optim)
                    amp.update()
                optim.zero_grad()
            if index == last:
                if save:
                    session.checkpoint_files(save, event="save", record_folder=True)
                break
        return session.state_dict()


if __name__ == "__main__":
    case, actual, plain = sys.argv[1], *map(Path, sys.argv[2:])
    if case == "restored":
        # Both sides restore the folder Accelerate saved, never each other's records.
        folder = actual.parent.parent / "state"
        accelerate(actual.with_name("prefix.jsonl"), case, save=folder)
        accelerate(actual, case, load=folder)
        state = plain_loop(plain.with_name("prefix.jsonl"), case, save=folder)
        plain_loop(plain, case, load=folder, state=state)
    else:
        accelerate(actual, case)
        plain_loop(plain, case)
