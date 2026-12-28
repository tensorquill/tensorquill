"""CPU training pairs for test_integration_twins. Run one pair per process."""

import sys
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

import tensorquill


def capture(path, *, metadata=None, **more):
    return dict(run_id="twins", sink=tensorquill.JsonlSink(str(path)), capture="full", every=2,
                system=False, heartbeat_seconds=None, stack_seconds=None, quiet=True, **(metadata or {}), **more)


def run_metadata():
    url = "https://private-user:private-pass@example.org/{};private-param?X-Amz-Signature=private-sig#private-ref"
    return dict(project="language-models", name=url.format("run"), group=url.format("study"),
                tags=["baseline", url.format("tag")],
                config={"source": {"url": url.format("data"), "apiKey": "private-key", "cache": "/home/private-user"},
                        "matrix": [[0] * 256 for _ in range(256)], "seed": 2**127 + 1,
                        "model": "org/model", "eos_token_id": 1, "max_tokens": 512, "lr": 0.01, "shuffle": True})


def examples():
    return [{"input_ids": torch.arange(i, i + 4), "labels": torch.ones(4)} for i in range(12)]


def batches():
    return DataLoader(examples(), batch_size=2)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 4)
        nn.init.constant_(self.net.weight, 0.25)
        nn.init.zeros_(self.net.bias)

    def forward(self, input_ids, labels):
        return {"loss": (self.net(input_ids.float()) - labels).square().mean()}


def optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.01)


def trainer_release():
    from packaging.version import Version

    return Version(version("transformers")).release


def plain_loop(path, name, extra=None, make=optimizer, **options):
    record_batches = name == "trainer"
    trainer = trainer_release() if record_batches else None
    # Trainer 4.47.0 divides the logged loss for these batches. Scaling before backward starts in 4.48.
    unscaled = record_batches and trainer < (4, 48)
    model = Model()
    optim = make(model)
    with ExitStack() as stack, tensorquill.init(model, data_wait=True, **capture(path, **options)) as session:
        if record_batches:
            dataset = examples()[:10] if extra else examples()
            sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(42))
            loader = DataLoader(dataset, sampler=sampler, batch_size=2)
            _, shuffle, rank = tensorquill.sampler_info(loader)
            tap = tensorquill.tap_sampler(loader.batch_sampler)
            assert tap is not None
            stack.callback(tap.close)
        else:
            loader = batches()
        if name == "lightning":
            with session.not_a_step(), session.phase("eval"), torch.no_grad():
                model.eval()
                for batch in list(batches())[:2]:
                    session.data([999])
                    model(**batch)
                    session.tick()
                model.train()
        if name == "accelerate":
            with session.not_a_step():
                (model(**next(iter(batches())))["loss"] / 2).backward()
                optim.zero_grad()
        def evaluate(phase, step):
            with session.phase(phase), torch.no_grad():
                model.eval()
                value = model(**next(iter(batches())))["loss"].item()
                session.tick()
                session.log({"eval/loss": value}, step=step)
                model.train()

        if record_batches and extra:
            evaluate("baseline", 0)
        total = 0
        for index, batch in enumerate(loader):
            if record_batches:
                session.data(tap.pop_indices(), epoch=0, sampler_epoch=0, shuffle=shuffle, data_rank=rank,
                             batch_index=index, batch_ref=True, batch=batch, shift_labels=False)
            short = extra and record_batches and index == 4
            # From 4.55 the divisor is the actual number of microbatches in the last window.
            loss = model(**batch)["loss"] / (1 if unscaled or (short and trainer >= (4, 55)) else 2)
            loss.backward()
            session.record_training_loss(loss, log=name != "lightning")
            total += loss.detach()
            if extra and name == "accelerate":
                session.record_microbatches(index % 2 + 1)
            if index % 2 == 1 or short:
                if name in ("lightning", "trainer"):
                    session.record_microbatches(1 if short else 2)
                if name == "lightning":
                    session.log({"train/loss": total})
                norm = nn.utils.clip_grad_norm_(model.parameters(), 0.05)
                optim.step()
                optim.zero_grad()
                if extra and record_batches:
                    reported = total.item() / 2 if trainer < (4, 47, 1) else total.item()
                    if trainer < (5, 0):
                        reported = round(reported, 4)
                    session.log({"trainer/loss": reported, "trainer/grad_norm": norm.item(),
                                 "trainer/learning_rate": 0.01}, step=index // 2)
                    if index == 4:
                        evaluate("eval", 2)
                total = 0
                if extra and record_batches and index == 4:
                    session.checkpoint_files(extra / "checkpoint-3", event="save", record_folder=True)
                if extra and name == "accelerate":
                    session.log({"score": index}, step=index // 2)
                    if index == 1:
                        session.checkpoint_files(extra, event="save", record_folder=True)
                        session.checkpoint_files(extra, event="load", record_folder=True)
                if extra and name == "lightning" and index == 5:
                    state = torch.load(extra / "final.ckpt", weights_only=False, map_location="cpu")
                    session.checkpoint(state, path=extra / "final.ckpt", folder=extra)
                if extra and name == "lightning":
                    session.log({"trainer/score": float(index)}, step=index // 2)
        if extra and name == "lightning":
            session.log({"trainer/validation": 2.5}, step=2)


def lightning(actual, extra=None, make=optimizer, **options):
    import lightning.pytorch as L
    from tensorquill.integrations.lightning import TensorQuillCallback

    class Module(Model, L.LightningModule):
        def training_step(self, batch, batch_idx):
            if extra:
                self.log("score", float(batch_idx), on_step=True, on_epoch=False)
            return self(**batch)

        def on_train_batch_end(self, outputs, batch, batch_idx):
            if extra and batch_idx == 5:
                self.trainer.save_checkpoint(extra / "final.ckpt")

        def validation_step(self, batch, batch_idx):
            if self.trainer.sanity_checking:
                callback.session.data([999])
            if extra:
                self.log("validation", float(batch_idx), on_step=False, on_epoch=True)
            return self(**batch)

        def configure_optimizers(self):
            return make(self)

    model = Module()
    callback = TensorQuillCallback(metrics=bool(extra), record_folder=bool(extra), **capture(actual, **options))
    trainer = L.Trainer(default_root_dir=actual.parent, accelerator="cpu", devices=1, max_epochs=1,
                        callbacks=[callback], accumulate_grad_batches=2, gradient_clip_val=0.05,
                        logger=L.loggers.CSVLogger(actual.parent) if extra else False, log_every_n_steps=1,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(model, batches(), batches())


def resumed_manual_fit(actual, plain, folder):
    import lightning.pytorch as L
    from lightning.pytorch.plugins.precision import MixedPrecision
    from tensorquill.data import load_manifest
    from tensorquill.integrations.lightning import TensorQuillCallback

    class Manual(Model, L.LightningModule):
        automatic_optimization = False

        def training_step(self, batch, batch_idx):
            opt = self.optimizers()
            opt.zero_grad()
            self.manual_backward(self(**batch)["loss"])
            opt.step()

        def configure_optimizers(self):
            return optimizer(self)

    path = folder / "final.ckpt"
    callback = TensorQuillCallback(record_folder=True, **capture(actual))
    precision = MixedPrecision("16-mixed", "cpu", scaler=torch.amp.GradScaler("cpu", init_scale=16.))
    trainer = L.Trainer(default_root_dir=actual.parent, accelerator="cpu", devices=1, max_steps=1,
                        callbacks=[callback], plugins=[precision], logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(Manual(), DataLoader(examples()[:2] * 6, batch_size=2), ckpt_path=path)

    state = torch.load(path, weights_only=False, map_location="cpu")
    model = Model()
    model.load_state_dict(state["state_dict"])
    opt = optimizer(model)
    opt.load_state_dict(state["optimizer_states"][0])
    note = load_manifest(state, model, model_state=state["state_dict"])
    scaler = torch.amp.GradScaler("cpu", init_scale=16.)
    progress = tensorquill.RestoredProgress(state["callbacks"][callback.state_key],
                                            checkpoint_next_step=state["global_step"])
    with tensorquill.init(model, resume_state=progress, scaler=scaler, data_wait=True, **capture(plain)) as session:
        session.checkpoint_manifest(note, event="load", folder=folder)
        batch = next(iter(batches()))
        opt.zero_grad()
        with torch.autocast("cpu", dtype=torch.float16):
            loss = model(**batch)["loss"]
        scaler.scale(loss).backward()
        session.record_training_loss(loss)
        session.log({"train/loss": loss.detach()})
        scaler.step(opt)
        scaler.update()


def accelerate(actual, extra=None, make=optimizer, **options):
    from accelerate import Accelerator
    from tensorquill.integrations.accelerator import watch_accelerator

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    model = Model()
    model, optim, loader = accelerator.prepare(model, make(model), batches())
    with tensorquill.init(model, **capture(actual, **options)) as session:
        if extra:
            watch_accelerator(session, accelerator=accelerator, count_microbatches=True, metrics=True, record_folder=True)
        else:
            watch_accelerator(session)
        with session.not_a_step():
            accelerator.backward(model(**next(iter(batches())))["loss"])
            optim.zero_grad()
        for index, batch in enumerate(loader):
            with accelerator.accumulate(model):
                accelerator.backward(model(**batch)["loss"])
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 0.05)
                optim.step()
                optim.zero_grad()
                if extra and accelerator.sync_gradients:
                    accelerator.log({"score": index}, step=index // 2)
                    if index == 1:
                        accelerator.save_state(str(extra))
                        accelerator.load_state(str(extra))


def hugging_face(actual, extra=None, make=optimizer, **options):
    from transformers import Trainer, TrainingArguments
    from tensorquill.integrations.huggingface import TensorQuillCallback

    model = Model()
    # Three updates include the short last window, which 4.47.0 omits from its epoch budget.
    # Saving by step avoids 4.47.0 saving twice at the end of the epoch.
    args = TrainingArguments(output_dir=str(extra or actual.parent), max_steps=3, per_device_train_batch_size=2,
                             gradient_accumulation_steps=2, lr_scheduler_type="constant", max_grad_norm=0.05,
                             seed=42, data_seed=42, use_cpu=True, save_strategy="steps" if extra else "no", save_steps=3,
                             disable_tqdm=True, logging_steps=1 if extra else 500, eval_on_start=bool(extra),
                             eval_strategy="epoch" if extra else "no", report_to="none")
    callback = TensorQuillCallback(batch_refs=True, batch_stats=True, shift_labels=False,
                                   metrics=bool(extra), record_folder=bool(extra), **capture(actual, **options))
    trainer = Trainer(model=model, args=args, train_dataset=examples()[:10] if extra else examples(),
                      eval_dataset=examples()[:2] if extra else None, optimizers=(make(model), None),
                      callbacks=[callback])
    try:
        trainer.train()
    finally:
        callback.close()


def resumed_update(name, actual, plain, folder):
    """Reopen the same training state on both sides of a fresh process pair."""
    from safetensors.torch import load_file

    trainer = name == "trainer"
    step = 3 if trainer else 1
    model = Model()
    if trainer:
        from transformers import Trainer, TrainingArguments
        from tensorquill.integrations.huggingface import TensorQuillCallback

        folder = folder / "checkpoint-3"
        args = TrainingArguments(output_dir=str(folder.parent), per_device_train_batch_size=2, max_steps=4,
                                 gradient_accumulation_steps=2, lr_scheduler_type="constant", max_grad_norm=0.05,
                                 use_cpu=True, save_strategy="no", disable_tqdm=True, report_to="none")
        callback = TensorQuillCallback(record_folder=True, **capture(actual))
        fit = Trainer(model=model, args=args, train_dataset=[examples()[0]] * 12, optimizers=(optimizer(model), None),
                      callbacks=[callback])
        try:
            fit.train(resume_from_checkpoint=str(folder))
        finally:
            callback.close()
    else:
        from accelerate import Accelerator
        from tensorquill.integrations.accelerator import load_accelerator_state, watch_accelerator

        accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
        model, opt = accelerator.prepare(model, optimizer(model))
        restored = load_accelerator_state(accelerator, str(folder), record_folder=True)
        with tensorquill.init(model, resume_state=restored, **capture(actual)) as session:
            watch_accelerator(session, accelerator=accelerator, count_microbatches=True)
            for batch in list(batches())[:2]:
                with accelerator.accumulate(model):
                    accelerator.backward(model(**batch)["loss"])
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), 0.05)
                    opt.step()
                    opt.zero_grad()

    model = Model()
    model.load_state_dict(load_file(folder / "model.safetensors"))
    opt = optimizer(model)
    opt.load_state_dict(torch.load(folder / ("optimizer.pt" if trainer else "optimizer.bin"), weights_only=True))
    state = {"version": 1, "run_id": "twins", "next_step": step}
    progress = tensorquill.RestoredProgress(state, trainer_next_step=step if trainer else None,
                                            folder=folder, record_folder=True)
    with tensorquill.init(model, data_wait=True, resume_state=progress, **capture(plain)) as session:
        loader = DataLoader([examples()[0]] * 4, batch_size=2) if trainer else batches()
        unscaled = trainer and trainer_release() < (4, 48)
        for batch in list(loader)[:2]:
            loss = model(**batch)["loss"] / (1 if unscaled else 2)
            loss.backward()
            session.record_training_loss(loss, log=True)
        session.record_microbatches(2)
        nn.utils.clip_grad_norm_(model.parameters(), 0.05)
        opt.step()
        opt.zero_grad()


if __name__ == "__main__":
    name, actual, plain, *more = sys.argv[1:]
    run = {"lightning": lightning, "accelerate": accelerate, "trainer": hugging_face}[name]
    if more:
        # Both sessions receive the same framework checkpoint, never each other's capture records.
        folder = Path(more[0])
        run(Path(actual), folder)
        plain_loop(Path(plain), name, folder)
        if name == "lightning":
            resumed_manual_fit(Path(actual).with_name("again.jsonl"), Path(plain).with_name("again.jsonl"), folder)
        else:
            resumed_update(name, Path(actual).with_name("again.jsonl"), Path(plain).with_name("again.jsonl"), folder)
    else:
        plain_loop(Path(plain), name, metadata=run_metadata())
        run(Path(actual), metadata=run_metadata())
