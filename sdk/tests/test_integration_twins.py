"""The same CPU training through each integration and through public calls in a plain PyTorch loop."""

import json
import math
import random
from contextlib import closing
from importlib.util import find_spec

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

import tensorquill


@pytest.fixture
def twin_paths(tmp_path):
    """Keep two writers for one run separate and undo the trainers' process-wide seeding."""
    python_state = random.getstate()
    if find_spec("numpy") is not None:
        import numpy as np
        numpy_state = np.random.get_state()
    else:
        numpy_state = None
    with torch.random.fork_rng(devices=[]):
        try:
            yield tmp_path / "integration" / "twins.rank0.jsonl", tmp_path / "plain" / "twins.rank0.jsonl"
        finally:
            random.setstate(python_state)
            if numpy_state is not None:
                np.random.set_state(numpy_state)


def capture(path):
    return dict(run_id="twins", sink=tensorquill.JsonlSink(str(path)), capture="full", every=2,
                system=False, heartbeat_seconds=None, stack_seconds=None, quiet=True)


def comparable_records(path):
    """Keep the order and every field, normalizing only clock readings after validating them."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows
    attempt = rows[0]["attempt"]
    assert type(attempt) is int and attempt > 0
    for row in rows:
        # attempt is the session start in Unix milliseconds. ts is the wall time of this record.
        assert type(row["attempt"]) is int and row["attempt"] == attempt
        assert type(row["ts"]) is float and math.isfinite(row["ts"]) and row["ts"] > 0
        row["attempt"] = row["ts"] = None
        # Loader fetch duration and elapsed training time vary with host scheduling.
        for key in ("data_wait", "step_time"):
            if key in row:
                assert type(row[key]) is float and math.isfinite(row[key]) and row[key] >= 0
                row[key] = None
    return rows


def assert_same_records(actual, plain):
    rows = comparable_records(actual)
    expected = comparable_records(plain)
    assert len(rows) == len(expected)
    for index, (record, reference) in enumerate(zip(rows, expected)):
        # Comparing dicts directly would accept true in place of 1, even inside a batch reference.
        assert json.dumps(record, sort_keys=True) == json.dumps(reference, sort_keys=True), f"record {index}"
    return rows


def assert_same_training(actual, plain):
    rows = assert_same_records(actual, plain)
    assert [row["step"] for row in rows] == [0, 1, 2]
    for row in rows:
        assert row.get("seq") is None and row["layers"] and row["grad_norms"]
        assert row["clip_grad_norm"] > 0.05 and row["scalars"]["train/loss"] > 0
        assert row["lr"] == [0.01] and "data_wait" in row
        assert ("step_time" in row) == (row["step"] > 0)
    return rows


def batches():
    return DataLoader(torch.arange(48, dtype=torch.float32).reshape(12, 4) / 10, batch_size=2)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 1)
        nn.init.constant_(self.net.weight, 0.25)
        nn.init.zeros_(self.net.bias)

    def forward(self, x):
        return self.net(x).square().mean()


def optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.01)


def plain_loop(model, path):
    optim = optimizer(model)
    with tensorquill.init(model, data_wait=True, **capture(path)) as session:
        total = 0
        for index, batch in enumerate(batches(), 1):
            loss = model(batch) / 2
            loss.backward()
            total += loss.detach()
            if index % 2 == 0:
                session.log({"train/loss": total})
                nn.utils.clip_grad_norm_(model.parameters(), 0.05)
                optim.step()
                optim.zero_grad()
                total = 0


def test_lightning_records_match_the_plain_loop(tmp_path, twin_paths):
    actual, plain = twin_paths
    if find_spec("lightning") is None:
        pytest.skip("Lightning is not installed")
    import lightning.pytorch as L
    from tensorquill.integrations.lightning import TensorQuillCallback

    class Module(Model, L.LightningModule):
        def training_step(self, batch, batch_idx):
            return self(batch)

        def configure_optimizers(self):
            return optimizer(self)

    model = Module()
    callback = TensorQuillCallback(**capture(actual))
    trainer = L.Trainer(default_root_dir=tmp_path, accelerator="cpu", devices=1, max_epochs=1,
                        callbacks=[callback], accumulate_grad_batches=2, gradient_clip_val=0.05,
                        logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(model, batches())
    plain_loop(Model(), plain)
    assert_same_training(actual, plain)


def test_accelerate_records_match_the_plain_loop(twin_paths):
    actual, plain = twin_paths
    if find_spec("accelerate") is None:
        pytest.skip("Accelerate is not installed")
    from accelerate import Accelerator
    from tensorquill.integrations.accelerator import watch_accelerator

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    model = Model()
    model, optim, loader = accelerator.prepare(model, optimizer(model), batches())
    with tensorquill.init(model, **capture(actual)) as session:
        watch_accelerator(session)
        for batch in loader:
            with accelerator.accumulate(model):
                accelerator.backward(model(batch))
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 0.05)
                optim.step()
                optim.zero_grad()
    plain_loop(Model(), plain)
    assert_same_training(actual, plain)


def test_hugging_face_trainer_records_match_the_plain_loop(tmp_path, twin_paths):
    actual, plain = twin_paths
    if find_spec("transformers") is None or find_spec("accelerate") is None:
        pytest.skip("Trainer needs Transformers and Accelerate")
    from transformers import Trainer, TrainingArguments
    from tensorquill.integrations.huggingface import TensorQuillCallback

    class Regression(Model):
        def forward(self, input_ids, labels):
            return {"loss": (self.net(input_ids.float()) - labels).square().mean()}

    dataset = [{"input_ids": torch.arange(i, i + 4), "labels": torch.ones(4)} for i in range(12)]
    model = Regression()
    args = TrainingArguments(output_dir=str(tmp_path), num_train_epochs=1, per_device_train_batch_size=2,
                             gradient_accumulation_steps=2, lr_scheduler_type="constant", max_grad_norm=0.05,
                             seed=42, data_seed=42, use_cpu=True, save_strategy="no", disable_tqdm=True,
                             report_to="none")
    callback = TensorQuillCallback(batch_refs=True, batch_stats=True, shift_labels=False,
                                   **capture(actual))
    trainer = Trainer(model=model, args=args, train_dataset=dataset, optimizers=(optimizer(model), None),
                      callbacks=[callback])
    try:
        trainer.train()
    finally:
        callback.close()

    sampler = torch.utils.data.RandomSampler(dataset, generator=torch.Generator().manual_seed(42))
    loader = DataLoader(dataset, sampler=sampler, batch_size=2)
    model = Regression()
    optim = optimizer(model)
    _, shuffle, rank = tensorquill.sampler_info(loader)
    tap = tensorquill.tap_sampler(loader.batch_sampler)
    assert tap is not None
    with closing(tap), tensorquill.init(model, data_wait=True, **capture(plain)) as session:
        total = 0
        for index, batch in enumerate(loader):
            session.data(tap.pop_indices(), epoch=0, sampler_epoch=0, shuffle=shuffle, data_rank=rank,
                         batch_index=index, batch_ref=True, batch=batch, shift_labels=False)
            loss = model(**batch)["loss"] / 2
            loss.backward()
            total += loss.detach()
            if index % 2 == 1:
                session.log({"train/loss": total})
                nn.utils.clip_grad_norm_(model.parameters(), 0.05)
                optim.step()
                optim.zero_grad()
                total = 0
    rows = assert_same_training(actual, plain)
    assert [row["data"]["sampler_epoch"] for row in rows] == [0, 0, 0]
    for row in rows:
        assert row["data"]["input_tokens"] == row["data"]["loss_tokens"] == 16
        assert len(row["data"]["microbatches"]) == 2
    indices = [i for row in rows for mb in row["data"]["microbatches"] for i in mb["ref"]["indices"]]
    assert sorted(indices) == list(range(12))
