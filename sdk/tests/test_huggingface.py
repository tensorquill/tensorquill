import itertools
import json
import os
import subprocess
import sys
import weakref
from collections.abc import Sized
from pathlib import Path

import pytest
import torch
from torch import nn

transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")

import tensorquill  # noqa: E402
from accelerate import Accelerator  # noqa: E402
from tensorquill.integrations.huggingface import TensorQuillCallback  # noqa: E402
from test_batch_plan import found  # noqa: E402
from test_batch_plan_capture import (  # noqa: E402
    Embedded, Text, TextStream, groups, prefetched, start, states, steps, trainer_records, units)
from test_integration_twins import assert_same_training  # noqa: E402


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
        self.losses = []

    def forward(self, x, labels=None):
        loss = (self.net(x).squeeze(-1) - labels).pow(2).mean()
        if not torch.compiler.is_compiling():
            self.losses.append(loss.item())
        return {"loss": loss}


def _data(n=64):
    torch.manual_seed(0)
    return [{"x": torch.randn(4), "labels": torch.randn(())} for _ in range(n)]


def _trainer(tmp_path, model, callback, **kwargs):
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), max_steps=4, per_device_train_batch_size=8, report_to="none",
        save_strategy="no", disable_tqdm=True, use_cpu=True, learning_rate=0.01, logging_steps=2, **kwargs,
    )
    return transformers.Trainer(model=model, args=args, train_dataset=_data(), callbacks=[callback])


def test_callback_records_steps_clipping_and_loss(tmp_path, monkeypatch):
    from packaging.version import Version

    scales = []

    class BackwardLoss(Model):
        def forward(self, x, labels=None):
            output = super().forward(x, labels)
            output["loss"].register_hook(lambda grad: scales.append(grad.item()))
            return output

    monkeypatch.setenv("MLFLOW_RUN_ID", "mlflow-run-9")
    sink = tensorquill.MemorySink()
    model = BackwardLoss()
    callback = TensorQuillCallback(sink=sink, capture="full")
    trainer = _trainer(tmp_path, model, callback, max_grad_norm=0.05, gradient_accumulation_steps=2)
    originals = (Accelerator.clip_grad_norm_, Accelerator.backward)
    trainer.train()
    assert (Accelerator.clip_grad_norm_, Accelerator.backward) == originals and callback.session is None
    records = sink.records
    assert [r["step"] for r in records] == list(range(trainer.state.global_step)) == [0, 1, 2, 3]
    assert all(r["run_id"] == "mlflow-run-9" for r in records)
    # The norm before clipping, recorded once: it is the norm Trainer logs (every 2 steps),
    # while the captured gradients are read after clipping.
    logged = [entry["grad_norm"] for entry in trainer.state.log_history if "grad_norm" in entry]
    assert [records[1]["clip_grad_norm"], records[3]["clip_grad_norm"]] == pytest.approx(logged, rel=1e-4)
    assert all(r["grad_norm"] == pytest.approx(0.05, rel=1e-3) for r in records)
    # Trainer 4.47 scales this loss for reporting only. Check what actually reached backward.
    scale = 1. if Version(transformers.__version__).release < (4, 48) else 0.5
    assert scales == [scale] * 8
    expected = [(a + b) * scale for a, b in zip(model.losses[::2], model.losses[1::2])]
    assert [r["scalars"]["train/loss"] for r in records] == pytest.approx(expected, rel=1e-5)


def test_trainer_records_shuffled_batches_as_shuffled(tmp_path):
    """A Trainer with seed 42 and batch size 2 draws [6, 3], [0, 7], [2, 1], [4, 5]. Accelerate's
    prepared loader also exposes a SequentialSampler, which is not the sampler that draws those
    batches. They are recorded with shuffle true, so a later pass in the same order is compared."""
    import copy

    class Indexed(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, index):
            return {"x": torch.tensor([float(index), 0.0, 0.0, 0.0]), "labels": torch.tensor(0.0)}

    sink = tensorquill.MemorySink()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), num_train_epochs=1, per_device_train_batch_size=2,
        report_to="none", save_strategy="no", disable_tqdm=True, use_cpu=True, seed=42,
    )
    trainer = transformers.Trainer(
        model=Model(), args=args, train_dataset=Indexed(),
        callbacks=[TensorQuillCallback(sink=sink, batch_refs=True)],
    )
    trainer.train()
    data = [record["data"] for record in sink.records]
    assert len(data) == 4 and all(batch["shuffle"] is True for batch in data)
    indices = [mb["ref"]["indices"] for batch in data for mb in batch["microbatches"]]
    assert indices == [[6, 3], [0, 7], [2, 1], [4, 5]]

    repeated = []
    for record in sink.records:
        copy_record = copy.deepcopy(record)
        copy_record["step"] += 4
        copy_record["data"]["epoch"] = 1
        repeated.append(copy_record)
    incidents = tensorquill.build_evidence([*sink.records, *repeated])["incidents"]
    assert any(incident["kind"] == "epoch_order_repeated" for incident in incidents)


def test_a_sequential_trainer_is_not_recorded_as_shuffled(tmp_path):
    class Indexed(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, index):
            return {"x": torch.tensor([float(index), 0.0, 0.0, 0.0]), "labels": torch.tensor(0.0)}

    sink = tensorquill.MemorySink()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), max_steps=4, per_device_train_batch_size=2,
        report_to="none", save_strategy="no", disable_tqdm=True, use_cpu=True, seed=42,
        train_sampling_strategy="sequential",
    )
    trainer = transformers.Trainer(
        model=Model(), args=args, train_dataset=Indexed(),
        callbacks=[TensorQuillCallback(sink=sink, batch_refs=True)],
    )
    trainer.train()
    data = [record["data"] for record in sink.records]
    assert len(data) == 4 and all(batch["shuffle"] is False for batch in data)
    indices = [mb["ref"]["indices"] for batch in data for mb in batch["microbatches"]]
    assert indices == [[0, 1], [2, 3], [4, 5], [6, 7]]


@pytest.mark.parametrize("shuffle", [True, False])
def test_sampler_metadata_through_sharded_and_skipped_batches(shuffle):
    from accelerate.data_loader import prepare_data_loader, skip_first_batches
    from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler

    from tensorquill.data import _sampler_info

    dataset = torch.arange(32)
    sampler = DistributedSampler(dataset, num_replicas=2, rank=1, shuffle=shuffle)
    sampler.set_epoch(5)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler)
    loader = prepare_data_loader(loader, num_processes=2, process_index=1)
    loader = skip_first_batches(loader, num_batches=1)

    actual_sampler, actual_shuffle, rank = _sampler_info(loader)
    assert actual_sampler is sampler and actual_sampler.epoch == 5
    assert actual_shuffle is shuffle and rank == 1

    sequential = prepare_data_loader(DataLoader(list(range(8)), batch_size=2, shuffle=False))
    found, found_shuffle, _ = _sampler_info(skip_first_batches(sequential, num_batches=1))
    assert isinstance(found, SequentialSampler) and found_shuffle is False


def test_callback_under_trainer_torch_compile(tmp_path):
    sink = tensorquill.MemorySink()
    model = Model()
    trainer = _trainer(
        tmp_path, model, TensorQuillCallback(sink=sink, capture="full"),
        torch_compile=True, torch_compile_backend="aot_eager",
    )
    trainer.train()
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    assert all(r["layers"] and r["grad_norm"] > 0 and "train/loss" in r["scalars"] for r in sink.records)


def test_second_train_call_and_resumed_step_numbers(tmp_path):
    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, Model(), TensorQuillCallback(sink=sink))
    trainer.train()
    trainer.state.global_step = 0  # train() again from scratch: a second session
    trainer.train()
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3] * 2
    assert len({r["attempt"] for r in sink.records}) == 2
    assert all(r["training_loss"]["contributions"] == 1 for r in sink.records)

    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    state = transformers.TrainerState(global_step=40)
    callback.on_train_begin(None, state, None, model=Model(), optimizer=None)
    assert callback.session._next_step == 40
    callback.close()


def test_a_failed_train_can_be_closed_and_the_next_one_starts_clean(tmp_path):
    class Broken(Model):
        def forward(self, x, labels=None):
            if len(self.losses) == 2:
                raise RuntimeError("boom")
            return super().forward(x, labels)

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    with pytest.raises(RuntimeError, match="boom"):
        _trainer(tmp_path, Broken(), callback).train()
    assert callback.session is not None
    callback.close()
    callback.close()
    assert callback.session is None and [r["step"] for r in sink.records] == [0, 1]
    assert all(r["training_loss"]["contributions"] == 1 for r in sink.records)
    _trainer(tmp_path, Model(), callback, gradient_accumulation_steps=2).train()
    assert [r["step"] for r in sink.records[2:]] == [0, 1, 2, 3]
    assert all(r["training_loss"]["contributions"] == 2 for r in sink.records[2:])


def test_the_callback_leaves_the_run_id_to_init(tmp_path, monkeypatch):
    # `init` resolves the run ID and shares rank 0's with every rank through the process
    # group's store, so the callback no longer shares it itself (that was a collective, and it
    # was called as "explicit"): the run's source is the tracker's.
    import types

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    run = types.SimpleNamespace(id="wandb-run-3", project="proj-3", name="name-3", group=None)
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(run=run))
    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    callback.on_train_begin(types.SimpleNamespace(output_dir=str(tmp_path)), types.SimpleNamespace(global_step=0),
                            None, model=Model())
    try:
        assert (callback.session.run.run_id, callback.session.run.source) == ("wandb-run-3", "wandb")
    finally:
        callback.close()


# ---- Capture off: the callback takes a DisabledSession --------------------------------------------------


def test_callback_with_capture_off_trains_evaluates_and_records_nothing(tmp_path, monkeypatch):
    """`TensorQuillCallback(enabled=False)`: training and evaluation run, `Accelerator` is left as it is, and
    no hook or file is made."""
    from tensorquill.disabled import DisabledSession

    monkeypatch.chdir(tmp_path)
    model = Model()
    callback = TensorQuillCallback(enabled=False)
    originals = (Accelerator.clip_grad_norm_, Accelerator.backward)
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "out"), max_steps=4, per_device_train_batch_size=8, report_to="none",
        save_strategy="no", disable_tqdm=True, use_cpu=True, learning_rate=0.01, eval_strategy="steps",
        eval_steps=2, eval_on_start=True,
    )
    trainer = transformers.Trainer(model=model, args=args, train_dataset=_data(), eval_dataset=_data(8),
                                   callbacks=[callback])
    seen = []
    original = TensorQuillCallback.on_train_begin

    def keep(self, *args, **kwargs):
        original(self, *args, **kwargs)
        seen.append((self.session, (Accelerator.clip_grad_norm_, Accelerator.backward), self._watch, self._pid))

    monkeypatch.setattr(TensorQuillCallback, "on_train_begin", keep)
    trainer.train()
    assert trainer.state.global_step == 4
    assert isinstance(seen[0][0], DisabledSession) and seen[0][1] == originals
    assert seen[0][2:] == (None, None)  # no watch and no exit hook while capture is off
    assert callback.session is None and callback._watch is None
    assert (Accelerator.clip_grad_norm_, Accelerator.backward) == originals
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    assert not (tmp_path / "tensorquill-out").exists()


def test_a_resumed_train_over_the_runs_records_is_not_warned_of_and_a_fresh_one_is(tmp_path, monkeypatch):
    """`Trainer` loads its state before `on_train_begin`, so the callback passes the restored global step as
    `start_step` and `init`'s warning of a numbering started again from 0 stays silent on a resume. A `train()`
    from scratch under the same run ID numbers from 0 again over the run's records, and is warned of once."""
    import warnings

    monkeypatch.chdir(tmp_path)
    for name in ("TENSORQUILL_DIR", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)

    def train(max_steps, resume=None):
        args = transformers.TrainingArguments(
            output_dir=str(tmp_path / "out"), max_steps=max_steps, per_device_train_batch_size=8, report_to="none",
            save_strategy="steps", save_steps=2, disable_tqdm=True, use_cpu=True, learning_rate=0.01,
        )
        callback = TensorQuillCallback(run_id="hf-resume", quiet=True)
        trainer = transformers.Trainer(model=Model(), args=args, train_dataset=_data(), callbacks=[callback])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.train(resume_from_checkpoint=resume)
        return [str(w.message) for w in caught if "numbers its steps from 0 again" in str(w.message)]

    assert train(4) == []
    assert train(6, resume=str(tmp_path / "out" / "checkpoint-4")) == []
    path = tmp_path / "tensorquill-out" / "hf-resume.rank0.jsonl"
    assert [r["step"] for r in tensorquill.load_records(path, all_attempts=True)] == [0, 1, 2, 3, 4, 5]
    fresh = train(2)
    assert len(fresh) == 1 and "the last written being step 5" in fresh[0]


def test_the_old_name_update_adapters_fails_the_train_as_an_invented_option_does(tmp_path, monkeypatch):
    """The callback hands its keywords to `init` at the start of training, so `update_adapters=` fails `train()` there
    with the exception an option name `init` does not have gives, the message the same up to the name, and nothing
    recorded."""
    monkeypatch.chdir(tmp_path)
    said = {}
    for name in ("update_adapters", "made_up_option"):
        callback = TensorQuillCallback(updates=True, **{name: {torch.optim.AdamW: lambda optimizer: {}}})
        with pytest.raises(TypeError) as raised:
            _trainer(tmp_path / name, Model(), callback).train()
        assert f"'{name}'" in str(raised.value) and callback.session is None
        said[name] = (type(raised.value), str(raised.value).partition(f"'{name}'")[0])
    assert said["update_adapters"] == said["made_up_option"]
    assert not (tmp_path / "tensorquill-out").exists()


def _train_stream(tmp_path, stream, **options):
    from test_batch_loss_mask import _tiny_causal_lm

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, **options)
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=2, report_to="none",
        save_strategy="no", disable_tqdm=True, use_cpu=True,
    )
    trainer = transformers.Trainer(model=_tiny_causal_lm(), args=args, train_dataset=stream, callbacks=[callback])
    trainer.train()
    assert trainer.state.global_step == 2 and callback.session is None
    assert [r["step"] for r in sink.records] == [0, 1]
    for step, record in enumerate(sink.records):
        data = record["data"]
        assert "batch_hash" not in data
        if "batch_refs" in options:
            assert data["microbatches"][0]["ref"] == {"batch_index": step}
        if "batch_stats" in options:
            assert data["input_tokens"] == 6 and data["loss_tokens"] == 4
        if "reply_endings" in options:
            assert data["reply_endings"]["supervised"] == 2


@pytest.mark.parametrize("option", ["batch_stats", "batch_refs", "reply_endings"])
def test_trainer_watches_a_stream_without_length(tmp_path, option):
    from tensorquill.reply_endings import ReplyEndings

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            for _ in range(8):
                yield {"input_ids": [1, 2, 3], "labels": [1, 2, 3]}

    value = ReplyEndings(3, sequence_end=True, require=True) if option == "reply_endings" else True
    _train_stream(tmp_path, Stream(), **{option: value})


def test_trainer_prepared_scaler_outcome(tmp_path):
    class Overflow(Model):
        def forward(self, x, labels=None):
            result = super().forward(x, labels)
            if len(self.losses) == 1:
                result["loss"] = result["loss"] * float("inf")
            return result

    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, Overflow(), TensorQuillCallback(sink=sink), gradient_accumulation_steps=2)
    trainer.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=16.)
    trainer.train()
    assert trainer.state.global_step == 4
    assert [r["step_skipped"] for r in sink.records] == [True, False, False, False]
    assert [r["grad_scale"] for r in sink.records] == [16., 8., 8., 8.]


@pytest.mark.parametrize("notes", [False, True])
def test_trainer_counts_trained_inputs(tmp_path, notes):
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, batch_refs=notes, loss_name=None)
    args = transformers.TrainingArguments(output_dir=str(tmp_path), num_train_epochs=1, use_cpu=True,
                                           per_device_train_batch_size=2, gradient_accumulation_steps=2,
                                           save_strategy="no", report_to="none", disable_tqdm=True)
    trainer = transformers.Trainer(model=Model(), args=args, train_dataset=_data(10), callbacks=[callback])
    before = trainer.training_step
    trainer.train()
    assert trainer.training_step == before and len(trainer.model.losses) == 5
    assert [r.get("microbatches") for r in sink.records] == [2, 2, 1]
    assert all("microbatches_noted" not in r for r in sink.records)
    if notes:
        assert [r["data"]["batches"] for r in sink.records] == [2, 2, 1]
    else:
        assert all("data" not in r for r in sink.records)


@pytest.mark.parametrize("dataset,size,every,options,passes", [
    (Text(10), 2, 2, {"num_train_epochs": 2}, [{}, {}]),
    (Text(10), 2, 2, {"max_steps": 2}, [{"updates": 2}]),
    (Text(10), 2, 2, {"num_train_epochs": 1}, [{"skip": 2}]),
    (TextStream(), 1, 1, {"max_steps": 7}, [{}, {"updates": 2}]),
], ids=["two epochs", "stopped early", "resumed", "stream found empty"])
def test_a_real_trainer_and_a_prefetching_loop_say_the_same_of_their_batches(
        tmp_path, dataset, size, every, options, passes):
    stream = isinstance(dataset, torch.utils.data.IterableDataset)
    plan = {"microbatches": every, "tail": "flush", "rows": size * every}
    options = {"per_device_train_batch_size": size, "gradient_accumulation_steps": every, **options}
    resumed = "skip" in passes[0]
    if resumed:
        trainer_records(tmp_path, dataset, plan, max_steps=1, save_strategy="steps", save_steps=1, **options)
    folder = str(tmp_path / "checkpoint-1") if resumed else None
    trained = trainer_records(tmp_path, dataset, plan, resume=folder, **options)
    _, session = start(plan, start_step=int(resumed))
    for how in passes:
        prefetched(session, torch.utils.data.DataLoader(dataset, batch_size=size), every=every, **how)
    looped = steps(session)
    assert units(looped, stream) == units(trained, stream) and looped[0]["batch_plan"] == trained[0]["batch_plan"]
    assert not any("input_tokens" in r["data"] for r in trained + looped)


PLANNED_UPDATE = {"microbatches": 2, "tail": "flush", "rows": 4}


@pytest.mark.parametrize("wrapped", [False, True], ids=["standard", "wrapped"])
def test_a_failed_batch_note_does_not_shorten_a_trainer_update(tmp_path, monkeypatch, wrapped):
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_stats=True, batch_plan=PLANNED_UPDATE)
    args = transformers.TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=2,
                                           gradient_accumulation_steps=2, max_steps=3, report_to="none",
                                           save_strategy="no", disable_tqdm=True, use_cpu=True)
    trainer = transformers.Trainer(model=Embedded(), args=args, train_dataset=Text(12), callbacks=[callback])
    if wrapped:
        original = trainer.training_step
        trainer.training_step = lambda *a, **kw: original(*a, **kw)
    note = tensorquill.Session.data
    calls = 0

    def miss_one(session, *a, **kw):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ValueError("refused batch")
        return note(session, *a, **kw)

    monkeypatch.setattr(tensorquill.Session, "data", miss_one)
    trainer.train()
    records = [r for r in sink.records if r.get("seq") is None]
    assert [tensorquill.training_loss(r)["contributions"] for r in records] == [2, 2, 2]
    assert [r.get("microbatches") for r in records] == [2, None if wrapped else 2, 2]
    assert records[1]["microbatches_noted"] == records[1]["data"]["train_batches"] == 1
    evidence = tensorquill.build_evidence(records)
    assert not found(evidence)
    if wrapped:
        assert records[1]["batch_units"]["groups"] == []
        for name in ("grouping", "units"):
            category = evidence["batch_plan"]["categories"][name]
            assert category == dict(state="unavailable", compared=2, not_checked=["batch_count_unknown"])


def _planned_twins(actual, plain):
    """The Trainer of `_integration_training` and a plain loop, each with the plan, in a process of their own as that
    module asks. Its `plain_loop` names no loader pass, so this loop fetches an update's batches first, as the Trainer
    does, and notes each with `session.loader_pass`. `trained.json` holds the samples each model was given, in order."""
    import _integration_training as twins

    given, trained = twins.capture, []

    class Seen(twins.Model):
        def forward(self, input_ids, labels):
            trained.append(input_ids[:, 0].tolist())  # an example's first token is its index
            return super().forward(input_ids, labels)

    twins.Model = Seen
    twins.capture = lambda path: {**given(path), "batch_plan": PLANNED_UPDATE}

    model, dataset = Seen(), twins.examples()
    optimizer = twins.optimizer(model)
    sampler = torch.utils.data.RandomSampler(dataset, generator=torch.Generator().manual_seed(42))
    loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=2)
    with tensorquill.init(model, data_wait=True, **twins.capture(plain)) as session:
        passed, batches = session.loader_pass(loader), enumerate(loader)
        while held := list(itertools.islice(batches, 2)):
            for at, batch in held:
                passed.data(batch["input_ids"][:, 0].tolist(), inputs=batch, batch_index=at, epoch=0, sampler_epoch=0,
                            shuffle=True, batch_ref=True, batch=batch, shift_labels=False)
                loss = model(**batch)["loss"] / len(held)
                loss.backward()
                session.record_training_loss(loss, log=True)
            session.record_microbatches(len(held))
            nn.utils.clip_grad_norm_(model.parameters(), 0.05)
            optimizer.step()
            optimizer.zero_grad()
        passed.exhausted()

    twins.hugging_face(actual)
    Path("trained.json").write_text(json.dumps(trained))


def test_a_planned_trainer_and_a_planned_plain_loop_write_the_same_records(tmp_path):
    """Every field of every line is the same, and is what was planned and what the two models were given."""
    actual, plain = (tmp_path / side / "twins.rank0.jsonl" for side in ("integration", "plain"))
    worker = Path(__file__).resolve()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(worker.parents[1] / "src"),
                                                       os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, worker, actual, plain], cwd=tmp_path, env=env, check=True, timeout=120)
    rows = assert_same_training(actual, plain)

    first = rows[0]["batch_plan"]
    assert (first["plan"], first["world_size"], first["completed"]) == ({**PLANNED_UPDATE, "scope": "rank"}, 1, 0)
    assert not any("batch_plan" in r for r in rows[1:])
    update = {"pass": "loader:1", "n": 2, "rows": 4, "examples": None, "indices": 4}
    assert [r["batch_units"]["groups"] for r in rows] == [[update], [update], [{**update, "end": True}]]
    assert [(r["microbatches"], r["data"]["batches"]) for r in rows] == [(2, 2)] * 3
    assert not any("microbatches_noted" in r or "ended" in r["batch_units"] for r in rows)
    recorded = [mb["ref"]["indices"] for r in rows for mb in r["data"]["microbatches"]]
    assert json.loads((tmp_path / "trained.json").read_text()) == recorded * 2
    assert sorted(itertools.chain(*recorded)) == list(range(12))
    judged = states(actual)
    assert (judged["grouping"], judged["units"]) == ("matched", "matched")


class FourTexts(torch.utils.data.IterableDataset):
    def __iter__(self):
        return (Text(4)[i] for i in range(4))


PLANNED = {"batch_plan": {"microbatches": 1}, "batch_refs": True, "batch_stats": True}
TWO_PASSES = {"num_train_epochs": 2}


def _joined(held):
    """A fetch's batches as one new batch with the rows of each."""
    return [{key: torch.cat([batch[key] for batch in held]) for key in held[0]}] if held else held


@pytest.mark.parametrize("left_out", [False, True], ids=["trained", "left out"])
def test_a_batch_whose_ids_cannot_be_read_is_counted_and_moves_no_other(tmp_path, caplog, left_out):
    """`ids` raises for the first batch each time it is asked. Trained, that batch is counted by its rows and tokens
    with no indices. The others keep their own ids and places. An end is said only at a pass's last place, and never of
    the pass whose first batch was left out. The failure is named once and raises nothing where warnings are errors."""
    import warnings

    seen = []

    def unread(batch):
        seen[:] = seen or [batch]
        return batch is seen[0]

    def ids(batch):
        if unread(batch):
            raise LookupError("planted")
        return batch["input_ids"][:, 0].tolist()

    def trained(held):
        return [batch for batch in held if not (left_out and unread(batch))]

    with warnings.catch_warnings():
        warnings.filterwarnings("error", "TensorQuill")
        records, _ = _train_fetched(tmp_path, Text(16), TWO_PASSES, trained=trained, ids=ids, **PLANNED)
    first = [] if left_out else [[(1, 2, None)]]
    assert [[(g["n"], g["rows"], g["indices"]) for g in r["batch_units"]["groups"]] for r in records] == (
        first + [[(1, 2, 2)]] * 15)
    assert {r["data"]["input_tokens"] for r in records} == {6}
    refs = [r["data"]["microbatches"][0].get("ref", {}) for r in records]
    assert [ref.get("batch_index") for ref in refs[-15:]] == [*range(1, 8), *range(8)]
    assert left_out or ("batch_hash" not in records[0]["data"] and refs[0] in ({}, {"batch_index": 0}))
    ended = _ended(records)
    assert "loader:2" in ended and not (left_out and "loader:1" in ended)
    assert {refs[at].get("batch_index") for at, [(_, _, end)] in enumerate(groups(records)) if end} == {7}
    assert sum("ids" in line and "LookupError" in line for line in caplog.messages) == 1


def _twice(held):
    """A fetch's first batch, the same object, in the place of each."""
    return held[:1] * len(held)


def _train_fetched(tmp_path, dataset, length, fetched=list, trained=list, collate=None, **options):
    """A real Trainer's records and final weights, with updates of one microbatch. Each fetch asks for two batches of
    two rows: `fetched` is what it gives the callback, and `trained` what the Trainer then trains of that. `collate`
    makes the loader's batches in place of the Trainer's own collator."""
    class Fetching(transformers.Trainer):
        def get_batch_samples(self, *args, **kwargs):
            held, count = super().get_batch_samples(*args, **kwargs)
            return fetched(held), count

    class Between(transformers.TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            seen = trainer.get_batch_samples

            def get_batch_samples(iterator, asked, *rest):
                held, count = seen(iterator, 2 * asked, *rest)
                return trained(held), count

            trainer.get_batch_samples = get_batch_samples

    torch.manual_seed(0)
    model, sink = Embedded(), tensorquill.MemorySink()
    args = transformers.TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=2, save_strategy="no",
                                           report_to="none", disable_tqdm=True, use_cpu=True, **length)
    trainer = Fetching(model=model, args=args, train_dataset=dataset, data_collator=collate,
                       callbacks=[TensorQuillCallback(sink=sink, quiet=True, **options), Between()])
    trainer.train()
    return [r for r in sink.records if r.get("seq") is None], model.net.weight.detach().clone()


def test_a_batch_an_override_joins_has_its_own_counts_and_not_what_its_parts_were_drawn_with(tmp_path):
    """The Trainer's own `get_batch_samples` gives one new batch of four rows for the two it drew. That is fewer than
    were asked for, which does not say that the loader ran out, and the indices drawn first are not the new batch's."""
    whole, _ = _train_fetched(tmp_path, Text(16), TWO_PASSES, **PLANNED)
    records, _ = _train_fetched(tmp_path, Text(16), TWO_PASSES, fetched=_joined, **PLANNED)
    assert _ended(whole) == ["loader:1", "loader:2"]
    assert len(records) == 8 and _ended(records) == []
    for record in records:
        data, [group] = record["data"], record["batch_units"]["groups"]
        assert (data["batches"], data["input_tokens"]) == (1, 12)
        assert (group["n"], group["rows"], group["indices"]) == (1, 4, None)
        assert not {"batch_hash", "sampler_epoch"} & data.keys() and "ref" not in data["microbatches"][0]


def _ended(records):
    """The passes that any record says have ended."""
    said = [r["batch_units"] for r in records]
    return sorted({name for unit in said for name in unit.get("ended", [])}
                  | {g["pass"] for unit in said for g in unit["groups"] if "end" in g})


@pytest.mark.parametrize("dataset,length,updates,ends", [
    (Text(16), TWO_PASSES, 8, ["loader:1", "loader:2"]),
    (FourTexts(), {"max_steps": 4}, 4, ["loader:1"]),
], ids=["samples", "stream"])
def test_a_batch_made_of_the_fetched_ones_says_only_what_it_shows_and_ends_no_pass(
        tmp_path, dataset, length, updates, ends):
    """The Trainer trains one new batch of four rows in place of the two it fetched, and later finds the loader empty.
    The new batch has its own counts and shape. What the fetched ones were drawn with is not known of it, and they were
    never trained, so no end is known either."""
    from tensorquill.reply_endings import ReplyEndings

    options = {**PLANNED, "reply_endings": ReplyEndings(2, sequence_end=True)}
    control, _ = _train_fetched(tmp_path, dataset, length, **options)
    assert _ended(control) == ends
    assert {(r["data"]["input_tokens"], r["data"]["reply_endings"]["replies"]) for r in control} == {(6, 2)}

    records, weights = _train_fetched(tmp_path, dataset, length, trained=_joined, **options)
    assert len(records) == updates and _ended(records) == []
    for record in records:
        data, [group] = record["data"], record["batch_units"]["groups"]
        assert (data["batches"], data["input_tokens"], data["reply_endings"]["replies"]) == (1, 12, 4)
        assert not {"batch_hash", "sampler_epoch"} & data.keys() and "ref" not in data["microbatches"][0]
        assert (group["n"], group["rows"], group["indices"]) == (1, 4, None)

    off, unwatched = _train_fetched(tmp_path, dataset, length, trained=_joined, enabled=False, **options)
    del options["batch_plan"]
    plain, unplanned = _train_fetched(tmp_path, dataset, length, trained=_joined, **options)
    assert [r["data"] for r in plain] == [r["data"] for r in records]
    assert off == [] and not any({"batch_plan", "batch_units"} & r.keys() for r in plain)
    assert torch.equal(unwatched, weights) and torch.equal(unplanned, weights)


def test_a_batch_made_of_the_fetched_ones_is_named_by_its_own_ids(tmp_path):
    made = []

    def ids(batch):
        return batch["input_ids"][:, 0].tolist()

    def joined(held):
        new = _joined(held)
        made.extend(ids(batch) for batch in new)
        return new

    records, _ = _train_fetched(tmp_path, Text(16), TWO_PASSES, trained=joined, ids=ids, **PLANNED)
    refs = [r["data"]["microbatches"][0]["ref"] for r in records]
    assert [ref["indices"] for ref in refs] == made and not any("batch_index" in ref for ref in refs)
    assert [r["batch_units"]["groups"][0]["indices"] for r in records] == [4] * 8


@pytest.mark.parametrize("fetched", [list, _twice], ids=["two objects", "one object twice"])
def test_a_fetched_batch_that_is_never_trained_leaves_its_pass_open(tmp_path, fetched):
    """Each fetch's second batch is dropped, the pass's last one among them. A later fetch that finds the loader empty
    does not make the one trained before it the last."""
    whole, _ = _train_fetched(tmp_path, Text(16), TWO_PASSES, **PLANNED)
    kept, _ = _train_fetched(tmp_path, Text(16), TWO_PASSES, fetched=fetched, trained=lambda held: held[:1], **PLANNED)
    assert _ended(whole) == ["loader:1", "loader:2"] and _ended(kept) == []
    assert groups(kept) == [[(1, 2, False)]] * 8
    assert [r["data"] for r in kept] == [r["data"] for r in whole[::2]]


def test_one_object_fetched_twice_keeps_what_each_draw_was(tmp_path):
    """The collator gives one object for both draws of each fetch, and each draw has indices of its own. The object is
    trained twice, in the order drawn, and each time has the indices and the place of that draw."""
    fetches, made = [], []
    length = {**TWO_PASSES, "dataloader_pin_memory": False}  # pinning would copy the object at each draw

    def collate(samples):
        made.append(Unmoved({key: torch.stack([sample[key] for sample in samples]) for key in samples[0]}))
        return made[-1] if len(made) % 2 else made[-2]

    def fetched(held):
        fetches.append(held)
        return held

    whole, _ = _train_fetched(tmp_path, Text(16), length, **PLANNED)
    twice, _ = _train_fetched(tmp_path, Text(16), length, fetched=fetched, collate=collate, **PLANNED)
    assert [held[0] is held[1] for held in fetches if held] == [True] * 8
    refs = [r["data"]["microbatches"][0]["ref"] for r in whole]
    assert [ref["batch_index"] for ref in refs] == [*range(8)] * 2
    assert sorted(index for ref in refs[:8] for index in ref["indices"]) == list(range(16))
    assert [(r["data"], r["batch_units"]) for r in twice] == [(r["data"], r["batch_units"]) for r in whole]


def test_a_batch_given_again_in_place_of_another_has_its_own_counts_and_not_the_others_draw(tmp_path):
    """Each fetch draws two batches and gives the first one twice, so the second is never trained. The first time, that
    batch has the indices and the place it was drawn with. The second time it has its own counts alone: the second
    draw's indices and place are those of the batch left out. No end is said, since a pass's last batch is left out."""
    whole, twice = (_train_fetched(tmp_path, Text(16), TWO_PASSES, fetched=fetched, **PLANNED)[0]
                    for fetched in (list, _twice))
    assert len(twice) == len(whole) == 16
    assert [(r["data"], r["batch_units"]["groups"]) for r in twice[::2]] == [
        (r["data"], r["batch_units"]["groups"]) for r in whole[::2]]
    for record in twice[1::2]:
        data, [group] = record["data"], record["batch_units"]["groups"]
        assert (data["batches"], data["input_tokens"]) == (1, 6)
        assert (group["n"], group["rows"], group["indices"]) == (1, 2, None)
        assert not {"batch_hash", "sampler_epoch"} & data.keys() and "ref" not in data["microbatches"][0]
    assert _ended(whole) == ["loader:1", "loader:2"] and _ended(twice) == []


@pytest.mark.parametrize("copied,fetched,places", [
    (True, _twice, [0, None, 2, None]),
    (False, _twice, [0, 1, 2, 3]),
    (True, list, [0, 1, 2, 3]),
], ids=["copy left out", "one object drawn twice", "copy trained"])
def test_a_batch_given_again_does_not_take_the_draw_of_one_that_shares_its_tensors(tmp_path, copied, fetched, places):
    """Each fetch's second draw holds the tensors of its first, in an object of its own or in the same one. Where the
    fetch gives the first object twice, a second object was left out: the tensors they share do not make it trained, so
    the second time has its own counts alone and no end is said. Where the loader gave one object for both draws, or
    both objects are trained, each draw has its indices and its place."""
    made = []
    once = {"num_train_epochs": 1, "dataloader_pin_memory": False}  # pinning would copy the object at each draw

    def collate(samples):
        if len(made) % 2 == 0:
            made.append(Unmoved({key: torch.stack([sample[key] for sample in samples]) for key in samples[0]}))
        else:
            made.append(Unmoved(made[-1]) if copied else made[-1])
        return made[-1]

    whole, _ = _train_fetched(tmp_path, Text(8), once, **PLANNED)
    records, _ = _train_fetched(tmp_path, Text(8), once, fetched=fetched, collate=collate, **PLANNED)
    assert [r["data"]["microbatches"][0].get("ref", {}).get("batch_index") for r in records] == places
    assert _ended(whole) == ["loader:1"] and _ended(records) == ([] if None in places else ["loader:1"])
    for record, at in zip(records, places, strict=True):
        if at is not None:
            assert (record["data"], record["batch_units"]) == (whole[at]["data"], whole[at]["batch_units"])
            continue
        data, [group] = record["data"], record["batch_units"]["groups"]
        assert (data["batches"], data["input_tokens"]) == (1, 6)
        assert (group["n"], group["rows"], group["indices"]) == (1, 2, None)
        assert not {"batch_hash", "sampler_epoch"} & data.keys() and "ref" not in data["microbatches"][0]


@pytest.mark.parametrize("taken", [False, True], ids=["drawn ids", "ids taken out"])
def test_one_object_drawn_once_that_two_fetches_gave_keeps_its_draw(tmp_path, taken):
    """The first fetch's second batch still waits to be trained when the next fetch gives it in place of the first one
    that fetch drew. The loader gave that object once, so its ids and its place are those of that draw. The batch it
    stands in for was never trained, so no end is said at the pass's last place. `ids` is asked of it once: one that
    takes the column it reads out of the batch has nothing to read a second time."""
    class Named(Text):
        def __getitem__(self, index):
            return {**super().__getitem__(index), "id": torch.tensor(index)}

    fetches, read = [], []
    once = {"num_train_epochs": 1, "remove_unused_columns": not taken}  # the Trainer would take `id` out first

    def ids(batch):
        read.append(batch)
        return batch.pop("id")

    def fetched(held):
        fetches.append(held)
        return [fetches[0][1], *held[1:]] if len(fetches) == 2 else held

    def trained(held):
        return held[:1] if len(fetches) == 1 else held

    dataset, options = (Named(16), {**PLANNED, "ids": ids}) if taken else (Text(16), PLANNED)
    whole, _ = _train_fetched(tmp_path, dataset, once, **options)
    records, _ = _train_fetched(tmp_path, dataset, once, fetched=fetched, trained=trained, **options)
    assert _ended(whole) == ["loader:1"] and _ended(records) == []
    data, [group] = records[1]["data"], records[1]["batch_units"]["groups"]
    ref = data["microbatches"][0]["ref"]
    assert (data["batches"], data["input_tokens"], group["n"], group["rows"], group["indices"]) == (1, 6, 1, 2, 2)
    assert ref["batch_index"] == 1 and data["batch_hash"] == tensorquill.batch_hash(ref["indices"])
    assert [index % 7 for index in ref["indices"]] == fetches[0][1]["input_ids"][:, 0].tolist()
    assert [r["data"] for r in records] == [whole[at]["data"] for at in (0, 1, 3, 4, 5, 6, 7)]
    assert sum(batch is fetches[0][1] for batch in read) == int(taken)


class Unmoved(dict):
    """A batch whose own `to` gives back the same object, so that a loader can give one object for two draws."""

    def to(self, *args, **kwargs):
        return self


def test_one_object_that_two_fetches_gave_has_the_draw_of_neither(tmp_path):
    """The collator gives one object for the pass's second and third draws, which two fetches make, each with indices of
    its own. Both draws still wait when that object is trained. Unlike one fetch that gives an object twice, nothing
    tells which draw is trained: it has its own counts, no indices and no place. The others keep theirs, and no end is
    said at the pass's last place, since one of the two was left out."""
    fetches, made = [], []
    once = {"num_train_epochs": 1, "dataloader_pin_memory": False}  # pinning would copy the object at each draw

    def collate(samples):
        made.append(Unmoved({key: torch.stack([sample[key] for sample in samples]) for key in samples[0]}))
        return made[1] if len(made) == 3 else made[-1]

    def fetched(held):
        fetches.append(held)
        return held

    def trained(held):
        return held[:1] if len(fetches) == 1 else held

    whole, _ = _train_fetched(tmp_path, Text(16), once, **PLANNED)
    records, _ = _train_fetched(tmp_path, Text(16), once, fetched=fetched, trained=trained, collate=collate, **PLANNED)
    assert fetches[0][1] is fetches[1][0] and whole[1]["data"]["batch_hash"] != whole[2]["data"]["batch_hash"]
    assert _ended(whole) == ["loader:1"] and _ended(records) == []
    data, [group] = records[1]["data"], records[1]["batch_units"]["groups"]
    assert (data["batches"], data["input_tokens"], group["n"], group["rows"], group["indices"]) == (1, 6, 1, 2, None)
    assert not {"batch_hash", "sampler_epoch"} & data.keys() and "ref" not in data["microbatches"][0]
    assert [r["data"] for r in records[:1] + records[2:]] == [whole[at]["data"] for at in (0, 3, 4, 5, 6, 7)]


@pytest.mark.parametrize("options", [{"batch_refs": True}, {"batch_plan": {"microbatches": 1}}], ids=["refs", "plan"])
@pytest.mark.parametrize("prepared", [False, True], ids=["sized iterator", "generator"])
def test_a_fetch_override_finds_a_length_only_where_its_iterator_has_one(tmp_path, prepared, options):
    """An unprepared `DataLoader` gives an iterator with a length, which an override can ask for. Accelerate's prepared
    one gives a generator, which has none, and an override that looks for one first must not find it. Capture changes
    nothing that is trained, and each batch is recorded as it was drawn."""
    sized, sink = [], tensorquill.MemorySink()

    class Asking(transformers.Trainer):
        def get_train_dataloader(self):
            loader = torch.utils.data.DataLoader(self.train_dataset, batch_size=2)
            return self.accelerator.prepare(loader) if prepared else loader

        def get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs):
            sized[-1].append(isinstance(epoch_iterator, Sized))
            if sized[-1][-1] or not prepared:
                num_batches = min(num_batches, len(epoch_iterator))
            return super().get_batch_samples(epoch_iterator, num_batches, *args, **kwargs)

    def train(*callbacks):
        sized.append([])
        torch.manual_seed(0)
        model = Model()
        args = transformers.TrainingArguments(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=2,
                                               save_strategy="no", report_to="none", disable_tqdm=True, use_cpu=True)
        trainer = Asking(model=model, args=args, train_dataset=_data(4), callbacks=list(callbacks))
        try:
            trainer.train()
        finally:
            for callback in callbacks:
                callback.close()
        assert trainer.state.global_step == len(model.losses) == 2
        return model.losses, nn.utils.parameters_to_vector(model.parameters()).tolist()

    plain = train()
    assert train(TensorQuillCallback(enabled=False, **options)) == plain
    assert train(TensorQuillCallback(sink=sink, quiet=True, **options)) == plain
    assert sized == [[not prepared] * 2] * 3
    records = [r for r in sink.records if r.get("seq") is None]
    assert [r["data"]["batch_hash"] for r in records] == [tensorquill.batch_hash(drawn) for drawn in ([0, 1], [2, 3])]
    if "batch_refs" in options:
        assert [mb["ref"] for r in records for mb in r["data"]["microbatches"]] == [
            {"indices": [0, 1], "batch_index": 0}, {"indices": [2, 3], "batch_index": 1}]
    else:
        rows = None if prepared else 2  # with no `input_ids`, only PyTorch's own `DataLoader` shows them
        assert groups(records) == [[(1, rows, False)], [(1, rows, True)]]


REFS_OR_PLAN = pytest.mark.parametrize("options", [{"batch_refs": True}, {"batch_plan": {"microbatches": 1}}],
                                       ids=["refs", "plan"])


def _train_drawn(tmp_path, dataset, draw, options):
    """Two passes of three batches, trained by a Trainer whose `get_batch_samples` gives what `draw(iterator, asked)`
    takes from its iterator: without the callback, with capture off, and with capture on. Returns what each model was
    given, by the first token of each example, with its final weights, and the records of the last."""
    runs, sink = [], tensorquill.MemorySink()

    class Reading(Embedded):
        def forward(self, input_ids, labels=None):
            runs[-1][0].append(input_ids[:, 0].tolist())
            return super().forward(input_ids, labels)

    class Drawing(transformers.Trainer):
        def get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs):
            given = draw(epoch_iterator, num_batches)
            return super().get_batch_samples(iter(given), num_batches, *args, **kwargs)

    for callbacks in ([], [TensorQuillCallback(enabled=False, **options)],
                      [TensorQuillCallback(sink=sink, quiet=True, **options)]):
        torch.manual_seed(0)
        runs.append(([], Reading()))
        args = transformers.TrainingArguments(output_dir=str(tmp_path), num_train_epochs=2, save_strategy="no",
                                               per_device_train_batch_size=2, remove_unused_columns=False,
                                               report_to="none", disable_tqdm=True, use_cpu=True)
        Drawing(model=runs[-1][1], args=args, train_dataset=dataset, callbacks=callbacks).train()
    return ([(given, model.net.weight.tolist()) for given, model in runs],
            [r for r in sink.records if r.get("seq") is None])


def _assert_draws(records, given, places, options):
    """Each record has the indices and the place its batch was drawn with, and an end only at a pass's last place."""
    assert [r["data"].get("batch_hash") for r in records] == [tensorquill.batch_hash(drawn) for drawn in given]
    if "batch_refs" in options:
        assert [r["data"]["microbatches"][0].get("ref") for r in records] == [
            {"indices": drawn, "batch_index": at} for drawn, at in zip(given, places, strict=True)]
    else:
        assert groups(records) == [[(1, 2, at == 2)] for at in places]


@REFS_OR_PLAN
def test_an_override_that_refers_weakly_to_its_iterator_is_shown_one_a_pass(tmp_path, options):
    """The override keeps one batch ahead. It tells a new pass by an iterator that is not the one it refers to weakly,
    and lets go of what it kept there. With capture it must tell the same passes and so train every batch, and nothing
    may hold the iterator once training is over."""
    seen, ahead, same = [lambda: None], [], []

    def draw(iterator, asked):
        same.append(seen[0]() is iterator)
        if not same[-1]:
            seen[0] = weakref.ref(iterator)
            ahead.clear()
        ahead.extend(itertools.islice(iterator, asked + 1 - len(ahead)))
        given, ahead[:] = ahead[:asked], ahead[asked:]
        return given

    runs, records = _train_drawn(tmp_path, Text(6), draw, options)
    fetches = len(same) // 3
    assert same[:fetches].count(False) == 2 and same == same[:fetches] * 3
    assert sorted(itertools.chain(*runs[0][0])) == sorted([*range(6)] * 2) and runs == runs[:1] * 3
    assert seen[0]() is None
    _assert_draws(records, runs[0][0], [0, 1, 2] * 2, options)


@REFS_OR_PLAN
@pytest.mark.parametrize("held", [0, 1], ids=["at its fetch", "a fetch later"])
def test_a_drawn_batch_that_a_column_was_taken_out_of_keeps_its_draw(tmp_path, held, options):
    """The override takes out `sample_id`, which the model has no argument for. The batch is still the object that was
    drawn, with the tokens and labels it was drawn with, trained at its own fetch or held for the next one. The column
    says which samples it is made of."""
    class Numbered(Text):
        def __getitem__(self, index):
            return {**super().__getitem__(index), "sample_id": torch.tensor(index)}

    waiting, taken = [], []

    def draw(iterator, asked):
        for batch in itertools.islice(iterator, asked + held - len(waiting)):
            taken.append(batch.pop("sample_id").tolist())
            waiting.append(batch)
        given, waiting[:] = waiting[:asked], waiting[asked:]
        return given

    runs, records = _train_drawn(tmp_path, Numbered(6), draw, options)
    assert len(runs[0][0]) == 6 and runs == runs[:1] * 3 and taken == runs[0][0] * 3
    _assert_draws(records, runs[0][0], [0, 1, 2] * 2, options)


def _joined_in_place(held):
    """A fetch's batches as the first one's own object, with the rows of each."""
    for batch in held[:1]:
        batch.update(_joined(held)[0])
    return held[:1]


def _replaced_in_place(held):
    """A fetch's own batches, each with its labels and with other tokens than it was drawn with."""
    for batch in held:
        batch["input_ids"] = batch["input_ids"].flip(0)
    return held


@pytest.mark.parametrize("fetched,rows", [(_joined_in_place, 4), (_replaced_in_place, 2)], ids=["joined", "replaced"])
def test_a_drawn_batch_given_other_values_in_place_has_no_draw(tmp_path, fetched, rows):
    """The object is the one that was drawn, but what it holds is not. It has its own counts, without the indices and
    the place of the draw, and its pass is not said to end."""
    records, _ = _train_fetched(tmp_path, Text(16), TWO_PASSES, fetched=fetched, **PLANNED)
    assert len(records) == 32 // rows and _ended(records) == []
    for record in records:
        data, [group] = record["data"], record["batch_units"]["groups"]
        assert (data["batches"], data["input_tokens"]) == (1, 3 * rows)
        assert (group["n"], group["rows"], group["indices"]) == (1, rows, None)
        assert not {"batch_hash", "sampler_epoch"} & data.keys() and "ref" not in data["microbatches"][0]


@REFS_OR_PLAN
def test_a_batch_that_an_override_lets_go_is_freed_and_lends_its_draw_to_no_other(tmp_path, options):
    """The override lets go of the first batch of each fetch and trains the next. The first is freed before that fetch
    is over, as it is without capture, and the next has the indices and the place of its own draw. A pass's last batch
    is let go, so no end is said."""
    freed = []

    def draw(iterator, asked):
        let_go = [weakref.ref(batch["input_ids"]) for batch in itertools.islice(iterator, 1)]
        given = list(itertools.islice(iterator, asked))
        freed.extend(ref() is None for ref in let_go)
        return given

    runs, records = _train_drawn(tmp_path, Text(6), draw, options)
    assert freed == [True] * 12 and runs == runs[:1] * 3
    _assert_draws(records, runs[0][0], [1, 1], options)


def test_trainer_observed_checkpoint_destination(tmp_path):
    class Redirected(transformers.Trainer):
        def _get_output_dir(self, trial):
            return str(tmp_path / "trial")

    decoy = tmp_path / "checkpoint-2"
    decoy.mkdir()
    sink = tensorquill.MemorySink()
    args = transformers.TrainingArguments(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=4,
                                           save_steps=2, use_cpu=True, report_to="none", disable_tqdm=True)
    trainer = Redirected(model=Model(), args=args, train_dataset=_data(), callbacks=[TensorQuillCallback(sink=sink)])
    trainer.train()
    assert "save_to_json" not in vars(trainer.state)
    save = sink.records[-1]["checkpoint"]["save"]
    assert "optimizer" in save["components"] and "folder" not in save


def test_trainer_checkpoint_folder_only_after_save(tmp_path, monkeypatch):
    class Export(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            state.save_to_json(str(tmp_path / "separate.json"))

    def train(steps, sink, resume=False):
        args = transformers.TrainingArguments(output_dir=str(tmp_path), max_steps=steps, save_steps=2, use_cpu=True,
                                               disable_tqdm=True, report_to="none", per_device_train_batch_size=4)
        callback = TensorQuillCallback(sink=sink, record_folder=True)
        trainer = transformers.Trainer(model=Model(), args=args, train_dataset=_data(), callbacks=[callback, Export()])
        try:
            trainer.train(resume_from_checkpoint=True if resume else None)
        finally:
            callback.close()
            assert "save_to_json" not in vars(trainer.state)

    first, second, failure = [tensorquill.MemorySink() for _ in range(3)]
    train(2, first)
    train(4, second, True)
    folder = str(tmp_path / "checkpoint-2")
    assert "checkpoint" not in first.records[0]
    assert first.records[1]["checkpoint"]["save"]["folder"] == folder
    assert second.records[0]["checkpoint"]["load"]["folder"] == folder
    assert second.records[-1]["checkpoint"]["save"]["folder"] == str(tmp_path / "checkpoint-4")

    def fail(*args, **kwargs):
        raise OSError("rotation failed")

    if hasattr(transformers.Trainer, "_rotate_checkpoints"):
        monkeypatch.setattr(transformers.Trainer, "_rotate_checkpoints", fail)
    else:
        monkeypatch.setattr(transformers.trainer, "rotate_checkpoints", fail)
    with pytest.raises(OSError, match="rotation failed"):
        train(2, failure)
    assert len(failure.records) == 2 and all("checkpoint" not in r for r in failure.records)


def test_count_failure_leaves_the_trainer_update_intact(tmp_path, monkeypatch):
    import warnings

    def fail(*args, **kwargs):
        raise RuntimeError("observation failed")

    control, model = Model(), Model()
    model.load_state_dict(control.state_dict())
    _trainer(tmp_path, control, transformers.TrainerCallback()).train()
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    trainer = _trainer(tmp_path, model, callback)
    monkeypatch.setattr(tensorquill.Session, "record_microbatches", fail)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            trainer.train()
    finally:
        callback.close()
    assert trainer.state.global_step == 4 and not sink.records
    for actual, expected in zip(model.parameters(), control.parameters()):
        assert torch.equal(actual, expected)


def test_compiled_trainer_reuse_keeps_original_hooks(tmp_path):
    from test_per_block_compile import _hooks

    sink = tensorquill.MemorySink()
    capture = TensorQuillCallback(sink=sink)
    model = Model()
    trainer = _trainer(tmp_path, model, capture, torch_compile=True, torch_compile_backend="aot_eager")
    trainer.train()
    initial = _hooks(model)
    with pytest.warns(RuntimeWarning, match="compiled model"):
        trainer.train()
    assert trainer.state.global_step == 4 and _hooks(model) == initial
    assert [r["step"] for r in sink.records] == list(range(4))


def test_unreadable_prepared_scaler_leaves_skip_unknown():
    class Unreadable:
        @property
        def scaler(self):
            raise RuntimeError("no scaler")

    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    try:
        with pytest.warns(RuntimeWarning, match="scaler"):
            callback.on_train_begin(None, transformers.TrainerState(), None, model=model, optimizer=Unreadable())
        model(torch.ones(2, 4), torch.zeros(2))["loss"].backward()
        optimizer.step()
    finally:
        callback.close()
    assert len(sink.records) == 1 and "step_skipped" not in sink.records[0]


def test_trainer_preserves_a_replacement_batch_fetcher(tmp_path):
    callback = TensorQuillCallback(sink=tensorquill.MemorySink(), batch_refs=True)
    trainer = _trainer(tmp_path, Model(), callback)
    captured = []

    def replacement(*args, **kwargs):
        return captured[0](*args, **kwargs)

    class Replace(transformers.TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            captured.append(trainer.get_batch_samples)
            trainer.get_batch_samples = replacement

    trainer.add_callback(Replace())
    trainer.train()
    assert trainer.get_batch_samples is replacement and trainer.state.global_step == 4
    trainer.train()
    assert trainer.get_batch_samples is replacement


def test_remote_resume_location_reaches_folder_redaction_unchanged():
    # Simulate a trainer whose resolved argument is a URL. No remote I/O.
    def begin(resume_from_checkpoint):
        callback.on_train_begin(None, transformers.TrainerState(global_step=1), None, model=model)

    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, record_folder=True)
    try:
        begin("s3://name:password@bucket/run?key=hidden#section")
        optimizer.step()
    finally:
        callback.close()
    note = sink.records[0]["checkpoint"]["load"]
    assert note["folder"] == "s3://bucket/run"
    assert note["contents"] == {"state": "unavailable", "why": "remote"}


def test_best_strategy_reports_only_confirmed_saves_and_missing_load_contents(tmp_path):
    from pathlib import Path
    from transformers import trainer_utils

    class RemoveBest(transformers.TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps:
                Path(state.best_model_checkpoint).rename(tmp_path / "unavailable")

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, record_folder=True)
    args = transformers.TrainingArguments(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=4,
                                           save_strategy="best" if hasattr(trainer_utils, "SaveStrategy") else "steps",
                                           save_steps=1, eval_strategy="steps", eval_steps=1,
                                           metric_for_best_model="score", greater_is_better=True,
                                           load_best_model_at_end=True, use_cpu=True, disable_tqdm=True, report_to="none")
    values = iter([1., 2.])
    trainer = transformers.Trainer(model=Model(), args=args, train_dataset=_data(), eval_dataset=_data(8),
                                   callbacks=[callback, RemoveBest()], compute_metrics=lambda _: {"score": next(values)})
    trainer.train()
    assert [r["checkpoint"]["save"]["folder"] for r in sink.records] == [
        str(tmp_path / f"checkpoint-{n}") for n in (1, 2)]
    load = sink.records[-1]["checkpoint"]["load"]
    assert load["folder"] == trainer.state.best_model_checkpoint
    assert load["contents"] == {"state": "unavailable", "why": "missing"}


def test_unreadable_trainer_notifications_warn_once_and_cleanup():
    import warnings
    from types import SimpleNamespace

    class Opaque:
        global_step = 0

        @property
        def should_evaluate(self):
            raise RuntimeError("flow unavailable")

        @property
        def best_model_checkpoint(self):
            raise RuntimeError("best unavailable")

    state = Opaque()
    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, metrics=True)
    callback.on_train_begin(None, state, None, model=model)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            class BrokenMetrics(dict):
                def items(self):
                    raise RuntimeError("reading the evaluation failed")

            for n in (1, 2):
                optimizer.step()
                state.global_step = n
                callback.on_evaluate(None, state, None, metrics=BrokenMetrics())
                callback.on_step_end(None, state, state)
            callback.on_train_end(SimpleNamespace(load_best_model_at_end=True), state, state)
        assert sum("Trainer control" in str(w.message) for w in caught) == 1
        assert sum("Trainer evaluation" in str(w.message) for w in caught) == 1
        assert callback.session is None and len(sink.records) == 2
    finally:
        callback.close()


def test_trainer_restores_its_selected_progress(tmp_path):
    def train(limit, resume=None, **options):
        sink = tensorquill.MemorySink()
        args = transformers.TrainingArguments(output_dir=str(tmp_path), max_steps=limit, save_steps=2,
                                               per_device_train_batch_size=2, gradient_accumulation_steps=2,
                                               report_to="none", use_cpu=True, disable_tqdm=True)
        callback = TensorQuillCallback(sink=sink, **options)
        trainer = transformers.Trainer(model=Model(), args=args, train_dataset=_data(), callbacks=[callback])
        try:
            trainer.train(resume_from_checkpoint=resume)
        finally:
            callback.close()
        return sink.records

    first = train(4, run_id="trainer-run", start_step=10)
    assert [r["step"] for r in first] == [10, 11, 12, 13]
    assert "folder" not in first[-1]["checkpoint"]["save"]
    selected = tmp_path / "checkpoint-2"
    again = train(4, str(selected), record_folder=True)
    assert [r["step"] for r in again] == [12, 13]
    assert all(r["run_id"] == "trainer-run" and r["attempt"] != first[0]["attempt"] for r in again)
    assert again[0]["resume_position"]["trainer_next_step"] == 2
    assert [r["checkpoint"]["load"]["folder"] for r in again if "load" in r.get("checkpoint", {})] == [str(selected)]
    (tmp_path / "checkpoint-4" / "tensorquill-progress.json").unlink()
    legacy = train(6, True, run_id="legacy")
    assert [r["step"] for r in legacy] == [4, 5]
    assert "folder" not in legacy[0]["checkpoint"]["load"]
    assert legacy[0]["resume_position"]["source"] == "trainer"


def _objective_fit(path, *, planted=True, size=10, logging_steps=1, name="train/loss", overflow=False):
    class Objective(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(8.))
            self.ordinal = 0

        def forward(self, x, labels=None):
            self.ordinal += 1
            loss = self.weight - self.weight.detach() + self.ordinal
            if planted:
                loss = loss + {3: float("nan"), 6: float("inf"), 7: -float("inf")}.get(self.ordinal, 0.)
            return {"loss": loss}

    model = Objective()
    opt = torch.optim.SGD(model.parameters(), lr=.25)
    grads, weights = [], []
    opt.register_step_post_hook(lambda *_: (grads.append(model.weight.grad.item()), weights.append(model.weight.item())))
    out = path / "objective.rank0.jsonl"
    args = transformers.TrainingArguments(output_dir=str(path), num_train_epochs=1, per_device_train_batch_size=1,
        lr_scheduler_type="constant", max_grad_norm=0, use_cpu=True, disable_tqdm=True, report_to="none",
        gradient_accumulation_steps=2, save_strategy="no", logging_steps=logging_steps, logging_nan_inf_filter=True)
    callback = TensorQuillCallback(metrics=True, loss_name=name, run_id="objective", sink=tensorquill.JsonlSink(out))
    trainer = transformers.Trainer(model=model, args=args, train_dataset=_data(size), callbacks=[callback],
                                   optimizers=(opt, None))
    if overflow:
        trainer.accelerator.scaler = torch.amp.GradScaler("cpu")
        model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")) if model.ordinal == 4 else grad)
    try:
        trainer.train()
    finally:
        callback.close()
    history = [r["loss"] for r in trainer.state.log_history if "loss" in r]
    return tensorquill.load_records(out), history, weights, grads


def test_training_loss_survives_trainer_filter(tmp_path):
    from test_resume_progress import _replay

    for planted in (False, True):
        rows, history, weights, gradients = _objective_fit(tmp_path / str(planted), planted=planted)
        expected = [1.5, "nan", "inf", "-inf", 9.5] if planted else [1.5, 3.5, 5.5, 7.5, 9.5]
        assert gradients == [1.] * 5 and weights == [7.75, 7.5, 7.25, 7., 6.75]
        assert history == ([1.5, 2., 5., 4., 9.5] if planted else expected)
        assert [r["step"] for r in rows] == list(range(5))
        assert [tensorquill.training_loss(r) for r in rows] == [
            {"value": value, "contributions": 2, "name": "train/loss"} for value in expected]
        assert [str(r["scalars"]["train/loss"]) for r in rows] == list(map(str, expected))
        # Even when the interval summary is shown beside the raw objective, it is never evidence.
        with_history = [{**r, "scalars": {**r["scalars"], "trainer/loss": interval}}
                        for r, interval in zip(rows, history)]
        assert [tensorquill.training_loss(r)["value"] for r in with_history] == expected
        for trace in (rows, with_history):
            hits = [i for i in tensorquill.build_evidence(trace)["incidents"] if i["kind"] == "non_finite"]
            assert [(i["step"], i["training_loss"]["value"]) for i in hits] == ([(1, "nan")] if planted else [])
        _replay(rows)


def test_training_loss_follows_real_groups(tmp_path):
    rows, _, weights, _ = _objective_fit(tmp_path / "skip", planted=False, size=4, overflow=True)
    assert weights == [7.75] and [r["step_skipped"] for r in rows] == [False, True]
    assert tensorquill.training_loss(rows[-1]) == {"value": 3.5, "name": "train/loss", "contributions": 2}
    for name in ("objective", None):
        rows, history, weights, gradients = _objective_fit(tmp_path / str(name), planted=False, name=name,
                                                          size=5, logging_steps=2)
        assert history == [2.5] and gradients == [1.] * 3 and weights == [7.75, 7.5, 7.25]
        if name is None:
            assert all("training_loss" not in row and "train/loss" not in row.get("scalars", {}) for row in rows)
        else:
            assert [tensorquill.training_loss(r) for r in rows] == [
                {"value": value, "contributions": count, "name": name} for value, count in ((1.5, 2), (3.5, 2), (5., 1))]


if __name__ == "__main__":
    _planned_twins(*map(Path, sys.argv[1:]))


@pytest.mark.parametrize("limit", [0., 0.05])
def test_trainer_clips_once_per_accumulated_update(tmp_path, limit):
    import accelerate

    def train(enabled):
        torch.manual_seed(6)
        model = Model()
        sink = tensorquill.MemorySink()
        callback = TensorQuillCallback(enabled=enabled, sink=sink, clip_details=True)
        trainer = _trainer(tmp_path, model, callback, max_grad_norm=limit, gradient_accumulation_steps=2)
        trainer.train()
        return model, sink.records

    original = Accelerator.clip_grad_norm_
    expected, _ = train(False)
    actual, rows = train(True)
    assert Accelerator.clip_grad_norm_ is original
    assert expected.losses == actual.losses and len(rows) == 4
    for p, q in zip(expected.parameters(), actual.parameters(), strict=True):
        assert torch.equal(p, q)
    for row in rows:
        assert "clip_calls" not in row and row["clipping"]["omitted"] == 0
        calls = row["clipping"]["calls"]
        if not limit and transformers.__version__ == "4.47.0":
            assert not calls and "clip_grad_norm" not in row
            continue
        if not limit and not calls and transformers.__version__ != "5.27.1":
            assert "clip_grad_norm" not in row
            continue
        call, = calls
        assert call["limit"] == (limit or "inf")
        assert call["norm"] == pytest.approx(row["clip_grad_norm"])
        assert call["parameters"] == [0, 1, 2, 3]
        assert "changed" not in call and "coefficient" not in call
        if accelerate.__version__ == "1.1.0":
            assert (call["source"], call["outcome"]) == ("torch", "completed")
        elif accelerate.__version__ == "1.16.0" and torch.distributed.is_available():
            assert (call["source"], call["outcome"]) == ("accelerate", "norm_only")


@pytest.mark.parametrize("limit", [0., 0.05])
def test_trainer_with_a_mixed_mesh_norm_bypasses_the_accelerator(tmp_path, monkeypatch, limit):
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, clip_details=True)
    trainer = _trainer(tmp_path, Model(), callback, max_grad_norm=limit, gradient_accumulation_steps=2)
    # Exercise the upstream mixed-mesh routing on CPU where supported.
    mixed = hasattr(transformers.trainer, "has_mixed_dtensor")
    if mixed:
        monkeypatch.setattr(transformers.trainer, "has_mixed_dtensor", lambda tensors: True)
    trainer.train()
    assert len(sink.records) == 4
    for row in sink.records:
        if mixed:
            assert row["clipping"] == {"version": 1, "calls": [], "incomplete": "unobserved"}
            assert "clip_grad_norm" not in row
            if limit:
                assert row["grad_norm"] == pytest.approx(limit, rel=1.e-3)
        elif limit:
            assert len(row["clipping"]["calls"]) == 1
        elif transformers.__version__.startswith("4.47."):
            assert row["clipping"] == {"version": 1, "calls": [], "omitted": 0}


@pytest.mark.parametrize("limit", [0., 0.05])
def test_auxiliary_clips_do_not_hide_a_missing_trainer_boundary(tmp_path, monkeypatch, limit):
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, clip_details=True)
    trainer = _trainer(tmp_path, Model(), callback, max_grad_norm=limit, gradient_accumulation_steps=2)
    mixed = hasattr(transformers.trainer, "has_mixed_dtensor")
    if mixed:
        monkeypatch.setattr(transformers.trainer, "has_mixed_dtensor", lambda tensors: True)
    aux = torch.nn.Linear(1, 1)
    original = type(trainer).training_step
    between = callback.on_substep_end
    before = callback.on_pre_optimizer_step

    def training_step(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        self.accelerator.clip_grad_norm_(self.model.parameters(), float("inf"))
        return out

    def substep(*args, **kwargs):
        trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), float("inf"))
        return between(*args, **kwargs)

    def pre_step(*args, **kwargs):
        aux.weight.grad = torch.ones_like(aux.weight)
        assert trainer.accelerator.clip_grad_norm_([aux.weight], 1.).item() == 1.
        return before(*args, **kwargs)

    monkeypatch.setattr(type(trainer), "training_step", training_step)
    monkeypatch.setattr(callback, "on_substep_end", substep)
    monkeypatch.setattr(callback, "on_pre_optimizer_step", pre_step)
    trainer.train()
    assert len(sink.records) == 4
    for row in sink.records:
        clipping = row["clipping"]
        assert all(call["parameters"] == [0, 1, 2, 3] for call in clipping["calls"])
        if mixed:
            assert [call["limit"] for call in clipping["calls"]] == ["inf"] * 3
            assert "omitted" not in clipping and clipping["incomplete"] == "unobserved"
        elif transformers.__version__.startswith("4.47."):
            assert clipping["omitted"] == 0 and len(clipping["calls"]) == (4 if limit else 3)


@pytest.mark.parametrize("limit", [0., 0.05])
def test_trainer_needs_a_compatible_post_backward_norm(tmp_path, monkeypatch, limit):
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, clip_details=True)
    trainer = _trainer(tmp_path, Model(), callback, max_grad_norm=limit, gradient_accumulation_steps=2)
    mixed = hasattr(transformers.trainer, "has_mixed_dtensor")
    if mixed:
        monkeypatch.setattr(transformers.trainer, "has_mixed_dtensor", lambda tensors: True)
    before = callback.on_pre_optimizer_step
    seen = []

    def pre_step(*args, **kwargs):
        params = list(trainer.model.parameters())
        clip = trainer.accelerator.clip_grad_norm_
        seen.append([clip(params[:1], float("inf")).item(), clip(params, 2.).item(),
                     clip(params, limit or float("inf"), norm_type=1.).item()])
        return before(*args, **kwargs)

    monkeypatch.setattr(callback, "on_pre_optimizer_step", pre_step)
    trainer.train()
    assert len(sink.records) == len(seen) == 4
    for row, norms in zip(sink.records, seen, strict=True):
        clipping = row["clipping"]
        calls = clipping["calls"]
        assert [call["norm"] for call in calls[-3:]] == norms
        assert [call["parameters"] for call in calls[-3:]] == [[0], [0, 1, 2, 3], [0, 1, 2, 3]]
        assert [call["norm_type"] for call in calls[-3:]] == [2., 2., 1.]
        if mixed:
            assert len(calls) == 3
            assert "omitted" not in clipping and clipping["incomplete"] == "unobserved"
        else:
            assert clipping["omitted"] == 0
            if limit:
                assert len(calls) == 4 and calls[0]["limit"] == limit


@pytest.mark.parametrize("extra", ["duplicate", "foreign"])
def test_trainer_scope_rejects_a_larger_observed_group(tmp_path, monkeypatch, extra):
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, clip_details=True)
    trainer = _trainer(tmp_path, Model(), callback, max_grad_norm=0., gradient_accumulation_steps=2)
    mixed = hasattr(transformers.trainer, "has_mixed_dtensor")
    if mixed:
        monkeypatch.setattr(transformers.trainer, "has_mixed_dtensor", lambda tensors: True)
    before = callback.on_pre_optimizer_step
    foreign = torch.nn.Parameter(torch.ones(1))
    foreign.grad = torch.ones_like(foreign)
    seen = []

    def pre_step(*args, **kwargs):
        params = list(trainer.model.parameters())
        params.append(params[0] if extra == "duplicate" else foreign)
        seen.append(trainer.accelerator.clip_grad_norm_(params, float("inf")).item())
        return before(*args, **kwargs)

    monkeypatch.setattr(callback, "on_pre_optimizer_step", pre_step)
    trainer.train()
    assert len(seen) == len(sink.records) == 4
    for row, norm in zip(sink.records, seen, strict=True):
        clipping = row["clipping"]
        assert clipping["calls"][-1]["norm"] == norm
        if mixed or transformers.__version__.startswith("4.47."):
            assert len(clipping["calls"]) == 1
            assert row["clip_grad_norm"] == pytest.approx(norm)
        if mixed:
            assert "omitted" not in clipping and clipping["incomplete"] == "unobserved"
        else:
            assert clipping["omitted"] == 0
