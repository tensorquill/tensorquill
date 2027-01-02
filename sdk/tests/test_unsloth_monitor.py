"""Real offline SFT with the dedicated monitor. Optimized dispatch needs the separate CUDA trial."""

from pathlib import Path
import sys

import pytest


@pytest.fixture
def make_trainer(monkeypatch, tmp_path):
    for package in ("trl", "datasets", "peft", "transformers", "accelerate"):
        pytest.importorskip(package)
    from accelerate.state import GradientState

    # An interrupted DataLoaderShard can leave the last yielded batch in Accelerate's shared state.
    monkeypatch.setattr(GradientState(), "dataloader_references", [None])
    monkeypatch.setenv("TENSORQUILL_DIR", str(tmp_path / "records"))
    monkeypatch.delenv("UNSLOTH_ASYNC_CHECKPOINT", raising=False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from trl_sft_lora import build_trainer

    def make(name="fit"):
        trainer, _ = build_trainer(tmp_path / name, capture=False)
        trainer.train_dataset = trainer.train_dataset.select(range(5))
        return trainer

    return make


def test_monitor_owns_only_one_registration_even_when_interrupted(make_trainer):
    from tensorquill.integrations.huggingface import TensorQuillCallback
    from tensorquill.integrations.unsloth import monitor

    one, two = make_trainer(), make_trainer("second")
    before = list(one.callback_handler.callbacks)
    error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt) as raised:
        with monitor(one) as status, monitor(two) as other:
            assert status["attached"] and other["attached"]
            assert status["trainer"] == "SFTTrainer"
            assert status["import_order"] == status["patch_state"] == status["save_observed"] == "unknown"
            assert status["versions"]["trl"] == sys.modules["trl"].__version__
            with pytest.warns(RuntimeWarning, match="already") as warnings, monitor(one) as duplicate:
                assert duplicate["reason"] == "already_attached"
                assert len(one.callback_handler.callbacks) == len(before) + 1
            assert len(warnings) == 1
            raise error
    assert raised.value is error
    assert one.callback_handler.callbacks == before
    assert not any(isinstance(cb, TensorQuillCallback) for cb in two.callback_handler.callbacks)
    existing = TensorQuillCallback()
    one.add_callback(existing)
    with pytest.warns(RuntimeWarning, match="already"), monitor(one) as duplicate:
        assert not duplicate["attached"]
    assert one.callback_handler.callbacks == [*before, existing]


def test_save_reader_never_changes_async_eligibility(make_trainer, monkeypatch):
    from transformers import TrainerCallback
    from tensorquill.integrations.unsloth import monitor

    trainer = make_trainer()
    before = list(trainer.callback_handler.callbacks)
    assert all(type(cb).on_save is TrainerCallback.on_save for cb in before)
    for value, installed in ((" YeS ", False), ("0", True)):
        monkeypatch.setenv("UNSLOTH_ASYNC_CHECKPOINT", value)
        trainer._unsloth_async_checkpoint = installed
        with pytest.warns(RuntimeWarning, match="asynchronous"), monitor(trainer) as status:
            assert trainer.callback_handler.callbacks == before
            assert not status["attached"] and status["reason"] == "async_checkpoint"
            assert status["save_configured"] == "asynchronous"
            assert status["save_observed"] == "unknown"
            assert trainer._unsloth_async_checkpoint is installed
    with monitor(object(), enabled=False) as disabled:
        assert disabled == {"attached": False, "reason": "disabled"}
    with pytest.warns(RuntimeWarning, match="SFTTrainer"), monitor(object()) as refused:
        assert refused["reason"] == "unsupported_trainer"


def test_import_order_needs_a_positive_warning_and_patches_do_not_prove_dispatch(make_trainer, monkeypatch):
    from types import ModuleType
    from tensorquill.integrations.unsloth import monitor

    trainer = make_trainer()
    package = ModuleType("unsloth")
    monkeypatch.setitem(sys.modules, "unsloth", package)
    with monitor(trainer) as unknown:
        assert unknown["patch_state"] == unknown["import_order"] == "unknown"
    warning = "WARNING: Unsloth should be imported before [transformers] to ensure all optimizations are applied."
    package.__warningregistry__ = {(warning, UserWarning, 123): True}
    with pytest.warns(RuntimeWarning, match="Restart"), monitor(trainer) as conflict:
        assert conflict["import_order"] == "conflict"
        assert conflict["attached"]


def test_only_completed_sft_saves_restore_progress_and_rollback(make_trainer, tmp_path, monkeypatch):
    import json
    import tensorquill as tq
    from tensorquill.integrations.unsloth import monitor

    trainer = make_trainer()
    trainer.args.save_steps = 2
    folder = tmp_path / "fit" / "checkpoint-2"
    progress = folder / "tensorquill-progress.json"
    failure = OSError("after state write")
    sink = tq.MemorySink()

    def fail_after_state(*args, **kwargs):
        assert (folder / "trainer_state.json").is_file()
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr("transformers.trainer.rotate_checkpoints", fail_after_state)
        with pytest.raises(OSError) as raised, monitor(trainer, run_id="failed", sink=sink) as failed:
            trainer.train()
    assert raised.value is failure
    assert failed["save_observed"] == "unknown" and not progress.exists()
    assert not any("save" in row.get("checkpoint", {}) for row in sink.records)
    assert "training_step" not in vars(trainer) and "save_to_json" not in vars(trainer.state)

    with monitor(trainer, run_id="sft", config={"rank": 4}, record_folder=True) as complete:
        trainer.train()
    assert complete["save_observed"] == "synchronous"
    assert json.loads(progress.read_text())["state"]["next_step"] == 2
    config = json.loads((tmp_path / "records/sft.run.json").read_text())["config"]
    assert config["rank"] == 4 and config["tensorquill_unsloth"]["save_configured"] == "synchronous"
    rows = [json.loads(line) for line in (tmp_path / "records/sft.rank0.jsonl").read_text().splitlines()]
    saved = [r for r in rows if "save" in r.get("checkpoint", {})]
    assert saved[0]["step"] == 1 and saved[0]["checkpoint"]["save"]["folder"] == str(folder)
    assert [r["step"] for r in rows if r.get("scalars", {}).get("unsloth/save_synchronous") == 1] == [
        r["step"] for r in saved]
    for source in ("tensorquill", "trainer"):
        sink = tq.MemorySink()
        if source == "trainer":
            progress.unlink()
        resumed = make_trainer(source)
        with monitor(resumed, sink=sink, run_id="sft"):
            resumed.train(resume_from_checkpoint=str(folder))
        tail, = [row for row in sink.records if row.get("seq") is None]
        assert tail["step"] == 2 and tail["attempt"] != saved[0]["attempt"]
        assert tail["resume_position"]["source"] == source
        assert tail["resume_position"]["trainer_next_step"] == 2


def test_actual_short_window_overflow_and_filtered_loss_are_distinct(make_trainer):
    import math
    import torch
    from transformers import TrainerCallback
    import tensorquill as tq
    from tensorquill.integrations.unsloth import monitor

    trainer = make_trainer()
    assert trainer.args.device.type == "cpu"
    trainer.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=1.0)
    trainer.args.max_grad_norm = 0.05
    sink = tq.MemorySink()
    original = trainer.compute_loss
    seen, skips, grads = [], [], []

    def loss(model, inputs, *args, **kwargs):
        output = original(model, inputs, *args, **kwargs)
        if not model.training:
            return output
        if len(seen) == 2:
            output = output * float("nan")
        seen.append(float(output.detach()))
        return output

    class Control(TrainerCallback):
        def on_optimizer_step(self, args, state, control, optimizer, model, **kwargs):
            skips.append(optimizer.step_was_skipped)
            grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).norm().item())

    trainer.compute_loss = loss
    trainer.add_callback(Control())
    with monitor(trainer, sink=sink):
        trainer.train()
    rows = [r for r in sink.records if r.get("seq") is None]
    assert skips == [False, True, False] and len(seen) == 5
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert [r["microbatches"] for r in rows] == [2, 2, 1]
    assert [r["step_skipped"] for r in rows] == skips
    assert [r["diagnostic_context"]["outcome"] for r in rows] == ["applied", "skipped", "applied"]
    assert {r["diagnostic_context"]["budget"] for r in rows} == {3}
    assert [r["data"]["loss_tokens"] for r in rows] == [6, 6, 3]
    assert [r["batch_units"]["groups"][0]["examples"] for r in rows] == [2, 2, 1]
    assert [tq.training_loss(r)["contributions"] for r in rows] == [2, 2, 1]
    assert tq.training_loss(rows[1])["value"] == "nan"
    logs = [r["scalars"]["trainer/loss"] for r in sink.records if "trainer/loss" in r.get("scalars", {})]
    assert len(logs) == 3 and math.isfinite(logs[1])
    assert rows[0]["clip_grad_norm"] > 0.05 and grads[0] == pytest.approx(0.05, abs=1e-6)


@pytest.mark.parametrize("mode", ["packed", "padding_free", "missing"])
def test_independent_lengths_preserve_boundaries_examples_and_supervision(make_trainer, mode):
    import torch
    import tensorquill as tq
    from datasets import Dataset
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    from tensorquill.integrations.unsloth import monitor

    trainer = make_trainer(mode)
    trainer.args.remove_unused_columns = False
    # A genuine EOS with the same ID as the pad token is still supervised.
    documents = [[1, 8, 9, 2], [1, 2], [1, 7, 2]]
    targets = [[1, -100, 9, 2], [1, 2], [1, 7, 2]]
    counts = [4, 2, 3]
    if mode == "packed":
        ids, labels = [documents[0] + documents[1], documents[2]], [targets[0] + targets[1], targets[2]]
        data = dict(input_ids=ids, labels=labels, seq_lengths=[[4, 2], [3]])
    else:
        data = dict(input_ids=documents, labels=targets)
    trainer.train_dataset = Dataset.from_dict(data)
    trainer._train_batch_size = trainer.args.per_device_train_batch_size = len(data["input_ids"])
    collator = DataCollatorForLanguageModeling(pad_token_id=2, padding_free=True, pad_to_multiple_of=4)
    trainer.data_collator = collator
    original = collator.torch_call
    captured = []

    def with_lengths(examples):
        batch = original(examples)
        if mode != "missing":
            lengths = [length for row in examples for length in row.get("seq_lengths", [len(row["input_ids"])])]
            batch["packed_seq_lengths"] = torch.tensor(lengths, dtype=torch.int32)
        captured.append(batch.copy())
        return batch

    collator.torch_call = with_lengths
    if mode == "packed":
        collator._unsloth_packing_wrapped = True
    else:
        collator._unsloth_padding_free_lengths_wrapped = True
    sink = tq.MemorySink()
    with monitor(trainer, sink=sink) as status:
        trainer.train()
    row, = [r for r in sink.records if r.get("seq") is None]
    assert row["data"]["loss_tokens"] == 5
    assert row["batch_units"]["groups"][0]["rows"] == 1
    note, = row["data"]["packed"]
    if mode == "missing":
        assert note["position"]["reasons"] == ["packed_layout_untrusted"]
        assert row["batch_units"]["groups"][0]["examples"] is None
        assert "pad_tokens" not in row["data"]
        return
    assert status["batching"] == mode
    assert row["batch_units"]["groups"][0]["examples"] == 3
    assert row["data"]["non_pad_tokens"] == 9 and row["data"]["pad_tokens"] == 3
    assert note["first_token"] == {"checked": 2, "violations": 0, "reasons": []}
    assert note["position"] == {"checked": 9, "violations": 0, "reasons": []}

    batch = captured[0]
    plain = tq.MemorySink()
    model = torch.nn.Linear(1, 1)
    with tq.init(model, auto_step=False, batch_plan={}, sink=plain) as session:
        session.data(batch=batch, packed={"lengths": [counts], "position_policy": "reset", "padding_side": "right"},
                     batch_units={"examples": 3}, input_tokens=12, loss_tokens=5, pad_tokens=3)
        session.step(microbatches=1)
    twin, = plain.records
    assert twin["data"]["packed"] == row["data"]["packed"]
    for key in ("input_tokens", "loss_tokens", "non_pad_tokens", "pad_tokens"):
        assert twin["data"][key] == row["data"][key]


def test_partial_attachment_and_external_replacement_preserve_training(make_trainer, monkeypatch):
    import warnings
    from transformers import TrainerCallback
    from tensorquill import MemorySink
    from tensorquill.integrations.unsloth import monitor

    trainer = make_trainer()
    before = list(trainer.callback_handler.callbacks)
    original = trainer.add_callback

    def add_then_raise(callback):
        original(callback)
        raise ValueError("failed after registration")

    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("error")
        patch.setattr(trainer, "add_callback", add_then_raise)
        with monitor(trainer) as unavailable:
            assert unavailable["reason"] == "attachment_failed"
            assert trainer.callback_handler.callbacks == before

    interrupt = KeyboardInterrupt()
    replacement = trainer.training_step

    class External(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            trainer.training_step = replacement
            raise interrupt

    external = External()
    trainer.add_callback(external)
    sink = MemorySink()
    with pytest.raises(KeyboardInterrupt) as raised, monitor(trainer, sink=sink):
        trainer.train()
    assert raised.value is interrupt and trainer.training_step is replacement
    assert trainer.callback_handler.callbacks == [*before, external]
    assert [r["step"] for r in sink.records if r.get("seq") is None] == [0]


def test_offline_example_records_real_attempts_without_loading_unsloth(tmp_path, make_trainer, monkeypatch):
    import json
    from unsloth_sft_lora import main

    assert "unsloth" not in sys.modules
    monkeypatch.setattr(sys, "argv", ["unsloth_sft_lora.py", "--cpu", "--output-dir", str(tmp_path / "demo")])
    main()
    assert "unsloth" not in sys.modules
    path = tmp_path / "records/unsloth-sft-lora.rank0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["microbatches"] for r in rows if r.get("seq") is None] == [2] * 19 + [1]
    assert (tmp_path / "demo/checkpoint-10/tensorquill-progress.json").is_file()
    from _unsloth_run import check_history
    steps = [r for r in rows if r.get("seq") is None]
    check_history(steps, 0, 20, "unpacked")
    wrong = [*steps[:9], {k: v for k, v in steps[9].items() if k != "checkpoint"}, *steps[10:]]
    with pytest.raises(AssertionError, match="^save"):
        check_history(wrong, 0, 20, "unpacked")


def test_only_compatible_host_lengths_can_count_documents_and_padding():
    from types import SimpleNamespace
    import torch
    from tensorquill.readers.unsloth import training_batch

    trainer = SimpleNamespace(data_collator=SimpleNamespace(_unsloth_padding_free_lengths_wrapped=True,
                                                           pad_to_multiple_of=None))
    tensor = torch.empty(2, dtype=torch.int32, device="meta")
    positions = torch.empty(1, 5, dtype=torch.long, device="meta")
    inputs = {"input_ids": positions, "position_ids": positions, "packed_seq_lengths": tensor}
    stats = {"input_tokens": 5, "loss_tokens": 2}
    for lengths in (None, (2, 3), (2, 4), (3, 0), (2, 2), (1, 2, 2), (True, 4)):
        tensor._unsloth_lengths_tuple = lengths
        measured, count, layout = training_batch(trainer, inputs, stats)
        if lengths == (2, 3):
            assert count == 2 and measured["pad_tokens"] == 0 and layout["lengths"] == [lengths]
        else:
            assert count is None and "pad_tokens" not in measured and "lengths" not in layout


def test_same_named_alternate_writer_cannot_publish_progress(make_trainer, tmp_path):
    from types import MethodType
    from transformers import Trainer
    import tensorquill as tq
    from tensorquill.integrations.unsloth import monitor

    def _save_checkpoint(self, model, trial):
        Trainer._save_checkpoint(self, model, trial)

    trainer = make_trainer()
    trainer._save_checkpoint = MethodType(_save_checkpoint, trainer)
    sink = tq.MemorySink()
    with monitor(trainer, sink=sink) as status:
        trainer.train()
    assert (tmp_path / "fit/checkpoint-3/trainer_state.json").exists()
    assert status["save_observed"] == "unknown"
    assert not (tmp_path / "fit/checkpoint-3/tensorquill-progress.json").exists()
    assert not any("save" in r.get("checkpoint", {}) for r in sink.records)


@pytest.mark.parametrize("boundary", ["attach", "begin", "close", "remove"])
def test_job_timeout_escapes_the_monitor_and_allows_reattachment(make_trainer, monkeypatch, boundary):
    import signal
    from tensorquill import MemorySink
    from tensorquill.integrations.huggingface import TensorQuillCallback
    from tensorquill.integrations.unsloth import monitor

    trainer = make_trainer()
    before = list(trainer.callback_handler.callbacks)
    alarm = TimeoutError("job deadline")

    def handler(signum, frame):
        raise alarm

    fired = False

    def interrupt():
        nonlocal fired
        if not fired:
            fired = True
            signal.raise_signal(signal.SIGUSR1)

    class InterruptedList(list):
        def __delitem__(self, index):
            interrupt()
            super().__delitem__(index)

    original = signal.signal(signal.SIGUSR1, handler)
    try:
        with monkeypatch.context() as patch:
            if boundary == "attach":
                add = trainer.add_callback

                def register(callback):
                    add(callback)
                    interrupt()

                patch.setattr(trainer, "add_callback", register)
            elif boundary == "begin":
                begin = TensorQuillCallback.on_train_begin

                def start(self, *args, **kwargs):
                    begin(self, *args, **kwargs)
                    interrupt()

                patch.setattr(TensorQuillCallback, "on_train_begin", start)
            elif boundary == "close":
                close = TensorQuillCallback.close

                def stop(*args, **kwargs):
                    raise RuntimeError("interrupted fit")

                def finish(self):
                    interrupt()
                    close(self)

                patch.setattr(trainer, "compute_loss", stop)
                patch.setattr(TensorQuillCallback, "close", finish)
            else:
                patch.setattr(trainer.callback_handler, "callbacks", InterruptedList(before))
            with pytest.raises(TimeoutError) as raised, monitor(trainer, sink=MemorySink()):
                if boundary == "begin":
                    trainer.train()
                elif boundary == "close":
                    with pytest.raises(RuntimeError, match="interrupted fit"):
                        trainer.train()
                    assert "training_step" in vars(trainer)
            assert raised.value is alarm
            assert trainer.callback_handler.callbacks == before
            assert "training_step" not in vars(trainer)
    finally:
        signal.signal(signal.SIGUSR1, original)
    with monitor(trainer) as retry:
        assert retry["attached"]


def test_graph_bucket_tail_is_not_a_verified_document(monkeypatch):
    from types import SimpleNamespace
    import torch
    from tensorquill.readers.unsloth import training_batch

    collator = SimpleNamespace(_unsloth_packing_wrapped=True)
    loader = SimpleNamespace(collate_fn=SimpleNamespace(_unsloth_bucket_collator=True, inner=collator))
    trainer = SimpleNamespace(data_collator=collator, args=SimpleNamespace(packing_strategy="bfd"),
                              callback_handler=SimpleNamespace(train_dataloader=loader))
    backend = SimpleNamespace(graph_bucket_length=lambda n: {28: 64, 100: 112}.get(n, n))
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", backend)
    for lengths in ((7, 7, 7, 7, 36), (60, 40, 12)):
        width = sum(lengths)
        ids = torch.empty(1, width, dtype=torch.long, device="meta")
        segments = torch.empty(len(lengths), dtype=torch.int32, device="meta")
        segments._unsloth_lengths_tuple = lengths
        inputs = {"input_ids": ids, "position_ids": ids, "packed_seq_lengths": segments}
        stats = {"input_tokens": width, "loss_tokens": 12}
        measured, count, layout = training_batch(trainer, inputs, stats)
        assert count is None and "lengths" not in layout
        assert measured == {"input_tokens": width, "loss_tokens": 12}

    loader.collate_fn = collator
    measured, count, layout = training_batch(trainer, inputs, stats)
    assert count == 3 and measured["pad_tokens"] == 0 and layout["lengths"] == [lengths]


def test_flattened_recipe_has_only_complete_seven_token_documents(tmp_path, monkeypatch):
    for name in ("trl", "datasets", "peft", "tokenizers", "transformers", "accelerate"):
        pytest.importorskip(name)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from unsloth_sft_lora import build_trainer
    import trl

    config = trl.SFTConfig

    def with_flex_default(**kwargs):
        if kwargs.get("pad_to_multiple_of") in (None, "auto"):
            kwargs["pad_to_multiple_of"] = 64
        return config(**kwargs)

    monkeypatch.setattr(trl, "SFTConfig", with_flex_default)
    for batching, docs in (("packed", 4), ("padding_free", 2)):
        trainer = build_trainer(tmp_path / batching, batching=batching)
        batches = list(trainer.get_train_dataloader())
        assert len(batches) == 39
        for batch in batches:
            assert batch["input_ids"].shape == (1, 7 * docs)
            assert batch["position_ids"].tolist() == [list(range(7)) * docs]
            assert batch["labels"].tolist() == [[-100, -100, -100, -100, 6, 7, 2] * docs]
