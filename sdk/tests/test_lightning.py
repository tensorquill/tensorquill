import sys

import pytest
import torch
from torch import nn

L = pytest.importorskip("lightning.pytorch")

import tensorquill  # noqa: E402
from tensorquill.integrations.lightning import TensorQuillCallback  # noqa: E402


class Module(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
        self.losses = []

    def training_step(self, batch, batch_idx):
        loss = self.net(batch).pow(2).mean()
        self.losses.append(loss.item())
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)

    def train_dataloader(self):
        torch.manual_seed(0)
        return torch.utils.data.DataLoader(torch.randn(64, 4), batch_size=8)


class RunLogger(L.loggers.Logger):
    """Stands in for MLFlowLogger: a `run_id` on rank 0."""

    name, version = "run-logger", "0"

    @property
    def run_id(self):
        # Only rank 0 knows the run, as with MLFlowLogger; other ranks must get it by broadcast.
        dist = torch.distributed
        on_rank_zero = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        return "mlflow-run-7" if on_rank_zero else None

    def log_metrics(self, metrics, step=None):
        pass

    def log_hyperparams(self, params, *args, **kwargs):
        pass


class GivenOnRankZero(TensorQuillCallback):
    """A `run_id=` on rank 0 only, as `run_id=wandb.run.id if wandb.run else None` gives."""

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            self.init_kwargs = {**self.init_kwargs, "run_id": "given-0"}
        super().on_fit_start(trainer, pl_module)


def _trainer(tmp_path, callback, **kwargs):
    return L.Trainer(
        default_root_dir=tmp_path, max_steps=4, callbacks=[callback], enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1, **kwargs,
    )


def test_callback_records_steps_clipping_and_loss(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sink = tensorquill.MemorySink()
    module = Module()
    trainer = _trainer(
        tmp_path, TensorQuillCallback(sink=sink, capture="full"), logger=RunLogger(),
        gradient_clip_val=1.0, accumulate_grad_batches=2,
    )
    trainer.fit(module)
    records = sink.records
    assert [r["step"] for r in records] == list(range(trainer.global_step)) == [0, 1, 2, 3]
    assert all(r["run_id"] == "mlflow-run-7" for r in records)
    assert all(r["clip_grad_norm"] > 0 and r["grad_norm"] > 0 for r in records)
    assert [tensorquill.training_loss(r)["contributions"] for r in records] == [2] * 4
    assert [r["training_loss"]["value"] for r in records] == [r["scalars"]["train/loss"] for r in records]
    # Each step's loss is the mean over its two accumulated microbatches.
    expected = [(a + b) / 2 for a, b in zip(module.losses[::2], module.losses[1::2])]
    assert [r["scalars"]["train/loss"] for r in records] == pytest.approx(expected, rel=1e-5)


def test_callback_without_a_tracker_writes_a_generated_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("MLFLOW_RUN_ID", "TORCHELASTIC_RUN_ID", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    trainer = _trainer(tmp_path, TensorQuillCallback(), logger=False)
    trainer.fit(Module())
    files = list((tmp_path / "tensorquill-out").glob("run-*.rank0.jsonl"))
    assert len(files) == 1 and len(tensorquill.load_records(files[0])) == 4


def test_callback_closes_the_session_when_fitting_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class Broken(Module):
        def training_step(self, batch, batch_idx):
            if batch_idx == 2:
                raise RuntimeError("boom")
            return super().training_step(batch, batch_idx)

    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    with pytest.raises(RuntimeError, match="boom"):
        _trainer(tmp_path, callback, logger=False).fit(Broken())
    assert callback.session is None
    # With a file, the end marker says the fit raised, not that it closed normally (row S4).
    from tensorquill.sink import read_end_marker

    path = tmp_path / "broken.rank0.jsonl"
    callback = TensorQuillCallback(sink=tensorquill.JsonlSink(path))
    with pytest.raises(RuntimeError, match="boom"):
        _trainer(tmp_path, callback, logger=False).fit(Broken())
    end = read_end_marker(path)
    assert (end["state"], end["outcome"], end["exception"]) == ("closed", "raised", "RuntimeError")


@pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")
def test_rank_zero_run_id_reaches_every_rank_under_ddp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    trainer = L.Trainer(
        default_root_dir=tmp_path, max_steps=3, callbacks=[TensorQuillCallback()], logger=RunLogger(),
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        accelerator="cpu", devices=2, strategy="ddp_spawn",
    )
    trainer.fit(Module())
    out = tmp_path / "tensorquill-out"
    assert sorted(p.name for p in out.glob("*.jsonl")) == ["mlflow-run-7.rank0.jsonl", "mlflow-run-7.rank1.jsonl"]
    for path in out.glob("*.jsonl"):
        assert [r["step"] for r in tensorquill.load_records(path)] == [0, 1, 2]


@pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")
def test_a_run_id_given_on_rank_zero_only_reaches_every_rank(tmp_path, monkeypatch):
    # Every rank takes the same path whatever it was given: before lane T1 the callback
    # broadcast only on ranks with no run_id, so rank 1 waited in a broadcast rank 0 skipped.
    from datetime import timedelta

    from lightning.pytorch.strategies import DDPStrategy

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    trainer = L.Trainer(
        default_root_dir=tmp_path, max_steps=3, callbacks=[GivenOnRankZero()], logger=RunLogger(),
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        accelerator="cpu", devices=2, strategy=DDPStrategy(start_method="spawn", timeout=timedelta(seconds=20)),
    )
    trainer.fit(Module())
    out = tmp_path / "tensorquill-out"
    assert sorted(p.name for p in out.glob("*.jsonl")) == ["given-0.rank0.jsonl", "given-0.rank1.jsonl"]
    for path in out.glob("*.jsonl"):
        assert [r["step"] for r in tensorquill.load_records(path)] == [0, 1, 2]


# ---- Capture off: the callback takes a DisabledSession --------------------------------------------------


def test_callback_with_capture_off_fits_and_records_nothing(tmp_path, monkeypatch):
    """`TensorQuillCallback(enabled=False)`: the fit runs, validation and a checkpoint included, and no hook,
    file or loss is kept."""
    from tensorquill.disabled import DisabledSession

    monkeypatch.chdir(tmp_path)
    module = Module()
    module.val_dataloader = module.train_dataloader
    module.validation_step = lambda batch, batch_idx: None
    callback = TensorQuillCallback(enabled=False)
    trainer = L.Trainer(
        default_root_dir=tmp_path / "fit", max_steps=4, callbacks=[callback], enable_checkpointing=True,
        enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1, logger=False,
        val_check_interval=2, limit_val_batches=1,
    )
    seen = []
    original = TensorQuillCallback.on_fit_start

    def keep(self, trainer, pl_module):
        original(self, trainer, pl_module)
        seen.append(self.session)

    monkeypatch.setattr(TensorQuillCallback, "on_fit_start", keep)
    trainer.fit(module)
    assert trainer.global_step == 4 and isinstance(seen[0], DisabledSession)
    assert callback.session is None and callback._loss is None
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in module.modules())
    assert not (tmp_path / "tensorquill-out").exists()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device: MPS (CUDA was not tried)")
def test_losses_on_two_devices_before_one_optimizer_step_are_summed_without_raising():
    """AUDIT B-10: `on_before_backward` added the losses back-propagated for one optimizer step as given, so a
    one-element (not 0-dim) loss on the CPU and one on another device raised out of the fit's backward. Driven at the
    hook, not through a `Trainer`."""
    model = nn.Linear(4, 1)
    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    callback.session = tensorquill.init(model, sink=tensorquill.MemorySink())
    trainer = type("Trainer", (), {"precision_plugin": object()})()
    callback.on_before_backward(trainer, None, torch.ones(1))
    callback.on_before_backward(trainer, None, torch.full((1,), 2.0, device="mps"))
    assert float(callback._loss) == 3.0
    callback.session.close()


class LateRestore(L.strategies.SingleDeviceStrategy):
    """Use the checkpoint hook order of FSDP, DeepSpeed and model parallel on one CPU."""

    @property
    def restore_checkpoint_after_setup(self):
        return True


@pytest.mark.parametrize("late, start_step", [(False, None), (True, None), (True, 20)])
def test_a_resumed_fit_over_the_runs_records_is_not_warned_of(tmp_path, monkeypatch, late, start_step):
    """Both restoration orders must attach the load to the first resumed step, even with an override."""
    import warnings

    monkeypatch.chdir(tmp_path)
    for name in ("TENSORQUILL_DIR", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)

    def fit(max_steps, ckpt_path=None, **options):
        trainer = L.Trainer(
            default_root_dir=tmp_path, max_steps=max_steps, logger=False, enable_checkpointing=False,
            enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1,
            strategy=LateRestore("cpu") if late else "auto",
            callbacks=[TensorQuillCallback(run_id="pl-resume", quiet=True, **options)],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.fit(Module(), ckpt_path=ckpt_path)
        return trainer, [str(w.message) for w in caught if "numbers its steps from 0 again" in str(w.message)]

    trainer, said = fit(4)
    assert said == []
    trainer.save_checkpoint(tmp_path / "four.ckpt")
    options = {} if start_step is None else {"start_step": start_step}
    resumed, said = fit(6, tmp_path / "four.ckpt", **options)
    assert resumed.global_step == 6
    assert said == []
    path = tmp_path / "tensorquill-out" / "pl-resume.rank0.jsonl"
    rows = tensorquill.load_records(path, all_attempts=True)
    first = 4 if start_step is None else start_step
    assert [r["step"] for r in rows] == [0, 1, 2, 3, first, first + 1]
    assert [r["step"] for r in rows if "load" in r.get("checkpoint", {})] == [first]
    assert rows[4]["checkpoint"]["load"]["counters"]["global_step"] == 4


@pytest.mark.parametrize("abort", [False, True])
def test_pending_load_does_not_leak_into_a_new_fit_if_training_never_starts(tmp_path, abort):
    class RestoreCallback(TensorQuillCallback):
        def on_load_checkpoint(self, trainer, pl_module, checkpoint):
            super().on_load_checkpoint(trainer, pl_module, checkpoint)
            if abort:
                raise RuntimeError("restore failed")

    first = _trainer(tmp_path, TensorQuillCallback(enabled=False), logger=False)
    first.fit(Module())
    path = tmp_path / "complete.ckpt"
    first.save_checkpoint(path)
    sink = tensorquill.MemorySink()
    callback = RestoreCallback(sink=sink)
    trainer = _trainer(tmp_path, callback, logger=False, strategy=LateRestore("cpu"))
    if abort:
        with pytest.raises(RuntimeError, match="restore failed"):
            trainer.fit(Module(), ckpt_path=path)
    else:
        trainer.fit(Module(), ckpt_path=path)
    assert callback.session is None and not sink.records
    _trainer(tmp_path, callback, logger=False).fit(Module())
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    assert not any("load" in r.get("checkpoint", {}) for r in sink.records)


def test_the_old_name_update_adapters_fails_the_fit_as_an_invented_option_does(tmp_path, monkeypatch):
    """The callback hands its keywords to `init` when capture starts, so `update_adapters=` fails the fit there with the
    exception an option name `init` does not have gives, the message the same up to the name, and nothing recorded."""
    monkeypatch.chdir(tmp_path)
    said = {}
    for name in ("update_adapters", "made_up_option"):
        callback = TensorQuillCallback(updates=True, **{name: {torch.optim.SGD: lambda optimizer: {}}})
        with pytest.raises(TypeError) as raised:
            _trainer(tmp_path / name, callback, logger=False).fit(Module())
        assert f"'{name}'" in str(raised.value) and callback.session is None
        said[name] = (type(raised.value), str(raised.value).partition(f"'{name}'")[0])
    assert said["update_adapters"] == said["made_up_option"]
    assert not (tmp_path / "tensorquill-out").exists()


@pytest.mark.parametrize("late", [False, True])
def test_a_resumed_fit_records_the_note_taken_at_the_load_as_it_was_taken(tmp_path, monkeypatch, late):
    """The load is recorded through `Session.checkpoint_manifest` once the session exists: the note
    `load_manifest` took from Lightning's checkpoint and the `LightningModule`, with nothing read from the live
    optimizer (no `state_id`), in both restore orders."""
    from tensorquill.data import load_manifest

    monkeypatch.chdir(tmp_path)
    for name in ("TENSORQUILL_DIR", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)

    class AdamModule(Module):
        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=0.01)

    def fit(max_steps, ckpt_path=None):
        trainer = L.Trainer(
            default_root_dir=tmp_path, max_steps=max_steps, logger=False, enable_checkpointing=False,
            enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1,
            strategy=LateRestore("cpu") if late else "auto",
            callbacks=[TensorQuillCallback(run_id="pl-note", quiet=True)],
        )
        trainer.fit(AdamModule(), ckpt_path=ckpt_path)
        return trainer

    fit(4).save_checkpoint(tmp_path / "four.ckpt")
    fit(6, tmp_path / "four.ckpt")
    rows = tensorquill.load_records(tmp_path / "tensorquill-out" / "pl-note.rank0.jsonl", all_attempts=True)
    [load] = [r["checkpoint"]["load"] for r in rows if "load" in r.get("checkpoint", {})]
    checkpoint = torch.load(tmp_path / "four.ckpt", weights_only=False)
    assert "state_id" not in load
    assert load == load_manifest(checkpoint, AdamModule(), model_state=checkpoint["state_dict"])


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("errors", [False, True])
def test_a_checkpoint_whose_note_cannot_be_taken_records_no_load_and_the_fit_goes_on(
        tmp_path, monkeypatch, caplog, late, errors):
    """A checkpoint holding a mapping whose `items()` raises: `load_manifest` raises while it takes the note, so the
    callback records no load and says so once, and the resumed fit is still numbered from the checkpoint's
    `global_step`, in both restore orders, also with TensorQuill's warnings made errors."""
    import logging
    import warnings
    from collections.abc import Mapping

    monkeypatch.chdir(tmp_path)
    for name in ("TENSORQUILL_DIR", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)

    class ItemsRefused(Mapping):
        def __getitem__(self, key):
            raise KeyError(key)

        def __iter__(self):
            return iter(())

        def __len__(self):
            return 0

        def items(self):
            raise RuntimeError("items refused")

    class Refusing(Module):
        def on_load_checkpoint(self, checkpoint):
            checkpoint["odd"] = ItemsRefused()

    def fit(max_steps, module, ckpt_path=None):
        trainer = L.Trainer(
            default_root_dir=tmp_path, max_steps=max_steps, logger=False, enable_checkpointing=False,
            enable_progress_bar=False, enable_model_summary=False, accelerator="cpu", devices=1,
            strategy=LateRestore("cpu") if late else "auto",
            callbacks=[TensorQuillCallback(run_id="pl-refused", quiet=True)],
        )
        trainer.fit(module, ckpt_path=ckpt_path)
        return trainer

    fit(4, Module()).save_checkpoint(tmp_path / "four.ckpt")
    with warnings.catch_warnings(record=True) as caught, caplog.at_level(logging.WARNING, logger="tensorquill"):
        warnings.simplefilter("always")
        if errors:
            warnings.filterwarnings("error", message="TensorQuill")
        resumed = fit(6, Refusing(), tmp_path / "four.ckpt")
    assert resumed.global_step == 6
    rows = tensorquill.load_records(tmp_path / "tensorquill-out" / "pl-refused.rank0.jsonl", all_attempts=True)
    assert [r["step"] for r in rows] == [0, 1, 2, 3, 4, 5]
    assert not any("load" in r.get("checkpoint", {}) for r in rows)
    said = [str(w.message) for w in caught if "TensorQuill" in str(w.message)]
    said += [r.getMessage() for r in caplog.records if "TensorQuill" in r.getMessage()]
    assert len(said) == 1, said
    assert "items refused" in said[0] and "not recorded" in said[0]


def test_with_two_optimizers_each_batchs_losses_are_on_its_one_step(tmp_path, monkeypatch):
    """Manual optimization with two optimizers: the first ends the step, and the loss back-propagated for the
    second (`Session.is_follower`) is added to that step's."""
    monkeypatch.chdir(tmp_path)

    class TwoOptimizers(Module):
        def __init__(self):
            super().__init__()
            self.automatic_optimization = False
            self.pairs = []

        def training_step(self, batch, batch_idx):
            first, second = self.optimizers()
            losses = []
            for optimizer, loss in ((first, self.net(batch).pow(2).mean), (second, self.net(batch).abs().mean)):
                value = loss()
                optimizer.zero_grad()
                self.manual_backward(value)
                optimizer.step()
                losses.append(value.item())
            self.pairs.append(losses)

        def configure_optimizers(self):
            return [torch.optim.SGD(self.net[0].parameters(), lr=0.01),
                    torch.optim.Adam(self.net[2].parameters(), lr=0.01)]

    sink = tensorquill.MemorySink()
    module = TwoOptimizers()
    _trainer(tmp_path, TensorQuillCallback(sink=sink), logger=False).fit(module)
    assert [r["step"] for r in sink.records] == [0, 1] and len(module.pairs) == 2
    assert [r["scalars"]["train/loss"] for r in sink.records] == pytest.approx([a + b for a, b in module.pairs], rel=1e-5)


@pytest.mark.parametrize("errors", [False, True])
def test_manual_vector_loss_omits_the_optimizer_loss_and_training_continues(tmp_path, caplog, errors):
    import warnings

    class Manual(Module):
        def __init__(self):
            super().__init__()
            self.automatic_optimization = False

        def training_step(self, batch, batch_idx):
            optimizer = self.optimizers()
            optimizer.zero_grad()
            if batch_idx == 1:
                self.manual_backward(self.net(batch).mean())
            if batch_idx < 3:
                vector = self.net(batch[:2]).flatten().square()
                self.manual_backward(vector, torch.ones_like(vector))
            if batch_idx >= 2:
                scalar = self.net(batch).square().mean()
                self.manual_backward(scalar)
                self.losses.append(scalar.item())
            optimizer.step()

    sink = tensorquill.MemorySink()
    module = Manual()
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink), logger=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings("error" if errors else "always", message="TensorQuill")
        trainer.fit(module)
    assert trainer.global_step == 4
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    assert all(r["grad_norm"] > 0 for r in sink.records)
    assert all("train/loss" not in r.get("scalars", {}) for r in sink.records[:3])
    assert sink.records[3]["scalars"]["train/loss"] == pytest.approx(module.losses[-1])
    messages = caplog.messages if errors else [str(w.message) for w in caught]
    [notice] = [m for m in messages if "TensorQuill" in m and "train/loss" in m]
    assert "one element" in notice


@pytest.mark.parametrize("stage", ["validate", "test", "predict", "lr_find"])
def test_nonfit_restore_cannot_resume_a_fit(tmp_path, stage):
    import warnings

    class Unreadable(dict):
        def items(self):
            raise RuntimeError("non-fit checkpoint inspected")

    class Evaluated(Module):
        lr = 0.01

        def on_load_checkpoint(self, checkpoint):
            if self.trainer.state.fn != "fit":
                checkpoint["ignored"] = Unreadable({"a": 1})

        def validation_step(self, batch, batch_idx):
            return self.net(batch)

        test_step = predict_step = validation_step

        def val_dataloader(self):
            return self.train_dataloader()

        test_dataloader = predict_dataloader = val_dataloader

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    trainer = _trainer(tmp_path, callback, logger=False)
    model = Evaluated()
    if stage == "lr_find":
        from lightning.pytorch.tuner import Tuner

        Tuner(trainer).lr_find(model, num_training=10)
    else:
        source = _trainer(tmp_path, TensorQuillCallback(enabled=False), logger=False)
        source.fit(Module())
        path = tmp_path / "earlier.ckpt"
        source.save_checkpoint(path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(trainer, stage)(model, ckpt_path=path)
        assert not any("non-fit checkpoint inspected" in str(w.message) for w in caught)
    trainer.fit(model)
    assert trainer.global_step == 4
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    assert all("load" not in r.get("checkpoint", {}) for r in sink.records)


@pytest.mark.parametrize("scaled", [False, True])
def test_lightning_multi_optimizer_resume_axis(tmp_path, scaled):
    import warnings
    from lightning.pytorch.plugins.precision import MixedPrecision

    class Manual(Module):
        automatic_optimization = False

        def configure_optimizers(self):
            return [torch.optim.SGD(m.parameters(), lr=0.01) for m in (self.net[0], self.net[2])]

        def training_step(self, batch, batch_idx):
            for opt in self.optimizers():
                opt.zero_grad()
                self.manual_backward(self.net(batch).square().mean())
                opt.step()

    def fit(limit, path=None, **kwargs):
        sink = tensorquill.MemorySink()
        plugins = [MixedPrecision("16-mixed", "cpu", scaler=torch.amp.GradScaler("cpu"))] if scaled else []
        trainer = L.Trainer(default_root_dir=tmp_path, max_steps=limit, callbacks=[TensorQuillCallback(sink=sink, **kwargs)],
                            logger=False, accelerator="cpu", devices=1, plugins=plugins, enable_checkpointing=False,
                            enable_model_summary=False, enable_progress_bar=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.fit(Manual(), ckpt_path=path)
        assert trainer.global_step == limit
        assert all("microbatches" not in row for row in sink.records)
        return trainer, [r["step"] for r in sink.records], [w for w in caught if "multiple optimizers" in str(w.message)
                                                                          or "resume position" in str(w.message)]

    first, steps, said = fit(8)
    assert not said and steps == list(range(8 if scaled else 4))
    path = tmp_path / "both.ckpt"
    first.save_checkpoint(path)
    _, resumed, said = fit(12, path)
    expected = list(range(8, 12) if scaled else range(4, 6))
    assert resumed == expected and not said
    state = torch.load(path, weights_only=False)
    assert state["callbacks"][TensorQuillCallback().state_key]["next_step"] == len(steps)
    state["callbacks"].pop(TensorQuillCallback().state_key)
    legacy = tmp_path / "legacy.ckpt"
    torch.save(state, legacy)
    _, unknown, said = fit(12, legacy)
    assert not unknown and len(said) == 1
    _, manual, said = fit(12, legacy, start_step=len(steps))
    assert manual == expected and not said
    _, explicit, said = fit(12, path, start_step=len(steps))
    assert not said and explicit == list(range(8, 12) if scaled else range(4, 6))


def test_lightning_scaler_attempts(tmp_path):
    from lightning.pytorch.plugins.precision import MixedPrecision

    class Overflow(Module):
        def training_step(self, batch, batch_idx):
            loss = super().training_step(batch, batch_idx)
            return loss * float("inf") if batch_idx == 0 else loss

    sink = tensorquill.MemorySink()
    scaler = torch.amp.GradScaler("cpu", init_scale=128.)
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink), logger=False, accumulate_grad_batches=2,
                       plugins=[MixedPrecision("16-mixed", "cpu", scaler=scaler)])
    trainer.fit(Overflow())
    assert [r["step_skipped"] for r in sink.records] == [True, False, False, False]
    assert sink.records[0]["step_skipped_by"] == "scaler"
    assert [r.get("microbatches") for r in sink.records] == [2] * 4
    assert [r["grad_scale"] for r in sink.records] == [128., 64., 64., 64.]


def test_lightning_observed_microbatches(tmp_path):
    sink = tensorquill.MemorySink()
    trainer = L.Trainer(default_root_dir=tmp_path, max_epochs=1, limit_train_batches=5, accumulate_grad_batches=2,
                        callbacks=[TensorQuillCallback(sink=sink, loss_name=None)], logger=False,
                        accelerator="cpu", devices=1, enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False)
    trainer.fit(Module())
    assert trainer.global_step == 3
    assert [r.get("microbatches") for r in sink.records] == [2, 2, 1]
    assert all("data" not in r and "step_skipped" not in r for r in sink.records)


@pytest.mark.parametrize("late", [False, True])
def test_lightning_sanity_window(tmp_path, late):
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    phases = []

    class Validation(Module):
        def val_dataloader(self):
            return self.train_dataloader()

        def validation_step(self, batch, batch_idx):
            session = callback.session
            phases.append((self.trainer.sanity_checking, session.current_phase if session else None))
            if self.trainer.sanity_checking and session is not None:
                session.data([999], epoch=100)
            return self.net(batch)

    trainer = _trainer(tmp_path, callback, logger=False, val_check_interval=2, limit_val_batches=1,
                       num_sanity_val_steps=1, strategy=LateRestore("cpu") if late else "auto")
    trainer.fit(Validation())
    assert phases == [(True, "eval"), (False, "eval"), (False, "eval")]
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    assert all("data" not in r and r["microbatches"] == 1 for r in sink.records)


def test_failed_lightning_save_is_not_a_checkpoint(tmp_path, monkeypatch):
    from lightning.pytorch.plugins.io import TorchCheckpointIO

    def fail(*args, **kwargs):
        raise OSError("write refused")

    class Save(Module):
        def on_train_batch_end(self, outputs, batch, batch_idx):
            if batch_idx == 0:
                with pytest.raises(OSError, match="write refused"):
                    self.trainer.save_checkpoint(tmp_path / "failed.ckpt")

    monkeypatch.setattr(TorchCheckpointIO, "save_checkpoint", fail)
    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink), logger=False)
    trainer.fit(Save())
    assert trainer.global_step == len(sink.records) == 4
    assert not any("save" in r.get("checkpoint", {}) for r in sink.records)


def test_lightning_successful_checkpoint_parent(tmp_path):
    class Save(Module):
        def on_train_batch_end(self, outputs, batch, batch_idx):
            if batch_idx == 0:
                self.trainer.save_checkpoint(tmp_path / "one" / "earlier.ckpt")
                self.trainer.save_checkpoint(tmp_path / "two" / "weights.ckpt", weights_only=True)

    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink, record_folder=True), logger=False)
    save = trainer.strategy.save_checkpoint
    trainer.fit(Save())
    assert trainer.strategy.save_checkpoint == save
    from tensorquill.data_checks import record_saves

    saves = [s for r in sink.records for s in record_saves(r)]
    assert [(s["after_step"], s["folder"]) for s in saves] == [(0, str(tmp_path / "one")), (0, str(tmp_path / "two"))]
    assert "optimizer" in saves[0]["components"] and "optimizer" not in saves[1]["components"]
    again = tensorquill.MemorySink()
    resumed = _trainer(tmp_path, TensorQuillCallback(sink=again, record_folder=True), logger=False)
    resumed.fit(Module(), ckpt_path=tmp_path / "one" / "earlier.ckpt")
    assert again.records[0]["checkpoint"]["load"]["folder"] == str(tmp_path / "one")


@pytest.mark.parametrize("enabled", [True, False])
def test_lightning_final_logger_rows(tmp_path, enabled):
    class Metrics(Module):
        def training_step(self, batch, batch_idx):
            self.log("score", float(batch_idx), on_step=True, on_epoch=True)
            self.log("bar", 10., prog_bar=True, logger=False)
            self.log("private", 11., logger=False)
            return super().training_step(batch, batch_idx)

        def validation_step(self, batch, batch_idx):
            self.log("val", float(batch_idx), on_step=True, on_epoch=True)

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(metrics=True, start_step=8, sink=sink)
    loggers = [RunLogger(), RunLogger()] if enabled else []
    trainer = _trainer(tmp_path, callback, logger=loggers.copy() if enabled else False, log_every_n_steps=2,
                       accumulate_grad_batches=2, limit_val_batches=2)
    module = Metrics()
    trainer.fit(module, val_dataloaders=module.train_dataloader())
    assert trainer.loggers == loggers
    assert [r["step"] for r in sink.records if "seq" not in r] == [8, 9, 10, 11]
    rows = sorted((r for r in sink.records if "seq" in r), key=lambda r: r["seq"])
    expected = [(9, {"trainer/score_step": 3.}), (11, {"trainer/score_step": 7.}),
                (11, {"trainer/val_epoch": .5}), (11, {"trainer/score_epoch": 3.5})]
    assert [(r["step"], r["scalars"]) for r in rows] == (expected if enabled else [])
    assert all("whole" not in r for r in rows)


def test_observation_failures_leave_training_running(tmp_path, monkeypatch):
    import warnings

    def fail(*args, **kwargs):
        raise RuntimeError("count observation")

    control = Module()
    module = Module()
    module.load_state_dict(control.state_dict())
    _trainer(tmp_path, L.Callback(), logger=False).fit(control)
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    trainer = _trainer(tmp_path, callback, logger=False)
    monkeypatch.setattr(tensorquill.Session, "record_microbatches", fail)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trainer.fit(module)
    assert trainer.global_step == 4 and callback.session is None and not sink.records
    for actual, expected in zip(module.parameters(), control.parameters()):
        assert torch.equal(actual, expected)


def test_compiled_lightning_reuse_keeps_original_hooks(tmp_path):
    from test_per_block_compile import _hooks

    class Compiled(Module):
        def training_step(self, batch, batch_idx):
            return self.net(batch).square().mean()

    sink = tensorquill.MemorySink()
    model = Compiled()
    compiled = torch.compile(model, backend="eager")
    _trainer(tmp_path, TensorQuillCallback(sink=sink), logger=False).fit(compiled)
    initial = _hooks(model)
    again = _trainer(tmp_path, TensorQuillCallback(sink=sink), logger=False)
    with pytest.warns(RuntimeWarning, match="compiled model"):
        again.fit(model)
    assert again.global_step == 4 and _hooks(model) == initial
    assert [r["step"] for r in sink.records] == list(range(4))


def test_overlapping_lightning_fit_leaves_outer_session_open(tmp_path):
    sink = tensorquill.MemorySink()
    capture = TensorQuillCallback(sink=sink)
    inner = _trainer(tmp_path / "inner", capture, logger=False)

    class Outer(Module):
        def training_step(self, batch, batch_idx):
            if batch_idx == 0:
                session = capture.session
                inner.fit(Module())
                inner.save_checkpoint(tmp_path / "inner.ckpt")
                saved = torch.load(tmp_path / "inner.ckpt", weights_only=False, map_location="cpu")
                assert capture.state_key not in saved["callbacks"]
                assert capture.session is session and not session.closed
            return super().training_step(batch, batch_idx)

    outer = _trainer(tmp_path / "outer", capture, logger=False)
    outer.fit(Outer())
    assert inner.global_step == outer.global_step == 4 and capture.session is None
    inner.save_checkpoint(tmp_path / "reused.ckpt")
    saved = torch.load(tmp_path / "reused.ckpt", weights_only=False, map_location="cpu")
    assert capture.state_key not in saved["callbacks"]
    assert [r["step"] for r in sink.records] == list(range(4))


def test_unreadable_precision_plugin_cannot_interrupt_a_step():
    class Opaque:
        global_step = 0
        is_global_zero = False

        @property
        def precision_plugin(self):
            raise RuntimeError("plugin not available")

    trainer, module = Opaque(), Module()
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    optimizer = module.configure_optimizers()
    try:
        with pytest.warns(RuntimeWarning, match="scaler"):
            callback.on_train_start(trainer, module)
        loss = module.net(torch.ones(2, 4)).square().mean()
        callback.on_before_backward(trainer, module, loss)
        loss.backward()
        callback.on_before_optimizer_step(trainer, module, optimizer)
        optimizer.step()
    finally:
        callback.on_fit_end(trainer, module)
    assert len(sink.records) == 1 and "step_skipped" not in sink.records[0]
    assert "train/loss" not in sink.records[0].get("scalars", {})


def test_duplicate_lightning_registration_is_one_observer(tmp_path):
    class Validate(Module):
        def validation_step(self, batch, batch_idx):
            return self.net(batch)

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    trainer = L.Trainer(default_root_dir=tmp_path, max_steps=4, val_check_interval=4, limit_val_batches=1,
                        accelerator="cpu", devices=1, callbacks=[callback, callback], accumulate_grad_batches=2,
                        logger=False, enable_progress_bar=False, enable_model_summary=False, enable_checkpointing=False)
    model = Validate()
    trainer.fit(model, val_dataloaders=model.train_dataloader())
    assert [r.get("microbatches") for r in sink.records] == [2] * 4
    assert [r["scalars"]["train/loss"] for r in sink.records] == pytest.approx(
        [sum(model.losses[i:i + 2]) / 2 for i in range(0, 8, 2)])


def test_only_an_explicit_true_discloses_a_checkpoint_parent(tmp_path):
    class Save(Module):
        def on_train_batch_end(self, outputs, batch, batch_idx):
            if not batch_idx:
                self.trainer.save_checkpoint(tmp_path / "private.ckpt")

    sink = tensorquill.MemorySink()
    _trainer(tmp_path, TensorQuillCallback(sink=sink, record_folder="false"), logger=False).fit(Save())
    assert "folder" not in sink.records[0]["checkpoint"]["save"]
    again = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=again, record_folder=torch.ones(2))
    _trainer(tmp_path, callback, logger=False).fit(Module(), ckpt_path=tmp_path / "private.ckpt")
    assert "folder" not in again.records[0]["checkpoint"]["load"]


def test_directory_restore_keeps_mapping_without_guessing_a_file_parent(tmp_path):
    class Directory(L.strategies.SingleDeviceStrategy):
        def load_checkpoint(self, checkpoint_path, *args, **kwargs):
            return super().load_checkpoint(tmp_path / "shards" / "part.ckpt", *args, **kwargs)

    seed = L.Trainer(default_root_dir=tmp_path, max_steps=1, accelerator="cpu", devices=1,
                     enable_checkpointing=False, logger=False, enable_progress_bar=False, enable_model_summary=False)
    seed.fit(Module())
    seed.save_checkpoint(tmp_path / "shards" / "part.ckpt")
    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink, record_folder=True), logger=False,
                       strategy=Directory("cpu"))
    trainer.fit(Module(), ckpt_path=tmp_path / "shards")
    assert sink.records[0]["step"] == 1
    assert "folder" not in sink.records[0]["checkpoint"]["load"]


def test_epoch_cancel_cannot_add_discarded_loss_to_the_next_update(tmp_path):
    class Skip(Module):
        def on_train_batch_start(self, batch, batch_idx):
            if self.current_epoch == 0 and batch_idx == 1:
                return -1
            return None

        def training_step(self, batch, batch_idx):
            loss = super().training_step(batch, batch_idx)
            return loss + 50 if self.current_epoch == 0 else loss

    model = Skip()
    sink = tensorquill.MemorySink()
    trainer = L.Trainer(default_root_dir=tmp_path, accelerator="cpu", devices=1, callbacks=[TensorQuillCallback(sink=sink)],
                        max_epochs=2, limit_train_batches=2, accumulate_grad_batches=2, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(model)
    record, = sink.records
    assert len(model.losses) == 3 and record["microbatches"] == 2
    assert record["scalars"]["train/loss"] == pytest.approx(sum(model.losses[1:]) / 2)
    assert record["training_loss"]["value"] == record["scalars"]["train/loss"]


def test_lightning_keeps_both_private_checkpoint_saves(tmp_path):
    from lightning.pytorch.callbacks import ModelCheckpoint
    from tensorquill.data_checks import record_saves

    full = ModelCheckpoint(dirpath=tmp_path / "full", every_n_train_steps=1, save_top_k=-1)
    weights = ModelCheckpoint(dirpath=tmp_path / "weights", every_n_epochs=1, save_weights_only=True)
    sink = tensorquill.MemorySink()
    trainer = L.Trainer(default_root_dir=tmp_path, max_epochs=1, limit_train_batches=1, devices=1, accelerator="cpu",
                        callbacks=[TensorQuillCallback(sink=sink), full, weights], logger=False,
                        enable_model_summary=False, enable_progress_bar=False)
    trainer.fit(Module())
    saves = list(record_saves(sink.records[0]))
    assert len(saves) == 2 and all("folder" not in note for note in saves)
    assert ["optimizer" in note["components"] for note in saves] == [True, False]


def test_cleanup_cannot_mask_a_lightning_training_error(tmp_path):
    class Protected(L.strategies.SingleDeviceStrategy):
        def __delattr__(self, name):
            if name == "save_checkpoint":
                raise RuntimeError("cannot delete this method")
            super().__delattr__(name)

    class Broken(Module):
        def training_step(self, batch, batch_idx):
            raise RuntimeError("original training error")

    strategy = Protected("cpu")
    original = strategy.save_checkpoint
    callback = TensorQuillCallback(sink=tensorquill.MemorySink())
    trainer = _trainer(tmp_path, callback, strategy=strategy, logger=False)
    with pytest.raises(RuntimeError, match="original training error"):
        trainer.fit(Broken())
    assert strategy.save_checkpoint == original and callback.session is None


def test_unreadable_compiler_context_does_not_add_hooks_or_raise():
    class Unknown(Module):
        def __getattribute__(self, name):
            if name == "_compiler_ctx":
                raise RuntimeError("compiler unavailable")
            return super().__getattribute__(name)

    from types import SimpleNamespace

    model, sink = Unknown(), tensorquill.MemorySink()
    trainer = SimpleNamespace(global_step=0, precision_plugin=None, is_global_zero=False)
    callback = TensorQuillCallback(sink=sink)
    with pytest.warns(RuntimeWarning, match="compil"):
        callback.on_train_start(trainer, model)
    assert not model.net._forward_hooks
    callback.on_fit_end(trainer, model)


def test_lightning_omits_unconfirmed_async_saves_and_missing_backwards(tmp_path):
    from lightning.pytorch.plugins.io import AsyncCheckpointIO

    class Partial(Module):
        def training_step(self, batch, batch_idx):
            if batch_idx == 0:
                return None
            return super().training_step(batch, batch_idx)

        def on_train_batch_end(self, outputs, batch, batch_idx):
            if batch_idx == 1:
                self.trainer.save_checkpoint(tmp_path / "queued.ckpt")

    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink, record_folder=True), logger=False,
                       accumulate_grad_batches=2, plugins=[AsyncCheckpointIO()])
    trainer.fit(Partial())
    assert (tmp_path / "queued.ckpt").is_file()
    assert [r.get("microbatches") for r in sink.records] == [1, 2, 2, 2]
    assert all("checkpoint" not in r for r in sink.records)


def test_an_unfinished_backward_cannot_contribute_to_the_next_batch(tmp_path):
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink)
    trainer = _trainer(tmp_path, callback, logger=False)
    module = Module()
    opt = module.configure_optimizers()
    trainer.strategy.optimizers = [opt]
    callback.setup(trainer, module, "fit")
    callback.on_fit_start(trainer, module)
    try:
        callback.on_train_batch_start(trainer, module, None, 0)
        first = module.net[0].weight.sum() * 0 + 50
        callback.on_before_backward(trainer, module, first)
        first.backward()
        callback.on_after_backward(trainer, module)
        callback.on_train_batch_start(trainer, module, None, 1)
        callback.on_before_backward(trainer, module, torch.tensor(100.))
        with pytest.raises(RuntimeError, match="does not require grad"):
            torch.tensor(100.).backward()
        opt.zero_grad()
        callback.on_train_batch_start(trainer, module, None, 2)
        loss = module.net[0].weight.sum() * 0 + 3
        callback.on_before_backward(trainer, module, loss)
        loss.backward()
        callback.on_after_backward(trainer, module)
        callback.on_before_optimizer_step(trainer, module, opt)
        opt.step()
    finally:
        callback.on_fit_end(trainer, module)
    assert sink.records[0]["scalars"]["train/loss"] == 3
    assert tensorquill.training_loss(sink.records[0]) == {"value": 3., "name": "train/loss", "contributions": 1}
