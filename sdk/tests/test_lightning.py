import copy
import itertools
import sys
from collections import UserDict, defaultdict

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

L = pytest.importorskip("lightning.pytorch")

import tensorquill  # noqa: E402
from tensorquill.integrations.lightning import TensorQuillCallback  # noqa: E402
from test_batch_plan_capture import Embedded, groups  # noqa: E402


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


# ---- A batch plan: the rows of the batches that were trained --------------------------------------------


class Tokens(Embedded, L.LightningModule):
    """Trains on what `choose(session, batch_idx, batch)` makes of each batch, with no loss where that is None."""

    def __init__(self, callback, choose):
        super().__init__()
        self.callback, self.choose = callback, choose

    def training_step(self, batch, batch_idx):
        batch = self.choose(self.callback.session, batch_idx, batch)
        return None if batch is None else self(**batch)["loss"]

    def validation_step(self, batch, batch_idx):
        self(**batch)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


class Accumulating(L.strategies.SingleDeviceStrategy):
    """Accumulates on its own, as DeepSpeed does, so Lightning has it step on every batch."""

    handles_gradient_accumulation = True


def _tokens(rows, width=3):
    ids = torch.arange(rows * width).reshape(rows, width) % 8
    return {"input_ids": ids, "labels": ids}


def _sized(*rows):
    return [_tokens(n) for n in rows]


def _fit_tokens(tmp_path, module, batches, val=None, **options):
    options = {"max_epochs": 1, "accumulate_grad_batches": 2, **options}
    trainer = L.Trainer(default_root_dir=tmp_path, callbacks=[module.callback], logger=False, accelerator="cpu",
                        devices=1, num_sanity_val_steps=0, enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, **options)
    trainer.fit(module, DataLoader(batches, batch_size=None), val and DataLoader(val, batch_size=None))


def _same_as_plain(tmp_path, plan, batches, choose, *, limit=None, val=None):
    """The records of a fit on `batches`, two an update, each the same in every field and type as the one of a plain
    loop that tells the public session what it trained. `choose` may change its batch in place, so the loop states the
    rows of a copy taken before."""
    from test_integration_twins import assert_same_records

    fitted, plain = tmp_path / "fit.rank0.jsonl", tmp_path / "plain.rank0.jsonl"

    def options(path):
        return dict(run_id="rows", batch_plan=plan, sink=tensorquill.JsonlSink(path), capture="full", every=2,
                    system=False, heartbeat_seconds=None, stack_seconds=None, quiet=True)

    callback = TensorQuillCallback(**options(fitted))
    torch.manual_seed(0)
    _fit_tokens(tmp_path, Tokens(callback, choose), batches, val, limit_train_batches=limit,
                val_check_interval=1 if val else None)

    torch.manual_seed(0)
    model = Embedded()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    last = (limit or len(batches)) - 1
    with tensorquill.init(model, data_wait=True, **options(plain)) as session:
        held, total = 0, 0
        for index, batch in enumerate(itertools.islice(DataLoader(batches, batch_size=None), limit)):
            given = copy.copy(batch)
            trained = choose(session, index, batch)
            if trained is not None:
                loss = model(**trained)["loss"] / 2
                loss.backward()
                session.record_training_loss(loss)
                session.record_batch_rows(batch=given)
                held, total = held + 1, total + loss.detach()
            if index % 2 or index == last:
                session.record_microbatches(held)
                session.log({"train/loss": total})
                optimizer.step()
                optimizer.zero_grad()
                held, total = 0, 0
            for seen in val or ():
                with session.phase("eval"), torch.no_grad():
                    model(**seen)
                    session.tick()
    return assert_same_records(fitted, plain)


@pytest.mark.parametrize("batches, skip, options, rows, expected, states", [
    (_sized(1, 3, 2, 2), None, {}, 4, [[(2, 4, False)]] * 2, ("matched", "matched")),
    (_sized(1, 3, 2, 2, 3), None, {}, 4, [[(2, 4, False)]] * 2 + [[(1, 3, False)]], ("unavailable", "unavailable")),
    (_sized(1, 3, 2, 2, 1, 3), None, {"limit": 3}, 4, [[(2, 4, False)], [(1, 2, False)]],
     ("unavailable", "unavailable")),
    (_sized(1, 3, 2, 2), 0, {}, 4, [[(1, 3, False)], [(2, 4, False)]], ("unavailable", "unavailable")),
    (_sized(1, 3, 2, 2), None, {"val": _sized(5)}, 4, [[(2, 4, False)]] * 2, ("matched", "matched")),
    ([_tokens(1, width) for width in (4, 8, 6, 5)], None, {}, 2, [[(2, 2, False)]] * 2, ("matched", "matched")),
    ([_tokens(1), tuple(_tokens(3).values()), *_sized(2, 2)], None, {}, 4, [[(2, None, False)], [(2, 4, False)]],
     ("matched", "unavailable")),
], ids=["accumulated", "short last update", "limited pass", "skipped backward", "evaluated between", "packed rows",
        "custom batch"])
def test_lightning_batch_plan_rows_follow_backward(tmp_path, batches, skip, options, rows, expected, states):
    """A batch counts the rows its shape shows once its loss was back-propagated. The shape shows no example, no sample
    and no end of a pass, so a short last update stays unresolved, and rows it does not show are unknown."""
    def choose(session, index, batch):
        if index == skip:
            return None
        return batch if isinstance(batch, dict) else dict(zip(("input_ids", "labels"), batch))

    plan = {"microbatches": 2, "tail": "flush", "rows": rows}
    records = _same_as_plain(tmp_path, plan, batches, choose, **options)
    assert groups(records) == expected
    held = [g for r in records for g in r["batch_units"]["groups"]]
    assert {(g["pass"], g["examples"], g["indices"]) for g in held} == {(None, None, None)}
    assert not any("data" in r for r in records), "a row count is no data note"
    found = tensorquill.build_evidence(tmp_path / "fit.rank0.jsonl")["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == states


def test_lightning_explicit_units_take_precedence(tmp_path):
    """A batch that `training_step` notes itself keeps that note alone: the one row it cut out, the row's examples and
    the end of the pass. The shape speaks for the other batches, and says nothing of their examples."""
    def choose(session, index, batch):
        if index in (2, 3):
            return batch
        session.data([2 * index], epoch=0, batch_units={"rows": 1, "examples": 5, "pass_end": index == 4})
        return {key: value[:1] for key, value in batch.items()}

    plan = {"microbatches": 2, "tail": "flush", "rows": 2, "examples": 10}
    records = _same_as_plain(tmp_path, plan, _sized(2, 3, 1, 1, 4), choose)
    assert [r["batch_units"]["groups"] for r in records] == [
        [{"pass": "epoch:0", "n": 2, "rows": 2, "examples": 10, "indices": 2}],
        [{"pass": None, "n": 2, "rows": 2, "examples": None, "indices": None}],
        [{"pass": "epoch:0", "n": 1, "rows": 1, "examples": 5, "indices": 1, "end": True}]]
    found = tensorquill.build_evidence(tmp_path / "fit.rank0.jsonl")
    assert found["batch_plan"]["categories"]["grouping"]["state"] == "matched"
    assert found["batch_plan"]["categories"]["units"]["not_checked"] == ["batch_units_unknown"]
    assert [g["units"] for g in found["not_checked"] if g["check"] == "batch_units_unknown"] == [["examples"]]
    assert found["batch_plan"]["tails"] == {"legitimate": 1, "unresolved": 0}, "the end `training_step` stated"


@pytest.mark.parametrize("units, planned, rows, state", [
    (None, 6, 6, "matched"), ({"rows": 1}, 2, 2, "matched"), ({"rows": None}, 2, None, "unavailable"),
], ids=["not noted", "noted", "noted as unknown"])
def test_lightning_rows_are_the_step_s_input_unless_it_notes_them(tmp_path, units, planned, rows, state):
    """`training_step` trains one of the three rows it is given. A callback sees only the three, so a step that cuts
    its batch has to note the rows it trains. A note that leaves them unknown is not filled in from the shape."""
    def choose(session, index, batch):
        if units is not None:
            session.data([index], batch_units=units)
        return {key: value[:1] for key, value in batch.items()}

    plan = {"microbatches": 2, "tail": "flush", "rows": planned}
    records = _same_as_plain(tmp_path, plan, _sized(3, 3, 3, 3), choose)
    assert groups(records) == [[(2, rows, False)]] * 2
    found = tensorquill.build_evidence(tmp_path / "fit.rank0.jsonl")["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == ("matched", state)


@pytest.mark.parametrize("change", ["popped", "replaced"])
def test_lightning_rows_are_those_given_to_a_step_that_changes_its_batch(tmp_path, change):
    """`training_step` takes `input_ids` out of its batch, or puts the same tokens back as one row, and trains them all.
    The rows are those the batch had when the step began."""
    rows, tokens, batches = [], [], _sized(1, 3, 2, 2)

    def choose(session, index, batch):
        rows.append(len(batch["input_ids"]))
        if change == "popped":
            batch = {"input_ids": batch.pop("input_ids"), **batch}
        else:
            batch["input_ids"] = batch["input_ids"].reshape(1, -1)
        tokens.append(batch["input_ids"].flatten().tolist())
        return batch

    records = _same_as_plain(tmp_path, {"microbatches": 2, "tail": "flush", "rows": 4}, batches, choose)
    assert rows == [1, 3, 2, 2] * 2, "given to the steps of the fit, then of the plain loop"
    assert tokens == [batch["input_ids"].flatten().tolist() for batch in batches] * 2, "and all trained"
    assert groups(records) == [[(2, 4, False)]] * 2
    found = tensorquill.build_evidence(tmp_path / "fit.rank0.jsonl")["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == ("matched", "matched")


@pytest.mark.parametrize("case, planned, rows, state", [
    ("given", 2, 2, "matched"), ("turned", 2, 2, "matched"),
    ("wrapped", 2, 2, "matched"), ("overridden", 2, 2, "matched"), ("withheld", 4, None, "unavailable")])
def test_lightning_rows_are_those_a_plain_loop_states_of_the_same_batch(tmp_path, case, planned, rows, state):
    """Every step trains a copy of two rows of three tokens. One then turns its batch's `input_ids` in place, which
    leaves three rows of two there, and has still trained two. A `UserDict` gives its `input_ids` as a `dict` does, and
    so does a subclass whose own look-up finds them. One that refuses them has unknown rows, whatever it holds inside:
    here four rows that no step trains. The records are those of a plain loop that states the rows its step was given,
    and the weights those of a fit with capture off."""
    from test_integration_twins import assert_same_records

    class Overridden(UserDict):
        def __getitem__(self, key):
            return super().__getitem__(key)

    class Withheld(UserDict):
        def __getitem__(self, key):
            if key == "input_ids":
                raise KeyError(key)
            return super().__getitem__(key)

    def prepared(batch):
        ids = batch["input_ids"]
        if case == "wrapped":
            return UserDict(features=ids, input_ids=ids)
        if case == "overridden":
            return Overridden(features=ids, input_ids=ids)
        return Withheld(features=ids, input_ids=torch.zeros(4, 3)) if case == "withheld" else batch

    def loss_of(model, batch):
        ids = batch["features" if "features" in batch else "input_ids"]
        trained = ids.clone()
        loss = model(trained, trained)["loss"]
        if case == "turned":
            ids.transpose_(0, 1)
        seen.append((len(trained), len(ids)))
        return loss

    class Prepared(Tokens):
        def on_after_batch_transfer(self, batch, dataloader_idx):
            return prepared(batch)

        def training_step(self, batch, batch_idx):
            return loss_of(self, batch)

    def options(sink):
        return dict(run_id="rows", batch_plan={"microbatches": 1, "rows": planned}, sink=sink, capture="full", every=2,
                    system=False, heartbeat_seconds=None, stack_seconds=None, quiet=True)

    fitted, plain = tmp_path / "fit.rank0.jsonl", tmp_path / "plain.rank0.jsonl"
    seen, off = [], tensorquill.MemorySink()
    torch.manual_seed(0)
    model = Embedded()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with tensorquill.init(model, data_wait=True, **options(tensorquill.JsonlSink(plain))) as session:
        for batch in DataLoader(_sized(2, 2), batch_size=None):
            batch = prepared(batch)
            # The detached tensor keeps its shape when the step turns the batch's own.
            given = batch if isinstance(batch, UserDict) else {"input_ids": batch["input_ids"].detach()}
            loss = loss_of(model, batch)
            loss.backward()
            session.record_training_loss(loss)
            session.record_batch_rows(batch=given)
            session.record_microbatches(1)
            session.log({"train/loss": loss.detach()})
            optimizer.step()
            optimizer.zero_grad()

    for enabled, sink in ((False, off), (True, tensorquill.JsonlSink(fitted))):
        torch.manual_seed(0)
        module = Prepared(TensorQuillCallback(enabled=enabled, **options(sink)), None)
        _fit_tokens(tmp_path, module, _sized(2, 2), accumulate_grad_batches=1)
        assert torch.equal(module.net.weight, model.net.weight)
    assert not off.records
    assert seen == [(2, 3 if case == "turned" else 2)] * 6, "rows trained, then rows left in the batch's own tensor"
    records = assert_same_records(fitted, plain)
    assert groups(records) == [[(1, rows, False)]] * 2
    found = tensorquill.build_evidence(fitted)["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == ("matched", state)


@pytest.mark.parametrize("hook", ["callback", "module", "strategy"])
@pytest.mark.parametrize("start, given, units, incidents", [
    ((2, 3), (1, 6), {"state": "unavailable", "compared": 0, "not_checked": ["batch_pass_unknown"]}, []),
    ((1, 6), (2, 3), {"state": "mismatch", "compared": 1}, [(2, 4, "rows")]),
], ids=["joined", "split"])
def test_lightning_rows_are_those_left_after_every_start_hook(tmp_path, hook, start, given, units, incidents):
    """Lightning starts a batch with its callbacks in order, then the module, then the strategy, and only then calls
    `training_step`. One that comes after this callback gives both keys another shape, so the step trains other rows
    than the batch started with, and than the plan has. More rows than planned are a mismatch. Fewer stay unresolved,
    as the shape does not show the end of a pass. The records are those of a plain loop that states the rows it trains,
    and the weights those of a fit with capture off."""
    from test_integration_twins import assert_same_records

    batches, entered, off = [_tokens(*start), _tokens(*start)], [], tensorquill.MemorySink()
    fitted, plain = tmp_path / "fit.rank0.jsonl", tmp_path / "plain.rank0.jsonl"

    def reshape(by, batch):
        if by == hook:
            assert batch["input_ids"].shape == start
            batch.update({key: value.reshape(given) for key, value in batch.items()})

    class Later(L.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            reshape("callback", batch)

    class Reshaping(Tokens):
        def on_train_batch_start(self, batch, batch_idx):
            reshape("module", batch)

    class Starting(L.strategies.SingleDeviceStrategy):
        def on_train_batch_start(self, batch, batch_idx):
            reshape("strategy", batch)

    def choose(session, index, batch):
        entered.append(tuple(batch["input_ids"].shape))
        return batch

    def options(sink):
        return dict(run_id="rows", batch_plan={"microbatches": 2, "tail": "flush", "rows": 2 * start[0]}, sink=sink,
                    capture="full", every=2, system=False, heartbeat_seconds=None, stack_seconds=None, quiet=True)

    torch.manual_seed(0)
    model, total = Embedded(), 0
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with tensorquill.init(model, data_wait=True, **options(tensorquill.JsonlSink(plain))) as session:
        for index, batch in enumerate(DataLoader(batches, batch_size=None)):
            reshape(hook, batch)
            loss = model(**choose(session, index, batch))["loss"] / 2
            loss.backward()
            session.record_training_loss(loss)
            session.record_batch_rows(batch=batch)
            total = total + loss.detach()
            if index:
                session.record_microbatches(2)
                session.log({"train/loss": total})
                optimizer.step()

    for enabled, sink in ((False, off), (True, tensorquill.JsonlSink(fitted))):
        torch.manual_seed(0)
        callback = TensorQuillCallback(enabled=enabled, **options(sink))
        module, strategy = Reshaping(callback, choose), Starting("cpu")
        steps = strategy.training_step, module.training_step
        trainer = L.Trainer(default_root_dir=tmp_path, callbacks=[callback, Later()], strategy=strategy, logger=False,
                            accelerator="cpu", devices=1, max_epochs=1, accumulate_grad_batches=2,
                            enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
        trainer.fit(module, DataLoader(batches, batch_size=None))
        assert torch.equal(module.net.weight, model.net.weight)
        assert (strategy.training_step, module.training_step) == steps, "the fit leaves both as they were"
    assert not off.records
    assert entered == [given] * 6, "given to the steps of the plain loop, then of each fit"
    assert groups(tensorquill.load_records(fitted)) == [[(2, 2 * given[0], False)]]
    found = tensorquill.build_evidence(fitted)
    assert found["batch_plan"]["categories"]["grouping"] == {"state": "matched", "compared": 1}
    assert found["batch_plan"]["categories"]["units"] == units
    assert [(i["planned"], i["observed"], i["unit"]) for i in found["incidents"]
            if i["kind"] == "batch_plan_mismatch"] == incidents
    assert_same_records(fitted, plain)


def test_lightning_rows_are_unknown_after_a_start_hook_takes_the_input_ids_away(tmp_path):
    """The batch starts with two rows of `input_ids`, and the module's own start hook puts them under another key. The
    step is given no `input_ids`, so its rows are unknown. The two the batch started with do not stand in for them."""
    class Renaming(Tokens):
        def on_train_batch_start(self, batch, batch_idx):
            batch["features"] = batch.pop("input_ids")

    def choose(session, index, batch):
        return {"input_ids": batch["features"], "labels": batch["labels"]}

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 1, "rows": 2})
    _fit_tokens(tmp_path, Renaming(callback, choose), _sized(2), accumulate_grad_batches=1)
    assert groups(sink.records) == [[(1, None, False)]]
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == ("matched", "unavailable")


@pytest.mark.parametrize("options, asks", [
    ({"batch_plan": {"microbatches": 2, "tail": "flush", "rows": 4}}, True),
    ({"batch_plan": {"microbatches": 2, "tail": "flush"}}, False),
    ({}, False),
    ({"batch_plan": {"rows": 4}, "enabled": False}, False),
], ids=["rows", "counts alone", "no plan", "capture off"])
def test_lightning_asks_for_the_rows_of_a_batch_once_after_its_backward(tmp_path, monkeypatch, options, asks):
    """Not when the batch starts, not for one with no loss, and not at all unless the plan has rows."""
    done = []
    monkeypatch.setattr(tensorquill.Session, "record_batch_rows",
                        lambda self, *, batch: done.append(("rows", len(batch["input_ids"]))))

    class Watched(Tokens):
        def on_before_backward(self, loss):
            done.append("backward")

    def choose(session, index, batch):
        done.append(len(batch["input_ids"]))
        return None if index == 1 else batch

    callback = TensorQuillCallback(sink=tensorquill.MemorySink(), quiet=True, **options)
    _fit_tokens(tmp_path, Watched(callback, choose), _sized(1, 2, 3, 4))
    expected = [1, "backward", ("rows", 1), 2, 3, "backward", ("rows", 3), 4, "backward", ("rows", 4)]
    assert done == [event for event in expected if asks or type(event) is not tuple]


def test_rows_that_cannot_be_recorded_change_neither_the_fit_nor_its_counts(tmp_path, monkeypatch, caplog):
    """The session raises for every batch's rows, and a warning is an error. The weights are still those of a fit
    without TensorQuill, and each update keeps its count. Its rows are unknown."""
    import warnings

    def fail(*args, **kwargs):
        raise RuntimeError("row observation")

    class Unobserved(L.Callback):
        session = None

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 2, "tail": "flush", "rows": 4})
    control, module = [Tokens(each, lambda session, index, batch: batch) for each in (Unobserved(), callback)]
    module.load_state_dict(control.state_dict())
    _fit_tokens(tmp_path, control, _sized(1, 3, 2, 2))
    monkeypatch.setattr(tensorquill.Session, "record_batch_rows", fail)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _fit_tokens(tmp_path, module, _sized(1, 3, 2, 2))
    assert "could not record the rows" in caplog.text
    assert torch.equal(module.net.weight, control.net.weight)
    assert [r["microbatches"] for r in sink.records] == [2, 2]
    assert groups(sink.records) == [[], []]
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    assert found["grouping"] == {"state": "matched", "compared": 2}
    assert found["units"] == {"state": "unavailable", "compared": 0, "not_checked": ["batch_units_unknown"]}


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_lightning_explicit_units_outlive_rows_that_cannot_be_recorded(tmp_path, monkeypatch):
    """The session raises for the rows of the first update's two batches, and a warning is an error. `training_step`
    noted the two rows it trained of each, and those notes stand. The next update notes nothing and has the rows of its
    own batches alone. The weights are those of a fit without TensorQuill."""
    failed, record = [], tensorquill.Session.record_batch_rows

    def fail_first(self, **given):
        if self.next_step == 0:
            failed.append(given)
            raise RuntimeError("row observation")
        record(self, **given)

    def choose(session, index, batch):
        if index > 1:
            return batch
        if session is not None:
            session.data([index], epoch=0, batch_units={"rows": 2})
        return {key: value[:2] for key, value in batch.items()}

    sink, unobserved = tensorquill.MemorySink(), L.Callback()
    unobserved.session = None
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 2, "tail": "flush", "rows": 4})
    control, module = [Tokens(each, choose) for each in (unobserved, callback)]
    module.load_state_dict(control.state_dict())
    _fit_tokens(tmp_path, control, _sized(5, 6, 1, 3))
    monkeypatch.setattr(tensorquill.Session, "record_batch_rows", fail_first)
    _fit_tokens(tmp_path, module, _sized(5, 6, 1, 3))
    assert len(failed) == 2
    assert torch.equal(module.net.weight, control.net.weight)
    assert [r["microbatches"] for r in sink.records] == [2, 2]
    assert [r["batch_units"]["groups"] for r in sink.records] == [
        [{"pass": "epoch:0", "n": 2, "rows": 4, "examples": None, "indices": 2}],
        [{"pass": None, "n": 2, "rows": 4, "examples": None, "indices": None}]]
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == ("matched", "matched")


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("case", ["mapping", "user dict"])
def test_lightning_rows_of_a_batch_that_cannot_be_read_are_unknown(tmp_path, case):
    """The second of three batches raises when anything but `training_step` reads or copies it. The `UserDict` reads
    and trains as usual and raises for its `__dict__` alone. A warning is an error. The rows of that batch are unknown,
    not the two of the batch before it, and the third batch has its own. The weights are those of a fit without
    TensorQuill."""
    from collections.abc import Mapping

    class Sealed(Mapping):
        def __init__(self, batch):
            self.batch = batch

        def refuse(self, *args):
            raise RuntimeError("sealed batch")

        __getitem__ = __iter__ = __len__ = __copy__ = __deepcopy__ = refuse

    class SealedDict(UserDict):
        def __getattribute__(self, name):
            if name == "__dict__":
                raise RuntimeError("sealed batch")
            return super().__getattribute__(name)

    kind = Sealed if case == "mapping" else SealedDict

    class Sealing(Tokens):
        def on_after_batch_transfer(self, batch, dataloader_idx):
            return kind(batch) if len(batch["input_ids"]) == 3 else batch

    def choose(session, index, batch):
        return batch.batch if isinstance(batch, Sealed) else batch

    sink, unobserved = tensorquill.MemorySink(), L.Callback()
    unobserved.session = None
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 1, "rows": 2})
    control, module = [Sealing(each, choose) for each in (unobserved, callback)]
    module.load_state_dict(control.state_dict())
    for each in (control, module):
        _fit_tokens(tmp_path, each, _sized(2, 3, 2), accumulate_grad_batches=1)
    assert torch.equal(module.net.weight, control.net.weight)
    assert [r["microbatches"] for r in sink.records] == [1, 1, 1]
    before, sealed, after = groups(sink.records)
    assert before == after == [(1, 2, False)]
    assert [rows for _, rows, _ in sealed if rows is not None] == []
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    assert found["grouping"] == {"state": "matched", "compared": 3}
    assert found["units"] == {"state": "unavailable", "compared": 2, "not_checked": ["batch_units_unknown"]}


@pytest.mark.parametrize("case, held, state", [
    ("manual", [], "unavailable"), ("manual and noted", [(1, 2, False)], "matched"),
    ("LBFGS", [], "unavailable"), ("strategy", [], "unavailable")])
def test_lightning_rows_need_one_backward_a_batch(tmp_path, case, held, state):
    """Manual steps, a closure that runs again and a strategy that accumulates on its own leave the rows unknown, except
    where `training_step` notes them."""
    manual = case.startswith("manual")

    class Other(Tokens):
        automatic_optimization = not manual

        def training_step(self, batch, batch_idx):
            loss = super().training_step(batch, batch_idx)
            if not manual:
                return loss
            optimizer = self.optimizers()
            optimizer.zero_grad()
            self.manual_backward(loss)
            optimizer.step()

        def configure_optimizers(self):
            if case == "LBFGS":
                return torch.optim.LBFGS(self.parameters(), lr=0.1, max_iter=2)
            return super().configure_optimizers()

    def choose(session, index, batch):
        if case == "manual and noted":
            session.data([index], batch=batch)
        return batch

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"rows": 2})
    options = {"strategy": Accumulating("cpu")} if case == "strategy" else {"accumulate_grad_batches": 1}
    _fit_tokens(tmp_path, Other(callback, choose), _sized(2, 2), **options)
    assert groups(sink.records) == [held] * 2
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    assert found["units"]["state"] == state


class Cancelled(Tokens):
    """Leaves its first epoch at the second batch, in the middle of an update."""

    def on_train_batch_start(self, batch, batch_idx):
        return -1 if self.current_epoch == 0 and batch_idx == 1 else None


def test_a_cancelled_accumulation_adds_no_rows_to_the_next_update(tmp_path):
    """Lightning clears the gradients of an epoch left in the middle of an update, so that batch trained nothing. Its
    three rows are not the next update's, which has its own four."""
    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 2, "tail": "flush", "rows": 4})
    _fit_tokens(tmp_path, Cancelled(callback, lambda session, index, batch: batch), _sized(3, 1), max_epochs=2)
    record, = sink.records
    assert record["microbatches"] == 2
    assert groups([record]) == [[(2, 4, False)]]
    found = tensorquill.build_evidence(sink.records)
    assert found["batch_plan"]["categories"]["units"] == {"state": "matched", "compared": 1}
    assert not [i for i in found["incidents"] if i["kind"] == "batch_plan_mismatch"]


def test_rows_lost_after_a_cancelled_accumulation_are_unknown(tmp_path, monkeypatch):
    """The update after the cancelled batch cannot record its second batch's rows. The cancelled three and its own first
    three would pass for the rows of its two batches. They are unknown instead, the next update has its four, and the
    weights are those of a fit without TensorQuill."""
    asked, record = [], tensorquill.Session.record_batch_rows

    def lose_the_third(self, *, batch):
        asked.append(len(batch["input_ids"]))
        if len(asked) == 3:
            raise RuntimeError("row observation")
        record(self, batch=batch)

    sink, unobserved = tensorquill.MemorySink(), L.Callback()
    unobserved.session = None
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 2, "tail": "flush", "rows": 4})
    control, module = [Cancelled(each, lambda session, index, batch: batch) for each in (unobserved, callback)]
    module.load_state_dict(control.state_dict())
    _fit_tokens(tmp_path, control, _sized(3, 1), max_epochs=3)
    monkeypatch.setattr(tensorquill.Session, "record_batch_rows", lose_the_third)
    _fit_tokens(tmp_path, module, _sized(3, 1), max_epochs=3)
    assert asked == [3, 3, 1, 3, 1], "the cancelled batch, then two updates of two"
    assert torch.equal(module.net.weight, control.net.weight)
    assert [r["microbatches"] for r in sink.records] == [2, 2]
    lost, kept = groups(sink.records)
    assert 6 not in [rows for _, rows, _ in lost]
    assert kept == [(2, 4, False)]
    found = tensorquill.build_evidence(sink.records)
    units = found["batch_plan"]["categories"]["units"]
    assert (units["state"], units["compared"]) == ("unavailable", 1), "the second update alone is compared"
    assert not [i for i in found["incidents"] if i["kind"] == "batch_plan_mismatch"]


def test_lightning_rows_stay_unknown_where_the_step_draws_its_batches(tmp_path, monkeypatch):
    """With `training_step(self, dataloader_iter)` Lightning starts a step with the batch drawn in the step before, so
    the shape a callback is given is not the trained batch's. The batches are still counted."""
    started, trained, asked = [], [], []
    monkeypatch.setattr(tensorquill.Session, "record_batch_rows",
                        lambda self, *, batch: asked.append(batch and len(batch["input_ids"])))

    class Drawing(Tokens):
        def on_train_batch_start(self, batch, batch_idx):
            started.append(batch and len(batch["input_ids"]))

        def training_step(self, dataloader_iter):
            batch, _, _ = next(dataloader_iter)
            trained.append(len(batch["input_ids"]))
            return self(**batch)["loss"]

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 1, "rows": 4})
    _fit_tokens(tmp_path, Drawing(callback, None), _sized(4, 2, 4), accumulate_grad_batches=1)
    assert (started, trained, asked) == ([None, 4, 2], [4, 2, 4], [])
    assert [r["microbatches"] for r in sink.records] == [1, 1, 1]
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == ("matched", "unavailable")


@pytest.mark.parametrize("case, kept", [
    ("no loss", [True, False, False, False]), ("cancelled", [True, False, False]), ("raised", [True, False]),
    ("counts alone", [False, False, False, False])])
def test_lightning_lets_go_of_a_batch_with_no_backward(tmp_path, case, kept):
    """For a plan with rows the callback keeps a batch, or a copy of it, from its start to its backward. One that gets
    no backward is gone at the next hook: the batch's end, the epoch's where the batch cancelled it, or the end of a
    fit that raised."""
    seen = []

    class Untrained(Tokens):
        def look(self):
            held = list(vars(self.callback).values())
            held += [value for each in held if isinstance(each, dict) for value in each.values()]
            seen.append(any(value is self.batch or value is self.batch["input_ids"] for value in held))

        def on_train_batch_start(self, batch, batch_idx):
            self.batch = batch
            self.look()
            return -1 if case == "cancelled" else None

        def on_train_batch_end(self, outputs, batch, batch_idx):
            self.look()

        def on_train_epoch_end(self):
            self.look()

    def choose(session, index, batch):
        if case == "raised":
            raise RuntimeError("no loss")

    plan = {"microbatches": 1} if case == "counts alone" else {"rows": 2}
    module = Untrained(TensorQuillCallback(sink=tensorquill.MemorySink(), quiet=True, batch_plan=plan), choose)
    try:
        _fit_tokens(tmp_path, module, _sized(2))
    except RuntimeError:
        assert case == "raised"
    module.look()
    assert seen == kept


def test_a_closure_run_again_leaves_the_update_unknown(tmp_path):
    """An optimizer that clears the gradients of its first closure and runs it again, as a sharpness-aware one does,
    leaves only the last batch in the update. That is neither the two batches nor the four rows it was given."""
    class Rerun(torch.optim.SGD):
        def step(self, closure):
            closure()
            self.zero_grad()
            return super().step(closure)

    class Sharp(Tokens):
        def configure_optimizers(self):
            return Rerun(self.parameters(), lr=0.01)

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 2, "tail": "flush", "rows": 4})
    _fit_tokens(tmp_path, Sharp(callback, lambda session, index, batch: batch), _sized(1, 3, 2, 2))
    assert [r.get("microbatches") for r in sink.records] == [None, None]
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == ("unavailable", "unavailable")


@pytest.mark.parametrize("loss_name", ["train/loss", None])
def test_a_closure_run_again_by_optimizer_step_leaves_that_update_unknown(tmp_path, loss_name):
    """A module's `optimizer_step` may run the closure, clear the gradients and step with the closure again. Lightning
    announces the second run alone, and the update holds only its batch: neither the two batches nor the four rows. The
    next update runs its closure once and is known again. Both hold for a callback that logs no loss."""
    class Twice(Tokens):
        def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
            if batch_idx == 1:
                optimizer_closure()
                optimizer.zero_grad()
            optimizer.step(closure=optimizer_closure)

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, loss_name=loss_name,
                                   batch_plan={"microbatches": 2, "tail": "flush", "rows": 4})
    _fit_tokens(tmp_path, Twice(callback, lambda session, index, batch: batch), _sized(1, 3, 2, 2))
    assert [r.get("microbatches") for r in sink.records] == [None, 2]
    assert groups(sink.records) == [[], [(2, 4, False)]]
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    one_missing = {"state": "unavailable", "compared": 1, "not_checked": ["batch_count_unknown"]}
    assert (found["grouping"], found["units"]) == (one_missing, one_missing)


@pytest.mark.parametrize("update", [0, 1], ids=["first update", "later update"])
@pytest.mark.parametrize("by", ["module", "optimizer"])
def test_a_closure_run_again_over_explicit_notes_leaves_that_update_unknown(tmp_path, by, update):
    """`training_step` notes every batch, so the batch whose closure runs again is noted twice, and the gradients were
    cleared in between. The three notes are neither the update's batches nor its rows. Both are unknown, which is no
    mismatch, also where the update before it is known. The other updates keep their own two batches and four rows, and
    the weights are those of a fit without TensorQuill."""
    noted, again = [], 2 * update + 1

    class Once(torch.optim.SGD):
        steps = 0

        def step(self, closure):
            self.steps += 1
            if self.steps == update + 1:
                closure()
                self.zero_grad()
            return super().step(closure)

    class Twice(Tokens):
        def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
            if by == "module" and batch_idx == again:
                optimizer_closure()
                optimizer.zero_grad()
            optimizer.step(closure=optimizer_closure)

        def configure_optimizers(self):
            return Once(self.parameters(), lr=0.01) if by == "optimizer" else super().configure_optimizers()

    def choose(session, index, batch):
        if session is not None:
            noted.append(index)
            session.data([index], batch_units={"rows": len(batch["input_ids"])})
        return batch

    sink, unobserved = tensorquill.MemorySink(), L.Callback()
    unobserved.session = None
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 2, "tail": "flush", "rows": 4})
    control, module = [Twice(each, choose) for each in (unobserved, callback)]
    module.load_state_dict(control.state_dict())
    for each in (control, module):
        _fit_tokens(tmp_path, each, _sized(1, 3, 2, 2, 3, 1))
    assert noted == sorted([*range(6), again]), "one batch is noted twice"
    assert torch.equal(module.net.weight, control.net.weight)
    counts, held = [2, 2, 2], [[(2, 4, False)]] * 3
    counts[update], held[update] = None, []
    assert [r.get("microbatches") for r in sink.records] == counts
    assert groups(sink.records) == held
    found = tensorquill.build_evidence(sink.records)
    assert not [i for i in found["incidents"] if i["kind"] == "batch_plan_mismatch"]
    for name in ("grouping", "units"):
        judged = found["batch_plan"]["categories"][name]
        assert (judged["state"], judged["compared"]) == ("unavailable", 2), "the other two updates are compared"


def test_lightning_rows_are_not_made_up_for_a_missing_input_ids(tmp_path):
    """A batch may make up a key that is looked up, as a `defaultdict` does. One with no `input_ids` keeps the keys it
    has, and its rows are unknown, while its microbatch is still counted."""
    given, made = [], []

    def factory():
        made.append("input_ids")
        return torch.zeros(4, 3)

    class Features(Tokens):
        def on_after_batch_transfer(self, batch, dataloader_idx):
            given.append(defaultdict(factory, features=batch))
            return given[-1]

    sink = tensorquill.MemorySink()
    callback = TensorQuillCallback(sink=sink, quiet=True, batch_plan={"microbatches": 1, "rows": 4})
    _fit_tokens(tmp_path, Features(callback, lambda session, index, batch: batch["features"]), _sized(1),
                accumulate_grad_batches=1)
    assert made == []
    assert [list(batch) for batch in given] == [["features"]]
    assert groups(sink.records) == [[(1, None, False)]]
    found = tensorquill.build_evidence(sink.records)["batch_plan"]["categories"]
    assert (found["grouping"]["state"], found["units"]["state"]) == ("matched", "unavailable")


@pytest.mark.parametrize("algorithm, limit", [("norm", 0.), ("norm", 0.01), ("value", 0.01)])
def test_lightning_dispatch_preserves_the_observed_operation(tmp_path, algorithm, limit):
    def train(enabled):
        torch.manual_seed(18)
        module = Module()
        sink = tensorquill.MemorySink()
        trainer = _trainer(
            tmp_path, TensorQuillCallback(enabled=enabled, sink=sink, clip_details=True), logger=False,
            gradient_clip_val=limit, gradient_clip_algorithm=algorithm, accumulate_grad_batches=2,
        )
        trainer.fit(module)
        return module, sink.records

    original = torch.nn.utils.clip_grad_value_
    expected, _ = train(False)
    actual, rows = train(True)
    assert torch.nn.utils.clip_grad_value_ is original
    assert expected.losses == actual.losses and len(rows) == 4
    for p, q in zip(expected.parameters(), actual.parameters(), strict=True):
        assert torch.equal(p, q)
    for row in rows:
        clipping = row["clipping"]
        assert clipping["omitted"] == 0 and "clip_calls" not in row
        if not limit:
            assert clipping["calls"] == []
            continue
        call, = clipping["calls"]
        assert (call["ordinal"], call["source"], call["source_version"], call["outcome"]) == (
            1, "torch", torch.__version__.split("+")[0], "completed")
        assert (call["algorithm"], call["limit"], call["parameters"]) == (algorithm, limit, [0, 1, 2, 3])
        assert "coefficient" not in call and "changed" not in call
        if algorithm == "value":
            assert "norm" not in call and "norm_type" not in call and "clip_grad_norm" not in row
        else:
            assert call["norm"] == pytest.approx(row["clip_grad_norm"])


def test_custom_lightning_clipping_without_a_public_norm_stays_unobserved(tmp_path):
    from lightning.pytorch.plugins.precision import Precision

    class Custom(Precision):
        def clip_grad_by_norm(self, optimizer, clip_val):
            for parameter in self.main_params(optimizer):
                parameter.grad.clamp_(-clip_val, clip_val)

    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink, clip_details=True), logger=False,
                       gradient_clip_val=0.1, plugins=[Custom()])
    trainer.fit(Module())
    assert len(sink.records) == 4
    for row in sink.records:
        assert row["clipping"] == {"version": 1, "incomplete": "unobserved", "calls": []}
        assert "clip_grad_norm" not in row


def test_amp_clipping_precedes_a_skipped_lightning_update(tmp_path):
    from lightning.pytorch.plugins.precision import MixedPrecision

    class Overflow(Module):
        def training_step(self, batch, batch_idx):
            loss = super().training_step(batch, batch_idx)
            return loss * float("inf") if batch_idx == 0 else loss

    def train(enabled):
        torch.manual_seed(7)
        model = Overflow()
        sink = tensorquill.MemorySink()
        scaler = torch.amp.GradScaler("cpu", init_scale=128.)
        trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink, clip_details=True, enabled=enabled),
                           logger=False, accumulate_grad_batches=2, gradient_clip_val=0.1,
                           plugins=[MixedPrecision("16-mixed", "cpu", scaler=scaler)])
        trainer.fit(model)
        return model, scaler.state_dict(), sink.records

    expected, scales, _ = train(False)
    actual, observed, rows = train(True)
    assert observed == scales
    for p, q in zip(expected.parameters(), actual.parameters(), strict=True):
        assert torch.equal(p, q)
    assert [r["step_skipped"] for r in rows] == [True, False, False, False]
    for row in rows:
        call, = row["clipping"]["calls"]
        assert call["source"] == "torch" and call["outcome"] == "completed"
        assert "optimizer" not in call and "coefficient" not in call and "changed" not in call
        if row["step_skipped"]:
            assert call["norm"] in ("nan", "inf")
        else:
            assert call["norm"] == pytest.approx(row["clip_grad_norm"])


@pytest.mark.parametrize("limit", [None, 0.])
def test_lightning_custom_configuration_runs_even_with_a_disabled_limit(tmp_path, limit):
    class Custom(Module):
        calls = 0

        def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
            self.calls += 1
            for parameter in self.parameters():
                parameter.grad.clamp_(-0.01, 0.01)

    module = Custom()
    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink, clip_details=True), logger=False,
                       gradient_clip_val=limit)
    trainer.fit(module)
    assert module.calls == len(sink.records) == 4
    assert all(row["clipping"] == {"version": 1, "calls": [], "incomplete": "unobserved"}
               for row in sink.records)


def test_lightning_discarded_clip_returns_keep_the_plain_loop_details():
    from lightning.pytorch.plugins.precision import Precision
    from test_integration_twins import exact

    def run(adapter):
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        sink = tensorquill.MemorySink()
        with tensorquill.init(model, auto_step=False, sink=sink, clip_details=True) as session:
            for value in (False, True):
                model.weight.grad = torch.tensor([[3.]])
                model.bias.grad = torch.tensor([4.])
                if adapter:
                    precision = Precision()
                    clip = precision.clip_grad_by_value if value else precision.clip_grad_by_norm
                    assert clip(optimizer, 1.) is None
                else:
                    clip = torch.nn.utils.clip_grad_value_ if value else torch.nn.utils.clip_grad_norm_
                    clip(model.parameters(), 1.)
                session.step()
        return [row["clipping"] for row in sink.records]

    plain = run(False)
    assert plain[0]["calls"][0]["norm"] == 5.
    assert plain[1]["calls"][0]["algorithm"] == "value"
    assert exact(run(True)) == exact(plain)


@pytest.mark.parametrize("limit", [None, 0.])
@pytest.mark.parametrize("plugin", [False, True])
def test_disabled_limits_do_not_skip_custom_clipping_methods(tmp_path, limit, plugin):
    from lightning.pytorch.plugins.precision import Precision

    calls = []

    def clip(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        calls.append(gradient_clip_val)
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad.clamp_(-0.01, 0.01)

    class CustomModule(Module):
        clip_gradients = clip

    class CustomPrecision(Precision):
        clip_gradients = clip

    sink = tensorquill.MemorySink()
    trainer = _trainer(tmp_path, TensorQuillCallback(sink=sink, clip_details=True), logger=False,
                       gradient_clip_val=limit, plugins=[CustomPrecision()] if plugin else [])
    trainer.fit(Module() if plugin else CustomModule())
    assert len(calls) == len(sink.records) == 4
    assert all(row["clipping"] == {"version": 1, "calls": [], "incomplete": "unobserved"}
               for row in sink.records)
