"""Use the installed Trainer, engine, optimizer and scheduler with a CPU model and host data."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch import nn

from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.optim import optim
from torchtitan.tools import utils
from torchtitan.training_engine import TrainingEngine
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

from _integration_training import run_metadata


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(1, 1, bias=False)])
        nn.init.ones_(self.layers[0].weight)

    def forward(self, x):
        return self.layers[0](x.float().reshape(-1, 1))

    def preprocess_inputs(self, batch, **kwargs):
        return batch["input"], batch["labels"], {}, {}

    @staticmethod
    def _register_optimizer_hooks(*args):
        pass


def objective(output, labels, global_loss_token_counts=None):
    total = output.sum()
    return (total if global_loss_token_counts is None else total / global_loss_token_counts), {}


class Inputs:
    def __init__(self, values):
        self.values = values
        self.cursor = 0

    def __iter__(self):
        while self.cursor < len(self.values):
            x = self.values[self.cursor]
            self.cursor += 1
            yield TokenizedTrainingMicrobatch(
                input=torch.full((2,), x), labels=torch.zeros(2, dtype=torch.long),
                padding_mask=torch.zeros(2, dtype=torch.bool), positions=torch.arange(2),
                loss_token_counts=torch.tensor(2), routing_token_counts=torch.tensor([2]))

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]

    def close(self):
        pass


def runtime(engine):
    engine.device = torch.device("cpu")
    engine.parallelism_context = SimpleNamespace(
        dp_enabled=False, pp_enabled=False, dp_cp_enabled=False, dp_replicate_enabled=False, cp=1, non_data_parallel_size=1,
        activate_spmd=lambda **kw: nullcontext(), get_optional_mesh=lambda name: None)
    engine.garbage_collector = SimpleNamespace(run=lambda step: None)
    engine.device_memory_monitor = SimpleNamespace(
        device_name="CPU", reset_peak_stats=lambda: None,
        get_peak_stats=lambda: SimpleNamespace(max_reserved_gib=0., max_reserved_pct=0., max_active_gib=0.,
                                               max_active_pct=0., num_alloc_retries=0, num_ooms=0))


def model(engine, **kwargs):
    engine.model_parts = [Scale()]
    engine.model_cls = Scale
    engine.num_flops_per_token = 1
    engine.loss_fn = objective
    engine.pp_has_first_stage = engine.pp_has_last_stage = True
    engine.state_dict_adapter = None


def config(patch, root, *, values=(1, 3, 1, 3, 1, 3, 99), freq=2):
    cfg = llama3_debugmodel(seq_len=32)
    cfg.dump_folder = str(root)
    cfg.training = replace(cfg.training, steps=3, num_tokens_per_microbatch_per_dp_rank=2,
                           num_tokens_per_train_step=4, disable_cuda_graphs=True)
    cfg.optim.optimizer.optimizers[0] = replace(
        cfg.optim.optimizer.optimizers[0], lr=0.25, betas=(0., 0.), eps=1e-8, weight_decay=0., fused=False)
    cfg.optim.lr_scheduler = replace(cfg.optim.lr_scheduler, total_steps=4, warmup_steps=0, decay_ratio=1.)
    patch.setattr(TrainingEngine, "_initialize_distributed_runtime", runtime)
    patch.setattr(TrainingEngine, "_initialize_model", model)
    patch.setattr(optim, "device_module", SimpleNamespace(empty_cache=lambda: None, is_initialized=lambda: False))
    patch.setattr(utils, "device_type", "cpu")
    patch.setattr(type(cfg.tokenizer), "build", lambda self, **kw: None)
    patch.setattr(type(cfg.dataloader), "build", lambda self, **kw: Inputs(values))
    cfg.metrics.log_freq = freq
    patch.setattr(utils, "get_peak_flops", lambda name: 1)
    return cfg


def checkpoints(cfg, *, load=-1, exclude=()):
    from torchtitan.components.checkpointer.dcp import CheckpointManager
    cfg.checkpointer = CheckpointManager.Config(
        interval=2, keep_latest_k=0, last_save_model_only=False,
        load_step=load, exclude_from_loading=list(exclude))
    return cfg


def attempt(patch, root, load, *, exclude=(), plan=None):
    import tensorquill as tq
    from tensorquill.integrations.torchtitan import build_trainer

    cfg = checkpoints(config(patch, root), load=load, exclude=exclude)
    import json

    cfg.checkpointer.enable_first_step_checkpoint = True
    path = root / f"attempt-{load}.jsonl"
    trainer = build_trainer(cfg, run_id="restart", every=2, grads=True, updates=True,
                            sink=tq.JsonlSink(path), record_folder=True, **({"batch_plan": plan} if plan else {}))
    try:
        engine = trainer.engine
        loaded = engine.load_checkpoint()
        start = trainer.dataloader.cursor
        batches = trainer.microbatch_generator(trainer.dataloader)
        while trainer.should_continue_training():
            trainer.train_step(batches)
            if exclude:
                break  # A partial load has no agreed remaining step count.
            if not loaded:
                engine.save_checkpoint(last_step=not trainer.should_continue_training())
        weight = engine.model_parts[0].layers[0].weight.item()
    finally:
        trainer.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return {"cursor": start, "weight": weight, "steps": [r for r in rows if "seq" not in r]}


def validation(patch, cfg):
    from torchtitan.components.validator import Validator
    import time
    from torchtitan import trainer

    cfg.validator = Validator.Config(freq=2, steps=1)
    patch.setattr(type(cfg.dataloader), "build",
                  lambda self, **kw: Inputs([8] if self is not cfg.dataloader else [1, 3] * 3))
    patch.setattr(trainer.dist_utils, "set_pg_timeouts", lambda **kw: None)
    patch.setattr(trainer, "time", SimpleNamespace(
        sleep=lambda seconds: None, perf_counter=time.perf_counter))
    patch.setattr(torch.distributed, "get_rank", lambda *a, **kw: 0)
    return cfg


def plain(root, freq, *, load=None, plan=None):
    import tensorquill as tq

    folder = root / "checkpoint"
    path = root / ("plain.jsonl" if load is None else f"plain-{load}.jsonl")
    start = 1 if load in (None, -1) else load + 1
    options = dict(run_id="twins" if load is None else "restart", every=2, grads=True, updates=True,
                   mirror_scalars=False, auto_step=False, clip_norm=False, start_step=start)
    if plan:
        # The first step is numbered 1, so the updates done before it are one fewer than its number.
        options.update(batch_plan=plan, completed_updates=start - 1)
    elif load is None:
        options.update(run_metadata())
    model = Scale()
    nn.init.constant_(model.layers[0].weight, (1., .75, .5625)[start - 1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.25, betas=(0., 0.), eps=1e-8, weight_decay=0.,
                                  fused=False)
    with tq.init(model, optimizers=[optimizer], sink=tq.JsonlSink(path), **options) as s:
        note = {"components": {}, "contents": {"state": "unavailable", "why": "layout"}}
        if start > 1:
            s.checkpoint_manifest({**note, "saved_after_step": load}, event="load", folder=folder / f"step-{load}")
        for n, rate in enumerate((.25, .1875, .125)[start - 1:], start):
            optimizer.zero_grad()
            total = torch.zeros(())
            for value in (1, 3):
                loss = model(torch.full((2,), value)).sum() / 4
                loss.backward()
                total.add_(loss.detach())
                s.data(input_tokens=2, pad_tokens=0, loss_tokens=2)
            s.record_grads()
            optimizer.param_groups[0]["lr"] = rate
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
            optimizer.step()
            s.record_updates(optimizer)
            s.record_grad_norm(norm, whole=True)
            s.log({"train/loss": total})
            s.step(step=n, lr=[rate], microbatches=2)
            if n == 1 or n % freq == 0:
                s.log({"loss_metrics/global_avg_loss": total.item(), "loss_metrics/global_max_loss": total.item()}, step=n, whole=True)
            if start == 1:
                with s.phase("checkpoint"):
                    if n in (2, 3) or load == -1:
                        s.checkpoint_manifest(note, folder=folder / f"step-{n}")
            if load is None and n in (1, 2):
                with s.phase("eval"), s.not_a_step(), torch.no_grad():
                    model.eval()
                    value = float(model(torch.full((2,), 8)).mean())
                    s.log({"validation_metrics/loss": value}, step=n, whole=True)
                    model.train()
    assert model.layers[0].weight.item() == .4375


def twin(patch, root, freq, plan=None):
    import tensorquill as tq
    from tensorquill.integrations.torchtitan import build_trainer

    plain(root, freq, plan=plan)
    cfg = validation(patch, checkpoints(config(patch, root, freq=freq)))
    # Keep the integration's twins.run.json separate from the plain loop's manifest.
    output = root if plan else root / "integration"
    actual = build_trainer(cfg, sink=tq.JsonlSink(output / "actual.jsonl"), every=2, grads=True,
                           updates=True, record_folder=True, run_id="twins",
                           **({"batch_plan": plan} if plan else run_metadata()))
    try:
        actual.train()
        assert actual.engine.model_parts[0].layers[0].weight.item() == .4375
    finally:
        actual.close()


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys
    import pytest

    with pytest.MonkeyPatch.context() as patch:
        root = Path(sys.argv[1])
        if len(sys.argv) == 2:
            (root / "restart.json").write_text(json.dumps(attempt(patch, root, 2)))
        elif sys.argv[2] == "rollback":
            (root / "rollback.json").write_text(json.dumps(attempt(patch, root, 1)))
        else:
            twin(patch, root, int(sys.argv[2]), json.loads(sys.argv[3]) if sys.argv[3:] else None)
