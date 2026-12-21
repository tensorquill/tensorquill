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
        dp_enabled=False, pp_enabled=False, dp_cp_enabled=False, dp_replicate_enabled=False, cp=1,
        activate_spmd=lambda **kw: nullcontext(), get_optional_mesh=lambda name: None)
    engine.garbage_collector = SimpleNamespace(run=lambda step: None)
    engine.device_memory_monitor = SimpleNamespace(
        get_peak_stats=lambda: SimpleNamespace(max_reserved_gib=0., max_reserved_pct=0.))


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
    patch.setattr(type(cfg.metrics), "build", lambda self, **kw: SimpleNamespace(
        color=None, gpu_peak_flops=1, ntokens_since_last_log=0, data_loading_times=[],
        step_last_log=None, should_log=lambda n: n == 1 or n % freq == 0, reset=lambda: None,
        log=lambda *args, **kwargs: None, close=lambda: None))
    return cfg


def checkpoints(cfg, *, load=-1, exclude=()):
    from torchtitan.components.checkpointer.dcp import CheckpointManager
    cfg.checkpointer = CheckpointManager.Config(
        interval=2, keep_latest_k=0, last_save_model_only=False,
        load_step=load, exclude_from_loading=list(exclude))
    return cfg


def attempt(patch, root, load, *, exclude=()):
    import tensorquill as tq
    from tensorquill.integrations.torchtitan import build_trainer

    cfg = checkpoints(config(patch, root), load=load, exclude=exclude)
    sink = tq.MemorySink()
    trainer = build_trainer(cfg, run_id="restart", sink=sink, record_folder=True)
    try:
        engine = trainer.engine
        loaded = engine.load_checkpoint()
        start = trainer.dataloader.cursor
        batches = trainer.microbatch_generator(trainer.dataloader)
        while trainer.should_continue_training():
            trainer.train_step(batches)
            if loaded:
                break
            engine.save_checkpoint(last_step=not trainer.should_continue_training())
        weight = engine.model_parts[0].layers[0].weight.item()
    finally:
        trainer.close()
    return {"cursor": start, "weight": weight, "steps": [r for r in sink.records if "seq" not in r]}


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys
    import pytest

    with pytest.MonkeyPatch.context() as patch:
        root = Path(sys.argv[1])
        (root / "restart.json").write_text(json.dumps(attempt(patch, root, 2)))
