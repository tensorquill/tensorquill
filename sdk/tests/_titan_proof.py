"""Matched TorchTitan controls. Only the manual two-rank workers exercise the CUDA recipe."""

from dataclasses import replace

from torchtitan.components.checkpointer.dcp import CheckpointManager
from torchtitan.components.validator import Validator
from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel


def recipe(length, selector):
    cfg = llama3_debugmodel(seq_len=length)
    cfg.parallelism.data_parallel_shard_degree = 2
    cfg.training = replace(cfg.training, steps=7, disable_cuda_graphs=True, num_tokens_per_train_step=32 * length)
    cfg.optim.lr_scheduler = replace(cfg.optim.lr_scheduler, warmup_steps=1, decay_ratio=.5)
    cfg.checkpointer = CheckpointManager.Config(
        interval=2, keep_latest_k=0, last_save_model_only=False, enable_first_step_checkpoint=True, load_step=selector)
    cfg.validator = Validator.Config(freq=2, steps=1, dataloader=replace(cfg.dataloader))
    cfg.metrics.log_freq = 2
    cfg.debug.seed, cfg.debug.deterministic = 42, True
    return replace(cfg)


def check_recipe(cfg, length, selector):
    from torchtitan.models.common.attention.attention import VarlenInnerAttention
    from torchtitan.models.llama3.model import Llama3Model

    model, train, mesh = cfg.model, cfg.training, cfg.parallelism
    assert length in (128, 64) and type(model) is Llama3Model.Config
    assert (model.dim, model.vocab_size, len(model.layers)) == (256, 2048, 6)
    assert all(layer.attention.n_heads == 16 and isinstance(layer.attention.inner_attention, VarlenInnerAttention.Config)
               for layer in model.layers), "varlen attention"
    assert model.local_compile_regions == ["loss", "fused_binary_activation", "rope"], (
        "expected loss, fused_binary_activation and rope", model.local_compile_regions)
    assert train.max_context_length == model.max_context_length == length
    assert train.steps == 7 and train.num_tokens_per_microbatch_per_dp_rank == 8 * length
    assert train.num_tokens_per_train_step == 32 * length, "accumulation must cover two groups per rank"
    assert (mesh.data_parallel_shard_degree, mesh.data_parallel_replicate_degree) == (2, 1)
    assert (mesh.tensor_parallel_degree, mesh.pipeline_parallel_degree, mesh.context_parallel_degree,
            mesh.expert_parallel_degree) == (1, 1, 1, 1)
    assert (train.dtype, train.mixed_precision_param, train.mixed_precision_reduce) == ("float32", "bfloat16", "float32")
    assert train.disable_cuda_graphs and not cfg.optim.enable_cuda_graph
    assert cfg.debug.deterministic and cfg.debug.seed == 42 and not cfg.debug.batch_invariant
    assert cfg.loss.num_chunks == 8 and cfg.activation_remat is not None
    assert cfg.dataloader.max_num_documents == 16 and not cfg.dataloader.shuffle and cfg.dataloader.repeat
    adam, = cfg.optim.optimizer.optimizers
    assert adam.fused and (adam.lr, adam.betas, adam.eps, adam.weight_decay) == (.0008, (.9, .95), 1e-8, .1)
    assert cfg.metrics.log_freq == 2
    assert cfg.validator and (cfg.validator.freq, cfg.validator.steps) == (2, 1), "validator"
    save = cfg.checkpointer
    assert save and save.interval == 2 and save.enable_first_step_checkpoint, "checkpointer"
    assert save.async_mode == "disabled" and not save.last_save_model_only, "synchronous full DCP"
    assert save.load_step == selector and not save.exclude_from_loading and not save.last_save_in_hf


def collator(size, context):
    import grain
    from torchtitan.components.data.collators import TextCollator
    from torchtitan.components.data.types import DatasetBuildContext

    return TextCollator.Config().build(context=DatasetBuildContext(
        tokenizer=None, max_context_length=context, num_tokens_per_microbatch=size, read_options=grain.ReadOptions()))


def folded_groups():
    import numpy as np
    from torchtitan.components.data.dataset import TextSequence

    collate = collator(8, 4)
    first = TextSequence(input_ids=np.array([8, 1, 2]), labels=np.array([1, -100, 3]))
    second = TextSequence(input_ids=np.array([4, 6, 0]), labels=np.array([6, 1, -100]),
                          padding_mask=np.array([False, False, True]))
    short = TextSequence(input_ids=np.array([2, 2, 2]), labels=np.array([2, -100, 1]))
    return collate, collate([first, second]), collate([short]), short


def batches(values):
    from _titan_cpu import Inputs

    class Batches(Inputs):
        def __iter__(self):
            while self.cursor < len(self.values):
                self.cursor += 1
                yield self.values[self.cursor - 1]

    return Batches(values)


def train_folded(patch, root, a, b):
    import torch
    import tensorquill as tq
    from _titan_cpu import config, validation
    from tensorquill.integrations.torchtitan import build_trainer

    cfg = validation(patch, config(patch, root))
    cfg.training = replace(cfg.training, num_tokens_per_microbatch_per_dp_rank=8, num_tokens_per_train_step=16)
    sink = tq.MemorySink()
    trainer = build_trainer(cfg, sink=sink, every=2, weights=1, probe=torch.full((8,), 98), probe_every=1)

    def masked(output, labels, global_loss_token_counts=None):
        total = output.flatten()[labels != -100].sum()
        return (total if global_loss_token_counts is None else total / global_loss_token_counts), {}

    trainer.engine.loss_fn = masked
    trainer.dataloader = batches([a, b, b, b, a])
    try:
        trainer.train()
        weight = trainer.engine.model_parts[0].layers[0].weight.item()
    finally:
        trainer.close()
    return [r for r in sink.records if "seq" not in r], weight
