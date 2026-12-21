"""Fresh CPU process for one arm. There is no attention kernel or distributed runtime here."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from torchtitan.components.data.dataset import TextSequence
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.distributed.local_compile import apply_local_compile
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.training_engine import TrainingEngine

from _titan_cpu import Scale, checkpoints, config, model, validation
from _titan_proof import batches, collator, history, records, train
from _titan_regions import Trace
import tensorquill as tq


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        weights = torch.randn(32, 4)
        weights[31].fill_(4.)
        self.weight = nn.Parameter(weights)
        self.activation = SwiGLU.Config().build()

    def forward(self, tokens, rope):
        x = nn.functional.embedding(tokens, self.weight).unsqueeze(1)
        q, k = rope(x, x.clone(), torch.arange(len(tokens)))
        return self.activation(torch.cat((q, k), dim=1))


class Decoder(Scale):
    def __init__(self):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList([Block()])
        self.rope = ComplexRoPE.Config(dim=4, max_context_length=16).build()
        self.lm_head = nn.Linear(4, 2, bias=False)
        nn.init.zeros_(self.lm_head.weight)

    def forward(self, tokens):
        return self.layers[0](tokens, self.rope)


def initialize(engine, **kwargs):
    model(engine, **kwargs)
    apply_local_compile(engine.model_config.local_compile_regions)
    decoder = Decoder()
    engine.model_cls = Decoder
    engine.model_parts = [decoder]
    engine.loss_fn = ChunkedLossWrapper.Config().build()
    engine.loss_fn.set_lm_head(decoder.lm_head)


def run(arm):
    report = history(arm, 0, -1, 16)
    trace = Trace()
    torch.use_deterministic_algorithms(True)
    patch = pytest.MonkeyPatch()
    cfg = checkpoints(validation(patch, config(patch, Path.cwd())))
    cfg.debug.seed, cfg.debug.deterministic = 42, True
    cfg.training = replace(cfg.training, steps=7, num_tokens_per_microbatch_per_dp_rank=16, num_tokens_per_train_step=32)
    cfg.optim.lr_scheduler = replace(cfg.optim.lr_scheduler, total_steps=7)
    cfg.checkpointer.enable_first_step_checkpoint = True
    patch.setattr(TrainingEngine, "_initialize_model", initialize)
    collate = collator(16, 16)
    groups = []
    for i in range(14):
        values = np.arange(15 - i % 3) + i
        if i == 0:
            values[0] = 31
        labels = values % 2
        labels[1] = -100
        groups.append(collate([TextSequence(input_ids=values, labels=labels)]))
    patch.setattr(type(cfg.dataloader), "build",
                  lambda self, **kw: batches(groups if self is cfg.dataloader else groups[:1]))
    sink = tq.MemorySink()
    train(cfg, trace, report, sink)
    records(report, sink.records)
    torch.save(report, "report.pt")


if __name__ == "__main__":
    run(sys.argv[1])
