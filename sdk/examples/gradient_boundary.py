"""Record a finite forward with a singular derivative, then inspect the saved gradient norms."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

import tensorquill as tq


class Root(nn.Module):
    def forward(self, x):
        return x.sqrt()


def record(folder):
    def linear():
        layer = nn.Linear(2, 2, bias=False)
        nn.init.ones_(layer.weight)
        return layer

    model = nn.Sequential(linear(), linear(), nn.Sequential(Root(), linear()), linear())
    blocks = [
        {"index": i, "layer": str(i), "trainable": [f"{i}.{key}" for key, _ in block.named_parameters()],
         "frozen": []}
        for i, block in enumerate(model)
    ]
    layout = {"v": 1, "kind": "sequential", "scope": "full", "attempt": "all", "blocks": blocks}
    path = folder / "boundary.rank0.jsonl"
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with tq.init(model, run_id="boundary", sink=tq.JsonlSink(path), auto_step=False,
                 config={"tensorquill_gradient_layout": layout}, layers=[b["layer"] for b in blocks],
                 grads=True, quiet=True) as session:
        loss = model(torch.zeros(1, 2)).sum()
        session.record_training_loss(loss)
        loss.backward()
        optimizer.step()
        session.step(skipped=False)
    return path


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(tq.build_evidence(record(Path(directory)))["gradient_boundary"])
