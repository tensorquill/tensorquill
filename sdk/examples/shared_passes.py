"""Measure three uses of the same block with two different assignment distributions."""

import torch
from torch import nn

import tensorquill as tq


class Router(nn.Module):
    def forward(self, x):
        return (x[:, 0] < 0).long()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = Router()
        self.scale = nn.Parameter(torch.ones(2))

    def forward(self, x):
        return x * self.scale[self.gate(x), None]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()

    def forward(self, x):
        return self.block(x) + self.block(x * 2) + self.block(-x * 3)


if __name__ == "__main__":
    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, layers=["block"],
                 routers={"block.gate": tq.Router(2, point="requested")},
                 passes=tq.Passes("block", expected=3, same_population=True)):
        x = torch.tensor([[1.]] * 8 + [[-1.]] * 2)
        model(x).square().mean().backward()
        optimizer.step()
    row, = sink.records
    detail = tq.pass_diagnostics(row)
    assert detail["not_checked"] == []
    activation, routing = detail["targets"]
    assert abs(activation["pairs"][0]["ratio"] - 3) < 1e-6
    assert routing["pairs"][0]["changes"] == [-6, 6]
    assert routing["pairs"][0]["distance"] == .6
    for target in detail["targets"]:
        print(target["name"], target["pairs"][0])
