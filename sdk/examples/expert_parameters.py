"""Run one local step with four experts and examine one unrequested expert."""

import torch
from torch import nn

import tensorquill as tq


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(2, 4, bias=False)
        self.experts = nn.Parameter(torch.ones(4, 1, 2))
        with torch.no_grad():
            self.router.weight.copy_(torch.tensor([[2., 0.], [0., 2.], [-1., 0.], [0., -1.]]))

    def forward(self, x):
        choice = self.router(x).argmax(dim=-1)
        return (self.experts[choice, 0] * x).sum()


def main():
    model, sink = Model(), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.25)
    with tq.init(model, sink=sink, routers={"router": tq.Router(4)},
                 expert_parameters={"experts": tq.ExpertParameter(4)}):
        model(torch.eye(2)).backward()
        optimizer.step()
    row, = sink.records
    readings = tq.expert_parameters(row)
    sample = readings["parameters"]["experts"]
    assert readings["status"] == "measured"
    assert row["moe"]["router"] == [1, 1, 0, 0]
    assert sample["grad_l2"] == [1, 1, 0, 0]
    for i, expert in enumerate(sample["expert_ids"]):
        print(f"Expert {expert} received {row['moe']['router'][expert]} requests. "
              f"Gradient L2 {sample['grad_l2'][i]:.3f}, weight L2 {sample['weight_l2'][i]:.3f}, "
              f"update RMS {sample['update_rms'][i]:.3f}")


if __name__ == "__main__":
    main()
