"""A run that is still training when its view is read: one rank of a small plain loop that sends its steps to the
server named by TENSORQUILL_ENDPOINT, says "ready" once its steps are flushed, and keeps its session open until its
standard input closes.

Arguments: RUN_ID STEPS"""

import sys

import torch
from torch import nn

import tensorquill


def main() -> None:
    run_id, steps = sys.argv[1], int(sys.argv[2])
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    s = tensorquill.init(model, run_id=run_id, every=1, stack_seconds=None)
    for _ in range(steps):
        opt.zero_grad()
        model(torch.randn(2, 4)).pow(2).mean().backward()
        opt.step()
    s.flush()
    print("ready", flush=True)
    sys.stdin.read()
    s.close()


if __name__ == "__main__":
    main()
