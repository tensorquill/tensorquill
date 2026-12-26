"""One session of one rank of the known-update fixture: a plain training loop that writes its own records.

Run once per rank and session, each in its own process, as a launcher starts a rank: RANK, LOCAL_RANK and WORLD_SIZE
in the environment and TENSORQUILL_DIR naming the records folder. It calls capture alone (`tensorquill.init` and the
session's own calls) and reads nothing back. What it plants is what `expected.json` states, each fact with the line
here that plants it. The one value it cannot fix in advance, the attempt number a session takes (a time in
milliseconds), it writes to the file named by its third argument, from the session's own `attempt`.

Arguments: CASE SESSION PLANTED
  CASE: clean, rollback, no_rank1, no_layer, no_refs or order
  SESSION: 1 (starts at step 12470 and saves after step 12475) or 2 (loads that save and steps from 12476 again)
"""

import json
import os
import sys

import torch
from torch import nn

import tensorquill

RUN = "known-update"
FIRST_STEP = 12470
SAVED_AFTER = 12475
LAST_STEP = 12482
BAD_STEP = 12480
LOGGED_LOSS = 1.842
LOSS_NAME = "train/lm_loss"
MICROBATCHES = 2
ROLLED_BACK = ("rollback", "no_refs", "order")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Linear(4, 4)

    def forward(self, x):
        return x + torch.tanh(self.mlp(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(24))
        self.head = nn.Linear(4, 1)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def indices(case: str, rank: int, session: int, step: int, mb: int) -> list[int]:
    """The four sample indices of one microbatch: a step's batch is the same in both sessions where the data position
    was restored, and another one in the second session of the rolled-back cases."""
    other = 500 if case in ROLLED_BACK and session == 2 else 0
    base = (step - FIRST_STEP) * 16 + mb * 4 + rank * 1000 + other
    return [base, base + 1, base + 2, base + 3]


def main() -> None:
    case, session, planted_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rank = int(os.environ["RANK"])
    torch.manual_seed(1234 + rank)
    model = Net()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    layers = [f"blocks.{i}.mlp" for i in range(24) if not (case == "no_layer" and i == 23)] + ["head"]
    start = FIRST_STEP if session == 1 else SAVED_AFTER + 1
    state_path = os.path.join(os.path.dirname(planted_path), f"state.rank{rank}.pt")
    saved = torch.load(state_path) if session == 2 else None
    if saved is not None:
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
    sink = None
    if case == "order" and session == 2:
        sink = tensorquill.JsonlSink(os.path.join(os.environ["TENSORQUILL_DIR"], f"again-{rank}.jsonl"))
    s = tensorquill.init(model, run_id=RUN, every=1, start_step=start, heartbeat_seconds=None, stack_seconds=None,
                         layers=layers, sink=sink)
    if saved is not None:
        s.checkpoint(saved, event="load", model_state=saved["model"])
    planted = {"rank": rank, "session": session, "attempt": s.attempt, "case": case}
    gen = torch.Generator().manual_seed(99 + rank + 10 * session)
    for step in range(start, LAST_STEP + 1):
        opt.zero_grad()
        bad = case in ROLLED_BACK and session == 2 and rank == 0 and step == BAD_STEP
        for mb in range(MICROBATCHES):
            unreferenced = case == "no_refs" and bad and mb == 1
            s.data(indices(case, rank, session, step, mb), batch_ref=not unreferenced)
            x = torch.randn(4, 4, generator=gen)
            y = torch.randn(4, 1, generator=gen)
            term = nn.functional.mse_loss(model(x), y) / MICROBATCHES
            if bad and mb == 1:
                s.record_training_loss(term.detach() * float("nan"), loss_name=LOSS_NAME)
                term = term * 0.0
            else:
                s.record_training_loss(term, loss_name=LOSS_NAME)
            term.backward()
        if bad:
            s.log({"loss": LOGGED_LOSS})
        opt.step()
        if session == 1 and step == SAVED_AFTER:
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": torch.get_rng_state(),
                     "data_position": {"samples_seen": (step - FIRST_STEP + 1) * 16, "step": step}}
            torch.save(state, state_path)
            s.checkpoint(state, event="save")
    s.close()
    with open(planted_path, "w", encoding="utf-8") as out:
        json.dump(planted, out)


if __name__ == "__main__":
    main()
