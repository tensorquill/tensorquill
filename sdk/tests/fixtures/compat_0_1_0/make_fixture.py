"""Write the recording kept from 0.1.0 into an empty folder: `python make_fixture.py OUT`, on the CPU.

Run `compat-0-1-0` (rank 0, a run manifest): a small model with a router, its first attempt of 25 steps with
router counts and token entropy, update sizes, data wait, the frozen check, a batch plan, identified losses with
their totals, a dataset reading, a replica observation in a one-process gloo group, a probe every 10 steps, a scalar
row with its own step and a save after the last step. The manifest is then written back without its numerical
settings, as a build that recorded none would leave it, and a second attempt loads the save and trains 20 steps
more. Run `compat-0-1-0-gz` (rank 1, the gzip form, no manifest of its own) and run `compat-0-1-0-stopped` (capture
stopped after two steps, so a stop notice and no end marker) are written beside it. Seeds are fixed, so a second
making gives the same values but for the times and the attempts (which are times). The random 32-character tokens
the SDK draws (a replica observation's launch, a folder's start token) are then replaced, at the same length, by
fixed counters, so that no string in the files has the shape of a key and every file keeps its size."""

import json
import os
import re
import sys
from pathlib import Path

import torch
import torch.distributed as dist

OUT = Path(sys.argv[1]).resolve()
os.environ["TENSORQUILL_DIR"] = str(OUT)
for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "TORCHELASTIC_RUN_ID", "WANDB_RUN_ID",
            "MLFLOW_RUN_ID", "TENSORQUILL_CAPTURE", "TENSORQUILL_COMPRESS", "TENSORQUILL_DISABLED"):
    os.environ.pop(key, None)

import tensorquill as tq  # noqa: E402
from tensorquill.data import dataset_info  # noqa: E402

RUN = "compat-0-1-0"
EXPERTS, DIM, ROWS = 4, 8, 8


class Router(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(DIM, EXPERTS)

    def forward(self, h):
        logits = self.proj(h)
        return logits, logits.argmax(dim=-1)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(DIM, DIM)

    def forward(self, x):
        return torch.relu(self.fc(x)) + x


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), Block()])
        self.router = Router()
        self.experts = torch.nn.ModuleList(torch.nn.Linear(DIM, DIM) for _ in range(EXPERTS))
        self.frozen = torch.nn.Linear(DIM, DIM)
        self.frozen.requires_grad_(False)
        self.head = torch.nn.Linear(DIM, 1)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        _, choice = self.router(x)
        stacked = torch.stack([expert(x) for expert in self.experts], dim=1)
        picked = stacked.gather(1, choice[:, None, None].expand(-1, 1, DIM)).squeeze(1)
        return self.head(picked + self.frozen(x))


class Toy(torch.utils.data.Dataset):
    """A dataset the reader can name: a fixed name and revision."""

    def __init__(self, seed, count):
        g = torch.Generator().manual_seed(seed)
        self.items = [(torch.randn(DIM, generator=g), torch.randn(1, generator=g)) for _ in range(count * ROWS)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def train(session, model, opt, seed, steps, *, scalar_row_at=None):
    loader = torch.utils.data.DataLoader(Toy(seed, steps), batch_size=ROWS, shuffle=False)
    for i, (x, y) in enumerate(session.time_data(loader)):
        session.data(list(range(i * ROWS, (i + 1) * ROWS)))
        total = ((model(x) - y) ** 2).sum()
        loss = total / y.numel()
        opt.zero_grad()
        loss.backward()
        session.record_training_loss(loss.detach(), log=True, weighting={
            "objective": "token_mean", "precision": "float32", "loss_sum": total.detach(),
            "target_count": y.numel(), "rank_reduction": "local"})
        opt.step()
        if scalar_row_at == i:
            session.log({"eval/loss": 0.5}, step=session.next_step - 1)


def options(model, **more):
    probe = torch.randn(2, DIM, generator=torch.Generator().manual_seed(7))
    return dict(run_id=RUN, project="compat", config={"lr": 0.01, "dataset": dataset_info(Toy(1, 1), name="toy",
                                                                                         revision="r1")},
                routers={"router.proj": tq.Router(EXPERTS, 1)}, token_entropy=True, updates=True, data_wait=True, frozen_check=True,
                batch_plan={"rows": ROWS}, probe=probe, probe_every=10, replica_group=dist.group.WORLD,
                replica_every=10, **more)


def attempt_one():
    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    s = tq.init(model, **options(model))
    train(s, model, opt, 1, 25, scalar_row_at=3)
    state = {"model": model.state_dict(), "optimizer": opt.state_dict()}
    s.checkpoint(state)
    s.close()
    manifest = OUT / f"{RUN}.run.json"
    document = json.loads(manifest.read_text())
    document.pop("numerical_settings")
    manifest.write_text(json.dumps(document))
    return state


def attempt_two(state):
    torch.manual_seed(0)
    model = Net()
    model.load_state_dict(state["model"])
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    opt.load_state_dict(state["optimizer"])
    s = tq.init(model, **options(model, start_step=25))
    s.checkpoint(state, event="load", model_state=state["model"])
    train(s, model, opt, 2, 20)
    s.close()


def small(run_id, seed, steps, **more):
    torch.manual_seed(seed)
    model = Net()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    s = tq.init(model, run_id=run_id, project="compat", **more)
    loader = torch.utils.data.DataLoader(Toy(seed, steps), batch_size=ROWS, shuffle=False)
    for x, y in loader:
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        s.log({"train/loss": loss.detach()})
        opt.step()
    return s, model, opt


if __name__ == "__main__":
    dist.init_process_group("gloo", init_method=f"file://{OUT / 'group'}", rank=0, world_size=1)
    try:
        attempt_two(attempt_one())
    finally:
        dist.destroy_process_group()
        (OUT / "group").unlink(missing_ok=True)
    os.environ.update(RANK="1", LOCAL_RANK="0", WORLD_SIZE="2")
    s, _, _ = small(RUN + "-gz", 3, 3, compress="gzip")
    s.close()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        os.environ.pop(key)
    s, model, opt = small(RUN + "-stopped", 4, 2)
    s.flush()
    s.stop(RuntimeError("stopped on purpose"))
    s.close()
    tokens = {}
    for path in sorted(OUT.iterdir()):
        if not path.name.endswith(".gz"):
            path.write_text(re.sub(r'"([0-9a-f]{32})"', lambda m: '"%032x"' % tokens.setdefault(m[1], len(tokens) + 1),
                                   path.read_text(encoding="utf-8")), encoding="utf-8")
