"""One session of one rank of the recovery cases: the known-update fixture's rollback (its model, constants, batches,
save and load, imported from known_update_fixture.py) with what a case adds. It calls capture alone and reads nothing
back; the attempt number its session takes is written to the file named by its third argument.

Arguments: CASE SESSION PLANTED
  rollback: the known-update rollback as it is: session 2 loads the save after 12475, draws other batches from 12476
            and records a training loss that is not finite at 12480 on rank 0 while it logs a finite one.
  again:    the rollback, then a session 3 that does what session 2 did once more: it loads the same save after 12475
            and runs 12476 to 12482 again, drawing session 2's batches, with the same loss that is not finite at 12480
            on rank 0.
  late:     the rollback, session 1 starting at 11501 with a probe every 500 of its steps (its one probe is its 500th
            step, 12000); session 2 then logs two evaluations of steps of its own choosing, 12000 and 20000.
  hostile:  the rollback with hostile text where a training script can pass it (the run's name, group, tags and
            config, two watched side modules and the loss term's name; none holds a private path or a credential),
            and 293 plain side layers, so that 320 layers are watched; the two named side modules' outputs are not
            finite at 12480 with the loss.
  names:    the rollback with a signed URL and a private path in names the script gives: two watched side modules
            and the loss term; the side modules' outputs are not finite at 12480 with the loss. Also a scalar's key
            logged at each session's first step, the phase each session sets after its last step (heartbeats on, so the
            last beat holds it), the dataset named from 12480 of session 2, and in the checkpoint saved after 12475 and
            loaded by session 2 the key the model's state stands under, another key and a component under it.
  stopped:  the rollback, rank 0's session 2 writing through a subclass of the shipped file sink whose write fails
            from step 12479 on.
  drift:    the rollback, each session on a machine of its own (os.cpu_count and platform.machine give that
            session's values of MACHINES before init), and session 2 naming its dataset from step 12480 on alone, as a
            streaming source whose identity is known late. Both sessions run beside a W&B run (a stand-in module put in
            sys.modules before init) whose link is a signed URL and whose project, name and group are a private path
            and a signed URL.
"""

import json
import os
import platform
import sys
import time
import types

import torch
from torch import nn

import tensorquill
from known_update_fixture import (BAD_STEP, FIRST_STEP, LAST_STEP, LOGGED_LOSS, LOSS_NAME, MICROBATCHES, RUN,
                                  SAVED_AFTER, Net, indices)

PROBE_FIRST = 11501
PROBE_EVERY = 500
EVALUATIONS = {12000: 2.5, 20000: 2.25}
SIGNED = "https://ckpt-host.example.invalid/run/model.pt?X-Amz-Expires=3600&X-Amz-Signature=inventedSIGNATURE0001"
PRIVATE = "/Users/alice/secret-project/out"
SCRIPT = "<script>alert(1)</script>"
MARKDOWN = "[x](javascript:evil)"
OVERSIZED = "oversized-label-" * 5000
SIDE_MODULES = [SCRIPT, MARKDOWN]
PLAIN_SIDES = 293
HOSTILE_LOSS = "<script>alert(2)</script>[y](javascript:evil2)"
LAYER_URL = "https://ckpt-host/w?X-Amz-Signature=inventedSIGNATURE0002"
LAYER_PATH = "/Users/alice/secret-layer"
SECRET_LOSS = "https://loss-host/l?X-Amz-Signature=inventedSIGNATURE0003 /Users/alice/loss"
SECRET_SCALAR = "https://scalar-host/s?X-Amz-Signature=inventedSIGNATURE0006"
SECRET_PHASE = "/Users/alice/secret-phase"
SECRET_DATASET = "/Users/alice/secret-dataset"
SECRET_CKPT_KEY = "https://ckpt-key-host/k?X-Amz-Signature=inventedSIGNATURE0007"
SECRET_CKPT_PART = "/Users/alice/secret-component"
SECRET_MODEL_KEY = "https://model-key-host/m?X-Amz-Signature=inventedSIGNATURE0008"
STOP_FROM = 12479
MACHINES = {1: (6, "plant-machine-a"), 2: (3, "plant-machine-b")}
DATASET_FROM = 12480
LATE_DATASET = {"dataset_name": "plant-corpus", "dataset_revision": "rev-late-0002"}
TRACKER_URL = "https://tracker-host.example.invalid/r/1?X-Amz-Expires=60&X-Amz-Signature=inventedSIGNATURE0004"
TRACKER_LABELS = {"project": "/Users/alice/secret-tracker-project", "group": "/Users/alice/secret-tracker-group",
                  "name": "https://tracker-host.example.invalid/n?X-Amz-Signature=inventedSIGNATURE0005"}


class Sides(Net):
    """The known-update model with watched side modules whose outputs feed nothing: `named` see the input times
    `poison`, `plain` the input alone."""

    def __init__(self, named, plain):
        super().__init__()
        self.named = list(named)
        self.plain = [f"side{i}" for i in range(plain)]
        for name in self.named + self.plain:
            self.add_module(name, nn.Linear(4, 4))
        self.poison = 1.0

    def forward(self, x):
        for name in self.named:
            getattr(self, name)(x * self.poison)
        for name in self.plain:
            getattr(self, name)(x)
        return super().forward(x)


class FailingSink(tensorquill.JsonlSink):
    """The shipped file sink, whose write fails from STOP_FROM on, as a disk that is gone."""

    def write(self, records):
        kept = [r for r in records if r.get("step") is None or r["step"] < STOP_FROM]
        if kept:
            super().write(kept)
        if len(kept) < len(records):
            raise OSError("the records disk is gone")


def main() -> None:
    case, session, planted_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rank = int(os.environ["RANK"])
    torch.manual_seed(1234 + rank)
    hostile = case == "hostile"
    named = SIDE_MODULES if hostile else [LAYER_URL, LAYER_PATH] if case == "names" else []
    model = Sides(named, PLAIN_SIDES if hostile else 0)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    layers = [f"blocks.{i}.mlp" for i in range(24)] + ["head"] + model.named + model.plain
    first = PROBE_FIRST if case == "late" else FIRST_STEP
    start = first if session == 1 else SAVED_AFTER + 1
    state_path = os.path.join(os.path.dirname(planted_path), f"state.rank{rank}.pt")
    model_key = SECRET_MODEL_KEY if case == "names" else "model"
    saved = torch.load(state_path) if session >= 2 else None
    if saved is not None:
        model.load_state_dict(saved[model_key])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
    extra = {}
    if case == "late":
        extra = {"probe": torch.zeros(4, 4), "probe_every": PROBE_EVERY}
    if hostile:
        extra = {"name": SIGNED, "group": SCRIPT, "tags": [MARKDOWN, OVERSIZED],
                 "config": {"data_url": SIGNED, "out_dir": PRIVATE, "note": SCRIPT, "md": MARKDOWN, "big": OVERSIZED}}
    if case == "stopped" and session == 2 and rank == 0:
        extra = {"sink": FailingSink(os.path.join(os.environ["TENSORQUILL_DIR"], f"{RUN}.rank{rank}.jsonl"))}
    if case == "drift":
        cpus, machine = MACHINES[session]
        os.cpu_count = lambda: cpus
        platform.machine = lambda: machine
        run = types.SimpleNamespace(id="plant-tracker-run", url=TRACKER_URL, get_url=lambda: TRACKER_URL,
                                    **TRACKER_LABELS)
        sys.modules["wandb"] = types.SimpleNamespace(run=run)
    loss_name = HOSTILE_LOSS if hostile else SECRET_LOSS if case == "names" else LOSS_NAME
    beats = {"heartbeat_seconds": 0.2} if case == "names" else {"heartbeat_seconds": None}
    s = tensorquill.init(model, run_id=RUN, every=1, start_step=start, **beats, stack_seconds=None,
                         layers=layers, **extra)
    if saved is not None:
        s.checkpoint(saved, event="load", model_state=saved[model_key])
    planted = {"rank": rank, "session": session, "attempt": s.attempt, "case": case}
    gen = torch.Generator().manual_seed(99 + rank + 10 * session)
    for step in range(start, LAST_STEP + 1):
        opt.zero_grad()
        bad = session >= 2 and rank == 0 and step == BAD_STEP
        model.poison = float("nan") if bad else 1.0
        for mb in range(MICROBATCHES):
            late = LATE_DATASET if case == "drift" and session == 2 and step >= DATASET_FROM else {}
            late = {"dataset_name": SECRET_DATASET} if case == "names" and session == 2 and step >= BAD_STEP else late
            s.data([i + 100_000 for i in indices("rollback", rank, min(session, 2), step, mb)], batch_ref=True, **late)
            x = torch.randn(4, 4, generator=gen)
            y = torch.randn(4, 1, generator=gen)
            term = nn.functional.mse_loss(model(x), y) / MICROBATCHES
            if bad and mb == 1:
                s.record_training_loss(term.detach() * float("nan"), loss_name=loss_name)
                term = term * 0.0
            else:
                s.record_training_loss(term, loss_name=loss_name)
            term.backward()
        if bad:
            s.log({"loss": LOGGED_LOSS})
        if case == "names" and step == start:
            s.log({SECRET_SCALAR: 1.0})
        opt.step()
        if session == 1 and step == SAVED_AFTER:
            state = {model_key: model.state_dict(), "optimizer": opt.state_dict(), "rng": torch.get_rng_state(),
                     "data_position": {"samples_seen": (step - first + 1) * 16, "step": step}}
            if case == "names":
                state[SECRET_CKPT_KEY] = {SECRET_CKPT_PART: torch.zeros(1)}
            torch.save(state, state_path)
            s.checkpoint(state, event="save")
    if case == "names":
        s.set_phase(SECRET_PHASE)
        time.sleep(0.5)
    if case == "late" and session == 2:
        for step, value in EVALUATIONS.items():
            s.log({"eval/loss": value}, step=step)
    s.close()
    with open(planted_path, "w", encoding="utf-8") as out:
        json.dump(planted, out)


if __name__ == "__main__":
    main()
