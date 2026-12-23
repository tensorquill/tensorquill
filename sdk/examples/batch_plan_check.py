"""Compare what a declared batch plan records with an independent trace, over two ranks, a save and a resume.

    torchrun --standalone --nproc-per-node 2 sdk/examples/batch_plan_check.py            # two GPUs, NCCL
    torchrun --master-addr 127.0.0.1 --local-addr 127.0.0.1 --nproc-per-node 2 sdk/examples/batch_plan_check.py --cpu
                                                                                         # two processes, Gloo

Each rank trains 10 rows in microbatches of 2 with an accumulation of 2, so every pass has two whole updates and a short
last one. The first launch trains one pass and saves, the second resumes and trains the other. The script keeps its own
count of the microbatches and rows it gave to `backward`, reads each rank's records back, and compares the two rank by
rank and summed over the ranks. A third run steps too early on purpose and must be named at that step. Exit code 0 when
every comparison holds, 1 otherwise."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

import tensorquill as tq

ROWS, BATCH, ACCUMULATION, PASSES = 20, 2, 2, 2
UPDATES_A_PASS = 3
KIND = "batch_plan_mismatch"


def train(path, device, checkpoint, passes, planned, *, start=0, early=False):
    """Train `passes` and return this rank's own trace: the rows of each microbatch of each attempted update."""
    torch.manual_seed(0)
    data = TensorDataset(torch.arange(ROWS * 4, dtype=torch.float32).reshape(ROWS, 4) / 80)
    sampler = DistributedSampler(data, shuffle=True, seed=0)
    loader = DataLoader(data, batch_size=BATCH, sampler=sampler)
    model = DistributedDataParallel(nn.Linear(4, 1).to(device))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    if start:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.module.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    plan = {"microbatches": ACCUMULATION, "tail": "flush", "rows": BATCH * ACCUMULATION, "updates": planned}
    trace, group = [], []
    with tq.init(model, sink=tq.JsonlSink(path), run_id=path.name.split(".")[0], start_step=start, batch_plan=plan,
                 quiet=True) as session:
        watched = session.watch_loader(loader)
        for number in passes:
            sampler.set_epoch(number)
            for at, (rows,) in enumerate(watched, 1):
                (model(rows.to(device)).square().mean() / ACCUMULATION).backward()
                group.append(len(rows))
                if len(group) == ACCUMULATION or at == len(loader) or (early and at == 1):
                    optimizer.step()
                    optimizer.zero_grad()
                    trace.append(group)
                    group = []
        if dist.get_rank() == 0 and not start:
            torch.save({"model": model.module.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
    dist.barrier()
    return trace


def recorded(records):
    """The rows and microbatches of each update as the records hold them."""
    held = [r["batch_units"]["groups"] for r in records if "batch_units" in r]
    return [(sum(g["n"] for g in groups), sum(g["rows"] for g in groups)) for groups in held]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpu", action="store_true", help="two CPU processes with Gloo")
    parser.add_argument("--out", help="where the records go (default: a temporary folder)")
    options = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cpu") if options.cpu else torch.device("cuda", rank)
    if not options.cpu:
        torch.cuda.set_device(device)
    dist.init_process_group("gloo" if options.cpu else "nccl")
    folder = [options.out or tempfile.mkdtemp(prefix="batch-plan-") if rank == 0 else None]
    dist.broadcast_object_list(folder)
    out = Path(folder[0])
    checkpoint = out / "checkpoint.pt"

    failed = []

    def expect(what, found, wanted):
        if rank == 0:
            print(("PASS " if found == wanted else "FAIL ") + what + ("" if found == wanted else f": {found}, not {wanted}"))
        if found != wanted:
            failed.append(what)

    path = out / f"plan.rank{rank}.jsonl"
    trace = train(path, device, checkpoint, [0], UPDATES_A_PASS * PASSES)
    trace += train(path, device, checkpoint, [1], UPDATES_A_PASS * PASSES, start=len(trace))
    records = tq.load_records(path)
    mine = [(len(group), sum(group)) for group in trace]
    evidence = tq.build_evidence(path)
    ranks = [None] * dist.get_world_size()
    dist.all_gather_object(ranks, (mine, recorded(records), evidence.get("batch_plan", {}).get("updates", {}),
                                   [i for i in evidence["incidents"] if i["kind"] == KIND], evidence["kind_checks"][KIND]))
    for number, (traced, held, updates, incidents, check) in enumerate(ranks):
        expect(f"rank {number}: {len(traced)} updates recorded as trained", held, traced)
        expect(f"rank {number}: attempted updates", updates.get("attempted"), len(traced))
        expect(f"rank {number}: nothing raised", incidents, [])
        expect(f"rank {number}: every category settled", (check["value"], check["enough_history"]), ("checked", True))
    total = [sum(rows for _, rows in held) for _, held, *_ in ranks]
    expect("rows of the whole job", sum(total), sum(rows for traced, *_ in ranks for _, rows in traced))
    expect("rows of the whole job against the dataset", sum(total), ROWS * PASSES)

    path = out / f"early.rank{rank}.jsonl"
    train(path, device, checkpoint, [0], UPDATES_A_PASS, early=True)
    raised = [i for i in tq.build_evidence(path)["incidents"]
              if i["kind"] == KIND and i["category"] == "grouping"]
    ranks = [None] * dist.get_world_size()
    dist.all_gather_object(ranks, [(i["step"], i["planned"], i["observed"]) for i in raised])
    expect("early step", ranks, [[(0, ACCUMULATION, 1)]] * len(ranks))

    verdict = torch.tensor([len(failed)], device=device)
    dist.all_reduce(verdict)
    dist.destroy_process_group()
    if rank == 0:
        print("records in", out)
    sys.exit(1 if verdict.item() else 0)


if __name__ == "__main__":
    main()
