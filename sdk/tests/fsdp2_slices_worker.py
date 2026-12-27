"""One rank of the FSDP2 slice runs (`test_fsdp2_uneven_and_dim1_slices.py`): five parameters sharded by `fully_shard`
over two ranks on the CPU, two of them on dimension 0 and three on dimension 1 through `shard_placement_fn`, a few of
them unevenly and two with an empty slice on the second rank, trained three steps. Beside its records each rank writes
what PyTorch itself gives: each parameter's placement dimension, its gradient's and its weight's whole norm
(`full_tensor`) and the norm and element count of this rank's own chunk of that whole tensor (`torch.chunk` along the
shard dimension, so no padding is in it). Not a test module.

FSDP2 refuses to shard a dimension other than 0 unevenly before PyTorch 2.16 (`NotImplementedError`); there the two
parameters meant for that (`cols_uneven`, `col`) are sharded on dimension 0 and the worker says so."""

from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

import tensorquill

STEPS = 3
WORLD = 2
SHAPES = {
    "rows": (5, 4),         # dimension 0: 3 rows and 2
    "row": (1, 3),          # dimension 0: one row, so the second rank's slice is empty
    "cols": (3, 6),         # dimension 1: 3 columns a rank
    "cols_uneven": (4, 5),  # dimension 1: 3 columns and 2
    "col": (3, 1),          # dimension 1: one column, so the second rank's slice is empty
}
DIM1 = ("cols", "cols_uneven", "col")
UNEVEN_DIM1 = ("cols_uneven", "col")


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name, shape in SHAPES.items():
            self.register_parameter(name, nn.Parameter(torch.randn(shape)))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return sum(torch.tanh(getattr(self, name) * batch[name]).square().sum() for name in SHAPES)


def _uneven_dim1_allowed(mesh) -> bool:
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import Shard

    probe = nn.Module()
    probe.w = nn.Parameter(torch.zeros(2, 3))
    try:
        fully_shard(probe, mesh=mesh, shard_placement_fn=lambda p: Shard(1))
    except NotImplementedError:
        return False
    return True


def _own(tensor, dim: int, rank: int) -> dict:
    whole = tensor.full_tensor()
    chunks = list(torch.chunk(whole, WORLD, dim=dim))
    mine = chunks[rank] if rank < len(chunks) else whole.new_empty(0)
    return {"whole": float(whole.norm()), "mine": float(mine.norm()), "mine_numel": int(mine.numel()),
            "local_numel": int(tensor.to_local().numel())}


def main(rank: int, out: Path) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=WORLD, timeout=timedelta(seconds=60))
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.tensor import Shard

        mesh = init_device_mesh("cpu", (WORLD,), mesh_dim_names=("shard",))
        uneven_dim1 = _uneven_dim1_allowed(mesh)
        torch.manual_seed(0)
        model = Net()
        dims = {name: 1 if name in DIM1 and (uneven_dim1 or name not in UNEVEN_DIM1) else 0 for name in SHAPES}
        by_param = {id(getattr(model, name)): dims[name] for name in SHAPES}
        fully_shard(model, mesh=mesh, shard_placement_fn=lambda p: Shard(by_param[id(p)]))
        placed = {name: [pl.dim for pl in getattr(model, name).placements] for name in SHAPES}
        session = tensorquill.init(model, run_id="slices", sink=tensorquill.JsonlSink(out / f"slices.{rank}.jsonl"),
                                   grads=True, weights=1, every=1, heartbeat_seconds=None, stack_seconds=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        torch.manual_seed(1)
        batches = [{name: torch.randn(shape) for name, shape in SHAPES.items()} for _ in range(STEPS)]
        own = []
        with session:
            for step in range(STEPS):
                optimizer.zero_grad()
                model(batches[step]).backward()
                grads = {name: _own(getattr(model, name).grad, dims[name], rank) for name in SHAPES}
                optimizer.step()
                weights = {name: _own(getattr(model, name).detach(), dims[name], rank) for name in SHAPES}
                own.append({"grads": grads, "weights": weights})
        (out / f"slices.{rank}.own.json").write_text(json.dumps(
            {"uneven_dim1": uneven_dim1, "dims": dims, "placed": placed, "steps": own}))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def spawned(index: int, out: str, port: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    main(index, Path(out))
