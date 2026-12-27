"""FSDP2's uneven slices and slices on dimension 1 (`shard_placement_fn`), on two real ranks on the CPU over Gloo
(`fsdp2_slices_worker.py`): what TensorQuill records of each rank's slice against what PyTorch itself gives. Three
things are held for every parameter, every step, the gradient and the weight: the ranks' `local` counts add up to the
`whole` one; the whole-parameter norm `whole_series` combines from the ranks' records is the norm of PyTorch's own
`full_tensor()`; and no padded element is counted: each rank's `local` count is that of its own chunk of the whole
tensor, not of the padded slice FSDP2 keeps for its collectives, and its recorded norm is its own chunk's (which,
FSDP2's padding being zeros, cannot show a padded element read into it; below).

FSDP2 trains on the CPU from PyTorch 2.7 on, so these rows skip on the 2.6 floor, as `test_whole_norms_ranks.py`'s do.
It shards a dimension other than 0 unevenly from PyTorch 2.16 on and refuses before; there the two parameters meant
for that are sharded on dimension 0, and the even dimension-1 parameter is still held.

Equality is within a relative tolerance of 1e-5: the ranks sum in another order than `full_tensor().norm()`.

FSDP2 pads with zeros (the stored dimension-0 slice and the gradient's reduce-scatter), so a padded element read into
a norm leaves it unchanged; a padded element is seen here in the counts, and through them in the combining, which
reads a missing value as 0 only for a slice of no element. Deliberate breaks, each taken out again (macOS, CPU, Python
3.12, PyTorch 2.16.0, Dec 27, 2026): `whole` taken as a slice's count times the ranks fails the count and norm tests;
the whole norm combined as the largest slice's fails the norm test; `local` read from the slice's storage, which
holds FSDP2's padded rows, fails the count and norm tests; `unwrap_local` reading the slice's whole storage fails the
norm test.
"""

from __future__ import annotations

import json
import math
import os

import pytest
import torch
import torch.distributed as dist

from tensorquill import evidence as ev

import fsdp2_slices_worker as worker

TOLERANCE = 1e-5


def _cpu_fsdp2_supported() -> bool:
    stream = getattr(getattr(torch, "cpu", None), "Stream", None)
    return dist.is_available() and stream is not None and hasattr(stream, "record_event")


needs_cpu_fsdp2 = pytest.mark.skipif(not _cpu_fsdp2_supported(), reason="FSDP2 on the CPU needs PyTorch 2.7 or later")


def _close(ours: float, theirs: float) -> bool:
    return abs(ours - theirs) <= TOLERANCE * max(abs(theirs), 1e-12)


def _chunk_numel(shape: tuple[int, ...], dim: int, rank: int) -> int:
    """The element count of `rank`'s chunk of a tensor of `shape` cut along `dim` as `torch.chunk` cuts it."""
    step = -(-shape[dim] // worker.WORLD)
    length = max(0, min(step, shape[dim] - rank * step))
    return length * math.prod(shape) // shape[dim]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    import torch.multiprocessing as mp

    out = tmp_path_factory.mktemp("slices")
    port = str(29800 + os.getpid() % 90)
    mp.start_processes(worker.spawned, args=(str(out), port), nprocs=worker.WORLD, start_method="spawn")
    records = {rank: ev.load_records(out / f"slices.{rank}.jsonl", all_attempts=True) for rank in range(worker.WORLD)}
    own = {rank: json.loads((out / f"slices.{rank}.own.json").read_text()) for rank in range(worker.WORLD)}
    return records, own


@needs_cpu_fsdp2
def test_fsdp2_shards_each_parameter_on_its_dimension_and_unevenly_on_dimension_1_from_2_16(run):
    _, own = run
    allowed = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 16)
    for rank in range(worker.WORLD):
        assert own[rank]["uneven_dim1"] is allowed
        for name in worker.SHAPES:
            dim = 1 if name in worker.DIM1 and (allowed or name not in worker.UNEVEN_DIM1) else 0
            assert own[rank]["placed"][name] == [dim], (rank, name)


@needs_cpu_fsdp2
def test_the_slices_local_counts_add_up_to_the_whole_and_count_no_padding(run):
    records, own = run
    labels = {}
    for rank in range(worker.WORLD):
        (label,) = [r["slices"] for r in records[rank] if "slices" in r]
        assert label.get("not_combined", {}) == {}
        labels[rank] = label["params"]
    for name, shape in worker.SHAPES.items():
        dim = own[0]["dims"][name]
        whole = math.prod(shape)
        for rank in range(worker.WORLD):
            row = labels[rank][name]
            assert row["whole"] == whole and row["ranks"] == [0, 1], (rank, name, row)
            assert row["local"] == _chunk_numel(shape, dim, rank), (rank, name, row)
            for kind in ("grads", "weights"):
                assert all(s[kind][name]["local_numel"] == row["local"] == s[kind][name]["mine_numel"]
                           for s in own[rank]["steps"]), (rank, name, kind)
        assert sum(labels[rank][name]["local"] for rank in range(worker.WORLD)) == whole, name
    assert labels[1]["row"]["local"] == 0 and labels[0]["row"]["local"] == 3
    if own[0]["uneven_dim1"]:
        assert labels[1]["col"]["local"] == 0 and labels[0]["col"]["local"] == 3
        assert [labels[r]["cols_uneven"]["local"] for r in (0, 1)] == [12, 8]


@needs_cpu_fsdp2
def test_the_combined_whole_norms_are_full_tensors_norms_and_each_ranks_is_its_own_chunks(run):
    records, own = run
    found = ev.whole_series(records)
    assert found["not_checked"] == [] and found["not_combined"] == {}
    steps = {entry["step"]: entry for entry in found["steps"]}
    assert sorted(steps) == list(range(worker.STEPS))
    weighed = 0
    for step, entry in steps.items():
        assert entry["not_checked"] == [], entry["not_checked"]
        (group,) = entry["groups"]
        assert group["ranks"] == [0, 1]
        for name in worker.SHAPES:
            for kind, key in (("grads", "grad_norm"), ("weights", "weight_norm")):
                if key not in group["params"][name]:
                    assert kind == "weights", (step, name, sorted(group["params"][name]))
                    continue
                weighed += kind == "weights"
                combined = group["params"][name][key]
                theirs = own[0]["steps"][step][kind][name]
                assert _close(combined["whole"], theirs["whole"]), (step, name, kind, combined, theirs)
                for rank in range(worker.WORLD):
                    mine = own[rank]["steps"][step][kind][name]["mine"]
                    assert _close(combined["by_rank"][str(rank)], mine), (step, name, kind, rank, combined, mine)
        assert group["params"]["row"]["grad_norm"]["by_rank"]["1"] == 0.0
        total = math.sqrt(sum(own[0]["steps"][step]["grads"][name]["whole"] ** 2 for name in worker.SHAPES))
        assert _close(group["grad_norm"]["whole"], total), (step, group["grad_norm"], total)
    assert weighed > 0
