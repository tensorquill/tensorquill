"""AdamW pairs for test_integration_twins, with a weight check at every step. Run one integration per process."""

import json
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

import _integration_training as training


def adamw(model):
    return torch.optim.AdamW(model.parameters(), lr=0.01)


@contextmanager
def refused_norm(norms):
    """Refuse the norm of `net.weight` at the second weight check, in the batch and alone. Yields the AdamW maker that
    tells it the model. PyTorch works each refused norm out first, kept in `norms`: the refusal is the only fault."""
    foreach, single = torch._foreach_norm, torch.linalg.vector_norm
    weight, checks = None, 0

    def make(model):
        nonlocal weight
        weight = model.net.weight
        return adamw(model)

    def holds(tensors):
        return weight is not None and any(t.data_ptr() == weight.data_ptr() for t in tensors)

    def batched(tensors, *args, **kwargs):
        nonlocal checks
        if holds(tensors):
            checks += len(tensors) > 1  # a check reduces both parameters together, and each alone only after a failure
            if checks == 2:
                raise RuntimeError("cannot reduce the batch")
        return foreach(tensors, *args, **kwargs)

    def alone(tensor, *args, **kwargs):
        norm = single(tensor, *args, **kwargs)
        if checks == 2 and holds([tensor]):
            norms.append(norm.float().item())  # records hold float32
            raise NotImplementedError("cannot reduce this weight")
        return norm

    with patch.object(torch, "_foreach_norm", batched), patch.object(torch.linalg, "vector_norm", alone):
        yield make
    assert checks == 3
    assert torch._foreach_norm is foreach and torch.linalg.vector_norm is single


if __name__ == "__main__":
    name, folder = sys.argv[1], Path(sys.argv[2])
    runs = {"plain": partial(training.plain_loop, name=name),
            "integration": {"lightning": training.lightning, "accelerate": training.accelerate,
                            "trainer": training.hugging_face}[name]}
    refused = {side: [] for side in runs}
    for case in ("clean", "refused", "again"):
        for side, run in runs.items():
            # Each loop gets a fault of its own, found from its own model. Neither sees the other's records.
            with refused_norm(refused[side]) if case == "refused" else nullcontext(adamw) as make:
                run(folder / case / side / "twins.rank0.jsonl", make=make, weights=1, updates=True)
    (folder / "refused.json").write_text(json.dumps(refused))
