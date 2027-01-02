"""Scalar coefficients used by eager CPU Adam and AdamW on native tensors."""

from __future__ import annotations

from .. import evidence_integrity as _ev_integrity


def rate(optimizer, group):
    """A host rate on a native group with a participating gradient."""
    import torch

    if (type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW, torch.optim.SGD)
            or not _ev_integrity.number(group.get("lr")) or len(group["params"]) > 4096):
        return None
    for p in group["params"]:
        if type(p) not in (torch.Tensor, torch.nn.Parameter) or not p.is_leaf:
            return None
        if p.grad is not None:
            return group["lr"]
    return None


def arithmetic(optimizer, group):
    """Check the actual second moments after an applied step, including lazy initialization.

    Both the single tensor and CPU foreach paths multiply by the original scalar
    and pass a separately computed Python complement to addcmul. CPU reduced
    floating-point kernels use float scalars even when the result is stored in BF16.
    """
    import torch

    if (type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW) or optimizer._optimizer_step_post_hooks
            or any(group.get(key) is not False and group.get(key) is not None
                   for key in ("fused", "capturable", "differentiable"))
            or type(group["betas"][1]) is not float or len(group["params"]) > 4096):
        return None
    observed = None
    for p in group["params"]:
        if type(p) not in (torch.Tensor, torch.nn.Parameter) or not p.is_leaf:
            return None
        if p.grad is None:
            continue
        state = optimizer.state.get(p, {}).get("exp_avg_sq")
        if (type(p.grad) is not torch.Tensor or type(state) is not torch.Tensor
                or state.device.type != "cpu" or state.layout != torch.strided
                or state.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
                or p.dtype != state.dtype or p.device != state.device):
            return None
        scalar = "fp64" if state.dtype == torch.float64 else "fp32"
        if observed is not None and observed != scalar:
            return None
        observed = scalar
    return observed
