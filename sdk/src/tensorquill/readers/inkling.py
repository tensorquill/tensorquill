"""Transformers 5.27.1 Inkling-2 and Inkling-2 Loop. No optional imports."""

from functools import lru_cache
import os
import sys


_PREFIXES = ("transformers.models.inkling2.modeling_inkling2.Inkling2",
             "transformers.models.inkling2_loop.modeling_inkling2_loop.Inkling2Loop")
ROUTERS = tuple(prefix + "TopKRouter" for prefix in _PREFIXES)


def _exact(module, name):
    package, _, cls = name.rpartition(".")
    return type(module) is getattr(sys.modules.get(package), cls, None)


@lru_cache(maxsize=64)
def _indices(top_k):
    def selected(output):
        if isinstance(output, tuple) and len(output) == 3:
            _, weights, ids = output
            if (getattr(ids, "ndim", None) == 2 and ids.shape[1] == top_k
                    and getattr(weights, "shape", None) == ids.shape and weights.is_floating_point()
                    and weights.device == ids.device):
                return ids
        return None

    return selected


def _logits(output):
    first, _, ids = output
    return first if first is not None and first.ndim == 2 and first.shape[0] == ids.shape[0] else None


def has_router(model):
    """Whether a nested exact router is present under any wrapper prefix."""
    try:
        return any(_exact(module, name) for _, module in model.named_modules() for name in ROUTERS)
    except Exception:
        return False


def _selector(module, cls, experts, top_k):
    if (getattr(sys.modules.get("transformers"), "__version__", None) != "5.27.1" or not _exact(module, cls)
            or not _exact(module.score_fn, "torch.nn.modules.activation.Sigmoid")
            or any(type(dim) is not int for dim in (module.num_experts, module.top_k, module.hidden_dim))
            or module.num_experts != experts or module.top_k != top_k
            or module.weight.shape != (experts, module.hidden_dim)
            or module.e_score_correction_bias.shape != (experts,)):
        return None
    return dict(indices=_indices(top_k), logits=_logits, scoring="sigmoid", point="requested")


def _stack(module, name):
    if (getattr(sys.modules.get("transformers"), "__version__", None) != "5.27.1"
            or not any(_exact(module, prefix + "Experts") for prefix in _PREFIXES)
            or module._is_expert_parallel is not False or module.is_transposed is not False):
        return None
    n, h, i = module.num_experts, module.hidden_dim, module.intermediate_dim
    if any(type(dim) is not int for dim in (n, h, i, module.config.n_routed_experts)):
        return None
    expected = {"down_proj": (n, h, i), "gate_up_proj": (n, i * 2, h)}
    if name in expected and n == module.config.n_routed_experts and getattr(module, name).shape == expected[name]:
        return n
    return None


def _factor(module, key, adapter, weight):
    if getattr(sys.modules.get("peft"), "__version__", None) != "0.22.0":
        return None
    if key == "lora_B" and "unsloth_zoo" in sys.modules:
        # The process-wide legacy interpretation is indistinguishable by shape.
        utils = sys.modules.get("unsloth_zoo.temporary_patches.moe_utils")
        if (os.environ.get("UNSLOTH_MOE_LORA_B_LAYOUT", "rank_major") != "rank_major"
                or getattr(utils, "_MOE_LORA_B_LAYOUT", "rank_major") != "rank_major"):
            return None
    base = module.get_base_layer()
    n = _stack(base, module.parameter_name)
    if n is None or module.num_experts != n or n < 2:
        return None
    _, out_features, in_features = module.get_param().shape
    rank = module.r[adapter]
    if type(rank) is not int or rank < 1:
        return None
    expected = (n * rank, in_features) if key == "lora_A" else (out_features, rank * n)
    return n if weight.shape == expected else None


def _parameters(model):
    """Identify verified stacks and per-expert factors by parameter identity."""
    from ..evidence_experts import ExpertParameter

    found = {}
    for module in model.modules():
        if any(_exact(module, prefix + "Experts") for prefix in _PREFIXES):
            for name, p in module.named_parameters(recurse=False):
                try:
                    n = _stack(module, name)
                except Exception:
                    n = None
                found[id(p)] = "inkling2", ExpertParameter(n) if n else None
        elif (_exact(module, "peft.tuners.lora.layer.ParamWrapper")
              and type(module.num_experts) is int and module.num_experts > 1):
            for key in ("lora_A", "lora_B"):
                for adapter, layer in getattr(module, key).items():
                    p = layer.weight
                    try:
                        n = _factor(module, key, adapter, p)
                    except Exception:
                        n = None
                    found[id(p)] = "peft", ExpertParameter(n, key.lower()) if n else None
    return found


def _valid_source(source, layout):
    return (source == "inkling2" and layout == "stacked"
            or source == "peft" and layout in ("lora_a", "lora_b"))
