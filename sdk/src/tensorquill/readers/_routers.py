"""Descriptions shared by the registry and the modules supplying its defaults."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

INDICES = "indices"
LOGITS = "logits"
MAP_OR_INDICES = "map_or_indices"

LINEAR = "torch.nn.modules.linear.Linear"


@dataclass(frozen=True)
class Layout:
    """Where one version range of a model family keeps its routers.

    `path` is under the decoder (the base model), with `{i}` the layer index. `router` is the exact
    class the module at that path must have. `owner`, for the `LOGITS` form only, is the exact class of
    the module that holds the gate and makes the choice from its logits. `checked` says on what."""

    path: str
    router: str
    form: str
    checked: str
    owner: str | None = None
    indices: int | None = None
    logits: int | None = None


@dataclass(frozen=True)
class Entry:
    """One family with a source for counts and layers, and layouts in preference order."""

    family: str
    heads: Mapping[str, str]
    n_experts: str
    top_k: str
    layers: Callable[[Any], list[int]]
    layers_from: str
    layouts: Sequence[Layout]
    scoring: str = "softmax"
    source: str | None = "config"

    def __reduce__(self):
        if isinstance(self.heads, MappingProxyType):
            return _restore_entry, (dict(vars(self), heads=dict(self.heads)),)
        return super().__reduce__()


def _restore_entry(fields):
    fields["heads"] = MappingProxyType(fields["heads"])
    return Entry(**fields)


class _Absent(Exception):
    """A configuration value the entry needs, absent or not usable: its text is the reason."""


def _int(config: Any, key: str, least: int, subject: str = "the model's configuration") -> int:
    value = getattr(config, key, None)
    if value is None:
        raise _Absent(f"{subject} has no {key}")
    if type(value) is not int or value < least:
        shown = repr(value) if type(value) in (bool, int, float, str) else type(value).__name__
        raise _Absent(f"{subject} has {key}={shown[:100]}, not an integer of {least} or more")
    return value


def _shipped(layout: Layout) -> bool:
    from .huggingface import _ShippedLayout

    return type(layout) is _ShippedLayout


def _defaults() -> tuple[Entry, ...]:
    from .huggingface import _ENTRIES

    return _ENTRIES


_MODULE_FAMILIES = ("TorchTitan", "Megatron-LM", "Inkling-2")


def _module_routers(model, found, qualified):
    from . import torchtitan, megatron, inkling

    matches = []
    for name, module in model.named_modules():
        cls = qualified(type(module))
        if cls in torchtitan.ROUTERS:
            family, form, key = _MODULE_FAMILIES[0], INDICES, "top_k"
            found._slots = torchtitan.ID_SLOTS
        elif cls in inkling.ROUTERS:
            family, form, key = _MODULE_FAMILIES[2], INDICES, "top_k"
        elif cls == megatron.TOP_K_ROUTER:
            family, form, key = _MODULE_FAMILIES[1], MAP_OR_INDICES, "topk"
        else:
            continue
        if family not in matches:
            matches.append(family)
        try:
            n = _int(module, "num_experts", 1, "the router")
            k = _int(module, key, 1, "the router")
            if k > n:
                raise ValueError
            if cls in inkling.ROUTERS:
                selected = inkling._selector(module, cls, n, k)
                if selected is None:
                    found.refused[name] = "expected a Transformers 5.27.1 sigmoid router with matching weights and bias"
                    continue
                found._selectors[name] = selected
            found.routers[name] = n, k, form
        except Exception:
            found.refused[name] = "its expert count or top-k cannot be verified"
    found._matches = tuple(matches)
    return bool(matches)


def _post_logit_problem(cls, gate, owners, spec):
    from . import torchtitan, megatron, inkling
    from ..router_registry import qualified, _original_class

    from .huggingface import _unsafe_gate

    if cls in inkling.ROUTERS:
        if spec.point == "dispatched":
            return "this router runs before dispatch. Use counts= on a verified dispatcher return"
        if spec.indices is None and spec.counts is None:
            return "selection uses live routing bias. Use routers='auto' or read the selected IDs with indices="
    problem = _unsafe_gate(cls, spec)
    if problem:
        return problem
    if cls == megatron.TOP_K_ROUTER and spec.point == "requested":
        if getattr(getattr(gate, "config", None), "moe_expert_capacity_factor", None) is not None:
            return "the returned routing map can include capacity drops. Read the actual map with point='unknown'"
    if cls in torchtitan.DISPATCHERS:
        return "dispatch() bypasses forward hooks. Use counts= on an observable return in global expert order"
    if cls in torchtitan.ROUTERS or cls == megatron.TOP_K_ROUTER or any(
            layout.router == cls and cls != LINEAR for entry in _defaults() for layout in entry.layouts):
        if spec.point == "dispatched":
            return "this router runs before dispatch. Use counts= on a verified dispatcher return"
    for parent in owners:
        owner = qualified(_original_class(type(parent)))
        if owner in torchtitan.ROUTERS and parent._modules.get("gate") is gate:
            return ("the parent selects experts after this gate, possibly with live bias or grouping. "
                    "Read the parent router with indices= returning output[1], including padding")
    return None


def _explicit_selector(cls, gate, spec):
    from . import inkling

    if (cls in inkling.ROUTERS and spec.indices is None and spec.counts is None and spec.logits is None
            and spec.point != "dispatched" and spec.bias_attr is None and spec.n_groups is None):
        try:
            selected = inkling._selector(gate, cls, spec.n_experts, spec.top_k)
            if selected and spec.point is not None:
                selected["point"] = spec.point
            return selected
        except Exception:
            return None
    return None
