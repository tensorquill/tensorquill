"""Descriptions shared by the registry and the modules supplying its defaults."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

INDICES = "indices"
LOGITS = "logits"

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
