"""Resolve represented values before reading a local tensor subclass."""

from __future__ import annotations

from inspect import getattr_static
from typing import Any

import torch
from torch import nn

from . import readers as _readers
from .distributed import DTensor

ACTIVATION_UNREAD = "its output tensor conversion is unavailable"
PARTIAL_UNREAD = (
    "its output is a DTensor with a Partial placement: each rank holds an addend of the output, not its values"
)
COMPILED_UNREAD_SUFFIX = ", a tensor subclass, which TensorQuill does not read under torch.compile"
GRADIENT_UNREAD = "gradient tensor conversion unavailable"
WEIGHT_UNREAD = "weight tensor conversion unavailable"


class TensorReader:
    """An eager conversion for a tensor subclass, passed as an instance in `init(tensor_readers=[...])`.

    Give the reader a unique printable `name`. Match the exact class, never the contents. The first
    matching reader owns the result, even when it cannot convert this particular tensor. Neither
    method may change training state, wait on the device or communicate across ranks.
    """

    name: str

    def matches(self, tensor_type: type[torch.Tensor]) -> bool:
        """Whether this reader understands tensors of exactly this type."""
        raise NotImplementedError

    def to_plain_float(self, tensor: torch.Tensor) -> torch.Tensor | None:
        """Return detached floating values on the same device, in the same shape and element order."""
        raise NotImplementedError


def plan_tensors(model: nn.Module, tensor_readers: Any) -> tuple:
    if tensor_readers is None:
        return _readers._tensor_defaults()
    if not isinstance(tensor_readers, (tuple, list)):
        raise ValueError("tensor_readers must be a list or tuple of reader instances")
    names = set()
    for reader in tensor_readers:
        name = getattr_static(reader, "name", None)
        if isinstance(reader, type) or type(name) is not str or not name.strip() or not name.isprintable():
            raise ValueError("tensor_readers requires instances with a nonblank printable name")
        if name in names:
            raise ValueError("tensor_readers has a duplicate name")
        names.add(name)
        for method in ("matches", "to_plain_float"):
            fn = getattr_static(reader, method, None)
            if not callable(fn) or fn is getattr(TensorReader, method):
                raise ValueError(f"tensor_readers requires {method}")
    return tuple(tensor_readers)


@torch.no_grad()
def known_tensor_readers(model: nn.Module, readers: tuple) -> tuple[str, ...]:
    """Types known from the model at initialization. Forward results may add matches later."""
    if not readers:
        return ()
    seen = {torch.Tensor, nn.Parameter}
    matches = set()
    for tensors in (model.parameters(), model.buffers()):
        for tensor in tensors:
            try:
                if type(tensor) is DTensor:
                    tensor = tensor.to_local()
                cls = type(tensor)
                if cls in seen:
                    continue
                seen.add(cls)
                for index, reader in enumerate(readers):
                    if reader.matches(cls) is True:
                        matches.add(index)
                        break
            except Exception:  # noqa: BLE001
                continue
    return tuple(getattr_static(readers[i], "name") for i in sorted(matches))


def matching_reader(cls: type, readers: tuple) -> TensorReader | None:
    """Select by type alone so preflight never needs to convert a tensor."""
    for reader in readers:
        matched = reader.matches(cls)
        if matched is True:
            return reader
        if matched is not False:
            raise TypeError("a tensor reader must return a bool from matches")
    return None


def tensor_values(tensor: torch.Tensor, readers: tuple, *, strict: bool = False) -> torch.Tensor | None:
    """The represented local tensor, or None when it cannot be read."""
    return norm_input(tensor, readers, strict=strict)[0]


def norm_input(tensor: torch.Tensor, readers: tuple, *, strict: bool = False) -> tuple[torch.Tensor | None, bool]:
    """Return the local tensor and whether a reader converted it.

    A local shard or replica stays in its norm batch. A reader may materialize a floating copy,
    so reduce its result before converting the next tensor. Never chain reader conversions.
    An unclaimed subclass can still use its eager operations where capture already allowed that.
    A recognized packed format must never fall through to a storage reduction, even on opt-out.
    """
    if type(tensor) in (torch.Tensor, nn.Parameter):
        return tensor, False
    if torch.compiler.is_dynamo_compiling():
        return None, False
    try:
        with torch.no_grad():
            if type(tensor) is DTensor:
                if any(not (p.is_shard() or p.is_replicate()) for p in tensor.placements):
                    return None, False
                tensor = tensor.to_local()
                if type(tensor) in (torch.Tensor, nn.Parameter):
                    return tensor, False
                strict = True
            if DTensor is not None and isinstance(tensor, DTensor):
                return None, False
            cls = type(tensor)
            reader = matching_reader(cls, readers)
            if reader is not None:
                if tensor.is_nested or tensor.is_meta or tensor.layout != torch.strided:
                    return None, False
                value = reader.to_plain_float(tensor)
                if (type(value) is not torch.Tensor or value.requires_grad or value.is_nested
                        or value.layout != torch.strided or not value.is_floating_point()
                        or value.shape != tensor.shape or value.device != tensor.device):
                    return None, False
                return value, True
            if strict or any(r.matches(base) for r in _readers._tensor_defaults() for base in cls.__mro__):
                return None, False
            return tensor, False
    except Exception:  # noqa: BLE001
        return None, False
