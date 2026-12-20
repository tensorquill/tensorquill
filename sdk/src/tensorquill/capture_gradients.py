"""Session-local readers for parameters whose ordinary gradient is absent."""

from inspect import getattr_static
from typing import Any

import torch

from .distributed import unwrap_local
from .readers.megatron import MegatronGradientReader
from .readers import _reader_error
from .tracker import warn_safely


def zero_buffer_reason(start, step):
    return MegatronGradientReader._zero.format(start=start, step=step)


def plan_gradients(model: Any, gradient_readers: Any) -> tuple:
    default = gradient_readers is None
    if default:
        gradient_readers = (MegatronGradientReader,)
    if not isinstance(gradient_readers, (tuple, list)):
        raise ValueError("gradient_readers must be a list or tuple of reader classes")
    gradient_readers = tuple(gradient_readers)
    names = {}
    for reader in gradient_readers:
        name = getattr_static(reader, "name", None)
        if not isinstance(reader, type) or type(name) is not str or not name.strip() or not name.isprintable():
            raise ValueError("gradient_readers requires classes with a nonblank printable name")
        if name in names:
            raise ValueError(f"gradient_readers has a duplicate reader {name!r}")
        method = getattr_static(reader, "read", None)
        if not callable(method) and not hasattr(type(method), "__get__"):
            raise ValueError(f"gradient_readers: {name} needs read(parameter)")
        names[name] = reader
    with torch.no_grad():
        return tuple(_Reader(name, cls, model, default) for name, cls in names.items())


class _Reader:
    def __init__(self, name, cls, model, default):
        self.name = name
        self.shipped = cls is MegatronGradientReader
        self.notice = cls._notice if self.shipped else None
        self.warn_on_zero = self.shipped
        self.warned = False
        self.selected = True
        self.failure = None
        try:
            self.reader = cls(model)
            if default:
                self.selected = self.reader._matches(model)
        except Exception as error:
            self.failure = self.refuse(_reader_error(error))

    def refuse(self, reason):
        text = " ".join(reason.split()).replace("; ", ", ") or "no reason given"
        why = f"gradient reader {self.name}: {text[:200]}".encode("utf-8", "replace").decode()
        if not self.warned:
            self.warned = True
            warn_safely(f"TensorQuill could not read a gradient with {why}")
        return why

    def read(self, param, parameters, shard_view, prepared):
        if self.failure:
            return self.failure
        if self not in prepared:
            try:
                begin = getattr(self.reader, "begin_read", None)
                if begin is not None:
                    begin(parameters, shard_view=shard_view)
                prepared[self] = None
            except Exception as error:
                prepared[self] = self.refuse(_reader_error(error))
        if prepared[self]:
            return prepared[self]
        try:
            value = self.reader.read(param)
            if value is None:
                return None
            if type(value) is str:
                return value if self.shipped else self.refuse(value)
            if not isinstance(value, torch.Tensor):
                return self.refuse("expected a tensor, None or a reason")
            value = unwrap_local(value)
            if type(value) is not torch.Tensor or value.is_nested or value.is_meta:
                return self.refuse("expected a plain local tensor with values")
            if value.layout != torch.strided or not value.is_floating_point():
                return self.refuse("expected a dense floating-point gradient")
            local = unwrap_local(param)
            if value.device != local.device or value.shape != local.shape:
                return self.refuse("gradient device or shape differs from the weight")
            return value
        except Exception as error:
            return self.refuse(_reader_error(error))
