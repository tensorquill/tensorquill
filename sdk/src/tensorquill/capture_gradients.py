"""Session-local readers for parameters whose ordinary gradient is absent."""

from inspect import getattr_static
from typing import Any

import torch

from .capture_tensors import GRADIENT_UNREAD, norm_input
from .distributed import unwrap_local
from .manifest import sanitize_text
from .readers import _gradient_defaults, _gradient_policy, _reader_error
from .tracker import warn_safely


def plan_gradients(model: Any, gradient_readers: Any) -> tuple:
    default = gradient_readers is None
    if default:
        gradient_readers = _gradient_defaults()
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
        self.shown = sanitize_text(name)
        self.shipped, self.notice, self.zero_reason = _gradient_policy(cls)
        self.warned = False
        self.selected = True
        self.failure = None
        try:
            self.reader = cls(model)
            if default:
                self.selected = self.reader._matches(model)
        except Exception as error:
            self.failure = self.refuse(_reader_error(error))

    def refuse(self, reason, prepared=None):
        """Reuse common reasons within one read until its table reaches 64 entries.
        Longer reasons and overflow still pass the cleaner whole."""
        key = None
        if prepared is not None and len(prepared) < 64 and type(reason) is str and len(reason) <= 4096:
            key = (self, reason)
            if key in prepared:
                return prepared[key]
        text = " ".join(sanitize_text(reason).split()).replace("; ", ", ") or "no reason given"
        why = f"gradient reader {self.shown}: {text[:200]}".encode("utf-8", "replace").decode()
        if not self.warned:
            self.warned = True
            warn_safely(f"TensorQuill could not read a gradient with {why}")
        if key is not None:
            prepared[key] = why
        return why

    def read(self, param, parameters, shard_view, prepared, tensor_readers=()):
        """The gradient of `param` as the reader gives it, or why not. Called by `Session._read_grads` on the training
        thread at each step's reading of the gradients. An error `begin_read` or `read` raises is said by its type's name
        alone: its message is never read there, so none is kept; a reason the reader gives as text is cleaned."""
        if self.failure:
            return self.failure
        if self not in prepared:
            try:
                begin = getattr(self.reader, "begin_read", None)
                if begin is not None:
                    begin(parameters, shard_view=shard_view)
                prepared[self] = None
            except Exception as error:
                prepared[self] = self.refuse(type(error).__name__)
        if prepared[self]:
            return prepared[self]
        try:
            value = self.reader.read(param)
            if value is None:
                return None
            if type(value) is str:
                return value if self.shipped else self.refuse(value, prepared)
            if not isinstance(value, torch.Tensor):
                return self.refuse("expected a tensor, None or a reason")
            wrapped = type(value) not in (torch.Tensor, torch.nn.Parameter)
            value, converted = norm_input(value, tensor_readers, strict=True)
            if value is None:
                self.refuse(GRADIENT_UNREAD, prepared)
                return GRADIENT_UNREAD
            if type(value) is not torch.Tensor or value.is_nested or value.is_meta:
                return self.refuse("expected a plain local tensor with values")
            if value.layout != torch.strided or not value.is_floating_point():
                return self.refuse("expected a dense floating-point gradient")
            local = unwrap_local(param)
            if value.device != local.device or value.shape != local.shape:
                if wrapped:
                    self.refuse(GRADIENT_UNREAD, prepared)
                    return GRADIENT_UNREAD
                return self.refuse("gradient device or shape differs from the weight")
            if converted:
                prepared["converted"] = True
            return value
        except Exception as error:
            return self.refuse(type(error).__name__, prepared)
