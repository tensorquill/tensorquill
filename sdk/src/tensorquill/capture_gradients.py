"""Session-local readers for parameters whose ordinary gradient is absent."""

from inspect import getattr_static
from typing import Any

import torch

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


_RAISED = "reading it raised "
_KEPT = 4096
_FOLLOWS = " @"


def _raised(error: BaseException) -> str:
    """Why a gradient whose own reading raised `error` was not read, as `_read_grads` keeps it on the training thread:
    `_short`'s text, kept up to `_KEPT` characters and cut back to the last space there, so that no word, and so no
    key or path, is kept in part and what `_written` cleans before it cuts is bounded. When what is dropped holds
    `@`, `?`, `;`, `#` or `&`, or begins with `:`, by which the cleaner judges a URL before it, `_FOLLOWS` is kept
    after the mark so that `_written` cleans the kept URL as the whole text would have it cleaned, and is taken off
    after."""
    text = " ".join(f"{type(error).__name__}: {error}".split()).replace("; ", ", ")
    if len(text) > _KEPT:
        cut = max(text.rfind(" ", 0, _KEPT + 1), 0)
        follows = text.startswith(" :", cut) or any(text.find(mark, cut) >= 0 for mark in "@?;#&")
        text = text[:cut] + " …" + (_FOLLOWS if follows else "")
    return _RAISED + text


def _written(why: str) -> str:
    """A kept reason for `grads_not_read` as the writer thread writes it. After `_raised`'s words the error passes the
    shared cleaner (`manifest.sanitize_text`) and is then cut as `_short` cuts it, so a private path that only the whole
    text shows as one is not written in part; an error the cleaner leaves as it is reads as `_short` gives it. Any
    other reason is given as it is. Run once for each parameter, by the writer, never on the training thread."""
    if not why.startswith(_RAISED):
        return why
    text = sanitize_text(why[len(_RAISED):])
    if text.endswith(" …" + _FOLLOWS):
        text = text[:-len(_FOLLOWS)]
    return _RAISED + (text if len(text) <= 200 else text[:199] + "…")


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

    def refuse(self, reason):
        text = " ".join(sanitize_text(reason).split()).replace("; ", ", ") or "no reason given"
        why = f"gradient reader {self.shown}: {text[:200]}".encode("utf-8", "replace").decode()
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
