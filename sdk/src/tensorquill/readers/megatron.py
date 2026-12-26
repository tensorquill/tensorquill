"""Megatron-LM gradient storage and sharding observations. No Megatron installation needed."""

from __future__ import annotations

import sys
import weakref
from typing import Any, Sequence

import torch

from ..distributed import unwrap_local
from ..manifest import sanitize_text as _sanitize_text


_MIXED = (
    "its gradient is in main_grad, and Megatron-LM's distributed optimizer is in use, whose gradient sync reduces "
    "only this rank's shard of the buffer: main_grad mixes reduced gradients and this rank's own, so its norm is "
    "not the gradient's"
)


def _main_grad_error(error: Exception) -> str:
    """Keep the original one-line reason without invoking user formatters or reading tensors, cleaned by the shared
    cleaner (`manifest.sanitize_text`) before it is cut."""
    kind = type(error).__name__
    args = BaseException.args.__get__(error)
    formatter = BaseException.__str__
    if isinstance(error, OSError):
        args += tuple(field.__get__(error) for field in (
            OSError.errno, OSError.strerror, OSError.filename, OSError.filename2
        ))
        formatter = OSError.__str__
    elif isinstance(error, KeyError):
        formatter = KeyError.__str__
    if not all(any(type(arg) is t for t in (str, bytes, int, float, bool, type(None))) for arg in args):
        return kind
    text = " ".join(_sanitize_text(f"{kind}: {formatter(error)}").split()).replace("; ", ", ")
    return text if len(text) <= 200 else text[:199] + "…"


def _refuse_mark(mark: Any) -> bool:
    """Only test known host values for truth. An opaque mark may require a device read."""
    if mark is False or mark is None:
        return False
    if mark is True:
        return True
    host_types = (int, float, complex, str, bytes, bytearray, list, tuple, dict, set, frozenset, range)
    if any(type(mark) is t for t in host_types) or type(mark) is getattr(sys.modules.get("numpy"), "bool_", None):
        return bool(mark)
    return True


def _ddp_config_verdict(modules: Sequence[Any]) -> bool | None:
    """What the `ddp_config` of `modules` (Megatron-LM's DistributedDataParallel) says: True when one has
    `use_distributed_optimizer` True, False when every one present says otherwise, None when none has one
    in capture and preflight. Host reads.
    Raises what reading an attribute raises; its callers catch it."""
    seen = False
    for module in modules:
        config = getattr(module, "ddp_config", None) if module is not None else None
        if config is None:
            continue
        seen = True
        if getattr(config, "use_distributed_optimizer", False) is True:
            return True
    return False if seen else None


_SHARD_NOTE = "and gradients kept in main_grad are not read where only this rank's shard is reduced"
_NO_SHARD_MARK = "no Megatron-LM ddp_config or main_param_sharded mark was found;"


def _shard_observation(modules, trainable, holds_shard):
    verdict = _ddp_config_verdict(list(modules))
    if verdict is True:
        return "Megatron-LM's distributed optimizer, a ddp_config with use_distributed_optimizer"
    if verdict is None:
        if any(getattr(p, "main_param_sharded", False) is True for _, p in trainable):
            return "Megatron-LM's distributed optimizer, parameters marked main_param_sharded"
        if holds_shard():
            return "an optimizer given holds shards of the parameters, as Megatron-LM's distributed optimizer does"
    return None


class MegatronGradientReader:
    """Read the whole reduced buffer between sync and zero_grad_buffer().

    At Megatron-LM 4b11b8168 the DDP configuration determines whether gradient sync
    reduces only a shard. LayerWiseDistributedOptimizer can mark even all-reduced
    weights, so marks and optimizer views decide only without a visible wrapper.
    """

    name = "megatron"
    _zero = (
        "weight changed, but its main_grad was all zero at every read at steps {start} to {step}, "
        "as when it is read after the buffer is zeroed (call session.step() after optimizer.step() "
        "and before the next zero_grad_buffer())"
    )

    def __init__(self, model: Any):
        self._modules = [weakref.ref(m) for m in model.modules()]
        self._marked = False

    def _matches(self, model):
        for ref in self._modules:
            try:
                if getattr(ref(), "ddp_config", None) is not None:
                    return True
            except Exception:
                continue
        for parameter in model.parameters():
            try:
                if (isinstance(getattr(parameter, "main_grad", None), torch.Tensor)
                        or getattr(parameter, "main_param_sharded", False) is True):
                    return True
            except Exception:
                continue
        return False

    def begin_read(self, parameters, *, shard_view):
        self._params = parameters
        self._checked = False
        self._shard_view = shard_view

    def read(self, parameter):
        try:
            main = getattr(parameter, "main_grad", None)
        except Exception as error:
            return f"reading its main_grad raised {_main_grad_error(error)}"
        if not isinstance(main, torch.Tensor):
            return None
        if not self._checked:
            self._verdict = _ddp_config_verdict([ref() for ref in self._modules])
            self._distributed = self._verdict
            if self._verdict is None and (self._marked or self._shard_view):
                self._distributed = True
            self._checked = True
        mark = getattr(parameter, "main_param_sharded", False) if self._verdict is not False else False
        if _refuse_mark(mark):
            if self._verdict is None and mark is True:
                self._marked = True
                self._distributed = True
            return ("its gradient is in main_grad, which Megatron-LM's distributed optimizer reduces only in "
                    "this rank's shard")
        if type(main) is not torch.Tensor:
            main = unwrap_local(main)
            if type(main) is not torch.Tensor:
                return f"its main_grad is a {type(main).__name__}, not a plain tensor"
        local = unwrap_local(parameter)
        if main.layout != torch.strided:
            return f"its main_grad is a {str(main.layout).removeprefix('torch.')} tensor, not a dense one"
        if not main.is_floating_point():
            return f"its main_grad is {str(main.dtype).removeprefix('torch.')}, not floating point"
        if main.device != local.device:
            return f"its main_grad is on {main.device}, the weight on {local.device}"
        if main.shape != local.shape:
            return f"its main_grad has shape {list(main.shape)}, the weight {list(local.shape)}"
        if self._distributed is None:
            self._marked = any(getattr(p, "main_param_sharded", False) is True for p in self._params)
            self._distributed = self._marked
        return _MIXED if self._distributed else main

    @staticmethod
    def _notice(from_main):
        return (
            f"TensorQuill read the gradient norms of {from_main} parameter{'s' if from_main != 1 else ''} "
            "from main_grad, where .grad was None (Megatron-LM's data-parallel wrapper keeps gradients "
            "there). main_grad holds a step's whole gradient only after the gradient sync and before its "
            "buffer is zeroed: call session.step() after optimizer.step() and before the next "
            "zero_grad_buffer(). Said once; the record does not say which norms came from main_grad."
        )
