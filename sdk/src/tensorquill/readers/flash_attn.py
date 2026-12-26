"""FlashAttention 2 and Hopper Python call sites. Only loaded modules participate."""

import inspect
import math
import sys
from typing import Any

from . import _Refused
from .huggingface import _flash_aliases

_DENSE = {
    "flash_attn_func": "q k v",
    "flash_attn_kvpacked_func": "q kv",
    "flash_attn_qkvpacked_func": "qkv",
}
_FA2 = "dropout_p softmax_scale causal window_size softcap alibi_slopes deterministic return_attn_probs"
_FA3 = ("softmax_scale causal qv q_descale k_descale v_descale window_size attention_chunk softcap "
        "num_splits pack_gqa deterministic sm_margin")
_FA3_PACKED = ("softmax_scale causal q_descale k_descale v_descale window_size attention_chunk softcap "
               "deterministic num_heads_q sm_margin")


class FlashAttentionReader:
    """Observe the arguments of late-bound dense FlashAttention calls during the probe."""

    name = "flash_attn"
    _aliases = staticmethod(_flash_aliases)

    @staticmethod
    def _bindings(original):
        known = set()
        for module in ("flash_attn", "flash_attn.flash_attn_interface", "flash_attn_interface",
                       "flash_attn_3.flash_attn_interface"):
            owner = sys.modules.get(module)
            if owner is not None:
                for name in (*_DENSE, "flash_attn_varlen_func", "flash_attn_varlen_kvpacked_func",
                             "flash_attn_varlen_qkvpacked_func", "flash_attn_with_kvcache"):
                    if callable(vars(owner).get(name)):
                        known.add((name, id(original(owner, name))))
                        yield owner, name, name
        for owner, attr, name in _flash_aliases():
            if (name, id(original(owner, attr))) in known:
                yield owner, attr, name

    @staticmethod
    def _arguments(name: str, function: Any, args: tuple, kwargs: dict) -> tuple:
        import torch

        if "varlen" in name:
            raise _Refused(ValueError, "document boundaries require reading cumulative lengths")
        if "kvcache" in name:
            raise _Refused(ValueError, "cached keys are unavailable")
        signature = inspect.signature(function, follow_wrapped=False)
        prefix = _DENSE[name] + " "
        forms = [_FA2, _FA2.replace("softcap ", "")]
        if name == "flash_attn_func":
            forms.append(_FA3)
        if name == "flash_attn_qkvpacked_func":
            forms.append(_FA3_PACKED)
        if not any(list(signature.parameters) == (prefix + form).split() for form in forms):
            raise _Refused(ValueError, "unsupported signature")
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        given = bound.arguments
        for key in ("dropout_p", "softcap", "attention_chunk"):
            value = given.get(key, 0)
            if type(value) not in (float, int) or value != 0:
                raise _Refused(ValueError, f"unsupported {key}")
        for key in ("alibi_slopes", "qv", "q_descale", "k_descale", "v_descale"):
            if given.get(key) is not None:
                raise _Refused(ValueError, f"unsupported {key}")
        window = given["window_size"]
        if type(window) not in (tuple, list) or len(window) != 2 or any(type(x) is not int or x != -1 for x in window):
            raise _Refused(ValueError, "unsupported window_size")
        scale = given["softmax_scale"]
        if scale is not None and (type(scale) not in (float, int) or not math.isfinite(scale)):
            raise _Refused(ValueError, "softmax_scale is not a finite host number")
        for key in _DENSE[name].split():
            tensor = given[key]
            if (type(tensor) is not torch.Tensor or tensor.layout != torch.strided or tensor.is_nested
                    or tensor.is_meta or not tensor.is_floating_point() or not all(tensor.shape)
                    or tensor.ndim != (5 if "kv" in key else 4)):
                raise _Refused(ValueError, f"unsupported {key} layout")
        if "qkv" in given:
            q, k, v = given["qkv"].unbind(2)
        elif "kv" in given:
            q = given["q"]
            k, v = given["kv"].unbind(2)
        else:
            q, k, v = given["q"], given["k"], given["v"]
        if (q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1] or k.shape[:3] != v.shape[:3]
                or q.device != k.device or q.device != v.device or q.dtype != k.dtype or q.dtype != v.dtype):
            raise _Refused(ValueError, "incompatible query, key or value")
        heads = given.get("num_heads_q")
        if q.shape[2] % k.shape[2] or (heads is not None and (type(heads) is not int or heads != q.shape[2])):
            raise _Refused(ValueError, "incompatible heads")
        causal = given["causal"]
        if type(causal) is not bool or (causal and q.shape[1] != k.shape[1]):
            raise _Refused(ValueError, "ambiguous causal alignment")
        return q.transpose(1, 2), k.transpose(1, 2), None, causal, scale
