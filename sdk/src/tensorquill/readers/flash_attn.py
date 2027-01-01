"""FlashAttention 2 and Hopper Python call sites. Only loaded modules participate."""

import inspect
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
    """Observe the arguments of late-bound dense or packed FlashAttention calls during the probe."""

    _reads_tensors = True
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
    def _kernel(function):
        try:
            return "fa3" if "attention_chunk" in inspect.signature(function, follow_wrapped=False).parameters else "fa2"
        except (TypeError, ValueError):
            return "unknown"

    @staticmethod
    def _packed(name, args, kwargs):
        return "varlen" in name

    @staticmethod
    def _arguments(name: str, function: Any, args: tuple, kwargs: dict, *, readers=None):
        from ..probe_attention import _AttentionCall, _check, _tensor, _values

        if "kvcache" in name:
            raise _Refused(ValueError, "cached keys are unavailable")
        packed = "varlen" in name
        prefix = _DENSE[name.replace("_varlen", "")]
        if packed:
            prefix += (" cu_seqlens max_seqlen" if prefix == "qkv"
                       else " cu_seqlens_q cu_seqlens_k max_seqlen_q max_seqlen_k")
        fa2 = _FA2 + (" block_table" if name == "flash_attn_varlen_func" else "")
        forms = [fa2, fa2.replace("softcap ", "")]
        if name in ("flash_attn_func", "flash_attn_qkvpacked_func", "flash_attn_varlen_func"):
            fa3 = _FA3_PACKED if "qkvpacked" in name else _FA3
            if packed:
                fa3 = "seqused_q seqused_k " + fa3
            forms.extend([fa3, fa3 + " return_attn_probs"])
        signature = inspect.signature(function, follow_wrapped=False)
        _check(any(list(signature.parameters) == (prefix + " " + form).split() for form in forms),
               "unsupported signature")
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        given = bound.arguments
        hopper = "attention_chunk" in given
        for key in ("dropout_p", "attention_chunk"):
            value = given.get(key, 0)
            _check(type(value) in (float, int) and value == 0, f"unsupported {key}")
        for key in ("alibi_slopes", "qv", "q_descale", "k_descale", "v_descale",
                    "seqused_q", "seqused_k", "block_table"):
            _check(given.get(key) is None, f"unsupported {key}")
        tensors = []
        for key in ("qkv", "q", "kv", "k", "v"):
            if key in given:
                given[key] = _values(given[key], readers)
                tensors.append(given[key])
        _check(all(_tensor(x) and x.is_floating_point() for x in tensors), "unsupported layout")
        heads = given.get("num_heads_q")
        if "qkv" in given:
            tensor = given["qkv"]
            if hopper and tensor.ndim == 4:
                _check(type(heads) is int and heads > 0, "unsupported heads")
                groups = (tensor.size(-2) - heads) // 2
                q, k, v = tensor.split([heads, groups, groups], dim=-2)
            else:
                q, k, v = tensor.unbind(-3)
        elif "kv" in given:
            q = given["q"]
            k, v = given["kv"].unbind(-3)
        else:
            q, k, v = tensors
        _check(q.ndim == k.ndim == v.ndim == (3 if packed else 4) and k.shape[:-1] == v.shape[:-1]
               and (packed or q.size(0) == k.size(0)) and q.device == k.device == v.device
               and q.dtype == k.dtype == v.dtype, "incompatible query, key or value")
        _check(heads is None or (type(heads) is int and heads == q.size(-2)), "unsupported heads")
        cq = ck = None
        if packed:
            cq = given.get("cu_seqlens", given.get("cu_seqlens_q"))
            ck = given.get("cu_seqlens", given.get("cu_seqlens_k"))
            mq = given.get("max_seqlen", given.get("max_seqlen_q"))
            mk = given.get("max_seqlen", given.get("max_seqlen_k"))
            _check(type(mq) is int and type(mk) is int and mq >= 0 and mk >= 0, "invalid maximum length")
        else:
            mq, mk = q.size(1), k.size(1)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        causal = given["causal"]
        _check(type(causal) is bool, "invalid causal flag")
        window = given["window_size"]
        _check(type(window) in (tuple, list) and len(window) == 2 and all(
            type(x) is int and -1 <= x < 2**31 for x in window), "unsupported window_size")
        left, right = window
        if hopper:
            left = -1 if left >= mk - 1 else left
            right = -1 if right >= mq - 1 else right
        else:
            left = -1 if left >= mk else left
            right = -1 if right >= mk else right
            if causal:
                right = 0
            if left >= 0 and right == -1:
                right = mk
            elif left == -1 and right >= 0:
                left = mk
        return _AttentionCall(q, k, is_causal=causal, scale=given["softmax_scale"], window_size=(left, right),
                              softcap=given.get("softcap"), bottom_right=True, cu_seqlens_q=cq, cu_seqlens_k=ck,
                              max_q=mq, max_k=mk)
