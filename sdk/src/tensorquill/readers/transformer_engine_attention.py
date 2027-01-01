"""Observe Transformer Engine DotProductAttention without selecting another backend."""

import inspect
import sys


class TransformerEngineAttentionReader:
    """Read exact, unsharded DotProductAttention modules using vanilla softmax."""

    _reads_tensors = True
    name = "transformer_engine_attention"
    _model_bindings = True

    @staticmethod
    def modules(model):
        package = sys.modules.get("transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention")
        cls = getattr(package, "DotProductAttention", None)
        return [(name or "model", child) for name, child in model.named_modules() if type(child) is cls]

    @classmethod
    def _bindings(cls, original, model, explicit):
        targets = cls.modules(model)
        if targets:
            yield type(targets[0][1]), "forward", "DotProductAttention", {id(m): n for n, m in targets}

    @staticmethod
    def _packed(name, args, kwargs):
        layout = args[5] if len(args) > 5 else kwargs.get("qkv_format")
        if layout is None:
            layout = args[0].qkv_format
        return type(layout) is str and layout == "thd"

    @staticmethod
    def _arguments(name, function, args, kwargs, *, readers=None):
        import torch

        from ..probe_attention import _AttentionCall, _check, _tensor, _values

        bound = inspect.signature(function).bind(*args, **kwargs)
        bound.apply_defaults()
        given = bound.arguments
        module = args[0]
        for key, param in bound.signature.parameters.items():
            if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
                _check(not given[key], "unsupported attention options")

        def option(key):
            return getattr(module, key, None) if given.get(key) is None else given[key]

        ranks = getattr(module, "cp_global_ranks", None)
        _check(module.cp_group is None and (ranks is None or (type(ranks) in (list, tuple) and not ranks)),
               "unverified context parallelism")
        _check(type(module.softmax_type) is str and module.softmax_type == "vanilla"
               and getattr(module, "softmax_offset", None) is None,
               "unsupported softmax")
        _check(not module.training or (type(module.attention_dropout) in (int, float)
                                       and module.attention_dropout == 0), "active dropout")
        _check(getattr(module, "fp8", False) is False, "unverified quantized attention")
        bias_type = given.get("core_attention_bias_type", "no_bias")
        _check(type(bias_type) is str and bias_type == "no_bias", "unsupported attention bias")
        for key in ("core_attention_bias", "alibi_slopes", "score_mod", "score_mod_tensors", "score_mod_bprop",
                    "score_mod_bprop_tensors", "qkv_layer", "kv_layer", "inference_params", "thd_attention_policies"):
            _check(given.get(key) is None, f"unsupported {key}")
        q, k, v = (_values(given[key], readers) for key in ("query_layer", "key_layer", "value_layer"))
        layout = option("qkv_format")
        _check(type(layout) is str and layout in ("thd", "bshd", "sbhd"), "unsupported layout")
        _check(all(_tensor(t) and t.ndim == (3 if layout == "thd" else 4) for t in (q, k, v))
               and q.dtype == k.dtype == v.dtype and q.device == k.device == v.device
               and k.shape[:-1] == v.shape[:-1], "unsupported layout")
        mode = option("attn_mask_type")
        _check(type(mode) is str, "unsupported mask")
        mode = mode.replace(",", "_")
        if mode == "causal_padding":
            mode = "padding_causal"
        _check(mode in ("no_mask", "arbitrary", "causal", "padding", "padding_causal",
                        "causal_bottom_right", "padding_causal_bottom_right"), "unsupported mask")
        causal = "causal" in mode
        diagonal = option("bottom_right_diagonal")
        _check(diagonal is None or type(diagonal) is bool, "unverified alignment")
        bottom = mode.endswith("bottom_right") if causal else diagonal is not False
        window = option("window_size")
        if window is not None:
            _check(type(window) is tuple and len(window) == 2 and all(type(x) is int for x in window),
                   "unsupported window")
            if not causal and window == (-1, 0):
                window = None
        mask = given.get("attention_mask")
        cq, ck = given.get("cu_seqlens_q"), given.get("cu_seqlens_kv")
        for key, lengths in (("cu_seqlens_q_padded", cq), ("cu_seqlens_kv_padded", ck)):
            _check(given.get(key) is None or given[key] is lengths, "unsupported padded gaps")
        _check(given.get("pad_between_seqs") is None or given["pad_between_seqs"] is False, "unsupported padded gaps")
        options = {}
        if layout == "thd":
            _check("padding" in mode and mask is None and all(_tensor(t) and t.dtype == torch.int32
                                                            for t in (cq, ck)), "unsupported packed layout")
            options.update(cu_seqlens_q=cq, cu_seqlens_k=ck, max_q=given.get("max_seqlen_q"),
                           max_k=given.get("max_seqlen_kv"))
        else:
            _check(cq is None and ck is None, "unsupported dense offsets")
            axes = (1, 2, 0, 3) if layout == "sbhd" else (0, 2, 1, 3)
            q, k = q.permute(axes), k.permute(axes)
            _check(len(q) == len(k), "incompatible batches")
            if "padding" in mode:
                qm, km = mask if type(mask) is tuple else (mask, mask)
                for t, n in ((qm, q.size(2)), (km, k.size(2))):
                    _check(_tensor(t) and t.shape == (len(q), 1, 1, n), "unsupported padding mask")
                options.update(padding_q=qm[:, 0, 0], padding_k=km[:, 0, 0])
            elif mode == "arbitrary":
                _check(mask is not None, "missing mask")
                options.update(attn_mask=mask, exclude=True)
        return _AttentionCall(q, k, scale=module.softmax_scale, is_causal=causal, window_size=window,
                              bottom_right=bottom, softcap=option("softcap"), **options)
