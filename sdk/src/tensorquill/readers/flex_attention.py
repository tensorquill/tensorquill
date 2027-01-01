"""Observe FlexAttention and TorchTitan's cached callable without changing training hooks."""

import sys
from types import FunctionType


def _arguments(readers, unfused, query, key, value, score_mod=None, block_mask=None, scale=None, enable_gqa=False,
               return_lse=False, kernel_options=None, *, return_aux=None, out_dtype=None):
    from ..probe_attention import _AttentionCall, _check, _tensor, _values

    q, k, v = (_values(x, readers) for x in (query, key, value))
    _check(all(_tensor(x) and x.ndim == 4 for x in (q, k, v))
           and q.device == k.device == v.device and q.dtype == k.dtype == v.dtype
           and k.shape[:3] == v.shape[:3] and q.size(0) == k.size(0)
           and type(enable_gqa) is bool and (enable_gqa or q.size(1) == k.size(1)), "unsupported layout or heads")
    sparse = {}
    if block_mask is not None:
        module = sys.modules["torch.nn.attention.flex_attention"]
        _check(type(block_mask) is module.BlockMask, "unsupported block mask")
        size = block_mask.BLOCK_SIZE
        _check(type(size) is tuple and len(size) == 2 and all(type(n) is int and n > 0 for n in size),
               "unsupported block size")
        _check(block_mask.shape[-2] >= q.size(2) and block_mask.shape[-1] >= k.size(2),
               "block mask shorter than inputs")
        modifier = block_mask.mask_mod
        sparse = dict(block_size=size, element_mask_only=unfused, partial_counts=block_mask.kv_num_blocks,
                      partial_indices=block_mask.kv_indices, full_counts=block_mask.full_kv_num_blocks,
                      full_indices=block_mask.full_kv_indices,
                      mask_mod=None if modifier is module.noop_mask else modifier)
    return _AttentionCall(q, k, scale=scale, score_mod=score_mod, **sparse)


class FlexAttentionReader:
    """Read loaded FlexAttention functions and the cached TorchTitan static entry point.

    The unfused PyTorch math path applies only the element mask. If its result
    could differ from the sparse block layout, leave that call unread.
    """

    _reads_tensors = True
    name = "flex_attention"
    _model_bindings = True

    @staticmethod
    def _sites(model, original):
        module = sys.modules.get("torch.nn.attention.flex_attention")
        titan = sys.modules.get("torchtitan.models.common.attention.attention")
        cached = getattr(titan, "FlexInnerAttention", None)
        kernel = None
        if module is not None and callable(vars(module).get("flex_attention")):
            kernel = original(module, "flex_attention")
        for path, child in model.named_modules():
            if isinstance(cached, type) and isinstance(child, cached):
                yield path, child, cached, "compiled_flex_attn"
                continue
            if kernel is None or "forward" not in vars(type(child)):
                continue
            fn = original(type(child), "forward")
            if type(fn) is not FunctionType:
                continue
            owner = sys.modules.get(fn.__module__)
            if "flex_attention" in fn.__code__.co_names:
                for cell in fn.__closure__ or ():
                    try:
                        if cell.cell_contents is module:
                            yield path, child, module, "flex_attention"
                    except ValueError:  # an unbound closure
                        continue
            for name in fn.__code__.co_names:
                obj = fn.__globals__.get(name)
                if obj is module and "flex_attention" in fn.__code__.co_names:
                    yield path, child, module, "flex_attention"
                elif (owner is not None and vars(owner) is fn.__globals__ and callable(obj)
                      and original(owner, name) is kernel):
                    yield path, child, owner, name

    @classmethod
    def modules(cls, model):
        return [(path, child) for path, child, _, _ in cls._sites(model, lambda m, a: vars(m)[a])]

    @classmethod
    def _bindings(cls, original, model, explicit):
        sites, scopes = {}, {}
        for path, child, owner, field in cls._sites(model, original):
            path = path or "model"
            sites.setdefault((owner, field), set()).add(path)
            scope = type(child) if "forward" in vars(type(child)) else owner
            if isinstance(scope, type) and "forward" in vars(scope):
                scopes.setdefault(scope, {})[id(child)] = path
        module = sys.modules.get("torch.nn.attention.flex_attention")
        if explicit and module is not None and callable(vars(module).get("flex_attention")):
            if not sites:
                yield module, "flex_attention", "flex_attention"
            else:
                sites.setdefault((module, "flex_attention"), set())
        for owner, targets in scopes.items():
            yield owner, "forward", None, targets
        for (owner, field), paths in sites.items():
            if isinstance(owner, type):
                if not isinstance(vars(owner).get(field), staticmethod):
                    owner = None
                yield owner, field, "compiled_flex_attn", tuple(paths)
            else:
                yield owner, field, "flex_attention", tuple(paths)

    @staticmethod
    def _arguments(name, function, args, kwargs, *, readers=None):
        if name == "compiled_flex_attn":
            kwargs = {{"q": "query", "k": "key", "v": "value"}.get(k, k): v for k, v in kwargs.items()}
        unfused = function.__module__ in {"torch.nn.attention.flex_attention",
                                          "torchtitan.models.common.attention.attention"}
        return _arguments(readers, unfused, *args, **kwargs)
