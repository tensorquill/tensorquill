"""Owned attention inputs and bounded FP32 reduction shared by all probe readers."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import dis
import math
from types import CellType, FunctionType
from typing import Any

import torch

from .distributed import DTensor
from .readers import _Refused


def _check(ok, reason):
    if not ok:
        raise _Refused(ValueError, reason)


def _tensor(x):
    return (type(x) in (torch.Tensor, torch.nn.Parameter) and x.layout == torch.strided
            and not x.is_nested and not x.is_meta and not x.is_neg() and not x.is_conj())


def _values(x, readers):
    """Only complete score inputs can be interpreted as a whole attention call."""
    if type(x) in (torch.Tensor, torch.nn.Parameter):
        return x
    _check(isinstance(x, torch.Tensor) and readers is not None, "unsupported tensor subclass")
    if type(x) is DTensor:
        _check(all(p.is_replicate() for p in x.placements), "incomplete attention input")
    _check(x.numel() <= 1 << 24, "conversion exceeds probe budget")
    from .capture_tensors import tensor_values

    value = tensor_values(x, readers, strict=True)
    _check(_tensor(value), "unverified tensor conversion")
    return value


def _modifier(fn, arity):
    """Freeze a scalar expression with only pointwise operations and numeric constants.

    Calls, indexing, mutations, branches, reductions and arbitrary Python objects are
    unsupported. The only allowed call is the pointwise tanh of a score.
    """
    if fn is None:
        return None
    why = "unverified scalar modifier"
    _check(type(fn) is FunctionType, why)
    code = fn.__code__
    _check(code.co_argcount == arity and not code.co_kwonlyargcount and len(code.co_code) <= 512, why)
    closure = tuple(CellType(cell.cell_contents) for cell in fn.__closure__ or ())
    for value in (*code.co_consts, *(cell.cell_contents for cell in closure)):
        _check(value is None or (type(value) in (float, int, bool) and math.isfinite(value)), why)
    allowed = {"COPY_FREE_VARS", "RESUME", "LOAD_FAST", "LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW",
               "LOAD_FAST_BORROW_LOAD_FAST_BORROW", "LOAD_CONST", "LOAD_SMALL_INT", "LOAD_DEREF",
               "RETURN_VALUE", "RETURN_CONST", "UNARY_NEGATIVE", "UNARY_INVERT", "COMPARE_OP"}
    for op in dis.get_instructions(fn):
        if op.opname in allowed:
            continue
        if op.opname == "BINARY_OP" and op.argrepr in {"+", "-", "*", "/", "%", "//", "&", "|", "^"}:
            continue
        if arity == 5 and op.opname in {"LOAD_METHOD", "LOAD_ATTR"} and op.argval == "tanh":
            continue
        if arity == 5 and op.opname in {"CALL", "PRECALL"} and op.arg in (0, 1):
            continue
        if (arity == 5 and op.opname == "LOAD_GLOBAL" and op.argval == "torch"
                and fn.__globals__.get("torch") is torch):
            continue
        raise _Refused(ValueError, why)
    return FunctionType(code, {"torch": torch}, closure=closure or None)


@dataclass(frozen=True)
class _AttentionCall:
    query: torch.Tensor
    key: torch.Tensor
    attn_mask: torch.Tensor | None = None
    is_causal: bool = False
    scale: float | None = None
    window_size: tuple[int, int] | None = None
    softcap: float | None = None
    score_mod: Any = None
    mask_mod: Any = None
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_q: int | None = None
    max_k: int | None = None
    bottom_right: bool = False
    square_only: bool = False
    exclude: bool = False
    padding_q: torch.Tensor | None = None
    padding_k: torch.Tensor | None = None
    block_size: tuple[int, int] | None = None
    element_mask_only: bool = False
    partial_counts: torch.Tensor | None = None
    partial_indices: torch.Tensor | None = None
    full_counts: torch.Tensor | None = None
    full_indices: torch.Tensor | None = None

    def tensors(self):
        return {f.name: x for f in fields(self) if isinstance(x := getattr(self, f.name), torch.Tensor)}

    def validated(self, readers=None):
        q, k = _values(self.query, readers), _values(self.key, readers)
        _check(_tensor(q) and _tensor(k) and q.is_floating_point() and k.is_floating_point()
               and q.device == k.device and q.device.type in {"cpu", "cuda", "mps"}
               and q.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
               and k.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64), "unsupported inputs")
        _check(type(self.is_causal) is bool, "unsupported causal flag")
        for value, name in ((self.scale, "scale"), (self.softcap, "softcap")):
            _check(value is None or (type(value) in (float, int) and math.isfinite(value)), f"invalid {name}")
        _check(self.softcap is None or self.softcap >= 0, "invalid softcap")
        win = self.window_size
        if win is not None:
            _check(type(win) in (tuple, list) and len(win) == 2 and all(
                type(edge) is int and -1 <= edge < 2**31 for edge in win), "invalid window_size")
            win = tuple(win)
        packed = self.cu_seqlens_q is not None or self.cu_seqlens_k is not None
        _check(q.ndim == k.ndim == (3 if packed else 4) and q.shape[-1] == k.shape[-1] > 0, "unsupported layout")
        if packed:
            rows, heads, _ = q.shape
            keys, groups, _ = k.shape
            batch = 1
            for offsets, limit in ((self.cu_seqlens_q, self.max_q), (self.cu_seqlens_k, self.max_k)):
                _check(_tensor(offsets) and offsets.ndim == 1 and offsets.dtype in (torch.int32, torch.int64)
                       and 2 <= offsets.numel() <= 4097 and offsets.device == q.device, "invalid offsets")
                _check(limit is None or (type(limit) is int and 0 <= limit < 2**31), "invalid maximum length")
            _check(self.cu_seqlens_q.shape == self.cu_seqlens_k.shape, "mismatched offsets")
        else:
            batch = max(q.shape[0], k.shape[0])
            heads, rows = q.shape[1:3]
            groups, keys = k.shape[1:3]
            _check(all(x.shape[0] in (1, batch) for x in (q, k)) and batch > 0, "incompatible batches")
            _check(not self.square_only or rows == keys, "ambiguous rectangular alignment")
        _check(0 < groups <= heads <= 4096 and heads % groups == 0, "incompatible heads")
        for x in (self.padding_q, self.padding_k, self.attn_mask):
            if x is not None:
                _check(_tensor(x) and x.device == q.device and (x.dtype == torch.bool or (
                    x is self.attn_mask and not self.exclude and x.is_floating_point())), "unsupported mask")
        if self.attn_mask is not None:
            self.attn_mask.expand(batch, heads, rows, keys)
        if self.block_size is not None:
            pairs = [(self.partial_counts, self.partial_indices)]
            if self.full_counts is not None or self.full_indices is not None:
                pairs.append((self.full_counts, self.full_indices))
            for counts, indices in pairs:
                _check(all(_tensor(x) and x.dtype in (torch.int32, torch.int64) and x.device == q.device
                           for x in (counts, indices)) and counts.shape == indices.shape[:-1] and counts.ndim == 3
                       and counts.shape[0] in (1, batch) and counts.shape[1] in (1, heads)
                       and counts.shape[2] == (rows + self.block_size[0] - 1) // self.block_size[0],
                       "unsupported block layout")
        return replace(self, query=q, key=k, window_size=win, score_mod=_modifier(self.score_mod, 5),
                       mask_mod=_modifier(self.mask_mod, 4))

    def documents(self):
        if self.cu_seqlens_q is None:
            yield self.query, self.key, 0, 0
            return
        qs, ks = self.cu_seqlens_q.tolist(), self.cu_seqlens_k.tolist()
        for bounds, total, maximum in ((qs, len(self.query), self.max_q), (ks, len(self.key), self.max_k)):
            limit = total if maximum is None else maximum
            _check(bounds[0] == 0 and bounds[-1] == total
                   and all(0 <= b - a <= limit for a, b in zip(bounds, bounds[1:])), "invalid document boundaries")
        for i, (q0, k0) in enumerate(zip(qs[:-1], ks[:-1])):
            q, k = self.query[q0:qs[i + 1]], self.key[k0:ks[i + 1]]
            _check(not self.square_only or len(q) == len(k), "ambiguous rectangular alignment")
            yield q.transpose(0, 1)[None], k.transpose(0, 1)[None], q0, k0


def _sparse(call, b, h, rows, cols):
    """Use only each row's valid prefix. Full blocks bypass the element mask."""
    qr, kc = call.block_size
    row_ids, col_ids = rows // qr, cols // kc
    ncols = (len(cols) + kc - 1) // kc

    def listed(counts, indices):
        if counts is None:
            return torch.zeros((len(rows), len(cols)), dtype=torch.bool, device=cols.device)
        batch, head = b % counts.shape[0], h % counts.shape[1]
        length = counts[batch, head].index_select(0, row_ids)
        blocks = indices[batch, head].index_select(0, row_ids)
        _check(bool(((length >= 0) & (length <= blocks.shape[-1])).all()), "invalid block counts")
        prefix = torch.arange(blocks.shape[-1], device=cols.device) < length[:, None]
        ids = blocks.masked_fill(~prefix, ncols).long()
        _check(bool(((ids >= 0) & ((ids < ncols) | ~prefix)).all()), "invalid block index")
        selected = torch.zeros((len(rows), ncols + 1), device=cols.device, dtype=torch.bool)
        selected.scatter_(1, ids, True)
        _check(bool((selected[:, :ncols].sum(1) == length).all()), "duplicate block index")
        return selected.index_select(1, col_ids)

    partial = listed(call.partial_counts, call.partial_indices)
    full = listed(call.full_counts, call.full_indices)
    _check(not bool((partial & full).any()), "overlapping blocks")
    if call.element_mask_only:
        _check(bool((partial | full).all()) and (call.mask_mod is None or not bool(full.any())),
               "unfused attention does not verify block visibility")
    return partial, full


def _scores(call, q, k, b, h, rows, cols, delta, mask):
    scale = call.scale if call.scale is not None else 1 / math.sqrt(q.shape[-1])
    scores = (q.float() @ k.float().T) * scale
    if call.softcap:
        scores = call.softcap * torch.tanh(scores / call.softcap)
    valid = torch.ones_like(scores, dtype=torch.bool)
    if call.score_mod is not None or call.mask_mod is not None:
        bi, hi = (torch.full((), x, dtype=torch.int32, device=q.device) for x in (b, h))
        ii, jj = rows.int()[:, None], cols.int()[None]
    if call.score_mod is not None:
        scores = call.score_mod(scores, bi, hi, ii, jj).expand_as(scores)
        _check(scores.is_floating_point(), "invalid score modifier")
    if call.block_size is not None:
        partial, full = _sparse(call, b, h, rows, cols)
        if call.mask_mod is not None:
            i, j = partial.nonzero(as_tuple=True)
            keep = call.mask_mod(bi, hi, ii[i, 0], jj[0, j])
            _check(keep.dtype == torch.bool, "invalid mask modifier")
            partial[i, j] = keep
        valid &= partial | full
    elif call.mask_mod is not None:
        valid &= call.mask_mod(bi, hi, ii, jj)
    if call.is_causal or call.window_size is not None:
        center = rows[:, None] + delta
        left, right = call.window_size or (-1, -1)
        if left >= 0:
            valid &= cols >= center - left
        if call.is_causal or right >= 0:
            valid &= cols <= center + (0 if call.is_causal else right)
    if call.padding_q is not None:
        valid &= ~call.padding_q[b, rows, None] & ~call.padding_k[b, cols]
    if mask is not None:
        if mask.dtype == torch.bool:
            valid &= ~mask if call.exclude else mask
        else:
            scores = scores + mask.float()
    return scores.masked_fill(~valid, -math.inf)


def reduce_attention(call, map_size, chunk_elements):
    """Compute per-head statistics and sample zero's map in bounded row tiles.

    One batch and head at a time avoids expanding grouped keys. Bound the
    FP32 key cast separately and cap score tiles at a million elements, including
    the index and visibility work for sparse blocks. Packed rows use absolute
    bins but local mask coordinates. Only rows with two or more visible keys
    enter the entropy means.
    """
    packed = call.cu_seqlens_q is not None
    q, k = call.query, call.key
    batch = 1 if packed else max(len(q), len(k))
    rows, keys = (len(q), len(k)) if packed else (q.size(2), k.size(2))
    heads, groups = q.size(1), k.size(1)
    dev = q.device
    maximum = torch.full((heads,), -math.inf, device=dev, dtype=torch.float32)
    entropy, share, rich = torch.zeros(3, heads, device=dev, dtype=torch.float32)
    masked, invalid = torch.zeros(2, device=dev, dtype=torch.int64)
    height, width = min(rows, map_size), min(keys, map_size)
    pooled = torch.zeros(height, width, device=dev, dtype=torch.float32)
    hits = torch.zeros(height, device=dev, dtype=torch.float32)
    mask = None if call.attn_mask is None else call.attn_mask.expand(batch, heads, rows, keys)
    budget = min(chunk_elements, 1 << 20)
    if call.padding_q is not None:
        for padding in (call.padding_q, call.padding_k):
            _check(not bool((padding[:, :-1] & ~padding[:, 1:]).any()), "noncontiguous padding")
    for query, key, q0, k0 in call.documents():
        nq, nk, dim = query.size(2), key.size(2), query.size(3)
        if not nq or not nk:
            masked += nq * heads * batch
            continue
        _check(nk <= budget and nk * dim <= 1 << 24, "attention row exceeds probe budget")
        stride = max(nk, width, dim, 1)
        if call.block_size is not None:
            stride = max(stride, call.partial_indices.shape[-1],
                         call.full_indices.shape[-1] if call.full_indices is not None else 0)
        step = min(budget // nk, (1 << 20) // stride)
        _check(step > 0, "attention tile exceeds probe budget")
        cols = torch.arange(nk, device=dev)
        bins = (cols + k0) * width // keys
        for b in range(batch):
            delta = nk - nq if call.bottom_right else 0
            if call.padding_q is not None and call.bottom_right:
                delta = (~call.padding_k[b]).sum() - (~call.padding_q[b]).sum()
            for start in range(0, nq, step):
                stop = min(nq, start + step)
                row = torch.arange(start, stop, device=dev)
                sample = pooled.new_zeros(stop - start, width)
                valid_heads = hits.new_zeros(stop - start)
                for h in range(heads):
                    selected = None if mask is None else mask[b, h, q0 + start:q0 + stop, k0:k0 + nk]
                    score = _scores(call, query[b % len(query), h, start:stop],
                                    key[b % len(key), h // (heads // groups)], b, h, row, cols, delta, selected)
                    bad = (score.isnan() | score.isposinf()).any(-1)
                    visible = score.isfinite()
                    count = visible.sum(-1)
                    ok = ~bad & (count > 0)
                    invalid += bad.sum()
                    masked += (~bad & ~ok).sum()
                    score = score.masked_fill(~visible, -math.inf)
                    maximum[h] = torch.maximum(maximum[h], score.amax())
                    probs = score.softmax(-1).nan_to_num() * ok[:, None]
                    ent = -(probs * probs.clamp_min(1e-30).log()).sum(-1)
                    informative = ok & (count >= 2)
                    entropy[h] += (ent * informative).sum()
                    share[h] += (ent / count.clamp_min(2).float().log() * informative).sum()
                    rich[h] += informative.sum()
                    if not b:
                        sample.index_add_(1, bins, probs)
                        valid_heads += ok
                if not b:
                    targets = (row + q0) * height // rows
                    pooled.index_add_(0, targets, sample / valid_heads.clamp_min(1)[:, None])
                    hits.index_add_(0, targets, (valid_heads > 0).float())
    return dict(max_logit=maximum, entropy=entropy / rich, entropy_share=share / rich,
                masked_rows=masked, invalid_rows=invalid, rows=batch * heads * rows, query_len=rows,
                key_len=keys, map=pooled / hits.clamp_min(1)[:, None])
