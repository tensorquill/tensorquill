"""Watching MoE routers, below `Session`: `Router`, the forward hook that counts a router's chosen experts
on the device, its token entropy, the checks of a router given to `init`, and why a router is refused. Moved
out of `capture.py` as it stood, which re-exports every name here, so `tensorquill.capture.<name>` (and
`tensorquill.Router`) still resolves; `Router.__module__` is now this module's name.

- `Router`, and what `routers="auto"` hands a hook (`_AutoIndices`).
- The hook (`_router_hook`), its counts buffer's width (`_count_width`), and what it reads from a router's
  output (`_detached`, `_routing_map`, `_tokens`, `_ids_per_token`, `_token_entropy`).
- The refusals, each with its reason and its fix (`_refusal`, `_auto_refusal`, `_not_indices`,
  `_unusable`, `_index_range_problem`, `_entropy_refusal`), and the checks made before any hook
  (`_check_router`).
- `_router_stats`, what a record says of one router's counts: tokens routed, entropy, diversity, dead experts.

The two rules stated at the top of `capture.py` hold for the hook here. It is made by its factory
(`_router_hook` returns it) when `Session` registers it, before the model's first compiled call, so the function registered
is the one made there, as before the move; nothing in the package keys on a hook's `__module__` or
`__qualname__`.

It must not import `capture.py`:
`capture.py` and `capture_options.py` import it.
"""

from __future__ import annotations

import math
import operator
import weakref
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Callable, Sequence

import torch
from torch import nn

from . import capture_phases
from .readers._routers import INDICES, LINEAR, MAP_OR_INDICES, _post_logit_problem, _shipped
from .router_registry import qualified, _original_class, _display_label
from .capture_stats import (
    _first_tensor,
    _compiled_subclass,
    _Traced,
    _DTensor,
    _add_compiled,
    _entropy_update_compiled,
    _Evaluating,
    _evaluating,
    _Held,
    _skip_forward,
)


@dataclass(frozen=True)
class Router:
    """An MoE router to watch.

    `indices` picks the tensor of chosen expert indices out of the module's output. By
    default it is the first integer tensor in the output; else a bool routing map
    `[..., n_experts]` with one row per token, as Megatron's `TopKRouter` returns beside its
    probabilities, counted per expert as the map routes, leaving out entries whose paired float
    (the first floating-point tensor of the map's shape) is exactly zero (`_routing_map`); else
    the top-`top_k` indices of the first floating-point tensor whose last dimension equals
    `n_experts`.

    A function given as `indices` is checked as the default is, and more: it must return an
    integer tensor on the counts' device. One that raises, or returns anything else, has its router
    refused for the session (`_router_hook`), never an error in training.

    Expert ids, from `indices` or the default integer tensor, must number `top_k` for each token
    the router was called on (the open part of C06): any other count refuses the router with a
    reason naming the count, the tokens and the declared `top_k`, since `moe_top_k` tells the
    detectors how large an expert's share can be. Judged from shapes alone, so the same under
    `torch.compile`; not judged when the tokens cannot be read from the router's first argument.
    A `top_k` above `n_experts` refuses the router on every path (the default integer tensor, a
    function given as `indices`, a routing map and the top-k of logits), with the reason "its
    top_k is K but it has E experts".

    Expert ids, from `indices` or the default integer tensor, are judged on their values (the
    author's decision on C06): an id below 0 is no assignment (Megatron's -1 for no route), not
    counted, and how many there were in a step is recorded as `moe_unassigned`; an id at or above
    `n_experts` matches no expert and refuses the router from the block in which it appears. A
    routing map's entries left out of the counts (their paired float is exactly zero) are recorded
    per expert as `moe_left_out`, so `moe[e] + moe_left_out[e]` is the map's own count. Both are
    written with explicit zeros whenever their check ran, and left out when it did not apply.

    The function need not detach: it is called with grad off, on a detached view of the
    output, so it changes nothing in the model's autograd graph (activation checkpointing
    included). A router whose output holds no integer or floating-point tensor is refused.

    `n_experts` and `top_k` are integers of 1 or more: `init` refuses any other value, a bool included,
    with a ValueError before anything is made.

    `scoring` says how the router turns its logits into the scores it routes by, for its token entropy
    (`token_entropy=True`) only: `"softmax"` (the default) records the entropy of softmax(logits), and
    `"sigmoid"`, for a router that scores each expert with sigmoid(logit) as DeepSeek-V3's does, the entropy of
    its normalised scores, p_e = sigmoid(l_e) / sum over e' of sigmoid(l_e'), and no `z_loss`, a softmax quantity
    such a router does not have; its entry says `"scoring": "sigmoid"` (`_entropy_entry`). `routers="auto"` sets
    it from the registry entry (`router_registry.Entry.scoring`). `init` refuses any other value with a
    ValueError. Plain top-k selection is unchanged unless bias or groups are declared.

    `counts=` extracts one dense integer vector in global expert order. Do not include
    artificial padding, local-only expert slices or duplicate replicas in dispatched counts.
    `point=` declares `requested`, `dispatched` or `unknown`. Only declare dispatch at a
    verified observation after drops. Scores default to requested, other forms to unknown.
    A separate `logits=` for counts must describe the same tokens and experts.

    For raw gates using sigmoid selection, `bias_attr=` names a live floating vector
    on the gate or its sole parent. `n_groups=` and `topk_group=` select groups by
    their top two corrected scores. Neither modification affects entropy.
    """

    n_experts: int
    top_k: int = 1
    indices: Callable[[Any], torch.Tensor] | None = None
    logits: Callable[[Any], torch.Tensor | None] | None = None
    scoring: str = "softmax"
    _: KW_ONLY
    counts: Callable[[Any], torch.Tensor] | None = None
    point: str | None = None
    bias_attr: str | None = None
    n_groups: int | None = None
    topk_group: int | None = None


@dataclass(frozen=True, kw_only=True)
class _BoundRouter(Router):
    owner: weakref.ReferenceType[nn.Module] = field(repr=False)


class _ReturnedChoices(Router):
    """This module returns a pair with actual indices or a map. Never reconstruct from scores."""


_SCORINGS = ("softmax", "sigmoid")


def _detached(output: Any) -> Any:
    """The output as an `indices=` function is given it (`_router_hook`): a tensor, or a plain
    tuple, list or dict of what it holds, detached; any other output as it is. Only the top
    level, as `_first_tensor` reads it, and only the exact container types, so a named tuple or
    a model's own output class reaches the function unchanged."""
    def detached(x):
        if isinstance(x, torch.Tensor):
            return None if _compiled_subclass(x) else x.detach()
        return x

    if isinstance(output, torch.Tensor):
        return detached(output)
    if type(output) in (tuple, list):
        return type(output)(detached(x) for x in output)
    if type(output) is dict:
        return {k: detached(v) for k, v in output.items()}
    return output


def _routing_map(output: Any, n_experts: int, tokens: int | None) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """A router's bool routing map, and the float tensor paired with it, from its output's top level
    (as `_first_tensor` reads it); None when there is no map. The author's decision on F1.

    The map is the first bool tensor whose last dimension is `n_experts` and whose other dimensions
    multiply to the `tokens` the router was called on (not checked where the count is symbolic, as
    the integer branch of `_router_hook` does not), so a mask over the experts alone is not one.
    Megatron's `TopKRouter` returns `(probs, routing_map)`, both `[tokens, n_experts]`.

    Only an output that also holds a floating-point tensor is read this way, so that only an output
    of a float tensor and a bool map is counted differently from before: a bool tensor alone is
    refused, as it was. The paired float is the first floating-point tensor of exactly the map's
    shape; with none of that shape, every true entry of the map is counted. Where a router
    returns more than one (logits, then probabilities, then the map), the first is paired: logits
    are never exactly zero, so padding in the map (`pad_to_capacity`) would then be counted. Judged
    from types and shapes alone, so it traces the same under `torch.compile`."""
    if isinstance(output, torch.Tensor):
        candidates: Any = (output,)
    elif isinstance(output, (tuple, list)):
        candidates = output
    elif isinstance(output, dict):
        candidates = list(output.values())
    else:
        return None
    found = None
    for item in candidates:
        if (isinstance(item, torch.Tensor) and not _compiled_subclass(item) and item.dtype == torch.bool
                and item.ndim >= 1 and item.shape[-1] == n_experts):
            rows = item.numel() // n_experts if n_experts > 0 else None
            if tokens and type(rows) is int and rows != tokens:
                continue
            found = item
            break
    if found is None or not any(isinstance(item, torch.Tensor) and not _compiled_subclass(item)
                                and item.is_floating_point() for item in candidates):
        return None
    paired = None
    for item in candidates:
        if (isinstance(item, torch.Tensor) and not _compiled_subclass(item) and item.is_floating_point()
                and item.shape == found.shape):
            paired = item
            break
    return found, paired


def _tokens(args: Any) -> int | None:
    """How many tokens a router was called on: every dimension of its first tensor argument
    but the last. None when that cannot be read from the shapes alone."""
    x = args[0] if isinstance(args, (tuple, list)) and args else args
    if not isinstance(x, torch.Tensor) or _compiled_subclass(x) or x.ndim < 2:
        return None
    width = x.shape[-1]
    if type(width) is not int or width <= 0:
        return None
    total = x.numel()
    return total // width if type(total) is int else None


def _forms(spec: Router, counts: torch.Tensor, n: int) -> set[str]:
    rows = counts.reshape(n, _count_width(spec))[:, 2 * spec.n_experts + 2:].tolist()
    return {form for row in rows for i, form in ((0, "indices"), (2, "map"), (3, "scores"), (5, "counts"))
            if row[i]}


def _router_source(spec: Router, counts: torch.Tensor, n: int) -> dict[str, str] | None:
    forms = _forms(spec, counts, n)
    if not forms:
        return None
    form, = forms
    return {"form": form, "point": spec.point or ("requested" if form == "scores" else "unknown")}


def _index_range_problem(spec: Router, counts: torch.Tensor, n: int, steps: Sequence[int],
                         previous: str | None = None) -> tuple[str, None] | None:
    """Settle invalid inputs and source changes on the existing host snapshot before publication."""
    rows = counts.reshape(n, _count_width(spec))
    for i, outside in enumerate(rows[:, spec.n_experts + 1].tolist()):
        if outside:
            source = "its indices= function returned" if spec.indices is not None else "its output's first integer tensor held"
            return (
                f"{source} {outside} value{'s' if outside != 1 else ''} "
                f"outside 0 to {spec.n_experts - 1} at step {steps[i]}, which match no expert",
                None,
            )
    for i, invalid in enumerate(rows[:, -1].tolist()):
        if invalid:
            return f"its counts were negative or would overflow int64 at step {steps[i]}", None
    forms = _forms(spec, counts, n)
    if "scores" in forms and spec.point == "dispatched":
        return "scores cannot establish dispatched assignments", None
    if len(forms) > 1 or (previous and forms and previous not in forms):
        return "its measured assignment form changed during capture", None
    return None


def _refusal(name: str, spec: Router, why: str, fix: str | None = None, device: Any = None,
             auto: str | None = None) -> str:
    """Why a router is not counted and the two ways to have it counted, as one text: the
    session's warning and the value of `moe_refused` (so the evidence and the server print
    the same words). The fixes depend on how the router was named, which only the capture
    knows, and for two reasons on the reason itself (`fix`, set by `_router_hook`): output on
    another device than the counts (`device`), where the inner module's output would be too,
    and a `top_k` above the number of experts. No "; ": the evidence joins several routers'
    reasons with it.

    `auto`, for a router `routers="auto"` chose (lane SR2), names the class and entry that chose it.
    Its reason then says how the registry reads the router (an `indices=` of TensorQuill's, `_AutoIndices`,
    not the user's), and the fix is the one way left: the router given by hand."""
    if spec.counts is not None:
        return f"{why}. Supply counts= returning one nonnegative integer per expert on {device}"
    if auto is not None:
        position = spec.indices.position if isinstance(spec.indices, _AutoIndices) else None
        where = "as the first integer tensor of its output" if position is None else f"at output[{position}]"
        why = why.replace(
            "its indices= function returned", f'routers="auto" reads the chosen experts {where}, and found', 1,
        )
        hand = (
            f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...)}} by hand "
            f"with a function that returns the chosen expert indices from its output"
        )
        if fix == "device":
            hand += f" on {device}, where the counts are"
        return f'{why}. routers="auto" chose this router for {auto}. To count it, {hand}'
    inner = "name the module inside it whose output is the router's logits"
    if fix is not None and fix.startswith("top_k=") and int(fix.removeprefix("top_k=")) > spec.n_experts:
        fix = None
    if fix == "device":
        fix = (
            f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...)}} with a "
            f"function that returns the chosen expert indices from its output on {device}, where the counts are"
        )
    elif fix == "subclass":
        fix = (
            f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...)}} with a "
            f"function that returns the chosen expert indices as a plain torch.Tensor, or {inner}"
        )
    elif fix is not None and fix.startswith("top_k="):
        shown = fix.removeprefix("top_k=")
        if spec.indices is None:
            fix = (
                f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {shown})}} if it chooses {shown} "
                f"experts for each token, or tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...) with a "
                f"function that returns {spec.top_k} expert ids for each token from its output"
            )
        else:
            fix = (
                f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {shown}, indices=...)}} if it "
                f"chooses {shown} experts for each token, or change its indices= function to return {spec.top_k} "
                f"expert ids for each token"
            )
    elif fix == "top_k":
        fix = (
            f"pass routers={{{name!r}: tensorquill.Router(n_experts, top_k)}} with its number of experts and a "
            f"top_k of at most that number"
        )
    elif spec.indices is None:
        fix = (
            f"pass routers={{{name!r}: tensorquill.Router({spec.n_experts}, {spec.top_k}, indices=...)}} with a "
            f"function that returns the chosen expert indices from its output, or {inner}"
        )
    else:
        fix = (
            f"change its indices= function to return the chosen expert indices, integers from 0 to "
            f"{spec.n_experts - 1}, one or {spec.top_k} for each token, or drop indices= and {inner}"
        )
    return f"{why}. To count it, {fix}"


def _position(output: Any, position: int) -> Any:
    if isinstance(output, (tuple, list)) and position < len(output):
        return output[position]
    return None


class _PositionLogits:
    def __init__(self, position: int):
        self.position = position

    def __call__(self, output: Any) -> Any:
        return _position(output, self.position)


class _AutoIndices:
    """The `indices=` of a router `routers="auto"` chose in the registry's `INDICES` form
    (`router_registry`): the configured slot, otherwise the first integer tensor at the top level, which the
    entry's source was read to hold the chosen expert ids. With none, it returns the first
    floating-point tensor, or else the output as it is, which `_router_hook` refuses by its type (and
    `_refusal` words for `routers="auto"`): never the top-k of logits, which for a router that leaves
    the choice to its parent would count other experts
    with no refusal. Reads types only and never raises, so it is the same under `torch.compile`."""

    __slots__ = ("family", "position", "slots")

    def __init__(self, family: str, position: int | None = None, slots=()) -> None:
        self.family = family
        self.position = position
        self.slots = slots

    def __call__(self, output: Any) -> Any:
        if self.slots:
            if isinstance(output, tuple):
                for size, index in self.slots:
                    if len(output) == size:
                        return output[index]
            # Keep the diagnostic for earlier layouts which returned only logits.
            if isinstance(output, torch.Tensor) and not _compiled_subclass(output) and output.is_floating_point():
                return output
            return None
        if self.position is not None:
            return _position(output, self.position)
        found = _first_tensor(output, integer=True)
        if found is not None:
            return found
        other = _first_tensor(output, integer=False)
        return other if other is not None else output

    def __repr__(self) -> str:
        return f'<routers="auto" indices of {self.family}>'


def _auto_refusal(name: str, why: str, auto: Any, shown: str | None = None) -> str:
    """The `moe_refused` text of a router `routers="auto"` refused before any hook (`router_registry.resolve`):
    the registry's reason and how to count it by hand. Under the model class's own name when no router
    could be named (a class not in the registry, a configuration that does not say where routers are).
    The fix names no numbers: a router refused for its width or its top_k does not route with the
    configuration's, and one given those by hand would be counted wrongly; a name that is no module of
    the model cannot be given at all."""
    hand = "tensorquill.Router(n_experts, top_k) with the number of experts and the top_k it routes with"
    if name == auto.model_class:
        return f"{why}. To count its routers, pass routers= by hand, each router module's name mapped to {hand}"
    if name in auto.missing:
        return (f"{why}. To count the router of that layer, pass routers= by hand with the name of the module "
                f"that routes it, mapped to {hand}")
    return (f"{why}. To count it, pass routers={{{name if shown is None else shown!r}: {hand}}} by hand, with indices= if the first "
            f"integer tensor of its output is not the chosen expert ids")


def _not_indices(idx: Any, device: torch.device) -> str | None:
    """What makes the `indices=` function's result unusable as expert indices, from its type
    alone; None when it is an integer tensor on the counts' device."""
    if not isinstance(idx, torch.Tensor):
        return f"its indices= function returned {type(idx).__name__}, not a tensor"
    if idx.is_floating_point() or idx.is_complex() or idx.dtype == torch.bool:
        return f"its indices= function returned a {str(idx.dtype).removeprefix('torch.')} tensor, not integer expert indices"
    if idx.device != device:
        return f"its indices= function returned a tensor on {idx.device}, not on {device} where the counts are"
    wrong = _unusable(idx, device, "the tensor its indices= function returned")
    return None if wrong is None else wrong[0]


def _unusable(t: torch.Tensor, device: torch.device, what: str) -> tuple[str, str | None] | None:
    """What makes a tensor of indices or logits raise in the counting (`_router_hook`), from
    its type, layout, device and dtype alone: no data, so no sync, and the same under
    `torch.compile`, where an op that raises fails the trace before any `except` could see
    it. The reason, and the fix `_refusal` names for it; None when the counting can read the
    tensor. In eager mode only what raises is refused (and the hook's `try` catches the rest).
    Under `torch.compile` a tensor subclass other than `nn.Parameter` is refused by its type alone
    (`_compiled_subclass`), the well-behaved ones that AOTAutograd would have counted included:
    the author's decision on lane T2's item 3, since a raising op fails the trace there."""
    if _DTensor is not None and isinstance(t, _DTensor):
        return f"{what} is a DTensor, not a plain tensor", None
    if _compiled_subclass(t):
        return f"{what} is a {type(t).__name__}, a tensor subclass, which TensorQuill does not count under torch.compile", "subclass"
    if t.is_nested:
        return f"{what} is a nested tensor", None
    if t.layout != torch.strided:
        return f"{what} is a {str(t.layout).removeprefix('torch.')} tensor, not a dense one", None
    if t.device != device:
        return f"{what} is on {t.device}, not on {device} where the counts are", "device"
    if t.is_floating_point() and t.dtype.itemsize == 1:
        return f"{what} is {str(t.dtype).removeprefix('torch.')}, which TensorQuill cannot count", None
    return None



def _ids_per_token(chosen: Any, tokens: int | None, spec: Router) -> int | None:
    """How many expert ids for each token `chosen` ids, a whole multiple of `tokens`, are, when that
    is not the router's `top_k`, so the router is refused (`_ids_per_token_why`, and the fix
    `_refusal` names for it); None when they number `top_k` for each token, or when either count is
    not a plain int (no tokens read from the first argument; a symbolic size under `torch.compile`).
    Before, any whole multiple was counted whatever `top_k` said (C06): two ids a token under a
    declared top-1 were counted as top-1 assignments, and the share detectors, which read
    `moe_top_k`, judged them against the wrong limit."""
    if not tokens or type(tokens) is not int or type(chosen) is not int:
        return None
    if chosen == tokens * max(spec.top_k, 1):
        return None
    return chosen // tokens


def _ids_per_token_why(what: str, chosen: int, tokens: int, spec: Router) -> str:
    """The refusal's reason for `_ids_per_token`, built once (`refuse`)."""
    return (
        f"{what} {chosen} expert ids for the {tokens} tokens it was called on, {chosen // tokens} for each, "
        f"but its top_k is {spec.top_k}"
    )


_PROBABILITIES_TOKENS = 32


def _probabilities_tolerance(dtype: torch.dtype) -> float:
    """How far from 1 a row's sum, and the sum of its magnitudes, may be and still read as probabilities
    (`_token_entropy`): the larger of 1e-3 and the machine epsilon of the hooked output's dtype. A softmax rounded to
    that dtype has each `p_e` within half an epsilon of itself relative to it, so the row's sum is within half an
    epsilon of 1 whatever the number of experts (sum of `p_e * eps / 2` is `eps / 2`): bfloat16 0.0039, so its
    tolerance is 0.0078; float16 and float32 keep 1e-3. Read from the dtype alone, a constant under
    `torch.compile`."""
    return max(1e-3, float(torch.finfo(dtype).eps))


_ENTROPY_WIDTH = 6


def _token_entropy(logits: torch.Tensor, entropy: torch.Tensor, sigmoid: bool = False) -> None:
    """Add one forward's token entropy, z-loss (`logsumexp(logits)^2`), and largest `|logit|`
    to a router's `_ENTROPY_WIDTH`-slot `entropy` buffer (`token_entropy=True`), in place, with
    no sync: `[sum of H, tokens, tokens whose row reads as probabilities, sum of logsumexp^2,
    max(|logit|) ignoring -inf masks, forwards read]`.

    `sigmoid` (a router given `scoring="sigmoid"`, fixed when its hook is made, so one trace per router): H is
    the entropy of the normalised sigmoid scores, sigmoid(l_e) / sum of sigmoid(l_e'), which is the softmax of
    `y = logsigmoid(l)`. `y` is first shifted by its row's maximum, `u = y - max(y)`, which the softmax does not
    see, and H taken as `logsumexp(u) - sum of p_e * u_e`: both terms are at least 0, so H is never negative, and an
    exactly uniform row reads ln(n_experts) in float32. Without the shift float32 rounds `logsumexp(y)` once the logits
    reach about -1e3: every logit at -1e4 (uniform scores) read 1.19 at 64 experts against ln 64 = 4.16, -1e30 read
    6.3e31. The softmax form `-sum of p_e * log p_e` was within 2.5e-6 of a float64 reference at 256 experts and one
    token, this one within 4.1e-7 (CPU, PyTorch 2.15.0 and 2.6.0, Dec 10, 2026), since `u` is small where `log p` is
    near ln(n_experts). The z-loss slot gets 0, and the third slot counts the rows whose every value lies within [0, 1],
    as sigmoid scores do, and that are not constant: a constant row reads uniform whatever its value, so it is no
    evidence (a gate whose weights start at 0, or padding). A softmax router's counts rows that read as
    probabilities (`_probabilities_tolerance`).
    `max(|logit|)` reads the logits as given either way.

    A softmax router's H is taken the same way on its logits shifted by their row's maximum `m`, `u = x - m`:
    without it every logit at -1e30 (a large finite mask on every expert) read 0, a full collapse, against ln 64 at 64
    experts, and logits of -1e4 or +1e4 were 1e-3 off; with it H is never negative and a uniform row reads ln(n) in
    float32, at 4096 experts too. One `logsumexp` of `u` gives both H and `z_loss` (`(lse(u) + m)^2`, `m` itself
    where it is not finite, as `logsumexp` gives), avoiding a second reduction over experts; on the CPU the z-loss is
    bit for bit what `logsumexp(x)^2` gave (720 random inputs, PyTorch 2.15.0 and 2.6.0). `max(|logit|)` excludes `-inf` masked experts
    (while keeping `+inf` and `NaN`) and reduces via `maximum` across gradient-accumulation
    microbatches; empty batches (`0` tokens) trace without data-dependent branches.
    Under `torch.compile` the write goes through `_entropy_update_compiled`."""
    x = logits.float()
    floor = torch.finfo(torch.float32).min
    if sigmoid:
        scored = torch.nn.functional.logsigmoid(x)
        shifted = scored - scored.amax(dim=-1, keepdim=True)
        lse = torch.logsumexp(shifted, dim=-1)
        p = (shifted - lse.unsqueeze(-1)).exp()
        h = lse - p.mul_(shifted.clamp_min_(floor)).sum(dim=-1)
        z = torch.zeros_like(lse)
    else:
        top = x.amax(dim=-1, keepdim=True)
        shifted = x - top
        lse = torch.logsumexp(shifted, dim=-1)
        p = (shifted - lse.unsqueeze(-1)).exp()
        h = lse - p.mul_(shifted.clamp_min_(floor)).sum(dim=-1)
        top = top.squeeze(-1)
        z = torch.where(torch.isfinite(top), lse + top, top).square()
    if sigmoid:
        low, high = x.amin(dim=-1), x.amax(dim=-1)
        probs = (low >= 0) & (high <= 1) & (high > low)
    else:
        near = _probabilities_tolerance(logits.dtype)
        total = x.sum(dim=-1)
        size = torch.linalg.vector_norm(x, 1, dim=-1)
        probs = ((total - 1).abs() <= near) & ((size - 1).abs() <= near)
    row_max = torch.where(torch.isneginf(x), 0.0, x.abs()).amax(dim=-1).reshape(-1)
    max_abs = torch.cat((row_max, x.new_zeros(1))).amax().to(entropy.dtype)
    rows = torch.stack((h, torch.ones_like(h), probs.to(h.dtype), z), dim=-1).reshape(-1, 4)
    sums = rows.to(entropy.dtype).sum(dim=0)
    zero = sums.new_zeros(1)
    one = sums.new_ones(1)
    added = torch.cat((sums, zero, one))
    if torch.compiler.is_compiling():
        _entropy_update_compiled(entropy, added, max_abs)
    else:
        entropy.add_(added)
        entropy[4] = torch.maximum(entropy[4], max_abs)


def _count_width(spec: Router) -> int:
    """Slots in a router's counts buffer, filled by `_router_hook` and read in `flush` with the copy to
    the CPU made anyway, so the values are judged without a sync and the hook's shapes depend on the
    `Router` alone (the same under `torch.compile`). For `E = n_experts`:

    - `[0, E)`: assignments per expert (`moe`);
    - `E`: ids below 0, which are no assignment (Megatron's -1 for no route): `moe_unassigned`;
    - `E + 1`: ids at or above `E`, which match no expert, and ids of an unsigned tensor that its cast to int64 took
      below 0 (a uint64 id above int64's range): the router is refused (`_judge_index_ranges`);
    - `[E + 2, 2E + 2)`: true routing-map entries left out because their paired float is exactly 0,
      per expert, so `moe[e] + moe_left_out[e]` is Megatron's own `routing_map.sum(dim=0)`: `moe_left_out`;
    - `2E + 2`: forwards whose expert ids were checked (the integer and `indices=` paths);
    - `2E + 3`: forwards whose routing map was checked against a paired float;
    - `2E + 4`: forwards counted from a routing map, paired or not;
    - `2E + 5`: forwards counted from the top-k of scores (logits);
    - `2E + 6`: forwards left out as evaluations and held (`_skip_forward`, eager only): on a step
      where one was held and none of `2E + 2`, `2E + 4` and `2E + 5` counts a forward, nothing of the
      step's forward was read, and the router is left out of that record (AUD-1, wave AG).

    - `2E + 7`: forwards with a count vector, including an all-zero vector;
    - `2E + 8`: invalid vector inputs, latched before accumulation until settlement.
    """
    return 2 * spec.n_experts + 9


def _bias_valid(bias: Any, experts: int) -> bool:
    return (type(bias) in (torch.Tensor, nn.Parameter) and bias.layout == torch.strided
            and not bias.is_nested and bias.shape == (experts,) and bias.is_floating_point()
            and bias.dtype.itemsize > 1)


def _select(logits: torch.Tensor, top_k: int, bias: torch.Tensor | None, groups: int | None,
            keep: int | None) -> torch.Tensor:
    scores = logits.float().sigmoid()
    if bias is not None:
        scores = scores + bias.detach().float()
    if groups is not None:
        grouped = scores.unflatten(-1, (groups, scores.shape[-1] // groups))
        totals = grouped.topk(2, dim=-1).values.sum(-1)
        chosen = totals.topk(keep, dim=-1, sorted=False).indices
        selected = torch.zeros_like(totals, dtype=torch.bool).scatter_(-1, chosen, True)
        scores = grouped.masked_fill(~selected.unsqueeze(-1), -torch.inf).flatten(-2)
    return scores.topk(top_k, dim=-1, sorted=False).indices


def _vector_hits(counts: torch.Tensor, vector: torch.Tensor, experts: int) -> torch.Tensor:
    """Check every addend before addition, including overflow that could later wrap back."""
    values = vector.detach().to(torch.int64)
    invalid = (values < 0) | (values > (2**63 - 1) - counts[:experts])
    hits = torch.zeros_like(counts)
    hits[:experts] = values.masked_fill(invalid, 0)
    hits[-2] = 1
    hits[-1] = invalid.any()
    return hits


def _converted(tensor, readers):
    if type(tensor) in (torch.Tensor, nn.Parameter) or _compiled_subclass(tensor) or readers is None:
        return tensor
    from .capture_tensors import tensor_values

    if _DTensor is not None and isinstance(tensor, _DTensor):
        return tensor
    return tensor_values(tensor, readers)


def _represented_output(output, readers):
    """Resolve top-level tuple, list and dictionary slots before assigning roles by dtype.

    A refused slot cannot serve as map weights or raw logits. An independent slot
    holding integer assignments remains usable.
    """
    if not isinstance(output, (tuple, list, dict)):
        return output, False
    items = output.values() if isinstance(output, dict) else output
    if not any(isinstance(t, torch.Tensor) and type(t) not in (torch.Tensor, nn.Parameter) for t in items):
        return output, False
    values = []
    unread = False
    for t in items:
        if isinstance(t, torch.Tensor) and type(t) not in (torch.Tensor, nn.Parameter):
            t = _converted(t, readers)
            if type(t) not in (torch.Tensor, nn.Parameter):
                t = None
                unread = True
        values.append(t)
    if isinstance(output, dict):
        return dict(zip(output, values)), unread
    return tuple(values) if isinstance(output, tuple) else values, unread


def _extra_entropy(spec, output, tokens, entropy, sigmoid, tensor_readers):
    if entropy is None or spec.logits is None:
        return
    try:
        with torch.no_grad():
            extracted = spec.logits(_detached(output))
            if isinstance(extracted, torch.Tensor):
                extracted = _converted(extracted, tensor_readers)
            if (isinstance(extracted, torch.Tensor)
                    and _unusable(extracted, entropy.device, "its logits tensor") is None
                    and extracted.is_floating_point() and extracted.ndim >= 1
                    and extracted.shape[-1] == spec.n_experts
                    and (tokens is None or extracted.numel() == tokens * spec.n_experts)):
                _token_entropy(extracted.detach(), entropy, sigmoid)
    except Exception:  # noqa: BLE001 invalid optional logits must not discard valid assignments
        return


def _router_hook(
    counts: torch.Tensor,
    spec: Router,
    problems: list[tuple[str, str | None]] | None = None,
    phase: _Evaluating | None = None,
    held: _Held | None = None,
    entropy: torch.Tensor | None = None,
    traced: _Traced | None = None,
    custom: bool = False,
    tensor_readers=None,
    pass_target=None,
) -> Callable[..., None]:
    """The forward hook that adds a router's chosen experts to `counts`. Nothing in it raises
    into training: what cannot be counted refuses the router for the session (`problems`,
    said once by the session and written under `moe_refused`), first from types, layouts,
    devices and shapes alone, so the same under `torch.compile`, and in eager mode from any
    exception left, which is caught and said by its type's name alone: the hook never reads an
    error's message, so none is kept. A forward that is not training (`_evaluating`) is left
    out before anything is read, so an evaluation batch is neither counted nor refused.

    `entropy` accumulates token entropy independently from selection, from raw scores
    or a separate matching logits tensor. Missing logits leave measured assignments intact."""
    phase = phase or _Evaluating()
    sigmoid = spec.scoring == "sigmoid"
    traced = _Traced() if traced is None else traced
    traced.problems = problems
    experts = spec.n_experts
    ids_start = torch.zeros(_count_width(spec), dtype=counts.dtype, device=counts.device)
    ids_start[2 * experts + 2] = 1
    scores_start = torch.zeros_like(ids_start)
    scores_start[2 * experts + 5] = 1
    ids_start32, scores_start32 = ids_start.to(torch.int32), scores_start.to(torch.int32)
    no_ids = torch.zeros(2, dtype=counts.dtype, device=counts.device)
    map_checked = torch.tensor([0, 1, 1, 0, 0, 0, 0], dtype=counts.dtype, device=counts.device)
    unchecked_map = torch.zeros(experts + 9, dtype=counts.dtype, device=counts.device)
    unchecked_map[experts + 4] = 1

    def refuse(why: Callable[[], str], fix: str | None = None) -> None:
        if torch.compiler.is_compiling():
            traced.why, traced.fix = why(), fix
            return
        found = traced.problems
        if found is not None and not found:
            found.append((why(), fix))

    def count(args: Any, output: Any) -> None:
        if pass_target is not None:
            pass_target.observe()
        logits = None
        if isinstance(output, torch.Tensor) and _compiled_subclass(output):
            wrong = _unusable(output, counts.device, "its output's first floating-point tensor")
            refuse(lambda: wrong[0], wrong[1])
            return
        if spec.counts is None and (spec.indices is None or isinstance(spec.indices, _AutoIndices)):
            output, unread = _represented_output(output, tensor_readers)
            if unread and spec.indices is None and _first_tensor(output, integer=True) is None:
                refuse(lambda: "a router output could not be converted to plain values")
                return
        if spec.counts is not None:
            try:
                with torch.no_grad():
                    vector = spec.counts(_detached(output))
            except Exception:  # noqa: BLE001
                refuse(lambda: "its counts= function failed")
                return
            if (type(vector) not in (torch.Tensor, nn.Parameter)
                    or vector.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64,
                                            torch.uint16, torch.uint32, torch.uint64)
                    or vector.device != counts.device or vector.layout != torch.strided
                    or vector.is_nested or vector.shape != (experts,)):
                refuse(lambda: "its counts= function did not return a dense integer vector on the counts device")
                return
            if spec.top_k > experts:
                refuse(lambda: f"its top_k is {spec.top_k} but it has {experts} experts", "top_k")
                return
            hits = _vector_hits(counts, vector, experts)
            _extra_entropy(spec, output, _tokens(args), entropy, sigmoid, tensor_readers)
            idx = None
        elif spec.indices is not None:
            try:
                with torch.no_grad():
                    idx = spec.indices(_detached(output))
            except Exception as error:  # noqa: BLE001, F841 the lambda below reads it, and refuse calls that lambda at once
                refuse(lambda: f"its indices= function raised {type(error).__name__}")  # noqa: F821 refuse calls this lambda at once, inside the except
                return
            if isinstance(idx, torch.Tensor) and type(idx) not in (torch.Tensor, nn.Parameter):
                refuse(lambda: "its indices= function returned a tensor subclass, not plain expert IDs")
                return
            wrong = _not_indices(idx, counts.device)
            if wrong is not None:
                refuse(lambda: wrong)
                return
            tokens, chosen = _tokens(args), idx.numel()
            if (custom or isinstance(spec.indices, _AutoIndices)) and tokens == 0 and type(chosen) is int and chosen:
                refuse(lambda: "its indices= function returned expert ids for an empty input")
                return
            if tokens and type(chosen) is int and (chosen < tokens or chosen % tokens):
                refuse(lambda: (
                    f"its indices= function returned shape {tuple(idx.shape)}, which is not expert indices for "
                    f"the {tokens} tokens it was called on"
                ))
                return
            each = _ids_per_token(chosen, tokens, spec)
            if each is not None:
                refuse(lambda: _ids_per_token_why("its indices= function returned", chosen, tokens, spec), f"top_k={each}")
                return
            if spec.top_k > spec.n_experts:
                refuse(lambda: f"its top_k is {spec.top_k} but it has {spec.n_experts} experts", "top_k")
                return
            _extra_entropy(spec, output, tokens, entropy, sigmoid, tensor_readers)
        else:
            if isinstance(spec, _ReturnedChoices):
                if (not isinstance(output, tuple) or len(output) != 2
                        or not all(isinstance(v, torch.Tensor) and not _compiled_subclass(v) for v in output)
                        or not output[0].is_floating_point() or output[1].is_floating_point()
                        or (output[1].dtype == torch.bool and output[0].shape != output[1].shape)):
                    refuse(lambda: "its output does not contain the expected pair of weights and assignments")
                    return
            if isinstance(spec.logits, _PositionLogits):
                if (not isinstance(output, tuple) or len(output) != 2
                        or not all(isinstance(t, torch.Tensor) and not _compiled_subclass(t) for t in output)
                        or not output[0].is_floating_point() or output[0].shape != output[1].shape):
                    refuse(lambda: "its selection logits are not in the expected pair")
                    return
                output = spec.logits(output)
            if isinstance(output, torch.Tensor) and type(output) not in (torch.Tensor, nn.Parameter):
                output = _converted(output, tensor_readers)
                if output is None:
                    refuse(lambda: "its logits could not be converted to plain values")
                    return
            if custom or isinstance(spec.logits, _PositionLogits):
                if not isinstance(output, torch.Tensor) or _compiled_subclass(output) or not output.is_floating_point():
                    refuse(lambda: "its output is not a floating-point logits tensor")
                    return
                tokens = _tokens(args)
                if tokens is not None and output.numel() != tokens * spec.n_experts:
                    refuse(lambda: "its logits do not match the token and expert counts")
                    return
            idx = _first_tensor(output, integer=True)
            if idx is not None:
                tokens, chosen = _tokens(args), idx.numel()
                if tokens and type(chosen) is int and (chosen < tokens or chosen % tokens):
                    refuse(lambda: (
                        f"its output's first integer tensor has shape {tuple(idx.shape)}, which is not expert "
                        f"indices for the {tokens} tokens it was called on"
                    ))
                    return
                if spec.top_k > spec.n_experts:
                    refuse(lambda: f"its top_k is {spec.top_k} but it has {spec.n_experts} experts", "top_k")
                    return
                each = _ids_per_token(chosen, tokens, spec)
                if each is not None:
                    refuse(lambda: _ids_per_token_why("its output's first integer tensor holds", chosen, tokens, spec), f"top_k={each}")
                    return
                wrong = _unusable(idx, counts.device, "its output's first integer tensor")
                if wrong is not None:
                    refuse(lambda: wrong[0], wrong[1])
                    return
            elif (found := _routing_map(output, spec.n_experts, _tokens(args))) is not None:
                routing_map, paired = found
                if spec.top_k > spec.n_experts:
                    refuse(lambda: f"its top_k is {spec.top_k} but it has {spec.n_experts} experts", "top_k")
                    return
                for tensor, what in ((routing_map, "its routing map"), (paired, "the float tensor paired with its routing map")):
                    wrong = None if tensor is None else _unusable(tensor, counts.device, what)
                    if wrong is not None:
                        refuse(lambda: wrong[0], wrong[1])
                        return
                kept = routing_map.detach()
                if paired is None:
                    hits = torch.cat([kept.reshape(-1, experts).sum(0), unchecked_map])
                else:
                    left = (kept & (paired.detach() == 0)).reshape(-1, experts).sum(0)
                    routed = kept.reshape(-1, experts).sum(0) - left
                    hits = torch.cat([routed, no_ids, left, map_checked])
            else:
                if isinstance(spec, _ReturnedChoices):
                    refuse(lambda: "its output does not contain valid expert indices or a matching routing map")
                    return
                logits = _first_tensor(output, integer=False)
                if logits is None:
                    refuse(lambda: (
                        f"its output is a {str(output.dtype).removeprefix('torch.')} tensor, not expert indices or logits"
                        if isinstance(output, torch.Tensor)
                        else f"its output, a {type(output).__name__}, holds no integer or floating-point tensor "
                        f"at its top level"
                    ))
                    return
                if _compiled_subclass(logits):
                    wrong = _unusable(logits, counts.device, "its output's first floating-point tensor")
                    refuse(lambda: wrong[0], wrong[1])
                    return
                if logits.ndim < 1 or logits.shape[-1] != spec.n_experts:
                    refuse(lambda: (
                        f"its output has no integer tensor and its first floating-point tensor has shape "
                        f"{tuple(logits.shape)}, which is not logits for its {spec.n_experts} experts"
                    ))
                    return
                if spec.n_experts < max(spec.top_k, 1):
                    refuse(lambda: f"its top_k is {spec.top_k} but it has {spec.n_experts} experts", "top_k")
                    return
                wrong = _unusable(logits, counts.device, "its output's first floating-point tensor")
                if wrong is not None:
                    refuse(lambda: wrong[0], wrong[1])
                    return
                logits = logits.detach()
                if spec.bias_attr is not None or spec.n_groups is not None:
                    bias = None
                    if spec.bias_attr is not None:
                        bias = getattr(spec.owner(), spec.bias_attr, None)
                        if not _bias_valid(bias, experts) or bias.device != logits.device:
                            refuse(lambda: "its live selection bias is not a compatible floating vector")
                            return
                    idx = _select(logits, spec.top_k, bias, spec.n_groups, spec.topk_group)
                elif isinstance(spec.logits, _PositionLogits):
                    if logits.ndim != 2:
                        refuse(lambda: "its selection logits must be a matrix")
                        return
                    idx = logits.topk(spec.top_k, dim=1).indices
                else:
                    idx = (
                        logits.argmax(dim=-1)
                        if spec.top_k <= 1
                        else logits.topk(spec.top_k, dim=-1).indices
                    )
                if entropy is not None:
                    _token_entropy(logits, entropy, sigmoid)
        if idx is not None:
            flat = idx.detach().reshape(-1).to(torch.int64)
            narrow = flat.numel() < 2**31
            if spec.indices is not None or logits is None:
                below = experts if idx.dtype.is_signed else experts + 1
                slot = torch.where(flat < 0, below, torch.where(flat >= experts, experts + 1, flat))
                hits = (ids_start32 if narrow else ids_start).clone()
            else:
                slot = flat
                hits = (scores_start32 if narrow else scores_start).clone()
            hits.index_add_(0, slot, torch.ones_like(slot, dtype=hits.dtype))
            hits = hits.to(counts.dtype)
        if torch.compiler.is_compiling():
            _add_compiled(counts, hits)
        else:
            counts.add_(hits)
        if pass_target is not None:
            pass_target.routing(args, hits)

    def hook(module: nn.Module, args: Any, output: Any) -> None:
        if torch.compiler.is_compiling():
            if _evaluating(module, phase):
                return
            count(args, output)
            return
        if not phase.live:
            return
        before = held.n if held is not None else 0
        if _skip_forward(module, phase, held):
            if held is not None and held.n > before:
                try:
                    counts.narrow(0, 2 * experts + 6, 1).add_(1)
                except Exception:  # noqa: BLE001
                    pass
            return
        try:
            count(args, output)
        except Exception as error:  # noqa: BLE001, F841 the lambda below reads it, and refuse calls that lambda at once
            if capture_phases._from_signal_handler(error):
                raise
            refuse(lambda: f"counting its output raised {type(error).__name__}")  # noqa: F821 refuse calls this lambda at once, inside the except

    hook.traced = traced  # type: ignore[attr-defined]
    return hook


def _same_reading(a: Router, b: Router) -> bool:
    """Whether a hook made for router `a` counts router `b` as one made for `b` would: the same numbers, and
    the same `indices=` and `logits=` objects, or two of the objects `routers="auto"` makes anew at each `init`
    that read the same place."""

    def same(x: Any, y: Any) -> bool:
        if x is y:
            return True
        if type(x) is not type(y):
            return False
        if type(x) is _AutoIndices:
            return (x.family, x.position, x.slots) == (y.family, y.position, y.slots)
        return type(x) is _PositionLogits and x.position == y.position

    return (type(a) is type(b) and (a.n_experts, a.top_k, a.scoring) == (b.n_experts, b.top_k, b.scoring)
            and (a.point, a.bias_attr, a.n_groups, a.topk_group) == (b.point, b.bias_attr, b.n_groups, b.topk_group)
            and getattr(a, "owner", None) is getattr(b, "owner", None)
            and a.counts is b.counts and same(a.indices, b.indices) and same(a.logits, b.logits))


def _check_router(name: Any, spec: Any) -> None:
    """A router given by hand to `init(routers=...)`, checked before anything is made: its expert count (a bare
    count, or a `Router`'s `n_experts`) and its `top_k` must each be an integer of 1 or more, not a bool. Raises
    ValueError otherwise. Before, a count below 1 raised a torch error from deep inside `init` (the counts buffer has
    `_count_width(spec)` slots), and a `top_k` of 0 was written into every record as `moe_top_k`, which no share
    can be judged against. A `top_k` above the count is not refused here: the hook refuses that router by name."""
    if isinstance(spec, Router):
        if not isinstance(spec.scoring, str) or spec.scoring not in _SCORINGS:
            raise ValueError(f"routers[{name!r}]: scoring must be 'softmax' or 'sigmoid', not {spec.scoring!r}")
        checked = (("n_experts", spec.n_experts), ("top_k", spec.top_k))
    else:
        checked = (("its expert count", spec),)
    for what, value in checked:
        try:
            read = operator.index if isinstance(spec, Router) else int
            whole = None if isinstance(value, bool) else read(value)
        except (TypeError, ValueError, OverflowError):
            whole = None
        if whole is None or whole < 1 or (isinstance(value, float) and value != whole):
            shown = repr(value) if isinstance(value, (bool, int, float, str)) else type(value).__name__
            raise ValueError(f"routers[{name!r}]: {what} must be an integer of 1 or more, not {shown}")


    if not isinstance(spec, Router):
        return
    error = f"routers[{name!r}]: "
    if spec.point is not None and (type(spec.point) is not str or spec.point not in ("requested", "dispatched", "unknown")):
        raise ValueError(error + "point must be requested, dispatched or unknown")
    if spec.counts is not None and (not callable(spec.counts) or spec.indices is not None):
        raise ValueError(error + "counts must be a callable and cannot be combined with indices")
    if spec.counts is not None and spec.logits is not None and not callable(spec.logits):
        raise ValueError(error + "logits must be a callable")
    if spec.bias_attr is not None and (type(spec.bias_attr) is not str or not spec.bias_attr.isidentifier()):
        raise ValueError(error + "bias_attr must name a single attribute")
    groups = spec.n_groups
    keep = spec.topk_group
    if groups is not None or keep is not None:
        if (type(groups) is not int or type(keep) is not int or not 1 <= keep <= groups
                or spec.n_experts % groups or spec.n_experts // groups < 2
                or spec.n_experts // groups * keep < spec.top_k):
            raise ValueError(error + "n_groups and topk_group must select enough equal groups of at least two experts")
    if spec.bias_attr is not None or groups is not None:
        if (spec.scoring != "sigmoid" or spec.counts is not None or spec.indices is not None
                or spec.point == "dispatched"):
            raise ValueError(error + "bias and grouping require raw sigmoid selection, before dispatch")


def _prepare_routers(model: nn.Module, routers: dict[str, Router]) -> dict[str, str]:
    """Bind live correction vectors. Reject known unobservable choices before installing hooks."""
    from .readers._routers import _explicit_selector

    refused = {}
    if not routers:
        return refused
    modules = dict(model.named_modules())
    parents = {}
    for parent in modules.values():
        for child in parent._modules.values():
            parents.setdefault(id(child), {})[id(parent)] = parent
    for name, spec in list(routers.items()):
        gate = modules[name]
        owners = tuple(parents.get(id(gate), {}).values())
        cls = qualified(_original_class(type(gate)))
        if spec.point == "dispatched" and cls == LINEAR and spec.indices is None and spec.counts is None:
            raise ValueError(f"routers[{name!r}]: logits cannot establish dispatch")
        if spec.bias_attr is not None:
            if len(owners) > 1:
                raise ValueError(f"routers[{name!r}]: ambiguous parent for bias_attr")
            candidates = [obj for obj in (gate, *owners) if hasattr(obj, spec.bias_attr)]
            if len(candidates) != 1 or not _bias_valid(getattr(candidates[0], spec.bias_attr), spec.n_experts):
                raise ValueError(f"routers[{name!r}]: bias_attr must identify one floating vector of length n_experts")
            routers[name] = _BoundRouter(**vars(spec), owner=weakref.ref(candidates[0]))
        if selected := _explicit_selector(cls, gate, spec):
            spec = routers[name] = Router(spec.n_experts, spec.top_k, **selected)
        problem = _post_logit_problem(cls, gate, owners, spec)
        if problem:
            refused[name] = problem
            del routers[name]
    return refused


def _auto_routers(found: Any) -> dict[str, Router]:
    """Translate the matched layout into the same Router specs a plain loop uses.

    All blocks share the indices reader and one logits reader per expert count.
    PyTorch 2.6 guards a compiled hook on which object these are, so one each per router gave every router of
    blocks compiled one by one a compiled entry of its own, up to PyTorch's limit of 8 (2.15 does not guard them;
    both measured on the CPU on Dec 16, 2026)."""
    family = found.entry.family if found.entry is not None else found.model_class
    scoring = found.entry.scoring if found.entry is not None else "softmax"
    by_ids = [n for n, _, form in found.routers.values() if form == INDICES]
    layout = getattr(found, "layout", None)
    direct = bool(getattr(found, "_matches", ()))
    slots = getattr(layout, "_slots", ()) or getattr(found, "_slots", ())
    position = slots[0][1] if slots else layout.indices if layout else None
    requested = getattr(layout, "_requested", False)
    indices = _AutoIndices(family, position, slots) if by_ids else None
    extractor = getattr(layout, "_logits", None)
    if extractor:
        logits = {n: extractor(family, n) for n in set(by_ids)}
    else:
        selected = _PositionLogits(layout.logits) if layout and layout.logits is not None else None
        logits = dict.fromkeys(by_ids, selected)
    raw = _PositionLogits(layout._raw) if getattr(layout, "_raw", None) is not None else None
    selector = getattr(found, "_selectors", {})
    return {
        name: Router(n, k, **selector[name]) if name in selector else (_ReturnedChoices if form == MAP_OR_INDICES else Router)(
            n,
            k,
            indices=indices if form == INDICES else None,
            logits=logits[n] if form == INDICES else raw,
            scoring=scoring,
            point="requested" if requested or (form == INDICES and direct) else None,
        )
        for name, (n, k, form) in found.routers.items()
    }


def _entropy_fix(spec: Router) -> str:
    """How to have a router's token entropy read, said in each of its refusals for `token_entropy=True`; for a
    router given `scoring="sigmoid"` the `Router`s it names keep that scoring and its logits are pre-sigmoid."""
    given, before = (", scoring='sigmoid'", "pre-sigmoid") if spec.scoring == "sigmoid" else ("", "pre-softmax")
    named = f"tensorquill.Router({spec.n_experts}, {spec.top_k}{given})"
    return (
        "to have it read, name in its place a module whose output is the router's logits (an nn.Linear gate inside "
        f"it), with no indices=: routers={{'<that module>': {named}}}, "
        "or keep it and give it two functions of its output, indices= returning the chosen expert ids and logits= "
        f"returning its {before} logits of width {spec.n_experts}: tensorquill.Router({spec.n_experts}, "
        f"{spec.top_k}, indices=..., logits=...{given})"
    )


def _custom_family(auto: Any) -> str | None:
    layout = getattr(auto, "layout", None)
    if layout is not None and not _shipped(layout):
        return _display_label(auto.entry.family)
    return None


def _entropy_refusal(name: str, spec: Router, auto: Any) -> str | None:
    """Why a router's token entropy is not read (`token_entropy=True`), from its `Router` alone, before any hook;
    None when it is read. A router supplies raw logits, or a separate `logits=` extractor,
    including one supplied by an automatic router layout.
    A router with fewer than two experts has no entropy to speak of."""
    family = _custom_family(auto)
    prefix = f"router reader {family}: " if family else ""
    if spec.n_experts < 2:
        return prefix + f"it has {spec.n_experts} expert{'s' if spec.n_experts != 1 else ''}, and a token's entropy over fewer than two says nothing"
    if spec.counts is not None and spec.logits is None:
        return prefix + "per-expert counts cannot supply token entropy; supply matching pre-score logits with logits="
    if spec.indices is not None and spec.logits is None:
        return prefix + (
            "its chosen experts are read through its indices= function, not from its logits, and token_entropy "
            "reads only a router whose hooked module's output is its logits or that is given logits=: "
            f"{_entropy_fix(spec)}"
        )
    return None


def _entropy_entry(spec: Router, total: float, tokens: float, z_loss_sum: float, max_abs_logit: float) -> dict[str, Any]:
    """A step's `token_entropy` entry for one router read on some tokens, from its buffer's numbers on the CPU
    (`Session._entropy_entries`): the mean, the tokens and the largest `|logit|`, with the mean squared logsumexp
    (`z_loss`) for a softmax router; for a sigmoid one (`scoring="sigmoid"`) no `z_loss` and `"scoring":
    "sigmoid"`, so a reader can tell which distribution the mean is over. A softmax entry has no `scoring` key, as
    every entry written before the key existed, so an entry without it is a softmax's."""
    entry: dict[str, Any] = {"mean": total / tokens, "tokens": int(tokens), "max_abs_logit": max_abs_logit}
    if spec.scoring == "sigmoid":
        entry["scoring"] = "sigmoid"
    else:
        entry["z_loss"] = z_loss_sum / tokens
    return entry


def _router_stats(counts: list[int]) -> dict[str, Any]:
    n_experts = len(counts)
    total = sum(counts)
    if total > 0 and n_experts > 0:
        dead = sum(1 for c in counts if c == 0)
        shares = [c / total for c in counts if c > 0]
        entropy = -math.fsum(s * math.log(s) for s in shares)
        diversity = math.exp(entropy) / n_experts
        dead_frac = dead / n_experts
    else:
        dead = 0
        entropy = 0.0
        diversity = 0.0
        dead_frac = 0.0
    return {
        "routed_tokens": total,
        "entropy": entropy,
        "diversity": diversity,
        "dead_experts": dead,
        "dead_frac": dead_frac,
    }
