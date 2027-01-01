"""Tier 2 probe pass: activation histograms and attention statistics on a fixed batch.

Every `probe_every` steps the session runs one fixed batch through the model without the
compiler, in eval mode and without gradients, and records for each repeated block a
histogram of its output, and for each attention call the largest pre-softmax logit and
the attention entropy per head, plus a downsampled attention map. Fused attention kernels
never store the attention map, so the probe recomputes it from the query and key. When
the language-model head can be found (`find_head`), it also records four numbers of the
output logits (`_head_numbers`), applying the head a second time to the same hidden
states, in BF16 and in FP32. They are numbers only: nothing judges them.
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass, field, replace
import functools
import gc
from inspect import getattr_static
import math
import random
import sys
import threading
from types import BuiltinFunctionType, FunctionType, MappingProxyType, ModuleType
from weakref import WeakValueDictionary
from typing import Any, Callable, Iterator, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from .capture_tensors import ACTIVATION_UNREAD
from .distributed import DTensor, SIGNATURE_NAME, _dtype_word, _mix, _signed, dtype_name, fold64_finish, fold64_sum
from .manifest import sanitize_text
from .probe_attention import _AttentionCall, _check, _values, reduce_attention
from .sink import _finite
from .tracker import warn_safely
from .readers import _attention_defaults, _reader_error, _reason_text, _refusal_or_type, _RestoreFailed

HIST_BINS = 64
MAP_SIZE = 64
CHUNK_ELEMENTS = 1 << 26


class ProbeState:
    """Shared between the permanent probe hooks and the probe run.

    The hooks do nothing while `active` is False. Compiled code only runs while it is
    False, so Dynamo traces the hooks as no-ops and guards on the flag, and the probe,
    which runs without the compiler, never causes a recompile. While it is True they read
    only calls made on `thread`, the thread running the probe: another thread's forward of
    the same model is not the probe's.
    """

    def __init__(self) -> None:
        self.active = False
        self.thread: int | None = None
        self.block: str | None = None
        self.shown: Callable[[str], str] = _as_given
        self.histograms: dict[str, dict[str, Any]] = {}
        self.histograms_unread: dict[str, str] = {}
        self.attention: dict[str, Any] = {}
        self.bins = HIST_BINS
        self.map_size = MAP_SIZE
        self.head_name: str | None = None
        self.head_found_by: str | None = None
        self.head_note: str | None = None
        self.head_off = False
        self.head_calls: list[dict[str, Any]] = []
        self.head_problem: str | None = None
        self.compare = False
        self.compare_blocks: dict[str, tuple[torch.Tensor, torch.Tensor, list[int], str, str]] = {}
        self.compare_unread: dict[str, str] = {}
        self.compare_seeded = False
        self.device_names: dict[int, str | None] = {}
        self.compare_buffers: list[tuple[str, torch.Tensor, list[int], str]] = []
        self.compare_buffers_unread: str | None = None
        self.reshard_failed: dict[str, str] = {}
        self.left_gathered: list[torch.Tensor] = []
        self.readers: list[_AttentionChoice] | None = None
        self.bindings: Mapping = {}
        self.tensor_readers = None
        self.observing = False
        self.observed: set[str] = set()
        self.attention_scope: str | None = None
        self.attention_targets: frozenset[str] = frozenset()
        self.attention_owners: dict[str, tuple] = {}
        self.warned: set[str] = set()
        self.blocks: list[tuple[str, nn.Module]] = []
        self.attention_not_read: dict[str, str] = {}
        self.attention_restore_failed: dict[str, str] = {}
        self.attention_reader_failed: dict[str, str] = {}
        self.attention_note_failed: dict[str, str] = {}


def _as_given(name: str) -> str:
    return name


def install_probe_hooks(
    blocks: list[tuple[str, nn.Module]], state: ProbeState, handles: list[Any] | None = None,
) -> list[Any]:
    """Each handle goes into `handles` as its hook goes on, so a caller that gives the list it takes hooks off
    from holds a block's pre-hook even when the hook after it is refused."""
    state.blocks = list(blocks)
    handles = [] if handles is None else handles
    for name, module in blocks:
        def pre(_module: nn.Module, _args: Any, name: str = name) -> None:
            if state.active and state.thread == threading.get_ident():
                state.block = name

        def post(_module: nn.Module, _args: Any, output: Any, name: str = name) -> None:
            if state.active and state.thread == threading.get_ident():
                try:
                    tensor = _first_float(output, state.tensor_readers)
                    why = "its output holds no floating-point tensor" if tensor is None else _output_unread(tensor)
                except Exception:  # noqa: BLE001
                    tensor, why = None, ACTIVATION_UNREAD
                if why is None:
                    state.histograms[name] = _histogram(tensor, state.bins)
                    state.histograms_unread.pop(name, None)
                else:
                    state.histograms.pop(name, None)
                    state.histograms_unread[name] = why
                if state.compare:
                    if why is None:
                        _note_block(state, name, tensor)
                    else:
                        state.compare_blocks.pop(name, None)
                        state.compare_unread[name] = why
                state.block = None

        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))
    return handles


def _probe_values(tensor, readers):
    """Only CPU conversions can feed the probe's synchronous host summaries."""
    if type(tensor) in (torch.Tensor, nn.Parameter):
        return tensor
    _check(tensor.device.type == "cpu", "unverified probe tensor conversion")
    return _values(tensor, readers)


def _first_float(output: Any, readers) -> torch.Tensor | None:
    """Select by represented dtype, so integer storage can supply a floating output."""
    if isinstance(output, (tuple, list)):
        items: Any = output
    elif isinstance(output, dict):
        items = output.values()
    else:
        items = (output,)
    for item in items:
        if isinstance(item, torch.Tensor):
            tensor = _probe_values(item, readers)
            if tensor.is_floating_point():
                return tensor
    return None


REPLICA_PROBE_SEED = 0


def _output_unread(tensor: torch.Tensor) -> str | None:
    """Why a block's output holds no values the probe can read, from its layout and device alone (no data read); None
    when it can be read. Such an output has no histogram, and the cross-rank compare lists it with this reason
    (`_note_block`): read, it raised out of the probe's forward, and the whole probe was lost."""
    if tensor.is_nested:
        return "its output is a nested tensor"
    if tensor.layout != torch.strided:
        return f"its output is a {str(tensor.layout).removeprefix('torch.')} tensor, not a dense one"
    if tensor.device.type == "meta":
        return "its output is on meta, which holds no values"
    return None


def _note_block(state: ProbeState, name: str, tensor: torch.Tensor | None) -> None:
    """One block's output for the cross-rank compare, kept on the device (the CPU for MPS, which has no float64):
    its `fold64_sum` and count of values that are not finite (int64), and its population standard deviation and
    largest magnitude in float64. Read on the host once, when the probe ends (`_replica_probe_result`). A block
    whose output cannot be read is listed with why, never written as zeros; nothing here fails the probe. A block
    called twice in one forward keeps its last call, as its histogram does. Called in the block's forward hook during
    the probe's pass, on the training thread: an error the reading raises is kept by its type's name alone."""
    try:
        if tensor is None:
            state.compare_unread[name] = "its output holds no floating-point tensor"
            return
        why = _output_unread(tensor)
        if why is not None:
            state.compare_blocks.pop(name, None)
            state.compare_unread[name] = why
            return
        x = tensor.detach()
        if x.numel() == 0:
            state.compare_unread[name] = "its output is empty"
            return
        x = x.cpu() if x.device.type == "mps" else x
        wide = x.to(torch.float64)
        numbers = torch.stack([wide.std(correction=0), wide.abs().max()])
        counts = torch.stack([fold64_sum(x), (~torch.isfinite(wide)).sum()])
        state.compare_blocks[name] = (numbers, counts, list(tensor.shape), dtype_name(tensor.dtype), tensor.device.type)
        state.compare_unread.pop(name, None)
    except Exception as error:  # noqa: BLE001  loses the block's signature, not the probe
        state.compare_blocks.pop(name, None)
        state.compare_unread[name] = f"reading it raised {type(error).__name__}"


def _note_buffers(state: ProbeState, model: nn.Module) -> None:
    """Every buffer of the probed module, floating or integer (BatchNorm's running statistics and its
    `num_batches_tracked` among them), `fold64_sum`ed on its device as a replicated weight is, before the probe's
    forward: the forward depends on them as on the weights, and under DDP they are not the same on every rank between
    two training forwards (each rank's BatchNorm updates its own running statistics, and DDP broadcasts rank 0's only
    at the start of the next forward). No host read here: the sums are read with the blocks' at the probe's end. A
    buffer that cannot be read leaves the whole signature unread, with why, never a partial one. Called at the start of
    the probe's pass, on the training thread: an error the reading raises is kept by its type's name alone."""
    state.compare_buffers, state.compare_buffers_unread = [], None
    try:
        for name, buffer in model.named_buffers():
            buffer = _probe_values(buffer, state.tensor_readers)
            if buffer.is_meta or buffer.is_sparse or getattr(buffer, "is_nested", False):
                text = " ".join(f"ValueError: {name!r} is a {'meta' if buffer.is_meta else 'sparse or nested'} tensor".split())
                state.compare_buffers, state.compare_buffers_unread = [], (
                    f"reading a buffer raised {text if len(text) <= 200 else text[:199] + '…'}")
                return
            state.compare_buffers.append((name, fold64_sum(buffer.detach()), list(buffer.shape), dtype_name(buffer.dtype)))
    except Exception as error:  # noqa: BLE001  loses the buffers' signature, not the probe
        state.compare_buffers, state.compare_buffers_unread = [], f"reading a buffer raised {type(error).__name__}"


def _buffers_signature(sums: list[tuple[str, int, list[int], str]]) -> str:
    """One `fold64-v1` signature over the buffers: their count, then each buffer's name word and its own signature
    (`fold64_finish` of its sum, dtype and shape), mixed in by turn in the order of their names."""
    h = _mix(len(sums))
    for name, total, shape, dtype in sorted(sums):
        h = _mix(h ^ _dtype_word(name))
        h = _mix(h ^ (fold64_finish(total, dtype, shape) & ((1 << 64) - 1)))
    return str(_signed(h))


def _replica_probe_result(state: ProbeState, devices: list[torch.device]) -> dict[str, Any]:
    """What one probe gives the cross-rank compare, read on the host once per device the blocks ran on: each
    block's shape, dtype, signature, `std`, `abs_max` and `nonfinite`; the blocks not read; the device type the
    forward ran on (the blocks' outputs', else the parameters'), the CUDA device's name, the CPU threads (the order
    of a CPU reduction can depend on them) and the seed."""
    names = list(state.compare_blocks)
    blocks: dict[str, Any] = {}
    by_device: dict[torch.device, list[str]] = {}
    for name in names:
        by_device.setdefault(state.compare_blocks[name][0].device, []).append(name)
    buffers_on: dict[torch.device, list[int]] = {}
    for index, held in enumerate(state.compare_buffers):
        buffers_on.setdefault(held[1].device, []).append(index)
    buffer_sums: list[tuple[str, int, list[int], str]] = []
    for device in [*by_device, *(d for d in buffers_on if d not in by_device)]:
        group, kept = by_device.get(device, []), buffers_on.get(device, [])
        numbers = torch.stack([state.compare_blocks[n][0] for n in group]).tolist() if group else []
        counts = torch.stack([*(state.compare_blocks[n][1] for n in group),
                              *(torch.stack([state.compare_buffers[i][1], state.compare_buffers[i][1] * 0])
                                for i in kept)]).tolist()
        for name, (std, abs_max), (total, nonfinite) in zip(group, numbers, counts):
            _, _, shape, dtype, _ = state.compare_blocks[name]
            blocks[name] = {"shape": shape, "dtype": dtype, "sig": str(fold64_finish(total, dtype, shape)),
                            "std": _finite(std), "abs_max": _finite(abs_max), "nonfinite": int(nonfinite)}
        for index, (total, _) in zip(kept, counts[len(group):]):
            name, _, shape, dtype = state.compare_buffers[index]
            buffer_sums.append((name, total, shape, dtype))
    buffers = ({"not_read": state.compare_buffers_unread} if state.compare_buffers_unread is not None
               else {"sig": _buffers_signature(buffer_sums), "count": len(buffer_sums)})
    types = sorted({entry[4] for entry in state.compare_blocks.values()}) or sorted({d.type for d in devices})
    device = "+".join(types) if types else None
    cuda = sorted({d.index for d in devices if d.type == "cuda"}, key=lambda i: -1 if i is None else i)
    return {
        "device": device,
        "device_name": _cuda_name(state, cuda[0]) if device == "cuda" and cuda else None,
        "threads": torch.get_num_threads(),
        "signature": SIGNATURE_NAME,
        "seed": REPLICA_PROBE_SEED if state.compare_seeded else None,
        "buffers": buffers,
        "blocks": {name: blocks[name] for name in sorted(blocks)},
        "unread": dict(sorted(state.compare_unread.items())),
    }


def _cuda_name(state: ProbeState, index: int | None) -> str | None:
    """The CUDA device's name, read on the host once per device (no sync), or None when it cannot be read."""
    key = -1 if index is None else index
    if key not in state.device_names:
        try:
            state.device_names[key] = torch.cuda.get_device_name(index)
        except Exception:  # noqa: BLE001
            state.device_names[key] = None
    return state.device_names[key]


def _seed_generators(cuda: list[torch.device], numpy: Any = None) -> bool:
    """Seeds the generators the probe's fork saved (the CPU's, each CUDA device it forked, Python's `random`, and
    `numpy`'s global one, given only when the fork saved its state) with `REPLICA_PROBE_SEED`, so every rank's
    probe draws the same numbers. Called inside the fork only: no other generator is touched, and the fork restores
    these. Whether every one was seeded: a generator that cannot be seeded (a CUDA one: this path has not run on a
    GPU) leaves the probe to run with it unseeded, and the record's `seed` null, never fails the probe."""
    torch.default_generator.manual_seed(REPLICA_PROBE_SEED)
    random.seed(REPLICA_PROBE_SEED)
    try:
        if numpy is not None:
            numpy.random.seed(REPLICA_PROBE_SEED)
    except Exception:  # noqa: BLE001
        return False
    try:
        for device in cuda:
            index = device.index if device.index is not None else torch.cuda.current_device()
            torch.cuda.default_generators[index].manual_seed(REPLICA_PROBE_SEED)
    except Exception:  # noqa: BLE001
        return False
    return True


def input_signature(probe: Any) -> dict[str, Any]:
    """The probe batch's `fold64-v1` signature, read on the host before the probe, for the cross-rank compare: of a
    tensor, its signature with its shape and dtype; of a mapping of tensors, one signature over its keys in sorted
    order (each key's word, then its tensor's signature, mixed in by turn after the count of keys) with each key's
    own under `keys`. A callable, or a mapping holding anything but tensors, is `not_read` with why: the ranks'
    inputs then cannot be shown to be the same. Read at the start of the probe's pass, on the training thread: an error
    the reading raises is kept by its type's name alone."""
    try:
        if isinstance(probe, torch.Tensor):
            return _tensor_signature(probe)
        if isinstance(probe, Mapping):
            keys: dict[str, Any] = {}
            for key in sorted(probe, key=str):
                if not isinstance(probe[key], torch.Tensor):
                    return {"not_read": f"the probe batch's {str(key)!r} is a {type(probe[key]).__name__}, not a tensor"}
                keys[str(key)] = _tensor_signature(probe[key])
            h = _mix(len(keys))
            for key, part in keys.items():
                h = _mix(h ^ _dtype_word(key))
                h = _mix(h ^ (int(part["sig"]) & ((1 << 64) - 1)))
            return {"sig": str(_signed(h)), "keys": keys}
        return {"not_read": "probe= is a callable"}
    except Exception as error:  # noqa: BLE001
        return {"not_read": f"reading it raised {type(error).__name__}"}


def _tensor_signature(tensor: torch.Tensor) -> dict[str, Any]:
    _check(type(tensor) in (torch.Tensor, nn.Parameter), "unverified input tensor subclass")
    name, shape = dtype_name(tensor.dtype), list(tensor.shape)
    return {"sig": str(fold64_finish(int(fold64_sum(tensor.detach())), name, shape)), "shape": shape, "dtype": name}


def _histogram(tensor: torch.Tensor, bins: int) -> dict[str, Any]:
    x = tensor.detach().float().reshape(-1)
    finite = torch.isfinite(x)
    values = x[finite]
    nonfinite = int(x.numel() - values.numel())
    if values.numel() == 0:
        return {"lo": 0.0, "hi": 0.0, "counts": [0] * bins, "nonfinite": nonfinite}
    lo, hi = (float(v) for v in torch.aminmax(values))
    if lo == hi:
        counts = [0] * bins
        counts[min(bins // 2, bins - 1)] = int(values.numel())
        return {"lo": lo - 0.5, "hi": hi + 0.5, "counts": counts, "nonfinite": nonfinite}
    span_lo, span_hi, scaled = lo, hi, values
    if max(abs(lo), abs(hi)) * bins > _HIST_SCALE_ABOVE:
        span_lo, span_hi, scaled = lo * _HIST_SCALE, hi * _HIST_SCALE, values * _HIST_SCALE
    if torch.are_deterministic_algorithms_enabled():
        counts = _histc_counts(scaled, bins, span_lo, span_hi)
    else:
        counts = [int(c) for c in torch.histc(scaled, bins=bins, min=span_lo, max=span_hi).tolist()]
    return {"lo": lo, "hi": hi, "counts": counts, "nonfinite": nonfinite}


_HIST_SCALE_ABOVE = 2.0**120
_HIST_SCALE = 2.0**-64


def _histc_counts(values: torch.Tensor, bins: int, lo: float, hi: float) -> list[int]:
    """`torch.histc(values, bins, lo, hi)`'s counts, for when deterministic algorithms are on.

    `histc` has no deterministic CUDA kernel and raises then; `bincount` without weights
    counts with integer atomics and is allowed (`SummaryOps.cu`, PyTorch 2.6 and later). Each
    float32 value v goes to bin `int((v - lo) * bins / (hi - lo))`, in float32 and in that
    order, the top value to the last bin: histc's own arithmetic, on the CPU
    (`HistogramKernel.cpp`, LINEAR_INTERPOLATION, its edges from `linspace`, whose first and
    last are lo and hi) and on CUDA (`getBin`). `hi - lo` stays a tensor on the values'
    device, because CUDA divides by a CPU scalar as a product with its reciprocal. Two
    differences: counts are int64, where histc adds in float32 and stops counting a bin at
    2^24, and where `(v - lo) * bins` overflows float32 histc's index is undefined, while
    here the value goes to the last bin (`_histogram` scales values that large down first, so
    neither meets it). The bin index is made a chunk at a time, CHUNK_ELEMENTS int64 values
    at most.
    """
    left = torch.tensor(lo, dtype=torch.float32, device=values.device)
    span = torch.tensor(hi, dtype=torch.float32, device=values.device) - left
    counts = torch.zeros(bins, dtype=torch.int64, device=values.device)
    for start in range(0, values.numel(), CHUNK_ELEMENTS):
        pos = (values[start : start + CHUNK_ELEMENTS] - left) * bins / span
        pos = pos.nan_to_num_(0.0, bins - 1, 0.0).clamp_(0, bins - 1)
        counts += torch.bincount(pos.to(torch.int64), minlength=bins)
    return [int(c) for c in counts.tolist()]


def _not_plain_linear(module: nn.Module) -> str | None:
    """Why `module` cannot be read as the head, or None. Only `nn.Linear`'s own forward is
    known to compute `x @ weight.T + bias`; a subclass with its own forward (quantized,
    sharded, soft-capped) may compute something else, so it is refused, not guessed. The class is
    named with its module: `peft`'s LoRA layer is called `Linear` too."""
    named = f"{type(module).__module__}.{type(module).__qualname__}"
    if not isinstance(module, nn.Linear):
        return f"is a {named}, not an nn.Linear"
    if type(module).forward is not nn.Linear.forward:
        return f"is a {named}, a subclass of nn.Linear with its own forward"
    if type(module.weight) in (torch.Tensor, nn.Parameter) and not module.weight.is_floating_point():
        return f"has a {module.weight.dtype} weight"
    return None


def find_head(model: nn.Module, head: str | bool | None,
              shown: Callable[[str], str] = _as_given) -> tuple[str | None, str | None, str | None]:
    """The language-model head the probe reads: `(name, found_by, None)`, or
    `(None, None, reason)` when it is not read.

    Only two sources are trusted, and nothing is matched by name or position: a module
    the user names (`probe_head="lm_head"`), or the module a Hugging Face model reports as
    its output embeddings (`model.get_output_embeddings()`). Either must be a plain
    `nn.Linear`. A name the user gives that is missing or not a plain `nn.Linear` is an
    error at `init`, as an unknown router is. `head=False` turns the reading off.

    A model that does not report one itself, such as a LightningModule or a DDP around a Hugging
    Face model, is asked through the outermost modules inside it that do (`_inner_models`):
    one head among them is read, under its name in the whole model; two different ones are not.

    A module a reason names is named by `shown(name)`, the name the session records for it; the name returned is the
    module's name as given.
    """
    if head is False:
        return None, None, None
    modules = dict(model.named_modules())
    if isinstance(head, str):
        if head not in modules:
            raise ValueError(f"probe_head: no module named {head!r}")
        reason = _not_plain_linear(modules[head])
        if reason:
            raise ValueError(f"probe_head={head!r} {reason}; the probe reads only a plain nn.Linear head")
        return head, "probe_head", None
    if head is not None and head is not True:
        raise TypeError("probe_head must be a module name, True, False or None")
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            module = getter()
        except Exception as error:  # noqa: BLE001
            return None, None, f"get_output_embeddings() raised {type(error).__name__}; pass probe_head=<module name>"
        if module is None:
            return None, None, "get_output_embeddings() returned None: the model has no language-model head"
    else:
        inner = _inner_models(model, lambda m: callable(getattr(m, "get_output_embeddings", None)))
        if not inner:
            return None, None, "the model names no output head; pass probe_head=<module name> to read one"
        heads: dict[int, tuple[nn.Module, list[str]]] = {}
        for prefix, wrapped in inner:
            try:
                found = wrapped.get_output_embeddings()
            except Exception as error:  # noqa: BLE001
                return None, None, (f"{shown(prefix)!r}.get_output_embeddings() raised {type(error).__name__}; "
                                    "pass probe_head=<module name>")
            if found is not None:
                heads.setdefault(id(found), (found, []))[1].append(prefix)
        if not heads:
            return None, None, "get_output_embeddings() returned None: the model has no language-model head"
        if len(heads) > 1:
            names = ", ".join(repr(shown(p)) for _, prefixes in heads.values() for p in prefixes)
            return None, None, (f"the modules {names} inside the model each report a different output head; "
                                "pass probe_head=<module name> to read one")
        module = next(iter(heads.values()))[0]
    name = next((n for n, m in modules.items() if m is module), None)
    if name is None:
        return None, None, "get_output_embeddings() returned a module outside the model"
    reason = _not_plain_linear(module)
    if reason:
        return None, None, (f"{shown(name)!r} from get_output_embeddings() {reason}; the probe reads only a plain "
                             "nn.Linear head")
    return name, "get_output_embeddings", None


def _inner_models(model: nn.Module, test: Callable[[nn.Module], bool]) -> list[tuple[str, nn.Module]]:
    """The outermost modules inside `model` that pass `test`, with their names: those with no
    ancestor below `model` that passes it too. One wrapped Hugging Face model gives itself, not
    its decoder or its attention layers, which carry the same `config`."""
    found: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if not name or any(name.startswith(f"{outer}.") for outer, _ in found):
            continue
        if test(module):
            found.append((name, module))
    return found


def install_head_hook(head: nn.Module, state: ProbeState) -> list[Any]:
    """A permanent pre-hook on the head, a no-op unless the probe is running (as for the
    blocks, so compiled code never recompiles). It reads the head's input, the final
    hidden states, and the head's weight at the moment of the call: under FSDP the weight
    is gathered then, and may be sharded again once the forward is over. An error the reading
    raises is kept by its type's name alone: the hook never reads an error's message."""

    def pre(module: nn.Module, args: Any) -> None:
        if not state.active or state.thread != threading.get_ident() or state.head_problem is not None:
            return
        hidden = args[0] if args else None
        if not isinstance(hidden, torch.Tensor):
            state.head_problem = "the head was called without a floating-point tensor as its first input"
            return
        weight, bias = module.weight, module.bias
        if type(weight).__name__ == "DTensor" or type(bias).__name__ == "DTensor":
            state.head_problem = "the head's weight is a sharded DTensor at the call; its logits are not whole here"
            return
        try:
            hidden = _probe_values(hidden, state.tensor_readers)
            if not hidden.is_floating_point():
                state.head_problem = "the head was called without a floating-point tensor as its first input"
                return
            weight = _probe_values(weight, state.tensor_readers)
            if bias is not None:
                bias = _probe_values(bias, state.tensor_readers)
            with _autocast_off(hidden.device):
                sums: dict[str, Any] = _head_logit_sums(hidden, weight, bias)
            state.head_calls.append({**sums, "input_dtype": str(hidden.dtype), "weight_dtype": str(weight.dtype)})
        except Exception as error:  # noqa: BLE001  # loses the head's numbers, not the probe
            state.head_problem = _refusal_or_type(error)

    return [head.register_forward_pre_hook(pre)]


def _autocast_off(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """The hook runs inside the user's forward, perhaps under autocast, which would cast the
    FP32 pass to BF16 as well (and make the gap exactly 0). Both passes run with it off."""
    if torch.amp.is_autocast_available(device.type):
        return torch.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def _head_logit_sums(hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Per-position sums over the vocabulary, for `_head_numbers`.

    The head is applied twice to the same hidden states with `F.linear` on cast copies,
    never by calling the module, and with autocast turned off (`_autocast_off`), so the
    numbers do not depend on how the user's probe ran: once in FP32 (input, weight and bias
    in float32, the reference) and once in BF16 (all three cast to bfloat16, as autocast
    does for a linear layer; PyTorch's CPU BF16 GEMM accumulates in FP32 and rounds its
    output to BF16, `bf16_dot_with_fp32_arith`; the GPU kernels were not read). The
    numbers are of the head module's output, before any soft-cap or temperature the
    model applies after it. Inputs and weights already in BF16 upcast exactly, so for a run whose
    head is BF16 the BF16 pass is its own computation. The vocabulary is taken in chunks
    of at most CHUNK_ELEMENTS logits. Each chunk is reduced in float32 and the chunks are
    added in float64: on the logits' device, or on the CPU for MPS, which has no float64 (C22,
    lane AD3). Before, MPS added them in float32, where a squared norm above about 1.8e19
    overflows though the norm is finite; now only one vector of a value per position goes to the
    CPU for each of the five sums, a chunk at a time, and a norm, never its square, crosses in
    float32. The spread is summed about each position's mean over the first chunk, so a large
    common shift of the logits does not cancel it away. A row's sum that overflows float32 though
    its logits are finite (eight logits of 3e38) is taken again over the row divided by its largest
    magnitude (`_row_sum`), so that mean is read, not counted as overflow (C22, lane X4). A row
    whose difference from that mean overflows float32 though its logits are finite (logits near
    float32's largest value with both signs, such as 3e38, 3e38 and -3e38) is taken again from
    halves, `z / 2 - shift / 2`, which cannot overflow, and its sums multiplied back in float64
    (`_centred`; C22, lane AD3). So is a row whose gap `zb - zf` overflows float32 though both
    passes are finite (2e38 against -2e38): its gap is taken from halves (SDK-05, wave AF); a row
    whose BF16 logits are not finite keeps a gap that is not, and is counted. `logits_finite` says which positions' FP32 logits are all finite,
    read from the logits themselves, so a sum that overflows is not taken for a NaN or an Inf.
    """
    x = hidden.detach().reshape(-1, hidden.shape[-1])
    positions, vocab = x.shape[0], weight.shape[0]
    acc = torch.float64
    sums_on = torch.device("cpu") if x.device.type == "mps" else x.device
    xf, xb = x.float(), x.to(torch.bfloat16)
    rows = max(1, CHUNK_ELEMENTS // max(1, positions))
    shift = None
    zero = torch.zeros(positions, dtype=acc, device=sums_on)
    sq, dmean, dsq, gap = zero.clone(), zero.clone(), zero.clone(), zero.clone()
    lse = torch.full((positions,), -math.inf, dtype=acc, device=sums_on)
    logits_finite = torch.ones(positions, dtype=torch.bool, device=sums_on)
    for v0 in range(0, vocab, rows):
        w = weight[v0 : v0 + rows].detach()
        b = bias[v0 : v0 + rows].detach() if bias is not None else None
        zf = F.linear(xf, w.float(), None if b is None else b.float())
        zb = F.linear(xb, w.to(torch.bfloat16), None if b is None else b.to(torch.bfloat16)).float()
        chunk_finite = zf.isfinite().all(-1)
        logits_finite &= chunk_finite.to(sums_on)
        if shift is None:
            shift = _row_sum(zf, acc, zf.shape[-1], sums_on).to(device=x.device, dtype=torch.float32).unsqueeze(-1)
        lse = torch.logaddexp(lse, torch.logsumexp(zf, -1).to(sums_on).to(acc))
        sq += _square_norm(zf, acc, sums_on)
        part_gap = _square_norm(zb.sub_(zf), acc, sums_on)
        d = zf.sub_(shift)
        part_mean = _row_sum(d, acc, vocab, sums_on)
        part_sq = _square_norm(d, acc, sums_on)
        fine = chunk_finite.to(sums_on)
        where = fine & ~part_sq.isfinite()
        gap_where = fine & ~part_gap.isfinite()
        if bool((where | gap_where).any()):
            if bool(where.any()):
                broke = where.to(x.device)
                z = F.linear(xf[broke], w.float(), None if b is None else b.float())
                part_mean[where], part_sq[where] = _centred(z, shift[broke], acc, vocab, sums_on)
            if bool(gap_where.any()):
                broke = gap_where.to(x.device)
                zf_rows = F.linear(xf[broke], w.float(), None if b is None else b.float())
                zb_rows = F.linear(xb[broke], w.to(torch.bfloat16),
                                   None if b is None else b.to(torch.bfloat16)).float()
                part_gap[gap_where] = _square_norm(zb_rows * 0.5 - zf_rows * 0.5, acc, sums_on) * 4
        gap += part_gap
        dmean += part_mean
        dsq += part_sq
    assert shift is not None
    mean_d = dmean
    return {
        "norm": sq.sqrt(),
        "mean": shift.squeeze(-1).to(sums_on).to(acc) + mean_d,
        "var": (dsq / vocab - mean_d.square()).clamp_min(0),
        "log_z": lse,
        "gap_sq": gap,
        "vocab": torch.tensor(vocab),
        "logits_finite": logits_finite,
    }


def _centred(z: torch.Tensor, shift: torch.Tensor, acc: torch.dtype, divide: int,
             device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The sum over `divide` and the squared norm of `z - shift`, row by row, in `acc` on `device`,
    for rows whose float32 difference overflows though `z` and `shift` are finite. Both are halved
    first, which is exact for every normal float32 and leaves `z / 2 - shift / 2` within float32's
    range (each half is at most half of its largest value); the halves' sums are doubled, and the
    squared norm quadrupled, in `acc`. A half that falls below float32's normal range loses its
    last bits, at a size no difference these rows hold can show."""
    half = z * 0.5 - shift * 0.5
    return _row_sum(half, acc, divide, device) * 2, _square_norm(half, acc, device) * 4


def _row_sum(t: torch.Tensor, acc: torch.dtype, divide: int, device: torch.device | None = None) -> torch.Tensor:
    """Each row's sum over `divide`, in `acc` on `device` (the rows' own when None). A float32 sum
    overflows once its partial sums pass float32's range, though every entry is finite (eight
    logits of 3e38); then each such row is divided by its largest magnitude first, summed, divided
    by `divide` and multiplied back in `acc`, so a mean of finite values is finite. The common case
    costs one sum and one sync on a value per row, as `_square_norm`; only the rows whose sum is not
    finite are taken again, so a position with a NaN does not make every row pay. A row holding a
    NaN or an Inf stays non-finite."""
    device = t.device if device is None else device
    total = t.sum(-1)
    bad = ~total.isfinite()
    out = total.to(device).to(acc) / divide
    if not bool(bad.any()):
        return out
    rows = t[bad]
    top = rows.abs().amax(-1, keepdim=True)
    top = torch.where(top.isfinite() & (top > 0), top, torch.ones_like(top))
    scaled = (rows / top).sum(-1).to(device).to(acc)
    out[bad.to(device)] = scaled / divide * top.squeeze(-1).to(device).to(acc)
    return out


def _square_norm(t: torch.Tensor, acc: torch.dtype, device: torch.device | None = None) -> torch.Tensor:
    """Each row's squared L2 norm, in `acc` on `device` (the rows' own when None). `vector_norm`
    in float32 overflows once a row's sum of squares passes float32's range (finite logits of about
    1e19 over a large vocabulary); then each row is divided by its largest magnitude first, and its
    norm multiplied back in `acc`. Only the norm crosses to `device`, so a float32 norm up to
    float32's largest value is squared in `acc`. A row holding a NaN or an Inf stays non-finite."""
    device = t.device if device is None else device
    norm = torch.linalg.vector_norm(t, dim=-1)
    if not bool(norm.isinf().any()):
        return norm.to(device).to(acc).square()
    top = t.abs().amax(-1, keepdim=True)
    top = torch.where(top.isfinite() & (top > 0), top, torch.ones_like(top))
    scaled = torch.linalg.vector_norm(t / top, dim=-1).to(device).to(acc)
    return (scaled * top.squeeze(-1).to(device).to(acc)).square()


def _head_numbers(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """The four head numbers over every position the head saw in the probe (padding
    included: the probe has no mask for the head). Positions whose FP32 logits hold a NaN
    or an Inf are left out and counted (`nonfinite_positions`); so are positions whose logits
    are finite but whose BF16 pass is not (`overflow_positions`, listed only when there are
    some; the key keeps its name). Since lane AD3, and wave AF for a gap whose float32
    difference overflowed (SDK-05), that is the one case: the BF16 logits hold an Inf or a NaN,
    from a BF16 logit past BF16's range (about 3.39e38, below float32's 3.40e38), or a hidden
    state or weight that casts to an Inf in BF16. That cannot be read: BF16's own logit is then an Inf, so `gap`,
    the distance between it and the FP32 logit, has no finite value, and any number written for it
    would be made up. The position's other numbers are not read either, so that `positions` counts
    the same positions for every number. Read, and no longer counted (C22): a mean whose float32
    sum overflows (`_row_sum`, lane X4); a squared norm past float32's range on MPS, norms above
    about 1.8e19, now added in float64 on the CPU; and FP32 logits within a factor of two of
    float32's largest value with both signs, whose difference from the row's mean overflows
    (`_centred`); and finite BF16 and FP32 logits whose float32 difference overflows (SDK-05). Over positions t and vocabulary entries v of the FP32 logits z:

    - `norm`: the mean over t of the L2 norm of z_t over the vocabulary.
    - `mean`: the signed mean of z over every t and v.
    - `log_z`: the mean over t of logsumexp_v z_t, the log of the softmax's normaliser.
    - `gap`: RMS(z_bf16 - z_fp32) over every t and v, absolute, in logit units.
    - `gap_relative`: `gap` over the RMS over t of each position's standard deviation
      across the vocabulary; None when that is zero.
    """
    vocab = int(calls[0]["vocab"])
    if any(int(c["vocab"]) != vocab for c in calls):
        return {"not_read": "the head was called with different output sizes in one probe"}
    joined = {key: torch.cat([c[key] for c in calls]) for key in ("norm", "mean", "var", "log_z", "gap_sq")}
    sums_finite = torch.stack([v.isfinite() for v in joined.values()]).all(0)
    if all("logits_finite" in c for c in calls):
        logits_finite = torch.cat([c["logits_finite"] for c in calls])
    else:
        logits_finite = sums_finite
    finite = logits_finite & sums_finite
    n = int(finite.sum())
    nonfinite = int((~logits_finite).sum())
    overflow = int(finite.numel()) - n - nonfinite
    out: dict[str, Any] = {
        "positions": n, "nonfinite_positions": nonfinite, "vocab": vocab, "calls": len(calls),
        "input_dtype": calls[0]["input_dtype"].removeprefix("torch."),
        "weight_dtype": calls[0]["weight_dtype"].removeprefix("torch."),
    }
    if overflow:
        out["overflow_positions"] = overflow
    if n == 0:
        if finite.numel() == 0:
            reason = "the head saw no positions"
        elif not overflow:
            reason = "every position's FP32 logits hold a NaN or an Inf"
        elif not nonfinite:
            reason = ("every position's FP32 logits are finite but the BF16 pass overflows: its logits hold an Inf "
                      "or a NaN, so the gap has no value")
        else:
            reason = (f"no position read: {nonfinite} with a NaN or an Inf in their FP32 logits, {overflow} with "
                      "finite FP32 logits whose BF16 pass overflows")
        return {**out, "not_read": reason}
    pick = {key: value[finite] for key, value in joined.items()}
    gap = math.sqrt(float(pick["gap_sq"].sum()) / (n * vocab))
    spread = math.sqrt(float(pick["var"].mean()))
    out.update(
        norm=float(pick["norm"].mean()),
        mean=float(pick["mean"].mean()),
        log_z=float(pick["log_z"].mean()),
        gap=gap,
        gap_relative=gap / spread if spread > 0 else None,
    )
    return out


def _attention_stats(
    query: torch.Tensor,
    key: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    scale: float | None,
    map_size: int,
) -> dict[str, Any]:
    """Attention statistics per head over the batch, and sample 0's map.

    Rows are query positions of one head and batch item. Three kinds are kept apart, so
    padding and numerical failures do not look like concentrated attention:

    - `masked_rows`: every key masked out, as for padded queries. Left out of the rest.
    - `invalid_rows`: a NaN or +Inf score among the visible keys. Left out of the rest.
    - informative rows: at least two visible keys. Only these count in `entropy` (nats)
      and `entropy_share`, each row's entropy divided by the log of its own visible key
      count, so causal masking does not lower it: uniform attention is 1.0 in every row.

    `max_logit` is the largest finite visible pre-softmax score per head. The map averages
    sample 0's valid rows over heads, sums keys and averages query rows within each bin of
    at most `map_size` × `map_size`; rows of the map with no valid query are zero.

    It runs inside the user's forward, perhaps under autocast, whose `matmul` would cast the
    float32 query and key back to FP16 or BF16 (scores above 65,504 then overflow to Inf in
    FP16 and are counted invalid). So it runs with autocast off (`_autocast_off`), as the
    head's numbers do. The probe's other work inside the forward, the histograms
    (`_histogram`: `isfinite`, `aminmax`, `histc`), calls no op that autocast casts to a lower
    precision on the CPU, CUDA or MPS (PyTorch's `autocast_mode.cpp`).
    """
    call = _dense_call(query, key, attn_mask, is_causal, scale)
    return _settle_attention(_snapshot("SDPA", call.validated(), map_size))


def _dense_call(query, key, mask, causal, scale):
    if query.ndim == 3:
        query, key = query.unsqueeze(1), key.unsqueeze(1)
        if mask is not None and mask.ndim == 3:
            mask = mask.unsqueeze(1)
    if key.size(-2) == 0:
        raise ValueError("no keys")
    return _AttentionCall(query, key, mask, causal, scale)


def _materialize(stats: dict[str, Any]) -> dict[str, Any]:
    return {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in stats.items()}


_MAX_PENDING_BYTES = 256 << 20
_MAX_PENDING_CALLS = 512
_pending_lock = threading.Lock()
_pending: WeakValueDictionary = WeakValueDictionary()


@dataclass
class _PendingAttention:
    reader: str
    size: int
    map_size: int
    call: _AttentionCall | None = None
    stats: dict | None = None
    ready: Any = None


def _snapshot(reader, call, map_size):
    """Reserve space before copying on the producer stream. A discarded record
    releases its reservation even when the probe or writer is interrupted."""
    inputs = call.tensors()
    deferred = call.cu_seqlens_q is not None or call.block_size is not None or call.padding_q is not None
    if deferred:
        size = sum(x.numel() * x.element_size() for x in inputs.values())
    else:
        size = (3 * call.query.size(1) + map_size * map_size) * 4 + 16
    pending = _PendingAttention(reader, size, map_size)
    with _pending_lock:
        _check(len(_pending) < _MAX_PENDING_CALLS and
               size + sum(x.size for x in _pending.values()) <= _MAX_PENDING_BYTES, "probe snapshot limit")
        _pending[id(pending)] = pending
    stream = torch.cuda.current_stream(call.query.device) if call.query.is_cuda else None
    if stream is not None:
        for tensor in inputs.values():
            tensor.record_stream(stream)
    if deferred:
        pending.call = replace(call, **{key: tensor.detach().clone(memory_format=torch.contiguous_format)
                                       for key, tensor in inputs.items()})
    else:
        with torch.no_grad(), _autocast_off(call.query.device):
            pending.stats = reduce_attention(call, map_size, CHUNK_ELEMENTS)
    if stream is not None:
        pending.ready = stream.record_event()
    return pending


def _settle_attention(value):
    if value.ready is not None:
        value.ready.synchronize()
    call = value.call
    if call is None:
        return _materialize(value.stats)
    if call.query.is_cuda:
        stream = torch.cuda.current_stream(call.query.device)
        for tensor in call.tensors().values():
            tensor.record_stream(stream)
    with torch.no_grad(), _autocast_off(call.query.device):
        stats = _materialize(reduce_attention(call, value.map_size, CHUNK_ELEMENTS))
        if call.cu_seqlens_q is not None:
            stats["map_scope"] = "packed"
        return stats


def _finish_attention(probe: dict[str, Any]) -> None:
    """Settle snapshots on the writer. No wait or host read occurs in the observer."""
    attention = probe.get("attention", {})
    for label in tuple(attention):
        value = attention[label]
        if isinstance(value, _PendingAttention):
            try:
                attention[label] = _settle_attention(value)
            except Exception as error:
                del attention[label]
                probe.setdefault("attention_not_read", {})[label] = f"{value.reader}: {_refusal_or_type(error)}"
            finally:
                value.call = value.stats = None
                with _pending_lock:
                    _pending.pop(id(value), None)


_sdpa_lock = threading.Lock()
_sdpa_installed: tuple[Any, Any] | None = None
_sdpa_open = 0
_open_stack: contextlib.ExitStack | None = None
_sdpa_probes: dict[int, list[ProbeState]] = {}


def _make_probe_sdpa(original: Any) -> Any:
    def probe_sdpa(*args: Any, **kwargs: Any) -> Any:
        if torch.compiler.is_compiling():
            return original(*args, **kwargs)
        installed = _sdpa_installed
        probes = _sdpa_probes.get(threading.get_ident())
        if not probes or installed is None or installed[0] is not probe_sdpa:
            return original(*args, **kwargs)
        out = original(*args, **kwargs)
        if not probes[-1].observing:
            _note_attention(probes[-1], args, kwargs)
        return out

    return probe_sdpa


def _sdpa_arguments(query: Any, key: Any, value: Any, attn_mask: Any = None, dropout_p: float = 0.0,
                    is_causal: bool = False, scale: Any = None, **_: Any) -> tuple[Any, Any, Any, bool, Any]:
    return query, key, attn_mask, is_causal, scale


def record_probe_attention(state, name, query, key, **options) -> bool:
    """Offer one call only to the current thread's innermost active probe."""
    probes = _sdpa_probes.get(threading.get_ident())
    if not probes or probes[-1] is not state or not state.active or state.observing or torch.jit.is_tracing():
        return False
    return _note_attention(state, (query, key), options, custom=name)


_NATIVE = object()


def _target_label(state, name, source):
    label = f"{state.shown(name)}.{source}"
    state.shown(label)
    return label


def _module_target(state, path, reader):
    """The root has an empty path. A literal child named model needs its own target."""
    label = _target_label(state, path or "model", reader)
    return _target_label(state, label, "module") if path == "model" else label


def _call_label(state, name, source, packed, legacy, target=None):
    """Number repeated calls within a target. Never lend one kernel's series to another."""
    identity = name, source, packed
    separator = "#" if legacy and not packed else "."
    stem = _target_label(state, name, "packed") if packed else name
    if stem in state.attention_targets and stem != target:
        stem = _target_label(state, stem, "standalone")
    label, n = stem, 1
    while (label in state.attention or label in state.attention_not_read
           or (label in state.attention_targets and label != target)
           or state.attention_owners.get(label, identity) != identity):
        label, n = f"{state.shown(stem)}{separator}{n}", n + 1
    state.shown(label)
    state.attention_owners[label] = identity
    return label


def _note_attention(state, args, kwargs, binding=None, custom=_NATIVE, failure=None, target=None) -> bool:
    """An unread observation never substitutes a nested call or escapes into the model."""
    native = binding is None and custom is _NATIVE
    legacy = native or (binding is not None and not binding.qualified)
    reader, source = ("SDPA", "SDPA") if native else ("custom attention", "custom")
    name = state.block or "attention"
    packed = malformed = False
    try:
        try:
            if native:
                q, k, *options = _sdpa_arguments(*args, **kwargs)
                q, k = _values(q, state.tensor_readers), _values(k, state.tensor_readers)
                malformed = q.ndim not in (3, 4) or k.ndim not in (3, 4) or k.size(-2) == 0
                if q.device.type == "cpu":
                    result = _attention_stats(q, k, *options, state.map_size)
                    state.attention[_call_label(state, name, source, False, legacy)] = result
                    return True
                call = _dense_call(q, k, *options)
            elif binding is not None:
                reader = binding.reader
                source = (binding.expected, binding.name, binding.kernel, target)
                if target is not None:
                    name = target
                elif binding.qualified:
                    name = _target_label(state, name, binding.expected)
                if binding.packed is not None:
                    packed = binding.packed(binding.name, args, kwargs)
                if failure is not None:
                    label = _call_label(state, name, source, packed, legacy, target)
                    state.attention_not_read[label] = f"{reader}: {type(failure).__name__}"
                    return False
                call = binding.parse(binding.name, binding.original, args, kwargs)
                if isinstance(call, tuple):
                    call = _dense_call(*call)
            else:
                _check(type(custom) is str and 0 < len(custom) <= 200 and custom.isprintable()
                       and custom.strip(), "invalid name")
                name = custom
                square = kwargs["is_causal"] is True or kwargs["window_size"] is not None
                call = _AttentionCall(*args, square_only=square, **kwargs)
            packed = call.cu_seqlens_q is not None or call.cu_seqlens_k is not None
            result = _snapshot(reader, call.validated(state.tensor_readers), state.map_size)
        except Exception as error:  # noqa: BLE001
            label = _call_label(state, name, source, packed, legacy, target)
            state.attention_not_read[label] = f"{reader}: {_refusal_or_type(error)}"
            if malformed:
                state.attention[label] = {"error": type(error).__name__}
            return False
        state.attention[_call_label(state, name, source, packed, legacy, target)] = result
        return True
    except Exception:  # noqa: BLE001  bookkeeping must not escape into the model
        return False


_switch_owners: set[int] = set()
_bindings: dict[tuple[Any, str], tuple[Any, Any, int]] = {}


@dataclass(frozen=True)
class _Binding:
    reader: str
    name: str | None
    original: Any
    parse: Callable
    expected: str
    targets: Mapping | None
    sites: tuple[str, ...]
    qualified: bool
    packed: Callable | None
    kernel: str | None


def _observe_call(original, slot):
    @functools.wraps(original)
    def observe(*args: Any, **kwargs: Any) -> Any:
        if torch.compiler.is_compiling():
            return original(*args, **kwargs)
        probes = _sdpa_probes.get(threading.get_ident())
        state = probes[-1] if probes else None
        active = _bindings.get(slot)
        if (state is None or state.observing or not state.active or slot not in state.bindings
                or active is None or getattr(active[0], "__func__", active[0]) is not observe):
            return original(*args, **kwargs)
        binding = state.bindings[slot]
        target = None
        if binding is not None:
            if binding.targets is not None:
                if not args or id(args[0]) not in binding.targets:
                    return original(*args, **kwargs)
                target = binding.targets[id(args[0])]
                if binding.name is None:
                    prior, state.attention_scope = state.attention_scope, target
                    try:
                        return original(*args, **kwargs)
                    finally:
                        state.attention_scope = prior
            if state.attention_scope in binding.sites:
                target = state.attention_scope
            state.observed.add(target or binding.expected)
        state.observing = True
        try:
            result = original(*args, **kwargs)
            if binding is not None:
                _note_attention(state, args, kwargs, binding, target=target)
            return result
        except Exception as error:
            if binding is not None:
                _note_attention(state, args, kwargs, binding, failure=error, target=target)
            raise
        finally:
            state.observing = False

    return observe


def _prior(owner, attr):
    bound = _bindings.get((owner, attr))
    current = vars(owner)[attr]
    return bound[1] if bound and bound[0] is current else current


def _release(slot, choice, state):
    owner, attr = slot
    with _sdpa_lock:
        wrapper, original, count = _bindings[slot]
        if count > 1:
            _bindings[slot] = wrapper, original, count - 1
            return
        del _bindings[slot]
        try:
            if vars(owner).get(attr) is original:
                return
            if vars(owner).get(attr) is not wrapper:
                raise RuntimeError("binding replaced")
            setattr(owner, attr, original)
            # A lazy import can retain the wrapper beyond the last owner.
            if hasattr(choice.reader, "_aliases"):
                for alias, alias_name, _ in choice.reader._aliases():
                    if vars(alias).get(alias_name) is wrapper:
                        setattr(alias, alias_name, original)
        except Exception as error:
            state.attention_restore_failed[choice.shown] = choice.refuse(None, _refusal_or_type(error))


def _observe(model, state, choice, undo, bindings, expected):
    reader, shown = choice.reader, choice.shown
    with contextlib.ExitStack() as installing:
        added = {}
        with _sdpa_lock:
            if getattr_static(reader, "_model_bindings", False):
                sites = list(reader._bindings(_prior, model, choice.explicit))
            else:
                sites = list(reader._bindings(_prior))
            if choice.explicit and not sites:
                expected.add(shown)
            qualified = getattr_static(reader, "_model_bindings", False) or sum(
                getattr_static(item.reader, "_bindings", None) is not None for item in state.readers) > 1
            for owner, attr, name, *scope in sites:
                slot = owner, attr
                targets, paths = None, ()
                if scope and type(scope[0]) is dict:
                    targets = MappingProxyType({
                        key: _module_target(state, "" if key == id(model) else path, shown)
                        for key, path in scope[0].items()
                    })
                    expected.update(targets.values())
                elif scope:
                    paths = tuple(_module_target(state, path, shown) for path in scope[0])
                    expected.update(paths)
                else:
                    expected.add(shown)
                if owner is None:
                    continue
                if slot in bindings or slot in added:
                    old = bindings.get(slot) or added.get(slot)
                    if old is not None:
                        state.attention_not_read[old.expected] = "conflicting attention readers"
                    state.attention_not_read[shown] = "conflicting attention readers"
                    added[slot] = None
                    continue
                current = vars(owner)[attr]
                wrapper, descriptor, count = _bindings.get(slot, (None, current, 0))
                if count and wrapper is not current:
                    raise RuntimeError("binding replaced")
                original = descriptor.__func__ if isinstance(descriptor, staticmethod) else descriptor
                if not count:
                    wrapper = _observe_call(original, slot)
                    if isinstance(descriptor, staticmethod):
                        wrapper = staticmethod(wrapper)
                _bindings[slot] = wrapper, descriptor, count + 1
                installing.callback(_release, slot, choice, state)
                if not count:
                    setattr(owner, attr, wrapper)
                parse = reader._arguments
                if getattr_static(reader, "_reads_tensors", False):
                    parse = functools.partial(parse, readers=state.tensor_readers)
                display = sanitize_text(name)[:100] if type(name) is str else "call"
                kernel = getattr(reader, "_kernel", None)
                added[slot] = _Binding(f"{shown} {display}", name, original, parse, shown, targets, paths,
                                       qualified, getattr(reader, "_packed", None), kernel(original) if kernel else None)
        bindings.update(added)
        undo.callback(installing.pop_all().close)


def _uninstall_sdpa() -> None:
    global _sdpa_installed
    if _sdpa_installed is None:
        return
    wrapper, original = _sdpa_installed
    _sdpa_installed = None
    if F.scaled_dot_product_attention is wrapper:
        F.scaled_dot_product_attention = original


@contextlib.contextmanager
def _open_probe(state: ProbeState) -> Iterator[None]:
    """What a probe changes for the whole process, counted across open probes: the eager
    stance (`_eager_stance`) and the SDPA wrapper (`_make_probe_sdpa`), which reads the calls
    this thread makes while this probe is its newest."""
    global _sdpa_installed, _sdpa_open, _open_stack
    thread = threading.get_ident()
    with _sdpa_lock:
        if _sdpa_open == 0:
            stack = contextlib.ExitStack()
            try:
                stack.enter_context(_eager_stance())
                original = F.scaled_dot_product_attention
                wrapper = _make_probe_sdpa(original)
                F.scaled_dot_product_attention = wrapper
                _sdpa_installed = (wrapper, original)
                stack.callback(_uninstall_sdpa)
            except BaseException:
                stack.close()
                raise
            _open_stack = stack
        _sdpa_open += 1
        _sdpa_probes.setdefault(thread, []).append(state)
    try:
        yield
    finally:
        with _sdpa_lock:
            probes = _sdpa_probes.get(thread, [])
            if state in probes:
                del probes[len(probes) - 1 - probes[::-1].index(state)]
            if not probes:
                _sdpa_probes.pop(thread, None)
            _sdpa_open -= 1
            if _sdpa_open == 0 and _open_stack is not None:
                stack, _open_stack = _open_stack, None
                stack.close()


class AttentionReader:
    """The base of an attention reader, for a model whose attention calls a kernel other than PyTorch's
    `scaled_dot_product_attention` (such as a kernel of one's own), which the probe
    cannot read. Given as `init(..., attention_readers=[reader])`, it makes the model compute its attention through
    PyTorch's call for the probe's pass only, and puts the model back after it.

    At each probe, on the probe's thread, before its pass: `modules(model)` names the modules the reader switches,
    and `switch(module, unread)` is called on each and returns a function that puts that module back as it was; the
    probe calls each such function after the pass, whether the pass returned or raised, the last switched first. The
    record names a module by the probe block that holds it (`blocks.3` for `blocks.3.attn`, the key its attention
    has under `attention`), else by the name `modules` gave. A `switch` that raises leaves its module out, under the
    probe record's `attention_not_read` with the error; a `modules` that raises leaves the reader out, under
    `attention_reader_failed` by the reader's class name, and the evidence reads the attention kinds unavailable from
    that probe on; a `note` that raises is named under `attention_note_failed` instead and the base's note is said,
    which leaves nothing unread; a reason given to `unread` that cannot be made text still names the module. One
    restore that raises is under `attention_restore_failed`, said in a warning, and the others are still made; the
    evidence lists that module under `attention_not_read` from that probe on, since it may still hold what the reader
    switched it to. A switched module that meets a call it cannot compute as the model's own kernel would computes it
    with that kernel and calls `unread(why)`, which names the module under `attention_not_read`; it never records a
    different attention. The probe record's `attention_note` says `note` when a module was switched. A forward
    another thread makes while the probe runs is the switched module's to route."""

    note = "attention switched to scaled_dot_product_attention for the probe"

    def modules(self, model: nn.Module) -> Any:
        """The modules inside `model` this reader switches, as (name, module) pairs."""
        raise NotImplementedError

    def switch(self, module: nn.Module, unread: Callable[[str], None]) -> Callable[[], None]:
        raise NotImplementedError


@dataclass(frozen=True)
class _AttentionChoice:
    """A registered attention reader. Its name is cleaned once here (`shown`), where the readers are registered
    (`check_attention_readers`, at `init`, or at the first probe for the shipped ones), and every sentence and key of
    the probe's pass uses that cleaned name as it is."""

    name: str
    reader: Any
    selected: bool
    failure: str | None = None
    explicit: bool = False
    shown: str = field(init=False, default="")

    def __post_init__(self) -> None:
        object.__setattr__(self, "shown", sanitize_text(self.name))

    def refuse(self, state: ProbeState | None, why: str) -> str:
        why = sanitize_text(why)
        if getattr_static(self.reader, "_preserve_refusals", False) is True:
            return why
        text = _reason_text(why)
        named = f"attention reader {self.shown}: {text}"
        if state is not None and self.name not in state.warned:
            state.warned.add(self.name)
            warn_safely(f"TensorQuill could not read attention with {named}")
        return named if getattr_static(self.reader, "name", None) is not None else why


def _copy_attention_reader(reader):
    """Copy the reader's state, keeping live tensor and module targets by identity, including in slots."""
    memo, seen = {}, set()
    pending = [reader]
    while pending:
        obj = pending.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, (nn.Module, torch.Tensor)):
            memo[id(obj)] = obj
        elif not isinstance(obj, (type, FunctionType, BuiltinFunctionType, ModuleType)):
            pending.extend(gc.get_referents(obj))
    return copy.deepcopy(reader, memo)


def check_attention_readers(readers: Any, probe: Any, model: nn.Module) -> list[_AttentionChoice]:
    """Freeze names and selection before opening any output. A late match can still switch."""
    implicit = readers is None
    if implicit:
        readers = _attention_defaults() if probe is not None else []
    if not isinstance(readers, (list, tuple)):
        raise ValueError(f"attention_readers must be a list or tuple of attention readers, not a {type(readers).__name__}")
    choices: list[_AttentionChoice] = []
    for reader in readers:
        methods = [getattr_static(reader, attr, None) for attr in ("modules", "switch")]
        if isinstance(reader, type) or not (getattr_static(reader, "_bindings", None) is not None or
                all(callable(m) or hasattr(type(m), "__get__") for m in methods)):
            raise ValueError(f"attention_readers: a {type(reader).__name__} is not an attention reader: it needs "
                             "callable modules() and switch()")
        name = getattr_static(reader, "name", type(reader).__name__)
        if type(name) is not str or not name.strip() or not name.isprintable() or any(c.name == name for c in choices):
            raise ValueError("attention_readers need unique nonblank printable names")
        try:
            selected = not implicit or bool(reader.modules(model))
        except Exception:
            selected = False
        try:
            if not implicit:
                reader = _copy_attention_reader(reader)
            choices.append(_AttentionChoice(name, reader, selected, explicit=not implicit))
        except Exception as error:
            choices.append(_AttentionChoice(name, None, True, f"copying it raised {_reader_error(error)}"))
    if readers and probe is None:
        raise ValueError("attention_readers= switches attention for the probe, which probe= turns on: pass probe=")
    return choices


@contextlib.contextmanager
def _readers_switched(model: nn.Module, state: ProbeState) -> Iterator[tuple[bool, list[str]]]:
    """Each reader's modules switched for the pass (`AttentionReader`), and put back after it, the last switched first;
    yields the notes of the readers that switched a module. Never raises: what raised is on `state`."""
    claimed: set[int] = set()
    owned: set[int] = set()
    bindings, expected = {}, set()
    state.observed.clear()
    notes: list[str] = []
    undo = contextlib.ExitStack()

    def restore(name, choice, put_back):
        try:
            put_back()
        except Exception as error:
            state.attention_restore_failed[name] = choice.refuse(None, _refusal_or_type(error))

    inside = {id(sub): name for name, block in state.blocks for sub in block.modules()}
    try:
        switch_note_only = False
        if state.readers is None:
            state.readers = check_attention_readers(None, True, model)
        for choice in state.readers:
            if choice.failure:
                choice.refuse(state, choice.failure)
                state.attention_reader_failed[choice.shown] = choice.failure
                continue
            reader = choice.reader
            try:
                if callable(getattr(reader, "_bindings", None)):
                    _observe(model, state, choice, undo, bindings, expected)
                    continue
                if bindings:
                    # An earlier observer takes precedence over later backend switches.
                    continue
                found = []
                for name, module in reader.modules(model):
                    if type(name) is not str:
                        raise TypeError("expected a module name")
                    found.append((inside.get(id(module), name), module))
                # A shared target may already show another probe's temporary setting.
                if not found and _switch_owners and callable(getattr_static(reader, "_targets", None)):
                    targets = reader._targets(model)
                    with _sdpa_lock:
                        conflict = not _switch_owners.isdisjoint(targets)
                    if conflict:
                        state.attention_not_read["model"] = choice.refuse(state, "another probe owns this switch")
            except Exception as error:  # noqa: BLE001  the other readers are still asked
                why = f"its modules() raised {type(error).__name__}"
                choice.refuse(state, why)
                state.attention_reader_failed[choice.shown] = why
                continue
            switched = False
            for name, module in found:
                def unread(why: str, name: str = name, choice: _AttentionChoice = choice) -> None:
                    try:
                        try:
                            if isinstance(why, (torch.Tensor, dict, list, tuple, set, frozenset)):
                                said = "no readable reason"
                            else:
                                said = str(why) or "no reason given"
                        except Exception as error:  # noqa: BLE001  the module is still named
                            said = f"it was not read, and its reader's reason could not be read as text: {type(error).__name__}"
                        state.attention_not_read.setdefault(name, choice.refuse(state, said))
                    except Exception:  # noqa: BLE001  bookkeeping never reaches the forward
                        pass

                if id(module) in claimed:
                    continue
                claimed.add(id(module))
                try:
                    targets = {id(module)}
                    if callable(getattr_static(reader, "_targets", None)):
                        targets.update(reader._targets(module))
                    with _sdpa_lock:
                        if not targets.isdisjoint(_switch_owners):
                            raise RuntimeError("another probe owns this switch")
                        _switch_owners.update(targets)
                        owned.update(targets)
                    undo.callback(restore, name, choice, reader.switch(module, unread))
                    switched = True
                except Exception as error:  # noqa: BLE001  that module is named as not read
                    if isinstance(error, _RestoreFailed):
                        state.attention_restore_failed[name] = choice.refuse(None, str(error))
                    else:
                        state.attention_not_read[name] = choice.refuse(state, f"switching it raised {_refusal_or_type(error)}")
            if switched:
                switch_note_only |= getattr_static(reader, "_switch_note_only", False) is True
                try:
                    note = getattr(reader, "note", AttentionReader.note)
                    if type(note) is not str:
                        raise TypeError("expected a text note")
                    notes.append(note)
                except Exception as error:  # noqa: BLE001  the probe's record is kept
                    state.attention_note_failed[choice.shown] = f"its note raised {type(error).__name__}"
                    notes.append(AttentionReader.note)
        state.bindings = MappingProxyType(bindings)
        state.attention_targets = frozenset(expected)
        yield switch_note_only, notes
        for name in sorted(state.attention_targets - state.observed - state.attention_not_read.keys()):
            reason = f"{state.shown(name)}: no call seen through a supported function"
            notes.append(reason)
            state.attention_not_read[name] = reason
    finally:
        state.bindings = {}
        state.attention_targets = frozenset()
        try:
            undo.close()
        finally:
            with _sdpa_lock:
                _switch_owners.difference_update(owned)


@contextlib.contextmanager
def _fork_host_rng() -> Iterator[Any]:
    """Python's `random` and, when NumPy is already imported, NumPy's global state are as they
    were afterwards (`torch.random.fork_rng` does it for PyTorch's generators). Both are the
    process's: a draw another thread makes in between is rolled back too, as with fork_rng.
    Yields the NumPy module when its state was saved (so it may be seeded inside), else None."""
    python = random.getstate()
    numpy = sys.modules.get("numpy")
    try:
        numpy_state = numpy.random.get_state() if numpy is not None else None
    except Exception:  # noqa: BLE001
        numpy_state = None
    try:
        yield numpy if numpy_state is not None else None
    finally:
        random.setstate(python)
        if numpy_state is not None:
            try:
                numpy.random.set_state(numpy_state)
            except Exception:  # noqa: BLE001
                pass


def _eager_stance() -> contextlib.AbstractContextManager[Any]:
    set_stance = getattr(torch.compiler, "set_stance", None)
    return set_stance("force_eager") if set_stance is not None else contextlib.nullcontext()


def _unit_type() -> type | None:
    """FSDP2's unit type, from `torch.distributed.fsdp` if it is already imported (nothing is imported here)."""
    unit = getattr(sys.modules.get("torch.distributed.fsdp"), "FSDPModule", None)
    return unit if isinstance(unit, type) and DTensor is not None else None


def _held(module: nn.Module, unit: type) -> Iterator[tuple[nn.Module, str, torch.Tensor]]:
    """Each parameter registered on `module` and below it, not below a unit inside it, with the module that registers
    it and its name there."""
    for name, p in module.named_parameters(recurse=False):
        yield module, name, p
    for child in module.children():
        if not isinstance(child, unit):
            yield from _held(child, unit)


def _sharded_units(model: nn.Module) -> list[tuple[nn.Module, set[tuple[int, str]]]]:
    """The FSDP2 units inside `model` (modules `fully_shard` was applied to) with a parameter registered sharded, as
    a DTensor, before the probe, each with the places (the registering module and the name) of those parameters,
    counting those below the unit and not below a unit inside it. A plain parameter FSDP2 does not manage beside them
    is passed over; a unit with none sharded, as one the caller gathered, is left out. Found by the type FSDP2 gives
    such a module (`_unit_type`); none on a model FSDP2 never touched. Anything that cannot be read gives none."""
    try:
        unit = _unit_type()
        if unit is None:
            return []
        found = []
        for module in model.modules():
            if isinstance(module, unit):
                places = {(id(owner), name) for owner, name, p in _held(module, unit) if isinstance(p, DTensor)}
                if places:
                    found.append((module, places))
        return found
    except Exception:  # noqa: BLE001
        return []


def _training_states() -> Any:
    """FSDP2's `TrainingState`, from its module if it is already imported (nothing is imported here), or None."""
    return getattr(sys.modules.get("torch.distributed.fsdp._fully_shard._fsdp_common"), "TrainingState", None)


def fsdp_units(model: nn.Module) -> list[nn.Module]:
    """The FSDP2 units inside `model`, in `model.modules()` order; none when FSDP2 is not imported."""
    unit = _unit_type()
    return [] if unit is None else [module for module in model.modules() if isinstance(module, unit)]


def _casts_when_held(state: Any) -> bool:
    """Whether FSDP2 casts a unit's inputs and outputs under its mixed-precision policy in `TrainingState.PRE_BACKWARD`
    (PyTorch 2.13 and later, read in their sources: `_pre_forward` returns `_cast_forward_inputs` there and
    `_post_forward` `_cast_output_dtype`), told by those two methods of its state."""
    return callable(getattr(state, "_cast_forward_inputs", None)) and callable(getattr(state, "_cast_output_dtype", None))


def held_gathered_why(model: nn.Module) -> str | None:
    """Why this PyTorch's FSDP2 does not let `_units_held_gathered` hold `model`'s units, or None when it does:
    asked at `init`, on every rank alike, so a probe across ranks is on or off on all of them. Asked once, off the
    training step's path: an error the reading raises is kept with its message cleaned whole by the shared cleaner
    (`manifest.sanitize_text`), then cut."""
    try:
        kinds = _training_states()
        if kinds is None or not hasattr(kinds, "PRE_BACKWARD") or not hasattr(kinds, "IDLE"):
            return "this PyTorch's FSDP2 has no TrainingState.PRE_BACKWARD or IDLE"
        for unit in fsdp_units(model):
            state = unit._get_fsdp_state()
            if not hasattr(state, "_training_state") or not callable(getattr(unit, "unshard", None)):
                return f"this PyTorch's FSDP2 unit {type(unit).__name__} has no unshard() or training state"
            if not _casts_when_held(state) and not (
                (hasattr(state, "_fsdp_param_group") or hasattr(state, "_fsdp_param_groups"))
                and hasattr(getattr(state, "_state_ctx", None), "iter_forward_root")
            ):
                return (f"this PyTorch's FSDP2 unit {type(unit).__name__} can neither cast the probe's inputs while it "
                        "is held nor be held with its parameter group set aside")
    except Exception as error:  # noqa: BLE001
        text = sanitize_text(" ".join(f"{type(error).__name__}: {error}".split()))
        return f"reading its FSDP2 units raised {text if len(text) <= 200 else text[:199] + '…'}"
    return None


def _hold(units: list[nn.Module], undo: list[Callable[[], None]]) -> None:
    """Set every unit's FSDP2 state so that its forward hooks gather nothing, each change registered in `undo` as it is
    made. Where FSDP2 casts in `TrainingState.PRE_BACKWARD` (`_casts_when_held`) the state is set to it, and its
    hooks return at once but for the casts. Elsewhere (PyTorch 2.6 to 2.12) that state would skip the casts, so the
    state is left `IDLE` and its parameter group set aside instead: its hooks then run as in a training forward, the
    root's setup and the casts of the inputs to `param_dtype` and of the outputs to `output_dtype` among them, with
    no group to gather, reshard or prefetch (read in the sources of 2.6 to 2.12; under `no_grad` no backward hook is
    registered). The forward-root mark those hooks set is set back too, so a probe that raised inside leaves the next
    training forward to do the root's setup as before."""
    kinds = _training_states()
    seen: list[Any] = []
    for unit in units:
        state = unit._get_fsdp_state()
        if any(state is other for other in seen):
            continue
        seen.append(state)
        before = state._training_state
        undo.append(lambda state=state, before=before: setattr(state, "_training_state", before))
        if _casts_when_held(state):
            state._training_state = kinds.PRE_BACKWARD
            continue
        name = "_fsdp_param_groups" if hasattr(state, "_fsdp_param_groups") else "_fsdp_param_group"
        group = getattr(state, name)
        undo.append(lambda state=state, name=name, group=group: setattr(state, name, group))
        setattr(state, name, [] if name == "_fsdp_param_groups" else None)
        state._training_state = kinds.IDLE
        context = state._state_ctx
        if all(context is not getattr(s, "_state_ctx", None) for s in seen[:-1]):
            root = context.iter_forward_root
            undo.append(lambda context=context, root=root: setattr(context, "iter_forward_root", root))
            context.iter_forward_root = None


@contextlib.contextmanager
def _units_held_gathered(model: nn.Module, shown: Callable[[str], str] = _as_given) -> Iterator[str | None]:
    """Gather every FSDP2 unit inside `model` before anything else of the probe's pass, and hold them so that nothing
    inside the probe's own code gathers again, for a model sharded across ranks. Yields None when every unit is
    gathered and held, else why the probe's own code must not run on this rank.

    Each unit is gathered with `FSDPModule.unshard()`, in the order `model.modules()` lists them, which is the same
    on every rank, and each on its own: one whose gather raises is named and the units after it are still gathered,
    so this rank still makes every gather its peers make but that unit's own, whose collective may have been left
    part-way inside FSDP2 and cannot be held here. A unit the caller gathered is left as it is. Then every unit is
    held (`_hold`): the probe's forward, however often it calls a unit and whatever it raises, issues no collective,
    keeps FSDP2's casts of each unit's inputs and outputs under its mixed-precision policy, and leaves FSDP2's state
    for the next training step as it was (all set back afterwards, before `_reshard` shards the units again). So
    every rank issues the same gathers at the same point whether its probe returns, raises before, inside or after
    the model's forward, or is not run. When a gather or the hold failed the probe's own code is not run on this
    rank: a unit left sharded would gather inside it on this rank alone. A collective of the probe's own (a
    `generate` that syncs ranks, say) is not held. The units' gathered parameters are all held at once: during the
    pass every rank holds the whole model's parameters. Run in the probe's pass, on the training thread: an error a
    gather or the hold raises is named by its type's name alone, its message never read."""
    undo: list[Callable[[], None]] = []
    failed: dict[str, str] = {}
    try:
        units = fsdp_units(model)
    except Exception as error:  # noqa: BLE001
        units, failed["(the model's units)"] = [], type(error).__name__
    for unit in units:
        try:
            unit.unshard()
        except Exception as error:  # noqa: BLE001  the other units' gathers are still made, as on every peer
            failed[shown(_unit_name(model, unit))] = type(error).__name__
    why = None
    if failed:
        why = "gathering the FSDP2 unit" + ("s " if len(failed) > 1 else " ") + ", ".join(
            f"{name} raised {error}" for name, error in failed.items())
    else:
        try:
            _hold(units, undo)
        except Exception as error:  # noqa: BLE001
            why = f"holding the gathered FSDP2 units raised {type(error).__name__}"
    try:
        yield why
    finally:
        for step in reversed(undo):
            try:
                step()
            except Exception:  # noqa: BLE001
                pass


def _unit_name(model: nn.Module, unit: nn.Module) -> str:
    try:
        return next((name or "(root)" for name, m in model.named_modules() if m is unit), type(unit).__name__)
    except Exception:  # noqa: BLE001
        return type(unit).__name__


def _reshard(model: nn.Module, units: list[tuple[nn.Module, set[tuple[int, str]]]], state: ProbeState) -> None:
    """Shard again the FSDP2 units that were sharded before the probe, and note on `state` what stays gathered.
    Never raises.

    The probe's forward gathers each unit's parameters, and FSDP2 keeps the root unit's gathered after a forward,
    expecting the backward that a training forward has; after a probe none comes, so the root would hold its gathered
    parameters, not the sharded ones the optimizer and the session hold. `FSDPModule.reshard()` frees the gathered
    copy and registers the sharded parameters again; it sends nothing to another rank (PyTorch 2.6.0 and 2.15.0).
    Each unit is tried on its own: one whose `reshard()` raises is named in `state.reshard_failed` (its module name,
    the root as `(root)`, with the error's type's name alone: this runs in the probe's pass, on the training thread,
    where no error's message is read) and the units after it are still tried.

    After a probe that raised, the unit it raised in is sharded again, but the root's own state still reads as inside
    a forward, where its `reshard()` keeps the gathered parameters. The root then holds them until FSDP2 shards it
    again, at the next backward, or at a `state_dict()` or `load_state_dict()`, whose FSDP2 hook shards it first
    (measured on the CPU, PyTorch 2.15.0, Dec 16, 2026). The parameters registered gathered after this in a place that
    held a sharded one before the probe are in `state.left_gathered`: the session's scan of new parameters holds its
    judgement of them until they read sharded again (`Session._say_new_trainable`)."""
    failed: dict[nn.Module, str] = {}
    for unit, _ in units:
        try:
            unit.reshard()
        except Exception as error:  # noqa: BLE001  the probe's own error and results are kept
            failed[unit] = type(error).__name__
    try:
        if failed:
            names = {id(m): name or "(root)" for name, m in model.named_modules()}
            state.reshard_failed = {names.get(id(unit), type(unit).__name__): why for unit, why in failed.items()}
        kind = _unit_type()
        if kind is not None:
            state.left_gathered = [p for unit, places in units for owner, name, p in _held(unit, kind)
                                   if (id(owner), name) in places and not isinstance(p, DTensor)]
    except Exception:  # noqa: BLE001
        pass


def run_probe(
    model: nn.Module,
    fn: Callable[[nn.Module], Any],
    state: ProbeState,
    devices: list[torch.device],
    across_ranks: bool = False,
) -> dict[str, Any]:
    """Run `fn(model)` once with probing on and return what the hooks recorded.

    With `across_ranks` (a model FSDP2 shards across ranks) every FSDP2 unit is gathered before anything else and held
    so for `fn` (`_units_held_gathered`), so the probe's collectives are the same on every rank whatever `fn` does;
    when a unit could not be gathered or held, `fn` is not run and the pass raises with why.

    The deterministic-algorithms setting is the process's and is left as it is: with it on,
    the histograms count without `histc` (`_histc_counts`) and `index_add_` takes PyTorch's
    deterministic path on CUDA, so the probe's own work runs either way. On a model sharded by FSDP2 each unit
    sharded before the probe is asked to shard again after it, whether it returned or raised (`_reshard`); a unit
    that could not be is under `reshard_failed` beside the results, and after a probe that raised the root unit
    stays gathered until FSDP2 shards it again."""
    units = _sharded_units(model)
    try:
        with _units_held_gathered(model, state.shown) if across_ranks else contextlib.nullcontext() as unheld:
            switched, notes = _run_held(model, fn, state, devices, unheld)
    except BaseException:
        state.attention = {}
        raise
    finally:
        _reshard(model, units, state)
    result: dict[str, Any] = {"histograms": state.histograms, "attention": state.attention}
    if state.reshard_failed:
        result["reshard_failed"] = dict(state.reshard_failed)
    if notes and not switched and not state.attention:
        notes.append("no scaled_dot_product_attention call seen")
    if notes:
        result["attention_note"] = "; ".join(notes)
    elif not state.attention:
        result["attention_note"] = "no scaled_dot_product_attention call seen"
    if state.attention_not_read:
        result["attention_not_read"] = dict(sorted(state.attention_not_read.items()))
    if state.attention_restore_failed:
        result["attention_restore_failed"] = dict(state.attention_restore_failed)
    if state.attention_reader_failed:
        result["attention_reader_failed"] = dict(state.attention_reader_failed)
    if state.attention_note_failed:
        result["attention_note_failed"] = dict(state.attention_note_failed)
    if not state.head_off:
        result["head"] = _head_result(state)
    if state.compare:
        try:
            result["replica_probe"] = _replica_probe_result(state, devices)
        except Exception as error:  # noqa: BLE001  the rank reads as missing from the compare, never as equal
            result["replica_probe_error"] = type(error).__name__
    state.histograms, state.attention, state.block = {}, {}, None
    state.head_calls, state.head_problem = [], None
    state.compare_blocks, state.compare_unread, state.compare_buffers = {}, {}, []
    state.attention_not_read, state.attention_reader_failed, state.attention_note_failed = {}, {}, {}
    return result


def _run_held(model: nn.Module, fn: Callable[[nn.Module], Any], state: ProbeState, devices: list[torch.device],
              unheld: str | None) -> tuple[bool, list[str]]:
    """`run_probe`'s pass once the units are gathered: `fn(model)` in eval mode, without gradients, with the random
    streams forked, the attention readers' modules switched (`_readers_switched`) and probing on; whether
    a switch note stands alone, and the readers' notes. `unheld`, why the units
    could not be gathered and held, raises before `fn` is called."""
    training = {module: module.training for module in model.modules()}
    held = {t.device for t in (*model.parameters(), *model.buffers())} | set(devices)
    cuda = sorted((d for d in held if d.type == "cuda"), key=str)
    state.histograms, state.attention, state.block = {}, {}, None
    state.histograms_unread = {}
    state.head_calls, state.head_problem = [], None
    state.compare_blocks, state.compare_unread = {}, {}
    state.attention_not_read, state.attention_reader_failed, state.attention_note_failed = {}, {}, {}
    state.thread = threading.get_ident()
    try:
        for module in training:
            module.training = False
        if state.compare:
            _note_buffers(state, model)
        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.random.fork_rng(devices=cuda))
            if any(d.type == "mps" for d in held):
                stack.enter_context(torch.random.fork_rng(devices=["mps"], device_type="mps"))
            numpy = stack.enter_context(_fork_host_rng())
            if state.compare:
                state.compare_seeded = _seed_generators(cuda, numpy)
            stack.enter_context(torch.no_grad())
            stack.enter_context(_open_probe(state))
            if unheld is not None:
                raise RuntimeError(f"the probe was not run on this rank: {unheld}")
            switched, notes = stack.enter_context(_readers_switched(model, state))
            state.active = True
            try:
                fn(model)
            finally:
                state.active = False
    finally:
        for module, flag in training.items():
            module.training = flag
    return switched, notes


def _head_result(state: ProbeState) -> dict[str, Any]:
    if state.head_name is None:
        return {"not_read": state.head_note or "no head"}
    found = {"module": state.head_name, "found_by": state.head_found_by}
    if state.head_problem is not None:
        return {**found, "not_read": state.head_problem}
    if not state.head_calls:
        return {**found, "not_read": "the head was not called in the probe's forward"}
    return {**found, **_head_numbers(state.head_calls)}


def probe_callable(probe: Any) -> Callable[[nn.Module], Any]:
    """Accept a callable `fn(model)`, a batch tensor, or a mapping of keyword inputs."""
    if callable(probe) and not isinstance(probe, torch.Tensor):
        return probe
    if isinstance(probe, torch.Tensor):
        return lambda model: model(probe)
    if isinstance(probe, Mapping):
        return lambda model: model(**probe)
    raise TypeError("probe must be a callable taking the model, a tensor, or a mapping of inputs")
