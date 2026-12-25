"""Which modules a session watches by default: every outermost `ModuleList` of composite blocks
(lane Y1, SDK-23), and a model that is one leaf module, under its class name (lane V1, C24).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import tensorquill
from tensorquill.capture import _block_layers


# ==== Lane Y1 (capture): SDK-23 ===================================================================
# SDK-23: the default blocks were the children of the one `ModuleList` with the most parameters whose
# composite children share one class. A stack that mixes two block classes (a hybrid of attention and
# state-space layers) was skipped for a smaller list inside one of its blocks, and an encoder-decoder
# kept only its larger stack. Now every outermost `ModuleList` of composite blocks is watched, each
# block once; a list inside a block already watched is not, and a plain single-class stack is
# watched as before.


# --- SDK-23: which blocks are watched by default -------------------------------------------------


class Expert(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.up, self.down = nn.Linear(width, 2 * width), nn.Linear(2 * width, width)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class Attn(nn.Module):
    def __init__(self, experts: int = 4) -> None:
        super().__init__()
        self.qkv = nn.Linear(8, 8)
        self.experts = nn.ModuleList([Expert() for _ in range(experts)])

    def forward(self, x):
        h = self.qkv(x)
        return x + sum(e(h) for e in self.experts)


class Mamba(nn.Module):
    def __init__(self, experts: int = 4) -> None:
        super().__init__()
        self.inp = nn.Linear(8, 8)
        self.experts = nn.ModuleList([Expert() for _ in range(experts)])

    def forward(self, x):
        h = torch.tanh(self.inp(x))
        return x + sum(e(h) for e in self.experts)


class Hybrid(nn.Module):
    """Lane T6's case: attention and state-space layers in one `ModuleList`, each with experts."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.layers = nn.ModuleList([Attn(), Mamba(), Attn(), Mamba()])
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h).pow(2).mean()


class EncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn, self.mlp = nn.Linear(8, 8), nn.Linear(8, 8)

    def forward(self, x):
        return x + self.mlp(torch.relu(self.attn(x)))


class DecoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn, self.cross, self.mlp = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 8)

    def forward(self, x, memory):
        return x + self.mlp(torch.relu(self.attn(x) + self.cross(memory)))


class Stack(nn.Module):
    def __init__(self, layer: type[nn.Module], n: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([layer() for _ in range(n)])


class EncoderDecoder(nn.Module):
    """Two stacks of different layer classes; the decoder's is the larger."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.encoder = Stack(EncoderLayer, 2)
        self.decoder = Stack(DecoderLayer, 3)
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        memory = self.embed(x)
        for layer in self.encoder.layers:
            memory = layer(memory)
        h = self.embed(x)
        for layer in self.decoder.layers:
            h = layer(h, memory)
        return self.head(h).pow(2).mean()


class Plain(nn.Module):
    def __init__(self, n: int = 3) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(n)])
        self.heads = nn.ModuleList([nn.Linear(8, 1) for _ in range(2)])  # leaf modules: not blocks
        self.out = nn.Linear(8, 1)


class MoEStack(nn.Module):
    """One layer class, each layer holding a list of experts: the layers are the blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Attn(experts=6) for _ in range(3)])


class Stage(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([EncoderLayer() for _ in range(2)])


class Staged(nn.Module):
    """Swin-like: a list of stages, each a list of blocks. The stages are the outermost list."""

    def __init__(self) -> None:
        super().__init__()
        self.stages = nn.ModuleList([Stage() for _ in range(3)])


def _names(model):
    return [name for name, _ in _block_layers(model)]


def test_sdk23_a_stack_of_two_block_classes_is_watched_block_by_block():
    assert _names(Hybrid()) == ["layers.0", "layers.1", "layers.2", "layers.3"]


def test_sdk23_both_stacks_of_an_encoder_decoder_are_watched():
    assert _names(EncoderDecoder()) == [
        "encoder.layers.0", "encoder.layers.1", "decoder.layers.0", "decoder.layers.1", "decoder.layers.2",
    ]


def test_sdk23_a_block_in_two_lists_is_watched_once():
    class Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = Stack(EncoderLayer, 2)
            self.decoder = nn.ModuleList([self.encoder.layers[0], DecoderLayer(), DecoderLayer()])

    model = Shared()
    blocks = _block_layers(model)
    assert [name for name, _ in blocks] == ["encoder.layers.0", "encoder.layers.1", "decoder.1", "decoder.2"]
    assert len({id(module) for _, module in blocks}) == len(blocks)


def test_sdk23_a_list_inside_a_watched_block_is_not_watched_as_well():
    # Without the expert lists left out, every expert of every layer would be watched beside it.
    assert _names(MoEStack()) == ["layers.0", "layers.1", "layers.2"]
    assert _names(Staged()) == ["stages.0", "stages.1", "stages.2"]


@pytest.mark.parametrize(
    ("make", "names"),
    [
        (Plain, ["layers.0", "layers.1", "layers.2"]),
        (MoEStack, ["layers.0", "layers.1", "layers.2"]),
        (Staged, ["stages.0", "stages.1", "stages.2"]),
        (lambda: nn.ModuleList([EncoderLayer() for _ in range(3)]), ["0", "1", "2"]),
        (lambda: Stack(EncoderLayer, 1), []),  # one block is no repeated block
        (lambda: nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 1)), []),
    ],
    ids=["plain", "experts-inside", "stages", "root-list", "one-block", "no-list"],
)
def test_sdk23_a_single_class_stack_is_watched_as_before(make, names):
    assert _names(make()) == names


def test_sdk23_a_list_mixing_blocks_and_leaf_modules_is_not_taken_for_blocks():
    class Mixed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([EncoderLayer(), nn.LayerNorm(8), EncoderLayer()])

    assert _names(Mixed()) == []


@pytest.mark.parametrize(
    ("make", "names"),
    [
        (Hybrid, ["layers.0", "layers.1", "layers.2", "layers.3"]),
        (EncoderDecoder, ["encoder.layers.0", "encoder.layers.1", "decoder.layers.0", "decoder.layers.1", "decoder.layers.2"]),
    ],
    ids=["hybrid", "encoder-decoder"],
)
def test_sdk23_a_session_records_each_block_once(tmp_path, make, names):
    torch.manual_seed(0)
    model = make()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id="blocks", sink=sink, every=1)
    assert session.layer_names == names
    # One forward hook a block, and nothing hooked on a module inside one.
    hooked = [name for name, module in model.named_modules() if module._forward_hooks]
    assert hooked == names
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        model(torch.randn(4, 8)).backward()
        optimizer.step()
    session.close()
    assert sink.records and all(list(r["layers"]) == names for r in sink.records)
    assert all(r["layers"][name]["std"] > 0 for r in sink.records for name in names)


# ==== Lane V1 (wave V): C24 =======================================================================
# C24: a model that is one leaf module with parameters is observed, under its class name. Each
# test failed on `main` at 66b52d7, except the guard: a model with children adds no root layer.


def _steps(records: list[dict]) -> list[dict]:
    return [r for r in records if "step" in r]


# --- C24: what is observed, and what an end marker says -------------------------------------------


def test_a_model_that_is_one_leaf_module_is_observed_under_its_class_name():
    model = nn.Linear(2, 1)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    opt.zero_grad()
    model(torch.ones(4, 2)).sum().backward()
    opt.step()
    session.close()
    assert session.layer_names == ["Linear"]
    (record,) = _steps(sink.records)
    assert set(record["layers"]) == {"Linear"}


@pytest.mark.parametrize("layers", ["blocks", "all"])
def test_a_root_leaf_is_named_for_both_default_layer_choices(layers):
    session = tensorquill.init(nn.Linear(2, 1), sink=tensorquill.MemorySink(), every=1, layers=layers)
    session.close()
    assert session.layer_names == ["Linear"]


def test_a_compiled_root_leaf_gives_the_eager_statistics_without_recompiling():
    from torch._dynamo.testing import CompileCounter

    results, frames = [], None
    for compile_it in (False, True):
        torch._dynamo.reset()
        torch.manual_seed(0)
        model = nn.Linear(4, 3)
        sink = tensorquill.MemorySink()
        session = tensorquill.init(model, sink=sink, every=1, auto_step=False)
        counter = CompileCounter()
        run = torch.compile(model, backend=counter) if compile_it else model
        for _ in range(3):
            run(torch.randn(8, 4)).sum().backward()
            session.step()
        session.close()
        results.append([r["layers"] for r in _steps(sink.records)])
        frames = counter.frame_count
    eager, compiled = results
    assert set(eager[0]) == {"Linear"}
    for e, c in zip(eager, compiled):
        assert c["Linear"] == pytest.approx(e["Linear"], rel=1e-5, abs=1e-7)
    assert frames == 1


def test_a_model_with_children_does_not_add_its_root():
    session = tensorquill.init(nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1)), sink=tensorquill.MemorySink(),
                               every=1, layers="all")
    session.close()
    assert session.layer_names == ["0", "1"]


# ==== Blocks held in a ModuleDict ================================================
# A model that keeps its blocks as the values of an `nn.ModuleDict` (OLMo-core's `Transformer.blocks` and
# torchtitan's `layers`, keyed "0", "1", ...) fell back to every leaf module with parameters, the set
# `layers="all"` takes. The list rules now hold for the dict form, each held below for both forms.


def _box(kind: str, modules: list[nn.Module]) -> nn.Module:
    """The modules in a `ModuleList` or, keyed `b0`, `b1`, ..., in a `ModuleDict`."""
    if kind == "list":
        return nn.ModuleList(modules)
    return nn.ModuleDict({f"b{i}": module for i, module in enumerate(modules)})


def _key(kind: str, i: int) -> str:
    return str(i) if kind == "list" else f"b{i}"


class BoxedAttn(nn.Module):
    def __init__(self, kind: str, experts: int = 4) -> None:
        super().__init__()
        self.qkv = nn.Linear(8, 8)
        self.experts = _box(kind, [Expert() for _ in range(experts)])


class BoxedStage(nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.blocks = _box(kind, [EncoderLayer() for _ in range(2)])


class Holder(nn.Module):
    """A model whose one container is `self.layers`, beside an embedding and a head."""

    def __init__(self, layers: nn.Module) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.layers = layers
        self.head = nn.Linear(8, 1)


def _stack(kind, n=3):
    return Holder(_box(kind, [EncoderLayer() for _ in range(n)]))


class DictBlocks(nn.Module):
    """OLMo-core's layout: the blocks are the values of `self.blocks`, keyed by their index as a string."""

    def __init__(self, n: int = 12) -> None:
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.blocks = nn.ModuleDict({str(i): EncoderLayer() for i in range(n)})
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        h = self.embed(x)
        for block in self.blocks.values():
            h = block(h)
        return self.head(h).pow(2).mean()


def test_blocks_in_a_moduledict_are_watched_in_the_order_registered_under_their_keys():
    # "10" and "11" come after "9": the order is the dict's, not the keys' sorted order.
    assert _names(DictBlocks()) == [f"blocks.{i}" for i in range(12)]
    blocks = nn.ModuleDict()
    for key in ("zeta", "alpha", "mid"):
        blocks[key] = EncoderLayer()
    assert _names(Holder(blocks)) == ["layers.zeta", "layers.alpha", "layers.mid"]


def test_a_moduledict_of_blocks_is_watched_by_default_with_no_option_given():
    torch.manual_seed(0)
    model = DictBlocks(4)
    names = [f"blocks.{i}" for i in range(4)]
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id="dict-blocks", sink=sink, every=1, heartbeat_seconds=None)
    assert session.layer_names == names
    assert [name for name, module in model.named_modules() if module._forward_hooks] == names
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        model(torch.randn(4, 8)).backward()
        optimizer.step()
    session.close()
    steps = _steps(sink.records)
    assert len(steps) == 2 and all(list(r["layers"]) == names for r in steps)
    assert all(r["layers"][name]["std"] > 0 for r in steps for name in names)


@pytest.mark.parametrize("kind", ["list", "dict"])
@pytest.mark.parametrize(
    ("make", "names"),
    [
        (lambda kind: _stack(kind), ["layers.{0}", "layers.{1}", "layers.{2}"]),
        # a container inside a block already taken (the experts) is not taken as well
        (lambda kind: Holder(_box(kind, [BoxedAttn(kind) for _ in range(3)])), ["layers.{0}", "layers.{1}", "layers.{2}"]),
        # stages, each a container of blocks: the outermost container's items are the blocks
        (lambda kind: Holder(_box(kind, [BoxedStage(kind) for _ in range(3)])), ["layers.{0}", "layers.{1}", "layers.{2}"]),
        # a stack of two block classes, each composite
        (lambda kind: Holder(_box(kind, [EncoderLayer(), BoxedAttn(kind), EncoderLayer()])),
         ["layers.{0}", "layers.{1}", "layers.{2}"]),
        # whole sub-models: two blocks, not their layers
        (lambda kind: Holder(_box(kind, [Stack(EncoderLayer, 2), Stack(DecoderLayer, 3)])), ["layers.{0}", "layers.{1}"]),
        # one entry is no repeated block, and an empty container is none
        (lambda kind: _stack(kind, 1), []),
        (lambda kind: Holder(_box(kind, [])), []),
        # single layers (heads by name) are not blocks
        (lambda kind: Holder(_box(kind, [nn.Linear(8, 1) for _ in range(3)])), []),
        # blocks mixed with a leaf module are not taken for blocks
        (lambda kind: Holder(_box(kind, [EncoderLayer(), nn.LayerNorm(8), EncoderLayer()])), []),
    ],
    ids=["plain", "experts-inside", "stages", "two-classes", "sub-models", "one-entry", "empty", "leaf-heads",
         "mixed-with-a-leaf"],
)
def test_the_list_rules_hold_for_a_dict(kind, make, names):
    assert _names(make(kind)) == [name.format(*(_key(kind, i) for i in range(3))) for name in names]


def test_a_list_and_a_dict_side_by_side_are_both_watched_in_the_models_order():
    class Both(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = nn.ModuleDict({"first": DecoderLayer(), "second": DecoderLayer()})
            self.encoder = nn.ModuleList([EncoderLayer() for _ in range(2)])

    assert _names(Both()) == ["decoder.first", "decoder.second", "encoder.0", "encoder.1"]


@pytest.mark.parametrize(("outer", "inner"), [("list", "dict"), ("dict", "list")])
def test_the_outermost_container_wins_whether_it_is_a_list_or_a_dict(outer, inner):
    model = Holder(_box(outer, [BoxedStage(inner) for _ in range(3)]))
    assert _names(model) == [f"layers.{_key(outer, i)}" for i in range(3)]


def test_a_block_in_a_list_and_a_dict_is_watched_once_under_its_first_name():
    class Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.ModuleList([EncoderLayer() for _ in range(2)])
            self.decoder = nn.ModuleDict({"a": self.encoder[1], "b": EncoderLayer(), "c": EncoderLayer()})

    blocks = _block_layers(Shared())
    assert [name for name, _ in blocks] == ["encoder.0", "encoder.1", "decoder.b", "decoder.c"]
    assert len({id(module) for _, module in blocks}) == len(blocks)


def test_a_gpt2_shaped_dict_of_parts_still_gives_the_list_of_blocks_inside_it():
    class GPT(nn.Module):
        """nanoGPT's layout: `transformer` is a dict of an embedding, a dropout, the list of blocks and a norm."""

        def __init__(self) -> None:
            super().__init__()
            self.transformer = nn.ModuleDict({
                "wte": nn.Embedding(16, 8), "wpe": nn.Embedding(4, 8), "drop": nn.Dropout(0.0),
                "h": nn.ModuleList([EncoderLayer() for _ in range(3)]), "ln_f": nn.LayerNorm(8),
            })
            self.lm_head = nn.Linear(8, 16)

    assert _names(GPT()) == ["transformer.h.0", "transformer.h.1", "transformer.h.2"]


def test_a_dict_whose_values_are_bare_containers_is_looked_into():
    """A `ModuleList` or `ModuleDict` is never called, so a hook on one never runs: a dict holding containers is
    not taken, and the containers inside it are judged instead, as they were before dicts were taken."""
    lists = Holder(nn.ModuleDict({"enc": nn.ModuleList([EncoderLayer() for _ in range(2)]),
                                  "dec": nn.ModuleList([EncoderLayer() for _ in range(2)])}))
    assert _names(lists) == ["layers.enc.0", "layers.enc.1", "layers.dec.0", "layers.dec.1"]
    dicts = Holder(nn.ModuleDict({f"layer{i}": nn.ModuleDict({"a": EncoderLayer(), "b": EncoderLayer()})
                                  for i in range(2)}))
    assert _names(dicts) == ["layers.layer0.a", "layers.layer0.b", "layers.layer1.a", "layers.layer1.b"]
    mixed = Holder(nn.ModuleDict({"h": nn.ModuleList([EncoderLayer() for _ in range(2)]), "last": EncoderLayer()}))
    assert _names(mixed) == ["layers.h.0", "layers.h.1"]
    # a dict of dicts of single layers: no blocks, so every leaf module, as before
    heads = nn.Module()
    heads.model = nn.ModuleDict({f"layer{i}": nn.ModuleDict({k: nn.Linear(8, 8) for k in ("q", "k")}) for i in range(2)})
    assert _names(heads) == []
    session = tensorquill.init(heads, sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None)
    session.close()
    assert session.layer_names == [f"model.layer{i}.{k}" for i in range(2) for k in ("q", "k")]


def test_blocks_found_inside_a_dict_of_lists_are_recorded():
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stacks = nn.ModuleDict({"enc": nn.ModuleList([EncoderLayer() for _ in range(2)]),
                                         "dec": nn.ModuleList([EncoderLayer() for _ in range(2)])})

        def forward(self, x):
            for stack in self.stacks.values():
                for layer in stack:
                    x = layer(x)
            return x.pow(2).mean()

    torch.manual_seed(0)
    model, sink = Model(), tensorquill.MemorySink()
    names = ["stacks.enc.0", "stacks.enc.1", "stacks.dec.0", "stacks.dec.1"]
    session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        model(torch.randn(4, 8)).backward()
        optimizer.step()
    session.close()
    assert session.layer_names == names
    assert [list(r["layers"]) for r in _steps(sink.records)] == [names, names]


# ==== A layer that carries its helpers as submodules ==============================
# A module that holds parameters of its own and carries helpers that hold none (an activation, a dropout, a
# quantizer that keeps no learned value) was not a leaf: it had submodules, so neither the default's fallback
# nor `layers="all"` watched it, and nothing said so. Such a module is now watched, and a model that is itself
# one is watched under its class name. A module whose submodules hold parameters is still not watched: its
# submodules that hold them are, whatever they output.


class Gated(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 8) / 8)
        self.act, self.drop = nn.GELU(), nn.Dropout(0.0)

    def forward(self, x):
        return self.drop(self.act(x @ self.weight))


class WithGated(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gated, self.out = Gated(), nn.Linear(8, 2)

    def forward(self, x):
        return self.out(self.gated(x))


@pytest.mark.parametrize("layers", ["blocks", "all"])
def test_a_layer_whose_helpers_hold_no_parameters_is_watched_and_recorded(layers):
    torch.manual_seed(0)
    model, sink = WithGated(), tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1, layers=layers, heartbeat_seconds=None, auto_step=False)
    model(torch.randn(4, 8)).sum().backward()
    session.step()
    session.close()
    assert session.layer_names == ["gated", "out"]
    assert [sorted(r["layers"]) for r in _steps(sink.records)] == [["gated", "out"]]


@pytest.mark.parametrize("layers", ["blocks", "all"])
def test_a_model_that_is_one_such_layer_is_watched_under_its_class_name(layers):
    session = tensorquill.init(Gated(), sink=tensorquill.MemorySink(), every=1, layers=layers, heartbeat_seconds=None)
    session.close()
    assert session.layer_names == ["Gated"]


class Scaled(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(8))
        self.inner = nn.Linear(8, 8)

    def forward(self, x):
        return self.inner(x) * self.scale


@pytest.mark.parametrize("layers", ["blocks", "all"])
def test_a_layer_whose_submodules_hold_parameters_is_not_watched_but_those_submodules_are(layers):
    model = nn.Sequential(Scaled(), nn.Linear(8, 2))
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, layers=layers, heartbeat_seconds=None)
    session.close()
    assert session.layer_names == ["0.inner", "1"]


class _Symmetric(nn.Module):
    def forward(self, w):
        return (w + w.T) / 2


class _LowRank(nn.Module):
    """A parametrization that holds parameters of its own: a low-rank update of the weight."""

    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.a, self.b = nn.Parameter(torch.zeros(rows, 1)), nn.Parameter(torch.ones(1, cols))

    def forward(self, w):
        return w + self.a @ self.b


def _parametrized(kind: str) -> nn.Module:
    from torch.nn.utils import parametrizations, parametrize

    if kind == "weight norm":
        return parametrizations.weight_norm(nn.Linear(8, 8))
    if kind == "weight norm, no bias":
        return parametrizations.weight_norm(nn.Linear(8, 8, bias=False))
    if kind == "spectral norm":
        return parametrizations.spectral_norm(nn.Conv1d(8, 8, 1))
    if kind == "orthogonal":
        return parametrizations.orthogonal(nn.Linear(8, 8))
    if kind == "symmetric":
        layer = nn.Linear(8, 8)
        parametrize.register_parametrization(layer, "weight", _Symmetric())
        return layer
    layer = nn.Linear(8, 8)
    parametrize.register_parametrization(layer, "weight", _LowRank(8, 8))
    return layer


class _Channels(nn.Module):
    """A convolution's input as (batch, channels, length) around a linear head."""

    def __init__(self, first: nn.Module) -> None:
        super().__init__()
        self.first, self.head = first, nn.Linear(8, 2)

    def forward(self, x):
        y = self.first(x.unsqueeze(-1)).squeeze(-1) if isinstance(self.first, nn.Conv1d) else self.first(x)
        return self.head(torch.relu(y))


PARAMETRIZED = ["weight norm", "weight norm, no bias", "spectral norm", "orthogonal", "symmetric", "low rank"]


def _watched(model: nn.Module, layers=None) -> list[str]:
    session = tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, layers=layers, heartbeat_seconds=None)
    session.close()
    return session.layer_names


def _nested(names: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for a in names for b in names if a != b and b.startswith(a + ".")]


@pytest.mark.parametrize("layers", ["blocks", "all"])
@pytest.mark.parametrize("kind", PARAMETRIZED)
def test_a_parametrized_layer_is_watched_as_the_layer_it_is(kind, layers):
    torch.manual_seed(0)
    names = _watched(_Channels(_parametrized(kind)), layers)
    assert names == ["first", "head"]
    assert len(set(names)) == len(names) and _nested(names) == []


@pytest.mark.parametrize("kind", PARAMETRIZED)
def test_nothing_inside_a_parametrizations_container_is_ever_watched(kind):
    torch.manual_seed(0)
    model = _Channels(_parametrized(kind))
    inside = [n for n, _ in model.named_modules() if ".parametrizations" in f".{n}"]
    assert inside and not set(inside) & set(_watched(model, "all"))
    alone = _parametrized(kind)
    assert _watched(alone, "all") == [alone._get_name()] == [f"Parametrized{type(alone).__bases__[0].__name__}"]


def test_a_model_of_parametrized_layers_alone_records_each_layers_output(tmp_path):
    from torch.nn.utils import parametrizations

    from tensorquill import evidence

    torch.manual_seed(0)
    model = nn.Sequential(parametrizations.weight_norm(nn.Linear(8, 8, bias=False)), nn.ReLU(),
                          parametrizations.weight_norm(nn.Linear(8, 2, bias=False)))
    session = tensorquill.init(model, run_id="parametrized", capture="full", every=1, heartbeat_seconds=None,
                               auto_step=False, sink=tensorquill.JsonlSink(tmp_path / "p.jsonl"))
    for _ in range(6):
        model(torch.zeros(4, 8)).sum().backward()
        session.step()
    session.close()
    assert session.layer_names == ["0", "2"]
    records = tensorquill.load_records(tmp_path / "p.jsonl")
    assert len(records) == 6 and all(sorted(r["layers"]) == ["0", "2"] for r in records)
    for name in ("0", "2"):
        assert all(r["layers"][name]["abs_max"] == 0.0 and r["layers"][name]["zero_frac"] == 1.0 for r in records)
        assert float(getattr(model, name).weight.abs().max()) > 0
    checks = evidence.build_evidence(str(tmp_path / "p.jsonl"))["kind_checks"]
    assert [checks[k]["value"] for k in ("activation_spike", "dead_activations", "activation_drift")] == [
        "checked"] * 3


class _ParametrizedBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from torch.nn.utils import parametrizations

        self.fc, self.out = parametrizations.weight_norm(nn.Linear(8, 8)), nn.Linear(8, 8)

    def forward(self, x):
        return self.out(torch.relu(self.fc(x)))


def test_parametrized_layers_inside_repeated_blocks_leave_the_blocks_watched():
    torch.manual_seed(0)

    class Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_ParametrizedBlock() for _ in range(2)])

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return x

    assert _watched(Stack()) == ["blocks.0", "blocks.1"]
    names = _watched(Stack(), "all")
    assert names == ["blocks.0.fc", "blocks.0.out", "blocks.1.fc", "blocks.1.out"] and _nested(names) == []


def test_the_old_weight_norm_with_its_own_parameters_is_watched_as_before():
    torch.manual_seed(0)
    old = nn.utils.weight_norm(nn.Linear(8, 8))
    assert sorted(n for n, _ in old.named_parameters(recurse=False)) == ["bias", "weight_g", "weight_v"]
    assert _watched(_Channels(old)) == ["first", "head"]


def test_a_parametrized_layer_given_by_name_is_watched():
    torch.manual_seed(0)
    assert _watched(_Channels(_parametrized("symmetric")), ["first", "head"]) == ["first", "head"]


def test_a_list_of_blocks_whose_layers_carry_helpers_is_still_watched_block_by_block():
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gated, self.out = Gated(), nn.Linear(8, 8)

    class Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([Block() for _ in range(2)])
            self.head = Gated()

    session = tensorquill.init(Stack(), sink=tensorquill.MemorySink(), every=1, heartbeat_seconds=None)
    session.close()
    assert session.layer_names == ["blocks.0", "blocks.1"]
