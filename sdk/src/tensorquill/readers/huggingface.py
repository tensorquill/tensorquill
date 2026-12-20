"""Shipped router entries. The checked field of each layout records its source and CPU runs."""

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ._routers import Entry, Layout, INDICES, LOGITS, LINEAR, _Absent, _int


class _AutoLogits:
    """The `logits=` of a router `routers="auto"` chose in the registry's `INDICES` form:
    reads the `router_logits` tensor already returned in the router's 3-tuple output on
    transformers 5.x (`output[0]` on Mixtral, OLMoE, Qwen2-MoE, Qwen3-MoE, DeepSeek-V3 5.13+
    and Granite 5.21+; `output[2]` on Granite 5.13–5.20 where `output[0]` holds integer ids).
    Returns None when the output holds no such logits tensor (e.g. DeepSeek-V3 4.51–4.57's
    2-tuple `(indices, weights)`), so `token_entropy` refuses that router cleanly while its
    expert counts stay unaffected. Reads types and shapes only, so it traces identically under
    `torch.compile`."""

    __slots__ = ("family", "n_experts")

    def __init__(self, family: str, n_experts: int) -> None:
        self.family = family
        self.n_experts = n_experts

    def __call__(self, output: Any) -> Any:
        import torch

        if not isinstance(output, (tuple, list)) or len(output) < 3:
            return None
        first = output[0]
        if (
            isinstance(first, torch.Tensor)
            and first.is_floating_point()
            and first.ndim >= 1
            and first.shape[-1] == self.n_experts
        ):
            return first
        third = output[2]
        if (
            isinstance(first, torch.Tensor)
            and not first.is_floating_point()
            and isinstance(third, torch.Tensor)
            and third.is_floating_point()
            and third.ndim >= 1
            and third.shape[-1] == self.n_experts
        ):
            return third
        return None

    def __repr__(self) -> str:
        return f'<routers="auto" logits of {self.family}>'


@dataclass(frozen=True)
class _ShippedLayout(Layout):
    _logits = _AutoLogits


def _every_layer(config: Any) -> list[int]:
    return list(range(_int(config, "num_hidden_layers", 1)))


def _qwen_layers(config: Any) -> list[int]:
    """Qwen2-MoE and Qwen3-MoE (`Qwen2MoeDecoderLayer`, `Qwen3MoeDecoderLayer`, the same rule at every tag
    read): a layer has a router unless it is in `mlp_only_layers`, and only when `num_experts` is above 0
    and `(layer + 1) % decoder_sparse_step == 0`."""
    n = _int(config, "num_hidden_layers", 1)
    step = _int(config, "decoder_sparse_step", 1)
    dense = getattr(config, "mlp_only_layers", None)
    if dense is None:
        raise _Absent("the model's configuration has no mlp_only_layers")
    if not isinstance(dense, (list, tuple)) or not all(isinstance(i, int) and not isinstance(i, bool) for i in dense):
        plain = (int, float, bool, str, type(None))
        safe = type(dense) in plain or (type(dense) in (list, tuple) and all(type(i) in plain for i in dense))
        shown = repr(dense) if safe else type(dense).__name__
        raise _Absent(f"the model's configuration has mlp_only_layers={shown}, not a list of layer numbers")
    experts = _int(config, "num_experts", 0)
    return [i for i in range(n) if i not in dense and experts > 0 and (i + 1) % step == 0]


def _deepseek_layers(config: Any) -> list[int]:
    """DeepSeek-V3 (`DeepseekV3DecoderLayer`, every tag read): the layers from `first_k_dense_replace` on."""
    n = _int(config, "num_hidden_layers", 1)
    return list(range(_int(config, "first_k_dense_replace", 0), n))


_READ_4 = "read at 4.46.0 and the last patch of 4.46 to 4.57, run on 4.46.0, 4.51.3 and 4.57.6"
_READ_5 = ("read at the last patch of 5.0 to 5.23 and at 5.24.0.dev0, run on 5.0.0, 5.6.2, 5.12.1, 5.13.1, 5.20.2 "
           "and 5.23.0")


def _entry(family: str, module: str, prefix: str, n_experts: str, top_k: str, layers: Callable[[Any], list[int]],
           layers_from: str, layouts: Sequence[Layout], scoring: str = "softmax") -> Entry:
    base = f"transformers.models.{module}.modeling_{module}.{prefix}"
    return Entry(family=family, heads={f"{base}ForCausalLM": "model.", f"{base}Model": ""}, n_experts=n_experts,
                 top_k=top_k, layers=layers, layers_from=layers_from, layouts=tuple(layouts), scoring=scoring)


def _at(module: str, name: str) -> str:
    return f"transformers.models.{module}.modeling_{module}.{name}"


_QWEN_LAYERS = "num_hidden_layers, mlp_only_layers, decoder_sparse_step and num_experts"

_ENTRIES: tuple[Entry, ...] = (
    _entry("Mixtral", "mixtral", "Mixtral", "num_local_experts", "num_experts_per_tok", _every_layer,
           "num_hidden_layers", [
               _ShippedLayout("layers.{i}.mlp.gate", _at("mixtral", "MixtralTopKRouter"), INDICES,
                      f"5.0 and later, returns (logits or probabilities, weights, indices), {_READ_5}"),
               _ShippedLayout("layers.{i}.block_sparse_moe.gate", LINEAR, LOGITS,
                      f"4.46 to 4.57, MixtralSparseMoeBlock takes the top-k of the gate's softmax, {_READ_4}",
                      owner=_at("mixtral", "MixtralSparseMoeBlock")),
           ]),
    _entry("OLMoE", "olmoe", "Olmoe", "num_experts", "num_experts_per_tok", _every_layer, "num_hidden_layers", [
        _ShippedLayout("layers.{i}.mlp.gate", _at("olmoe", "OlmoeTopKRouter"), INDICES,
               f"5.0 and later, returns (logits or probabilities, weights, indices), {_READ_5}"),
        _ShippedLayout("layers.{i}.mlp.gate", LINEAR, LOGITS,
               f"4.46 to 4.57, OlmoeSparseMoeBlock takes the top-k of the gate's softmax, {_READ_4}",
               owner=_at("olmoe", "OlmoeSparseMoeBlock")),
    ]),
    _entry("Qwen2-MoE", "qwen2_moe", "Qwen2Moe", "num_experts", "num_experts_per_tok", _qwen_layers, _QWEN_LAYERS, [
        _ShippedLayout("layers.{i}.mlp.gate", _at("qwen2_moe", "Qwen2MoeTopKRouter"), INDICES,
               f"5.0 and later, returns (logits or probabilities, weights, indices), {_READ_5}"),
        _ShippedLayout("layers.{i}.mlp.gate", LINEAR, LOGITS,
               f"4.46 to 4.57, Qwen2MoeSparseMoeBlock takes the top-k of the gate's softmax, {_READ_4}",
               owner=_at("qwen2_moe", "Qwen2MoeSparseMoeBlock")),
    ]),
    _entry("Qwen3-MoE", "qwen3_moe", "Qwen3Moe", "num_experts", "num_experts_per_tok", _qwen_layers, _QWEN_LAYERS, [
        _ShippedLayout("layers.{i}.mlp.gate", _at("qwen3_moe", "Qwen3MoeTopKRouter"), INDICES,
               f"5.0 and later, returns (logits or probabilities, weights, indices), {_READ_5}"),
        _ShippedLayout("layers.{i}.mlp.gate", LINEAR, LOGITS,
               "4.51 to 4.57 (the family is absent before 4.51), Qwen3MoeSparseMoeBlock takes the top-k of the "
               "gate's softmax, read at the last patch of 4.51 to 4.57, run on 4.51.3 and 4.57.6",
               owner=_at("qwen3_moe", "Qwen3MoeSparseMoeBlock")),
    ]),
    _entry("DeepSeek-V3", "deepseek_v3", "DeepseekV3", "n_routed_experts", "num_experts_per_tok", _deepseek_layers,
           "num_hidden_layers and first_k_dense_replace", [
               _ShippedLayout("layers.{i}.mlp.gate", _at("deepseek_v3", "DeepseekV3TopkRouter"), INDICES,
                      "4.51 to 4.57 and 5.13 and later, returns the chosen indices, and 5.0 to 5.12 return logits "
                      "only and are refused, read at the last patch of 4.51 to 5.23 and at 5.24.0.dev0, counted on "
                      "4.51.3, 4.57.6, 5.13.1, 5.20.2 and 5.23.0 and refused on 5.0.0, 5.6.2 and 5.12.1"),
           ], scoring="sigmoid"),
    _entry("Granite-MoE", "granitemoe", "GraniteMoe", "num_local_experts", "num_experts_per_tok", _every_layer,
           "num_hidden_layers", [
               _ShippedLayout("layers.{i}.block_sparse_moe.router", _at("granitemoe", "GraniteMoeTopKRouter"), INDICES,
                      "5.13 and later, returns (indices, weights, logits) to 5.20 and (logits, weights, indices) "
                      "from 5.21, read at the last patch of 5.13 to 5.23 and at 5.24.0.dev0, run on 5.13.1, 5.20.2 "
                      "and 5.23.0"),
               _ShippedLayout("layers.{i}.block_sparse_moe.router.layer", LINEAR, LOGITS,
                      "4.46 to 5.12, GraniteMoeTopKGating takes the top-k of this layer's logits, read at 4.46.0 "
                      "and the last patch of 4.46 to 5.12, run on 4.46.0, 4.51.3, 4.57.6, 5.0.0, 5.6.2 and 5.12.1",
                      owner=_at("granitemoe", "GraniteMoeTopKGating")),
           ]),
)
