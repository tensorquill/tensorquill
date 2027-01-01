"""Shipped router entries. The checked field of each layout records its source and CPU runs."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from . import _Refused, _RestoreFailed, _dataset_attr, _dataset_name, _dataset_text, _revision
from ._routers import Entry, Layout, INDICES, LOGITS, LINEAR, _Absent, _int


def _gate_rows(value, width):
    """Check a probability slot by shape alone, including its padding rows."""
    if type(width) is not int or not 1 <= width <= 4096:
        raise ValueError
    if type(value) is list:
        rows = value[:4097]
        if len(rows) > 4096 or not all(type(row) is list and len(row) == width for row in rows):
            raise ValueError
        return len(rows)
    import torch

    if type(value) is not torch.Tensor or value.is_nested or value.ndim != 2 or value.shape[1] != width:
        raise ValueError
    return value.shape[0]


class MixtralRouterReader:
    """Read one already available Mixtral gate output outside compiled code."""

    @staticmethod
    def record(inputs, facts, output, *, eligible=None, applied=None, excluded=None, losses=None, auxiliary=None):
        """Submit selected IDs and normalized weights. A linear gate supplies no IDs.

        In Transformers 5.0–5.5 the first slot holds probabilities. Only use
        it as logits with a known 5.6+ gate. Supply flattened row eligibility
        and the actual kept slots for a post-drop observation. Pass excluded
        to mark whole experts as outside the eligible set.
        """
        import sys

        from ..capture_phases import _compiling, _from_signal_handler
        from ..capture_routing import _fields

        if _compiling():
            return None
        checked = {}
        try:
            checked = _fields(facts)
            if (type(output) is not tuple or len(output) != 3
                    or type(checked["scoring"]) is not int or checked["scoring"] != 0):
                return inputs.choices(checked, None)
            logits, weights, indices = output
            version = getattr(sys.modules.get("transformers"), "__version__", None)
            parts = version.split(".") if type(version) is str and len(version) <= 32 else []
            known = (len(parts) == 3 and parts[0] == "5" and parts[1].isdecimal() and parts[2].isdecimal()
                     and int(parts[1]) >= 6)
            if logits is not None and not known:
                if _gate_rows(logits, checked["experts"]) != _gate_rows(indices, checked["top_k"]):
                    return inputs.choices(checked, None)
        except Exception as error:
            if _from_signal_handler(error):
                raise
            return inputs.choices(checked, None)
        return inputs.choices(checked, indices, scores=weights, logits=logits if known else None,
                              eligible=eligible, applied=applied, excluded=excluded, losses=losses, auxiliary=auxiliary)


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

    @property
    def _raw(self):
        return 1 if self.router == _at("llama4", "Llama4Router") else None

    @property
    def _slots(self):
        if self.router == _at("deepseek_v3", "DeepseekV3TopkRouter"):
            return ((3, 2), (2, 0))
        if self.router in (_at("qwen3_next", "Qwen3NextTopKRouter"), _at("qwen3_5_moe", "Qwen3_5MoeTopKRouter")):
            return ((3, 2),)
        return ()

    def _version_problem(self):
        import sys

        if self._raw is not None or self._slots == ((3, 2),):
            version = getattr(sys.modules.get("transformers"), "__version__", None)
            if type(version) is not str or version not in ("5.23.0", "5.27.1"):
                return "this router layout was verified only on Transformers 5.23.0 and 5.27.1"
        return None

    @property
    def _requested(self):
        return self._raw is not None or bool(self._slots)


def _unsafe_gate(cls, spec):
    if spec.indices is not None or spec.counts is not None:
        return None
    if cls == _at("deepseek_v3", "DeepseekV3TopkRouter") and spec.bias_attr is None:
        return ("a raw top-k may omit correction bias and group selection. "
                "Read the returned expert IDs with indices= or use routers='auto'")
    if cls == _at("llama4", "Llama4Router") and not (
            spec.point == "requested" and getattr(spec.logits, "position", None) == 1):
        return "the first output contains masked scores. Use routers='auto' to read the selection logits"
    return None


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


def _llama4_layers(config: Any) -> list[int]:
    layers = getattr(config, "moe_layers", None)
    if type(layers) is not list:
        raise _Absent("the model's configuration has no list of moe_layers")
    return layers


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
    _entry("Qwen3-Next", "qwen3_next", "Qwen3Next", "num_experts", "num_experts_per_tok",
           _qwen_layers, _QWEN_LAYERS, [
               _ShippedLayout("layers.{i}.mlp.gate", _at("qwen3_next", "Qwen3NextTopKRouter"), INDICES,
                              "5.23.0 and 5.27.1, (logits, weights, indices)"),
           ]),
    Entry("Qwen3.5-MoE", {_at("qwen3_5_moe", "Qwen3_5MoeForCausalLM"): "model.",
                          _at("qwen3_5_moe", "Qwen3_5MoeTextModel"): ""},
          "num_experts", "num_experts_per_tok", _every_layer, "num_hidden_layers", (
              _ShippedLayout("layers.{i}.mlp.gate", _at("qwen3_5_moe", "Qwen3_5MoeTopKRouter"), INDICES,
                             "5.23.0 and 5.27.1, (logits, weights, indices)"),
          )),
    Entry("Llama 4", {_at("llama4", "Llama4ForCausalLM"): "model.", _at("llama4", "Llama4TextModel"): ""},
          "num_local_experts", "num_experts_per_tok", _llama4_layers, "moe_layers", (
              _ShippedLayout("layers.{i}.feed_forward.router", _at("llama4", "Llama4Router"), LOGITS,
                             "5.23.0 and 5.27.1, raw top-k of output[1]"),
          ), scoring="sigmoid"),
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


_FLASH_IMPLEMENTATIONS = ("flash_attention_2", "flash_attention_3")


def _configs(config: Any) -> list[tuple[Any, Any]]:
    """The model's config and its nested sub-configs (a Llava config's `text_config` and
    `vision_config`), each with its attention setting, a config before its own sub-configs."""
    found: list[tuple[Any, Any]] = []
    seen: set[int] = set()

    def visit(c: Any) -> None:
        if c is None or id(c) in seen:
            return
        seen.add(id(c))
        found.append((c, getattr(c, "_attn_implementation", None)))
        subs = getattr(c, "sub_configs", None)
        for key in subs if isinstance(subs, Mapping) else ():
            visit(getattr(c, key, None))

    visit(config)
    return found


def _set_attention(configs: list[tuple[Any, Any]], values: list[Any]) -> None:
    """Give each config its value, through its own setter, in order. Transformers' setter
    writes a config's value into every sub-config below it too, so a config is set before its
    sub-configs (the order `_configs` lists them in) and each is written only when it differs."""
    failed = False
    for (config, _), value in zip(configs, values):
        try:
            current = getattr(config, "_attn_implementation", None)
            if type(current) is not str and current is not None:
                failed = True
            elif current != value:
                config._attn_implementation = value
                actual = getattr(config, "_attn_implementation", None)
                if type(actual) is not type(value) or actual != value:
                    failed = True
        except Exception:  # noqa: BLE001  # still restore the other configs
            failed = True
    if failed:
        raise _Refused(RuntimeError, "could not set the attention implementation")


def _attention_config(config: Any) -> bool:
    """Whether `config` is a model's, with an attention setting: a LightningModule's own
    `config` of hyperparameters (a dict, a namespace) is not, so the model inside is asked."""
    if config is None:
        return False
    try:
        return hasattr(config, "_attn_implementation")
    except Exception:  # noqa: BLE001
        return False


def _model_configs(model: Any) -> list[tuple[Any, Any]]:
    roots: list[str] = []
    configs: dict[int, tuple[Any, Any]] = {}
    for name, module in model.named_modules():
        if any(name.startswith(f"{outer}.") for outer in roots):
            continue
        config = getattr(module, "config", None)
        if _attention_config(config):
            for entry in _configs(config):
                configs.setdefault(id(entry[0]), entry)
            if not name:
                break
            roots.append(name)
    return list(configs.values())


class HuggingFaceAttentionReader:
    """Temporarily select SDPA for the outermost models and restore each nested setting."""

    name = "huggingface"
    note = "FlashAttention switched to SDPA for the probe"
    _switch_note_only = True

    def modules(self, model: Any) -> list[tuple[str, Any]]:
        return [("model", model)] if any(type(v) is str and v in _FLASH_IMPLEMENTATIONS
                                        for _, v in _model_configs(model)) else []

    def _targets(self, module: Any) -> list[int]:
        return [id(c) for c, _ in _model_configs(module)]

    def switch(self, module: Any, unread: Callable[[str], None]) -> Callable[[], None]:
        configs = _model_configs(module)
        before = [impl for _, impl in configs]
        during = ["sdpa" if type(v) is str and v in _FLASH_IMPLEMENTATIONS else v for v in before]
        if any(type(v) is not str and v is not None for v in before):
            raise _Refused(ValueError, "unsupported attention implementation setting")
        try:
            _set_attention(configs, during)
        except BaseException as failure:
            try:
                _set_attention(configs, before)
            except RuntimeError as error:
                if not isinstance(failure, Exception):
                    raise failure  # noqa: B904 re-raises the original failure as it was
                raise _RestoreFailed("could not restore the attention implementation") from error
            raise
        return lambda: _set_attention(configs, before)


def _flash_aliases():
    """The direct imports in Transformers 4 and the cached functions in 5."""
    import sys

    module = sys.modules.get("transformers.modeling_flash_attention_utils")
    if module is not None:
        for key, name in (("_flash_fn", "flash_attn_func"), ("_flash_varlen_fn", "flash_attn_varlen_func"),
                          ("_flash_with_kvcache_fn", "flash_attn_with_kvcache")):
            for attr in (key, name):
                if callable(vars(module).get(attr)):
                    yield module, attr, name


def _common_file(lower):
    for label in ("optimizer", "scheduler", "scaler"):
        if lower.startswith(label):
            return label
    if lower.endswith((".safetensors", ".bin")) and "model" in lower:
        return "model"
    return None


def _trainer_step(read_json):
    state = read_json("trainer_state.json")
    value = state.get("global_step") if isinstance(state, Mapping) else None
    return value if type(value) is int and value >= 0 else None


class HuggingFaceCheckpointReader:
    """Classify Trainer files and trust a count only with its trainer_state.json."""

    name = "huggingface"
    _weak_model = True

    @staticmethod
    def file_component(filename):
        lower = filename.lower()
        if lower.startswith("rng_state"):
            return "rng"
        if lower == "trainer_state.json":
            return "data"
        return _common_file(lower)

    @staticmethod
    def _counters(read_json):
        step = _trainer_step(read_json)
        return {"global_step": step} if step is not None else {}

    @staticmethod
    def layout(manifest, *, read_json):
        components = manifest.get("components")
        data = components.get("data") if isinstance(components, Mapping) else None
        files = data.get("files") if isinstance(data, Mapping) else None
        if isinstance(files, list) and "trainer_state.json" in files:
            counters = manifest.get("counters")
            step = counters.get("global_step") if isinstance(counters, Mapping) else None
            if type(step) is int and 0 <= step < 2**63:
                return {"steps_completed": step}
        return None


def _host_label(value, module, kinds, attribute):
    """Read only the scalar field on the library's already loaded version and split classes."""
    import sys

    loaded = sys.modules.get(module)
    if loaded is not None and any(type(value) is getattr(loaded, kind, None) for kind in kinds):
        value = _dataset_attr(value, attribute)
    return _dataset_text(value)


class HuggingFaceDatasetReader:
    """Read Datasets provenance, keeping explicit dataset revisions ahead of fingerprints."""

    name = "huggingface"

    @staticmethod
    def read(dataset, *, fields):
        out = {}
        info = _dataset_attr(dataset, "info") if any(k in fields for k in ("name", "config")) else None
        if "revision" in fields:
            revision = _revision(dataset, "dataset_revision", "_fingerprint", "revision", "fingerprint")
            if revision is None:
                if "name" not in fields and "config" not in fields:
                    info = _dataset_attr(dataset, "info")
                version = _dataset_attr(info, "version")
                revision = (_host_label(version, "datasets.utils.version", ("Version",), "version_str")
                            or _revision(dataset, "version"))
            if revision:
                out["revision"] = revision
        if "name" in fields:
            name = (_dataset_text(_dataset_attr(info, "dataset_name"))
                    or _dataset_text(_dataset_attr(info, "builder_name"))
                    or _dataset_name(dataset, "dataset_name") or _dataset_name(dataset))
            if name:
                out["name"] = name
        if "config" in fields:
            config = _dataset_text(_dataset_attr(info, "config_name"))
            if config:
                out["config"] = config
        if "split" in fields:
            split = _host_label(_dataset_attr(dataset, "split"), "datasets.splits", ("NamedSplit", "NamedSplitAll"), "_name")
            if split:
                out["split"] = split
        return out or None
