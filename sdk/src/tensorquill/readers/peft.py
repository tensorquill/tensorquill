"""PEFT adapter names, storage identity and saved configuration evidence."""

import hashlib
import json
import os
from collections.abc import Callable, Mapping
from typing import Any


class PeftCheckpointReader:
    """Compare a PEFT model against the names saved for an individual adapter."""

    name = "peft"

    @staticmethod
    def _matches(model):
        return bool(_peft_adapters(model)[1])

    @staticmethod
    def saved_names(model, names):
        adapter = _peft_adapter(model)
        if adapter is None:
            return None
        return _saved_names(names, adapter)

    @staticmethod
    def _compare(model, names, rename, compare, folder, read_json):
        result = _as_adapter(model, names, rename, compare)
        if result is None or folder is None:
            return result
        tensors, match = result
        adapter = tensors["adapter"]
        identity = _config_identity(read_json, model, adapter)
        if identity is not None:
            tensors["adapter_config"] = identity
        own = os.path.basename(os.path.normpath(os.fspath(folder)))
        active, adapters, _ = _peft_adapters(model)
        if own in adapters and own != active:
            tensors["adapter_folder"] = own
            tensors.setdefault("adapters_active", [active] if active else [])
        return tensors, match


def _peft_model(model: Any) -> Any:
    """The `peft` model inside `DataParallel`, DDP (`module`) or `torch.compile` (`_orig_mod`), or the model itself."""
    import torch

    for _ in range(4):
        inner = next((vars(model).get("_modules", {}).get(name) for name in ("module", "_orig_mod")
                      if isinstance(vars(model).get("_modules", {}).get(name), torch.nn.Module)), None)
        if inner is None or getattr(model, "peft_config", None) is not None:
            break
        model = inner
    return model


def _peft_adapters(model: Any) -> tuple[str | None, list[str], Mapping[str, Any]]:
    """A `peft` model's active adapter (its `active_adapter` when it is one of its `peft_config`'s names, else the one
    name there is), every adapter's name, and `peft_config`; `(None, [], {})` for another model. Two attributes are
    read, `peft_config` and `active_adapter`; `peft` is never imported, and a read that raises is no adapter."""
    try:
        model = _peft_model(model)
        config = getattr(model, "peft_config", None)
        if not isinstance(config, Mapping) or not config:
            return None, [], {}
        names = [name for name in config if isinstance(name, str)]
        active = getattr(model, "active_adapter", None)
        if isinstance(active, (list, tuple)) and active:
            active = active[0]
        if not (isinstance(active, str) and active in config):
            active = names[0] if len(names) == 1 else None
        return active, names, config
    except Exception:  # noqa: BLE001  an attribute that raises says nothing
        return None, [], {}


def _peft_adapter(model: Any) -> str | None:
    """The active adapter's name of a `peft` model (`_peft_adapters`), or None."""
    return _peft_adapters(model)[0]


def _saved_name(name: str, adapter: str) -> str | None:
    """A model's tensor name as `peft` saves it for `adapter` (`get_peft_model_state_dict`, which `save_pretrained`
    writes), or None for a tensor that is not the adapter's: the adapter's name taken out where peft's own
    `_remove_adapter_name_from_state_dict_key` takes it out (the last part, or the one before it), and a
    `ModulesToSaveWrapper`'s `modules_to_save.<adapter>.` (its `adapter_state_dict_load_map`)."""
    wrapped = f".modules_to_save.{adapter}."
    if wrapped in name:
        return name.replace(wrapped, ".", 1)
    parts = name.split(".")
    if parts[-3:] == ["lora_magnitude_vector", adapter, "weight"]:
        return ".".join(parts[:-2])
    if len(parts) >= 2 and parts[-1] == adapter:
        return ".".join(parts[:-1])
    if len(parts) >= 3 and parts[-2] == adapter:
        return ".".join(parts[:-2] + parts[-1:])
    return None


def _saved_names(names, adapter):
    mapping = {name: saved for name in names if (saved := _saved_name(name, adapter)) is not None}
    return mapping if mapping and len(set(mapping.values())) == len(mapping) else None


def _peft_table(model: Any, names: dict[str, tuple[list[int], str, int | None]], adapter: str | None = None
                ) -> tuple[str, dict[str, tuple[list[int], str, int | None]], dict[str, str]] | None:
    """For a `peft` model: an adapter's name (the active one unless `adapter` names another), its tensors by the names
    peft saves them under, and those names back to the model's (lane H1, round 2, Dec 5, 2026; peft 0.22.0 read). The
    frozen base weights and any other adapter's tensors are left out: an adapter's checkpoint holds its own tensors
    alone, by design, and two adapters' would fold onto one name. None for another model, or one whose names fold."""
    adapter = adapter if adapter is not None else _peft_adapter(model)
    if adapter is None:
        return None
    mapping = _saved_names(names, adapter)
    if not mapping:
        return None
    back = {saved: live for live, saved in mapping.items()}
    return adapter, {saved: names[live] for saved, live in back.items()}, back


def _whole(tensors: Mapping[str, Any]) -> bool:
    return tensors.get("state") == "compared" and "missing" not in tensors and "shape_differs" not in tensors


def _as_adapter(model: Any, names: dict[str, tuple[list[int], str, int | None]], rename: Callable,
                compare: Callable[[dict[str, tuple[list[int], str, int | None]]], tuple[dict[str, Any], Any]]
                ) -> tuple[dict[str, Any], Any] | None:
    """For a comparison of a `peft` model that was not made against its own names: the same, against its active
    adapter's saved names (`_peft_table`), when that one is made; else None, and the first stands. Where the active
    adapter's comparison leaves a tensor missing or of another shape and another adapter of the model holds the
    checkpoint whole, the checkpoint is that adapter's (`adapter`, with `adapters_active` and
    `adapter_not_active`, lane H1 round 3): it was not the adapter being trained. No value is read."""
    active, adapters, _ = _peft_adapters(model)
    tried: tuple[dict[str, Any], Any] | None = None
    for adapter in ([active] if active else []) + [a for a in adapters if a != active]:
        peft = _peft_table(model, names, adapter)
        if peft is None:
            continue
        _, table, back = peft
        tensors, match = compare(table)
        if tensors.get("state") != "compared":
            continue
        named = {**rename(tensors, back), "adapter": adapter}
        if active:
            named["adapters_active"] = [active]
        if adapter == active and (_whole(named) or len(adapters) == 1):
            other = _storage_adapter(model, match, adapters, active)
            if other is not None:
                return {**named, "adapter": other, "adapter_not_active": True}, match
            return named, match
        if adapter != active and _whole(named):
            return {**named, "adapter_not_active": True}, match
        tried = tried or (named, match)
    return tried


def _storage_adapter(model: Any, match: Any, adapters: list[str], active: str) -> str | None:
    """The adapter whose own parameters a checkpoint dict's tensors are views of, by storage (data pointers; no value
    read), when it is another than the active one: `get_peft_model_state_dict(model, adapter_name=...)` with no copy
    gives such a dict, whose names and shapes are those of any adapter of one configuration (lane H1, round 3). A copy
    has storage of its own and is not told this way. The model's parameters are read through `torch.nn.Module`'s own
    walk, as the comparison reads them."""
    import torch

    mapping = getattr(match, "mapping", None)
    if not isinstance(mapping, Mapping) or len(adapters) < 2:
        return None
    try:
        pointers = {t.data_ptr() for t in mapping.values() if isinstance(t, torch.Tensor) and t.numel() > 0}
        if not pointers:
            return None
        rows = torch.nn.Module.named_parameters(_peft_model(model), remove_duplicate=False)
        owners = {p.data_ptr(): name for name, p in rows if p.numel() > 0}
    except Exception:  # noqa: BLE001  a model that cannot be walked says nothing
        return None
    for adapter in adapters:
        if adapter == active:
            continue
        own = {ptr for ptr, name in owners.items() if f".{adapter}." in f".{name}."}
        if pointers & own and not pointers & (set(owners) - own):
            return adapter
    return None


_ADAPTER_CONFIG_KEYS = ("peft_type", "r", "lora_alpha", "target_modules", "use_dora", "use_rslora", "modules_to_save",
                       "rank_pattern", "alpha_pattern", "bias", "layers_to_transform", "task_type")


def _config_value(value: Any) -> Any:
    """A configuration value as JSON holds it: an enum's value, a set as a sorted list, a list of strings sorted."""
    value = getattr(value, "value", value)
    if isinstance(value, (set, frozenset, tuple, list)):
        items = [getattr(v, "value", v) for v in value]
        return sorted(items, key=str) if all(isinstance(v, str) for v in items) else list(items)
    if isinstance(value, Mapping):
        return {str(k): _config_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    return value


def _config_identity(read_json: Callable, model: Any, adapter: str) -> dict[str, Any] | None:
    """The folder's `adapter_config.json` (at most 1 MiB) against the live configuration of `adapter` (lane H1, round
    3): `hash`, a SHA-256 of the keys that change what a load gives (`_ADAPTER_CONFIG_KEYS`, and the base model's
    name as its own hash, never the name, which can hold a local path), and `differs`, the keys whose values differ
    (not the base model's name, which one base can have two of).
    `inference_mode`, `auto_mapping` and `peft_version` are left out: they differ between a saved and a live
    configuration that load the same (peft 0.22.0 read). None where the file is absent or unreadable."""
    try:
        saved = read_json("adapter_config.json")
        if not isinstance(saved, Mapping):
            return None
        live = _peft_adapters(model)[2].get(adapter)
        if live is None:
            return None
        digest = lambda v: hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:16]  # noqa: E731
        theirs = {k: _config_value(saved.get(k)) for k in _ADAPTER_CONFIG_KEYS}
        ours = {k: _config_value(getattr(live, k, None)) for k in _ADAPTER_CONFIG_KEYS}
        theirs["base_model"], ours["base_model"] = digest(saved.get("base_model_name_or_path")), digest(
            getattr(live, "base_model_name_or_path", None))
        differs = sorted(k for k in theirs if k != "base_model" and json.dumps(theirs[k], sort_keys=True, default=str)
                         != json.dumps(ours[k], sort_keys=True, default=str))
        return {"hash": digest(json.dumps(theirs, sort_keys=True, default=str)), "differs": differs}
    except Exception:  # noqa: BLE001  nothing here may stop the training
        return None


def _loaded_type(module, package, name):
    import sys

    return type(module) is getattr(sys.modules.get(package), name, None)


def _active_names(module):
    names = module.active_adapters
    if type(names) not in (list, tuple) or not all(type(n) is str and n for n in names):
        raise ValueError("unreadable active adapter names")
    if type(module.disable_adapters) is not bool:
        raise ValueError("unreadable adapter state")
    return names


def _linear_target(module, path, params, adapter):
    import torch

    if type(module) is torch.nn.Linear:
        return False, "linear projection has no adapter", []
    if not _loaded_type(module, "peft.tuners.lora.layer", "Linear"):
        return None, "unsupported adapter layout", []
    names = [f"{path}.lora_{side}.{adapter}.weight" for side in ("A", "B")]
    present = [name for name in names if name in params]
    for name, factors in zip(names, (module.lora_A, module.lora_B)):
        if type(factors) is not torch.nn.ModuleDict or (
                adapter in factors and type(factors[adapter]) is not torch.nn.Linear):
            return None, f"unsupported or computed factor {name}", present
    if len(present) != 2:
        return False, "missing " + ", ".join(n for n in names if n not in params), present
    a, b = module.lora_A[adapter], module.lora_B[adapter]
    base = params.get(path + ".base_layer.weight")
    rank = module.r[adapter]
    if (type(module.base_layer) is not torch.nn.Linear or base is None or base.ndim != 2
            or a.weight is not params[names[0]] or b.weight is not params[names[1]]
            or type(rank) is not int or rank <= 0 or a.weight.shape != (rank, base.shape[1])
            or b.weight.shape != (base.shape[0], rank)):
        return None, "unsupported or inconsistent linear factors", present
    active = _active_names(module)
    if type(module.merged_adapters) is not list:
        return None, "unreadable merge state", present
    if module.disable_adapters:
        return False, "adapter disabled", present
    if module.merged_adapters:
        return False, "adapter layer merged", present
    if adapter not in active:
        return False, "adapter inactive", present
    for name in names:
        if not params[name].requires_grad:
            return False, f"{name} is frozen", present
    return True, "both factors are trainable", present


def _embedding_row(module, path, params, row):
    import torch

    wrapper = None
    if _loaded_type(module, "peft.utils.other", "TrainableTokensWrapper"):
        wrapper = module
        module = module.token_adapter
        path += ".token_adapter"
    if not _loaded_type(module, "peft.tuners.trainable_tokens.layer", "TrainableTokensLayer"):
        return None, "no proof of row ownership", []
    active = _active_names(module)
    if wrapper is not None and _active_names(wrapper) != active:
        return None, "inconsistent active row adapter", []
    if len(active) != 1:
        return None, "need exactly one active row adapter", []
    adapter = active[0]
    name = f"{path}.trainable_tokens_delta.{adapter}"
    delta = params.get(name)
    resolved = [name] if delta is not None else []
    if module.disable_adapters or (wrapper is not None and wrapper.disable_adapters):
        return None, f"row adapter {adapter} is disabled", resolved
    if type(module.merged_adapters) is not list or module.merged_adapters:
        return None, f"row adapter {adapter} is merged or merge status is unreadable", resolved
    base = params.get(path + ".base_layer.weight")
    if (type(module.base_layer) is not torch.nn.Embedding or base is None or delta is None
            or delta is not module.trainable_tokens_delta[adapter]):
        return None, f"inaccessible embedding or row parameter for adapter {adapter}", resolved
    embedding = module.base_layer
    if (type(embedding.num_embeddings) is not int or type(embedding.embedding_dim) is not int
            or base.shape != (embedding.num_embeddings, embedding.embedding_dim)):
        return None, f"inconsistent embedding dimensions for adapter {adapter}", [name]
    indices = module.token_indices[adapter]
    if (type(indices) not in (list, tuple)
            or not all(type(i) is int and 0 <= i < base.shape[0] for i in indices)
            or len(set(indices)) != len(indices) or delta.shape != (len(indices), base.shape[1])):
        return None, f"row indices unavailable or inconsistent with the embedding and delta for adapter {adapter}", [name]
    if row >= base.shape[0]:
        return False, f"outside the embedding for adapter {adapter}", [name]
    if row not in indices:
        return False, f"missing from adapter {adapter}", [name]
    if not delta.requires_grad:
        return False, f"adapter {adapter} row parameter is frozen", [name]
    return True, f"trainable through adapter {adapter}", [name]


def _factor_scale(module, adapter):
    value = module.scaling[adapter]
    return value if type(value) in (float, int) and 0 < value <= 1e15 else None


def _factor_groups(model, parameters):
    """Identify dense factors once. Read their host scaling at each gradient boundary."""
    import weakref

    from ..capture_phases import _from_signal_handler

    found, owners = {}, {}
    for path, module in model.named_modules():
        if not _loaded_type(module, "peft.tuners.lora.layer", "Linear"):
            continue
        try:
            for adapter in _active_names(module):
                ok, _, names = _linear_target(module, path, parameters, adapter)
                if ok is not True:
                    continue
                for name, side in zip(names, ("a", "b"), strict=True):
                    found[name] = dict(adapter=adapter, role=path.rsplit(".", 1)[-1], factor=side, scale=None)
                    owners[name] = (weakref.ref(module), weakref.ref(parameters[name]), adapter, side)
        except Exception as error:
            if _from_signal_handler(error):
                raise
            continue

    def bind(names):
        selected = {name: owners[name] for name in names}

        def read():
            scales = {}
            for name, (ref, original, adapter, side) in selected.items():
                try:
                    layer = ref()
                    param = original()
                    if (layer is None or param is None or not param.requires_grad or layer.disable_adapters
                            or layer.merged_adapters or adapter not in _active_names(layer)):
                        continue
                    factors = layer.lora_A if side == "a" else layer.lora_B
                    if factors[adapter].weight is param:
                        scales[name] = _factor_scale(layer, adapter)
                except Exception as error:
                    if _from_signal_handler(error):
                        raise
                    continue
            return scales

        return read

    return found, bind
