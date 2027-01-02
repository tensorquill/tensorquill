"""Exact-class automatic routers. Only a matched entry may name a router.

Resolve each path against the unwrapped model before registering hooks. Choose the
first layout matching any configured layer, then refuse each misfit by name.
Register returns an independent selection. There is no mutable global registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from .capture_names import RecordedNames as _RecordedNames, settled as _display_label
from .readers import _reader_error
from .readers._routers import Entry, Layout, INDICES, LOGITS, LINEAR, _Absent, _int, _defaults, _shipped, _module_routers, _MODULE_FAMILIES


def qualified(cls: type) -> str:
    """A class's module and qualified name, the only thing the registry matches a class on."""
    return f"{getattr(cls, '__module__', '')}.{getattr(cls, '__qualname__', getattr(cls, '__name__', ''))}"


def _original_class(cls: type) -> type:
    """For an FSDP2-sharded module (`torch.distributed.fsdp.fully_shard`, which replaces
    `module.__class__` with a dynamically generated `(FSDPModule, orig_cls)` class named
    `FSDP<OrigName>`), return `orig_cls`. For every other class — including user subclasses —
    return `cls` unchanged."""
    bases = getattr(cls, "__bases__", ())
    if (
        len(bases) == 2
        and getattr(bases[0], "__name__", "") == "FSDPModule"
        and getattr(bases[0], "__module__", "").startswith("torch.distributed.fsdp")
        and getattr(cls, "__name__", "") == f"FSDP{getattr(bases[1], '__name__', '')}"
    ):
        return bases[1]
    return cls


def _fsdp1_inner_attr(module: Any) -> str | None:
    """Attribute name holding the wrapped module for a PyTorch FSDP1 wrapper (or activation
    checkpoint wrapper inside one); None for every other module."""
    mod_name = getattr(type(module), "__module__", "")
    cls_name = getattr(type(module), "__name__", "")
    if mod_name.startswith("torch.distributed.fsdp") and cls_name == "FullyShardedDataParallel":
        return "_fsdp_wrapped_module"
    if mod_name.startswith("torch.distributed.algorithms._checkpoint"):
        return "_checkpoint_wrapped_module"
    return None


def _unwrap_fsdp1(module: Any) -> tuple[Any, str]:
    """Peel PyTorch FSDP1 wrapper container(s) off `module`, returning `(inner, path_prefix)`
    where `path_prefix` is the dot-terminated prefix matching `module.named_modules()`."""
    cur = module
    parts: list[str] = []
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        attr = _fsdp1_inner_attr(cur)
        if attr is None:
            break
        nxt = getattr(cur, attr, None)
        if nxt is None or nxt is cur:
            break
        parts.append(attr)
        cur = nxt
    prefix = ".".join(parts) + "." if parts else ""
    return cur, prefix


def _resolve_module_path(root: Any, root_prefix: str, rel_path: str) -> tuple[str, Any | None, Any | None]:
    """Walk `rel_path` from `root`, stepping transparently through any intermediate FSDP1
    layer wrappers (`_fsdp_wrapped_module`) so the returned name is an exact key of the
    outer model's `named_modules()`. Returns `(full_name, module, owner)`."""
    cur = root
    parts = [root_prefix[:-1]] if root_prefix else []
    owner: Any = None
    for seg in rel_path.split("."):
        cur, inner_prefix = _unwrap_fsdp1(cur)
        if inner_prefix:
            parts.append(inner_prefix[:-1])
        submodules = getattr(cur, "_modules", None)
        nxt = submodules.get(seg) if isinstance(submodules, Mapping) else None
        if nxt is None:
            return root_prefix + rel_path, None, None
        owner = cur
        parts.append(seg)
        cur = nxt
    cur, tail_prefix = _unwrap_fsdp1(cur)
    if tail_prefix:
        parts.append(tail_prefix[:-1])
    return ".".join(parts), cur, owner


@dataclass
class Resolution:
    """What `resolve` found: the model's class, the entry and layout matched (None when none), each
    router to count with `(n_experts, top_k, form)`, and each one refused with why (a reason with no
    fix: the capture adds how to count it by hand). A class not in the registry, or an entry whose
    routers cannot even be named, is refused under the class's qualified name."""

    model_class: str
    entry: Entry | None = None
    layout: Layout | None = None
    n_experts: int | None = None
    top_k: int | None = None
    routers: dict[str, tuple[int, int, str]] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)
    missing: set[str] = field(default_factory=set)
    _selectors: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _slots: tuple[tuple[int, int], ...] = field(default=(), init=False, repr=False, compare=False)
    _matches: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)
    _families: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)


def _name(value: Any) -> bool:
    return type(value) is str and bool(value.strip()) and value.isprintable()


def _path(value: Any) -> bool:
    return _name(value) and all(part and "{" not in part and "}" not in part for part in value.split("."))


def _checked_layout(layout: Layout) -> Layout:
    if type(layout) is not Layout and not _shipped(layout):
        raise ValueError("expected a registry layout")
    if (not _name(layout.path) or not _path(layout.path.replace("{i}", "0"))
            or not _path(layout.router) or not _name(layout.checked)
            or not _name(layout.form) or layout.form not in (INDICES, LOGITS)):
        raise ValueError("invalid router layout, path, class, checked text or form")
    if layout.owner is not None and (layout.form != LOGITS or not _path(layout.owner)):
        raise ValueError("only a logits gate may name its owner")
    for position in (layout.indices, layout.logits):
        if position is not None and (layout.form != INDICES or type(position) is not int or position < 0):
            raise ValueError("only an indices layout takes nonnegative integer output positions")
    if layout.indices is not None and layout.indices == layout.logits:
        raise ValueError("indices and logits need distinct output positions")
    if _shipped(layout) and (layout.indices is not None or layout.logits is not None):
        return Layout(layout.path, layout.router, layout.form, layout.checked, layout.owner,
                      layout.indices, layout.logits)
    return layout


def _snapshot(entries) -> tuple[Entry, ...]:
    if not isinstance(entries, (tuple, list)):
        raise ValueError("router_readers must be a list or tuple of registry entries")
    owners = {}
    families = set()
    result = []
    for entry in entries:
        if type(entry) is not Entry or not _name(entry.family):
            raise ValueError("router_readers requires entries with a nonblank printable family")
        if (not isinstance(entry.heads, Mapping) or not entry.heads or not callable(entry.layers)
                or not _name(entry.layers_from) or not _name(entry.n_experts) or not _name(entry.top_k)
                or (entry.source is not None and not _name(entry.source))
                or not _name(entry.scoring) or entry.scoring not in ("softmax", "sigmoid")
                or not isinstance(entry.layouts, (tuple, list)) or not entry.layouts):
            raise ValueError(f"invalid router entry for {_display_label(entry.family)}")
        heads = dict(entry.heads)
        for head, prefix in heads.items():
            if not _path(head) or "." not in head or type(prefix) is not str or (prefix and (
                    not _name(prefix) or not prefix.endswith(".") or not _path(prefix[:-1]))):
                raise ValueError(f"invalid class or decoder prefix for {_display_label(entry.family)}")
            if head in owners:
                raise ValueError(f"router class {_display_label(head)} registered by both {_display_label(owners[head])} and {_display_label(entry.family)}")
            owners[head] = entry.family
        if entry.family in families:
            raise ValueError(f"duplicate router reader {_display_label(entry.family)}")
        families.add(entry.family)
        layouts = tuple(_checked_layout(layout) for layout in entry.layouts)
        result.append(replace(entry, heads=MappingProxyType(heads), layouts=layouts))
    return tuple(result)


ENTRIES = _snapshot(_defaults())
REGISTRY = MappingProxyType({head: entry for entry in ENTRIES for head in entry.heads})


def register(entry: Entry, *, entries: Sequence[Entry] | None = None) -> tuple[Entry, ...]:
    """Return the defaults (or the supplied entries) plus entry for use as router_readers."""
    base = ENTRIES if entries is None else entries
    if not isinstance(base, (list, tuple)):
        raise ValueError("entries must be a list or tuple of registry entries")
    return _snapshot((*base, entry))


def lookup(cls: type, *, router_readers: Sequence[Entry] | None = None) -> Entry | None:
    """Match an exact qualified class after unwrapping the dynamic FSDP2 class."""
    name = qualified(_original_class(cls))
    if router_readers is None:
        return REGISTRY.get(name)
    return next((e for e in _snapshot(router_readers) if name in e.heads), None)


def is_registered(model: Any, *, router_readers: Sequence[Entry] | None = None) -> bool:
    """Whether the model has a registered class after unwrapping FSDP."""
    inner, _ = _unwrap_fsdp1(model)
    return lookup(type(inner), router_readers=router_readers) is not None


def _looked_for(entry: Entry, prefix: str, first: int, shown: Callable[[str], str]) -> str:
    return " or ".join(
        f"a {_display_label(layout.router).rsplit('.', 1)[-1]} at {shown(prefix + layout.path.format(i=first))}"
        for layout in entry.layouts
    )


def _rows(module: Any) -> int | None:
    weight = getattr(module, "weight", None)
    shape = getattr(weight, "shape", None)
    if shape is not None and len(shape) == 2:
        return shape[0] if type(shape[0]) is int else None
    if getattr(module, "_is_fsdp_managed_module", False) is True or getattr(weight, "_fsdp_flattened", False) is True:
        for attr in ("out_features", "num_experts"):
            val = getattr(module, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return int(val)
    return None


def _reason(error: Exception) -> str:
    text = _display_label(str(error))[:200] if isinstance(error, _Absent) else _reader_error(error)
    return " ".join(text.split()).replace("; ", ", ").encode("utf-8", "replace").decode()


def _source(entry: Entry) -> str:
    return "its configuration" if entry.source == "config" else f"its {_display_label(entry.source)}" if entry.source else "the model"


def _problem(name: str, module: Any, owner: Any, layout: Layout, entry: Entry, n_experts: int, top_k: int) -> str | None:
    """Why one router of the chosen layout does not fit the model in hand; None when it does."""
    source = _display_label(entry.source or "model")
    if _shipped(layout) and (problem := layout._version_problem()):
        return problem
    if module is None:
        return (f"there is no module {name}, where {_source(entry)} ({_display_label(entry.layers_from)}) puts a "
                f"{_display_label(layout.router).rsplit('.', 1)[-1]}")
    mod_cls = qualified(_original_class(type(module)))
    if mod_cls != layout.router:
        return f"{name} is a {_display_label(mod_cls)}, not the {_display_label(layout.router)} the entry reads"
    owner_cls = qualified(_original_class(type(owner))) if owner is not None else ""
    if layout.owner is not None and owner_cls != layout.owner:
        return f"{name} is held by a {_display_label(owner_cls)}, not the {_display_label(layout.owner)} whose routing the entry read"
    rows = _rows(module)
    if rows != n_experts:
        return f"the weight of {name} has {rows} rows, not the {n_experts} experts of {source}.{_display_label(entry.n_experts)}"
    held = getattr(module if layout.owner is None else owner, "top_k", None)
    if held is not None and type(held) is not int:
        return f"the top_k {name} is routed with is not an integer"
    if held is not None and held != top_k:
        return f"the top_k {name} is routed with is {held}, not {source}.{_display_label(entry.top_k)}={top_k}"
    return None


def resolve(model: Any, *, router_readers: Sequence[Entry] | None = None) -> Resolution:
    """The routers `routers="auto"` counts in `model`, and those it refuses, from the registry and the
    model's configuration. Reads class names, module paths, configuration attributes and weight
    shapes; calls nothing in the model and changes nothing."""
    return _resolve(model, router_readers, _display_label)


def _refusals_shown(model: Any, shown: Callable[[str], str], *,
                   router_readers: Sequence[Entry] | None = None) -> dict[str, str]:
    """`resolve(model).refused` with each module a reason names given as `shown` gives it (the name the capture
    records it under)."""
    return _resolve(model, router_readers, shown).refused


def _resolve(model: Any, router_readers: Sequence[Entry] | None, shown: Callable[[str], str]) -> Resolution:
    inner, root_prefix = _unwrap_fsdp1(model)
    cls = qualified(_original_class(type(inner)))
    found = Resolution(model_class=cls)
    entries = ENTRIES if router_readers is None else _snapshot(router_readers)
    found._families = tuple(_display_label(e.family) for e in entries)
    entry = REGISTRY.get(cls) if entries is ENTRIES else next((e for e in entries if cls in e.heads), None)
    if router_readers is None:
        found._families += _MODULE_FAMILIES
        if entry is None and _module_routers(model, found, lambda cls: qualified(_original_class(cls))):
            return found
    if entry is None:
        found.refused[cls] = (
            f"routers=\"auto\" found no router: the model's class {_display_label(cls)} is not in TensorQuill's router registry, "
            f"which matches a class exactly by its module and name and has entries for "
            f"{', '.join(_display_label(e.family) for e in entries) or 'no classes'}"
        )
        return found
    found.entry = entry
    matched = f"routers=\"auto\" matched {_display_label(cls)} ({_display_label(entry.family)})"
    prefix = entry.heads[cls]
    subject = "the model's configuration" if entry.source == "config" else _display_label(entry.source or "the model")
    try:
        config = inner if entry.source is None else getattr(inner, entry.source, None)
        if config is None:
            raise _Absent(f"the model has no {_display_label(entry.source)}")
        layers = entry.layers(config)
        if (not isinstance(layers, list) or any(type(i) is not int or i < 0 for i in layers)
                or len(set(layers)) != len(layers)):
            raise _Absent("expected a list of distinct nonnegative layer numbers")
    except Exception as error:
        found.refused[cls] = f"{matched} but cannot name its routers: {_reason(error)} (read for {_display_label(entry.layers_from)})"
        return found
    if not layers:
        found.refused[cls] = f"{matched} but {_source(entry)} puts a router in no layer ({_display_label(entry.layers_from)})"
        return found
    modules = dict(model.named_modules())

    def fits(lay: Layout, i: int) -> bool:
        _, mod, _ = _resolve_module_path(inner, root_prefix, prefix + lay.path.format(i=i))
        return mod is not None and qualified(_original_class(type(mod))) == lay.router

    layout = next((lay for lay in entry.layouts if any(fits(lay, i) for i in layers)), None)
    if layout is None:
        looked = _looked_for(entry, prefix, layers[0], shown)
        for i in layers:
            name, mod, _ = _resolve_module_path(inner, root_prefix, prefix + entry.layouts[0].path.format(i=i))
            found.refused[name] = f"{matched} and found no router where the entry puts one: it looked for {looked}"
            if mod is None or name not in modules:
                found.missing.add(name)
        return found
    if len(layers) > 1 and "{i}" not in layout.path:
        found.refused[cls] = f"{matched} but several layers name the same router"
        return found
    found.layout = layout
    resolved_paths = [
        _resolve_module_path(inner, root_prefix, prefix + layout.path.format(i=i))
        for i in layers
    ]
    try:
        n_experts = _int(config, entry.n_experts, 1, subject)
        top_k = _int(config, entry.top_k, 1, subject)
        if top_k > n_experts:
            raise _Absent(f"{subject} has {_display_label(entry.top_k)}={top_k} above {_display_label(entry.n_experts)}={n_experts}")
    except Exception as error:
        absent = _reason(error)
        for name, _, _ in resolved_paths:
            found.refused[name] = f"{matched} but {absent}"
        return found
    found.n_experts, found.top_k = n_experts, top_k
    for name, mod, owner in resolved_paths:
        try:
            why = _problem(shown(name), mod, owner, layout, entry, n_experts, top_k)
        except Exception as error:
            why = _reason(error)
        if why is None and name not in modules:
            why = f"{shown(name)} is not a distinct named module"
        if why is None:
            found.routers[name] = (n_experts, top_k, layout.form)
        else:
            found.refused[name] = f"{matched} but {why}"
            if mod is None or name not in modules:
                found.missing.add(name)
    if layout.router != LINEAR:
        for name, module in modules.items():
            if (
                name not in found.routers
                and name not in found.refused
                and qualified(_original_class(type(module))) == layout.router
            ):
                found.refused[name] = (
                    f"{matched} but {shown(name)} is in a layer {_source(entry)} gives no router ({_display_label(entry.layers_from)})"
                )
    return found


def chosen_line(found: Resolution) -> str:
    """Describe the selection using distinct, cleaned router names."""
    return _chosen_line(found, _RecordedNames(found.routers).recorded)


def _chosen_line(found: Resolution, shown: Callable[[str], str]) -> str:
    if found._matches:
        choices = ", ".join(
            f"{shown(name) or '<root>'} ({form}, n_experts={n}, top_k={k})"
            for name, (n, k, form) in found.routers.items()
        )
        return (f'routers="auto": {_display_label(found.model_class)} matched {", ".join(found._matches)} modules. '
                f'Counting {len(found.routers)} router(s): {choices or "none"}')
    entry, layout = found.entry, found.layout
    assert entry is not None and layout is not None
    path = shown(layout.path) if layout.path in found.routers else _display_label(layout.path)
    source = _display_label(entry.source or "model")
    router = _display_label(layout.router).rsplit(".", 1)[-1]
    return (
        f"routers=\"auto\": {_display_label(found.model_class)} matched the registry entry for {_display_label(entry.family)} "
        f"({layout.form} form, a {router} at {path}, {_display_label(layout.checked)}). "
        f"Counting {len(found.routers)} router(s) with n_experts={found.n_experts} ({source}.{_display_label(entry.n_experts)}) "
        f"and top_k={found.top_k} ({source}.{_display_label(entry.top_k)}): {', '.join(map(shown, found.routers)) or 'none'}"
    )
