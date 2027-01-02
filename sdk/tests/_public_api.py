"""Discover the SDK's public Python interfaces without executing the package."""

import ast
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple


class Definition(NamedTuple):
    category: str
    file: Path
    symbol: str
    line: int


FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


def _sources(root):
    @lru_cache(None)
    def read(file):
        return ast.parse((root / file).read_text(encoding="utf-8"), filename=str(file))
    return read


def _scope(node):
    """Include conditional definitions, never locals in another scope."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            yield child
        if not isinstance(child, (*FUNCTION, ast.ClassDef, ast.expr)):
            yield from _scope(child)


def _targets(node):
    if isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            yield from _targets(item)
    elif isinstance(node, ast.Name):
        yield node.id


def _definitions(node):
    for item in _scope(node):
        if isinstance(item, (*FUNCTION, ast.ClassDef)):
            yield item.name, item
        elif isinstance(item, (ast.Assign, ast.AnnAssign)):
            for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                for name in _targets(target):
                    yield name, item


def _internal(item):
    return isinstance(item, ast.ImportFrom) and (
        item.level or (item.module or "").split(".")[0] == "tensorquill"
    )


def _imports(file, node):
    for item in _scope(node):
        if _internal(item):
            if item.level:
                path = file.parents[item.level - 1].joinpath(*(item.module or "").split("."))
            else:
                path = Path(*item.module.split(".")[1:])
            path = path.with_suffix(".py") if path.name else Path("__init__.py")
            for part in item.names:
                if part.name == "*":
                    raise ValueError(f"{file} cannot discover star import")
                yield part.asname or part.name, (path, part.name)


def _resolve(read, name, file=Path("__init__.py"), seen=()):
    if (file, name) in seen:
        raise ValueError(f"{file} circular re-export {name}")
    tree = read(file)
    if name in (definitions := dict(_definitions(tree))):
        return file, definitions[name]
    imports = dict(_imports(file, tree))
    if name not in imports:
        raise ValueError(f"{file} missing definition of {name}")
    return _resolve(read, imports[name][1], imports[name][0], (*seen, (file, name)))


def _strings(expr, bindings):
    """Bounded expansion for the session's fixed lists of attribute names."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return {expr.value}
    if isinstance(expr, ast.Name) and expr.id in bindings:
        return _strings(bindings[expr.id], {k: v for k, v in bindings.items() if k != expr.id})
    if isinstance(expr, (ast.Tuple, ast.List)):
        return set().union(*(_strings(x, bindings) for x in expr.elts))
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left, right = _strings(expr.left, bindings), _strings(expr.right, bindings)
        if isinstance(expr.left, ast.Constant) and isinstance(expr.right, ast.Constant):
            return {expr.left.value + expr.right.value}
        return left | right
    if isinstance(expr, ast.IfExp):
        return _strings(expr.body, bindings) | _strings(expr.orelse, bindings)
    raise ValueError(f"cannot resolve setattr or slots at {expr.lineno}: {ast.unparse(expr)}")


def _body(node, receiver):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            continue
        if isinstance(child, FUNCTION) and any(a.arg == receiver for a in child.args.args):
            continue
        yield child
        yield from _body(child, receiver)


def _stores(method, receiver, module):
    aliases = {receiver}

    def namespace(expr):
        return any(ast.unparse(expr) in (name + ".__dict__", f"vars({name})") for name in aliases)

    bindings = {name: item.value for name, item in _definitions(module) if isinstance(item, ast.Assign)}
    for item in _body(method, receiver):
        if isinstance(item, (ast.Assign, ast.AnnAssign)):
            for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                if isinstance(target, ast.Name):
                    bindings[target.id] = item.value
                    if isinstance(item.value, ast.Name) and item.value.id in aliases:
                        aliases.add(target.id)
                    elif target.id != receiver:
                        aliases.discard(target.id)
        if isinstance(item, ast.For):
            expr = item.iter
            if isinstance(expr, ast.Call) and ast.unparse(expr.func) == "zip":
                bindings.update(zip(_targets(item.target), expr.args))
            elif isinstance(item.target, ast.Name):
                bindings[item.target.id] = expr
        if isinstance(item, ast.Subscript) and isinstance(item.ctx, ast.Store):
            if namespace(item.value):
                for name in _strings(item.slice, bindings):
                    yield name, item
        if isinstance(item, ast.Attribute) and isinstance(item.ctx, ast.Store):
            if isinstance(item.value, ast.Name) and item.value.id in aliases:
                yield item.attr, item
        if not isinstance(item, ast.Call):
            continue
        if isinstance(item.func, ast.Attribute) and item.func.attr == "update":
            if namespace(item.func.value):
                if item.args or any(kw.arg is None for kw in item.keywords):
                    raise ValueError(f"dynamic session namespace at {item.lineno}")
                for kw in item.keywords:
                    yield kw.arg, item
        if ast.unparse(item.func) in ("setattr", "object.__setattr__"):
            obj, key, _ = item.args
            if isinstance(obj, ast.Name) and obj.id in aliases:
                for name in _strings(key, bindings):
                    yield name, item


def _members(read, file, cls):
    if cls.keywords or cls.decorator_list:
        raise ValueError(f"unreviewed class construction for {cls.name}")
    for stmt in _scope(cls):
        if not isinstance(stmt, (*FUNCTION, ast.ClassDef)) and any(
            isinstance(n, ast.Name) and n.id in ("locals", "exec", "vars") for n in ast.walk(stmt)
        ):
            raise ValueError(f"dynamic class namespace on {cls.name}")
    for base in cls.bases:
        if not isinstance(base, ast.Name):
            raise ValueError(f"unknown base {ast.unparse(base)}")
        yield from _members(read, *_resolve(read, base.id, file))
    for name, item in _definitions(cls):
        if name in ("__getattr__", "__getattribute__", "__setattr__"):
            raise ValueError(f"dynamic session surface {name}")
        if name == "__slots__":
            for slot in _strings(item.value, {}):
                yield slot, "attribute", file, item
        if isinstance(item, FUNCTION):
            kind = "property" if any(ast.unparse(d) == "property" for d in item.decorator_list) else "method"
            yield name, kind, file, item
            args = item.args.posonlyargs + item.args.args
            if args:
                for attr, write in _stores(item, args[0].arg, read(file)):
                    yield attr, "attribute", file, write
        else:
            yield name, "attribute", file, item


def session_api(package, read=None):
    read = read or _sources(package)
    file, factory = _resolve(read, "init")
    built = [item for item in ast.walk(factory) if isinstance(item, ast.Assign)
             and isinstance(item.value, ast.Call) and ast.unparse(item.value.func) == "Session"]
    if len(built) != 1 or not isinstance(built[0].targets[0], ast.Name):
        raise ValueError("cannot discover session construction in init")
    result = built[0].targets[0].id
    if any(ast.unparse(item.value) != result for item in _scope(factory) if isinstance(item, ast.Return)):
        raise ValueError("unreviewed return path in init")
    surfaces = []
    for cls in ("Session", "DisabledSession"):
        surface = {}
        origin, definition = _resolve(read, cls)
        for name, item in _stores(read(origin), cls, read(origin)):
            raise ValueError(f"unreviewed class mutation {cls}.{name} at {origin}:{item.lineno}")
        for name, kind, path, item in _members(read, origin, definition):
            if not name.startswith("_") or name in ("__enter__", "__exit__"):
                surface.setdefault("s." + name, Definition(kind, path, cls + "." + name, item.lineno))
        for name in ("s.__enter__", "s.__exit__"):
            if name not in surface or surface.pop(name).category != "method":
                raise ValueError(f"{cls} lacks {name}")
        surfaces.append(surface)
    active, disabled = surfaces
    for name, item in _stores(factory, result, read(file)):
        if not name.startswith("_"):
            active.setdefault("s." + name, Definition("attribute", file, "init." + name, item.lineno))
    if active.keys() != disabled.keys():
        raise ValueError(f"Session and DisabledSession differ: {sorted(active.keys() ^ disabled.keys())}")
    return active


def _parameters(function):
    args = function.args
    if args.vararg or args.kwarg:
        raise ValueError(f"unreviewed variadic parameters on {function.name}")
    return args.posonlyargs + args.args + args.kwonlyargs


def options(package, read=None):
    read = read or _sources(package)
    result = {}
    registry = Path("router_registry.py")
    roots = {"tq." + name: _resolve(read, name) for name in _declared(read(Path("__init__.py")))}
    roots["tq.data.dataset_info"] = _resolve(read, "dataset_info", Path("data.py"))
    roots.update({"rr." + name: (registry, node) for name, node in _definitions(read(registry))
                  if not name.startswith("_")})
    for owner, (file, node) in roots.items():
        name = owner.split(".")[-1]
        if owner == "tq.Session":
            node = dict(_definitions(node))["__init__"]
        if not isinstance(node, FUNCTION):
            continue
        if name == "init" and list(_stores(read(file), name, read(file))):
            raise ValueError("unreviewed init signature overlay")
        if name == "init" and [ast.unparse(d) for d in node.decorator_list] != [
            "torch.compiler.disable", "_manifest.at_the_caller"
        ]:
            raise ValueError("unreviewed init signature wrapper")
        if name in ("init", "Session", "scan", "dataset_info", "checkpoint_manifest", "load_manifest") or file == registry:
            _parameters(node)
        args = node.args
        for arg in args.posonlyargs + args.args + args.kwonlyargs:
            key = owner + "." + arg.arg
            if (owner == "tq.init" or arg.arg.endswith("_readers") or key == "tq.data.dataset_info.session"
                    or (file == registry or owner == "tq.scan") and arg in args.kwonlyargs):
                kind = "init option" if name == "init" else "reader option"
                if owner == "tq.scan" and not arg.arg.endswith("_readers"):
                    kind = "scan option"
                result[key] = Definition(kind, file, node.name + "." + arg.arg, arg.lineno)
    for name in ("Router", "Entry", "Layout"):
        file, cls = _resolve(read, name, Path("__init__.py") if name == "Router" else registry)
        for field, item in _definitions(cls):
            if isinstance(item, ast.AnnAssign) and not field.startswith("_"):
                key = name + "." + field
                result[("tq." if name == "Router" else "rr.") + key] = Definition(
                    "reader field", file, key, item.lineno)
    return result


def _declared(tree):
    """Require literal inventories and ordinary module bindings, excluding function locals."""
    exports = []
    for item in _scope(tree):
        if isinstance(item, (*FUNCTION, ast.ClassDef)):
            continue
        for child in ast.walk(item):
            if isinstance(child, ast.Name) and child.id in ("globals", "locals", "exec"):
                raise ValueError(f"dynamic module namespace at {child.lineno}")
            if isinstance(child, ast.Name) and child.id == "_LAZY" and not isinstance(child.ctx, ast.Store):
                raise ValueError(f"dynamic _LAZY at {child.lineno}")
    for item in _scope(tree):
        if any(isinstance(n, ast.Name) and n.id == "__all__" for n in ast.walk(item)):
            if not isinstance(item, ast.Assign) or ast.unparse(item.targets[0]) != "__all__" or exports:
                raise ValueError("dynamic __all__")
            exports = ast.literal_eval(item.value)
            if not isinstance(exports, (list, tuple)) or len(set(exports)) != len(exports):
                raise ValueError("invalid or duplicate __all__")
    return exports


def _reader_options(node, key, path):
    if isinstance(node, ast.ClassDef):
        node = dict(_definitions(node)).get("__init__")
    if isinstance(node, FUNCTION):
        for arg in _parameters(node):
            if arg.arg not in ("self", "model"):
                yield key + "." + arg.arg, Definition("reader option", path, key + "." + arg.arg, arg.lineno)


def _surface(read, file, prefix):
    tree = read(file)
    defs = dict(_definitions(tree))
    if "__getattr__" in defs:
        raise ValueError(f"dynamic exports in {file}")
    names = set(_declared(tree))
    for name, node in defs.items():
        if name.startswith("_"):
            continue
        if (isinstance(node, (*FUNCTION, ast.ClassDef)) or prefix == "rr"
                or isinstance(node.value, (ast.Name, ast.Attribute, ast.Lambda))):
            names.add(name)
    for item in _scope(tree):
        if _internal(item):
            for alias in item.names:
                name = alias.asname or alias.name
                if not name.startswith("_") and (prefix == "rr" or file.stem == "__init__" or alias.asname):
                    names.add(name)
    for name in sorted(names):
        path, node = _resolve(read, name, file)
        key = prefix + "." + name
        kind = "integration" if prefix.split(".")[0] == "i" else "reader"
        yield key, Definition(kind, path, getattr(node, "name", name), node.lineno)
        if kind == "reader" and prefix != "rr":
            yield from _reader_options(node, key, path)


def interfaces(package, read=None):
    read = read or _sources(package)
    result = dict(_surface(read, Path("router_registry.py"), "rr"))
    for folder, short in (("readers", "r"), ("integrations", "i")):
        for path in sorted((package / folder).rglob("*.py")):
            parts = path.relative_to(package / folder).with_suffix("").parts
            if parts[-1] == "__init__":
                parts = parts[:-1]
            if not any(x.startswith("_") for x in parts):
                result.update(_surface(read, path.relative_to(package), ".".join((short, *parts))))
    file = Path("readers/optimizer.py")
    for name, method in _definitions(_resolve(read, "OptimizerReplay", file)[1]):
        if not name.startswith("_") and isinstance(method, FUNCTION):
            result[f"r.optimizer.OptimizerReplay.{name}"] = Definition("method", file, method.name, method.lineno)
    file = Path("readers/huggingface.py")
    for name, method in _definitions(_resolve(read, "MixtralRouterReader", file)[1]):
        if not name.startswith("_") and isinstance(method, FUNCTION):
            result[f"r.huggingface.MixtralRouterReader.{name}"] = Definition("method", file, method.name, method.lineno)
    for module in ("probe", "capture_updates"):
        file = Path(module + ".py")
        for name, node in _definitions(read(file)):
            if isinstance(node, ast.ClassDef) and not name.startswith("_") and (
                name.endswith("Reader") or any(ast.unparse(b).endswith("Reader") for b in node.bases)
            ):
                key = f"tq.{module}.{name}"
                result[key] = Definition("reader", file, name, node.lineno)
                result.update(_reader_options(node, key, file))
    file, cls = _resolve(read, "TensorReader")
    for name, method in _definitions(cls):
        if not name.startswith("_") and isinstance(method, FUNCTION):
            result[f"tq.TensorReader.{name}"] = Definition("method", file, name, method.lineno)
    file, cls = _resolve(read, "UpdateRounding")
    for name, method in _definitions(cls):
        if not name.startswith("_") and isinstance(method, FUNCTION):
            result[f"tq.UpdateRounding.{name}"] = Definition("method", file, method.name, method.lineno)
    for module, symbol in (("data", "dataset_info"), ("reply_endings", "reply_endings_for"),
                           ("resume_config", "build_config"), ("manifest", "sanitize_text"),
                           ("manifest", "sanitize_url"), ("measurements", "read_measurements"),
                           ("evaluation", "score"), ("evaluation", "envelope"), ("evaluation", "read_evaluations"),
                           ("capture_inputs", "TrainingInputs"), ("evidence_inputs", "InputEvidence"),
                           ("evidence_inputs", "read_training_inputs"),
                           ("evidence_integrity", "integrity"),
                           ("capture_optimizer", "OptimizerInputs"), ("evidence_optimizer", "OptimizerEvidence"),
                           ("evidence_optimizer", "read_optimizer_inputs"),
                           ("capture_routing", "RouterInputs"), ("evidence_routing", "RouterEvidence"),
                           ("evidence_routing", "read_router_inputs"),
                           ("capture_phases", "PhaseRecorder"), ("evidence_phases", "read_phases"),
                           ("evidence_phases", "PhaseEvidence"),
                           ("offline", "FileOrigin"), ("offline", "Occurrence"), ("offline", "RankWindow"),
                           ("offline", "export_summary"), ("offline", "rank_report"), ("offline", "read_summary"),
                           ("offline", "scope_summary"),
                           ("capture_probes", "ProbeInputs"), ("evidence_probes", "ProbeObservation"),
                           ("evidence_probes", "ProbeOmission"),
                           ("evidence_probes", "ProbeEvidence"), ("evidence_probes", "read_probe_inputs"),
                           ("capture_continuity", "CheckpointRecorder"),
                           ("evidence_continuity", "CheckpointEvent"), ("evidence_continuity", "Continuity"),
                           ("evidence_continuity", "Restoration"), ("evidence_continuity", "read_continuity"),
                           ("offline_devices", "export_devices"), ("offline_devices", "read_devices"),
                           ("offline_devices", "scope_devices"),
                           ("offline_research", "export_research"), ("offline_research", "read_research"),
                           ("offline_research", "scope_research"),
                           ("offline_traces", "export_traces"), ("offline_traces", "read_traces"),
                           ("offline_traces", "scope_traces"),
                           ("offline_operations", "export_operations"), ("offline_operations", "read_operations"),
                           ("offline_operations", "scope_operations"),
                           ("trigger", "DeliveryHistory"), ("trigger", "Trigger"),
                           ("evidence_host", "read_host"),
                           ("capture_host", "HostMonitor"), ("capture_host", "HostSubscription"),
                           ("capture_host", "HostTicks"), ("capture_host", "ProcessTicks"),
                           ("capture_host", "Filesystem"), ("capture_host", "DeviceTicks"),
                           ("capture_host", "LinuxHostSource")):
        file, node = _resolve(read, symbol, Path(module + ".py"))
        key = f"tq.{module}.{symbol}"
        result[key] = Definition("helper", file, symbol, node.lineno)
        if isinstance(node, ast.ClassDef):
            for name, method in _definitions(node):
                if not name.startswith("_") and isinstance(method, FUNCTION):
                    result[f"{key}.{name}"] = Definition("method", file, name, method.lineno)
    return result


def exports(package, read=None):
    read = read or _sources(package)
    file = Path("__init__.py")
    root = read(file)
    declarations = set(_declared(root))
    definitions = dict(_definitions(root))
    if sum(name == "_LAZY" for name, _ in _definitions(root)) != 1:
        raise ValueError("dynamic _LAZY assignment")
    literal = definitions["_LAZY"].value
    lazy = ast.literal_eval(literal)
    if len(lazy) != len(literal.keys):
        raise ValueError("duplicate _LAZY binding")
    typing, eager = {}, set()
    for item in root.body:
        if isinstance(item, ast.If) and ast.unparse(item.test) == "_TYPE_CHECKING":
            for name, (path, symbol) in _imports(file, item):
                if name in typing or name != symbol:
                    raise ValueError(f"ambiguous typing binding {name}")
                typing[name] = "." + ".".join(path.with_suffix("").parts)
        elif isinstance(item, (ast.Import, ast.ImportFrom)):
            eager.update(part.asname or part.name for part in item.names)
        elif isinstance(item, (ast.Expr, *FUNCTION, ast.ClassDef, ast.Assign, ast.AnnAssign)):
            eager.update(name for name, _ in _definitions(ast.Module(body=[item], type_ignores=[])))
        else:
            raise ValueError(f"unsupported package binding at {item.lineno}")
    if typing != lazy:
        raise ValueError(f"typing imports differ from _LAZY: {typing.items() ^ lazy.items()}")
    eager = {key for key in eager if not key.startswith("_") and key != "TORCH_EXTRA"}
    if eager & lazy.keys() or declarations != eager | lazy.keys():
        raise ValueError(f"__all__ differs from package bindings: "
                         f"{(declarations ^ (eager | lazy.keys())) | (eager & lazy.keys())}")
    getter = definitions["__getattr__"]
    statements = getter.body[1:] if ast.get_docstring(getter) else getter.body
    if (len(statements) != 3 or not isinstance(branch := statements[0], ast.If)
            or ast.unparse(branch.test) != "name in _LAZY"
            or ast.unparse(branch.body) != "value = getattr(_import(_LAZY[name], name), name)"
            or len(branch.orelse) != 1 or not isinstance(other := branch.orelse[0], ast.If)
            or ast.unparse(other.test) != "name in _SUBMODULES"
            or len(other.orelse) != 1 or not isinstance(other.orelse[0], ast.Raise)
            or ast.unparse(statements[1:]) != "globals()[name] = value\nreturn value"):
        raise ValueError("unsupported __getattr__ export path")
    result = {}
    for name in sorted(declarations):
        path, node = _resolve(read, name)
        result["tq." + name] = Definition("export", path, getattr(node, "name", name), node.lineno)
    return result


def inventory(package):
    """Map qualified access paths to source definitions, without consulting the manual."""
    read = _sources(package)
    return (exports(package, read) | session_api(package, read)
            | options(package, read) | interfaces(package, read))
