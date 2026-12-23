"""An example may use anything from its own framework. From the SDK it uses only names the README documents."""

import ast
from collections import ChainMap
import re

import pytest

from _public_api import FUNCTION, _definitions, _resolve, _scope, _sources, inventory
from test_framework_names import PACKAGE, SDK, _LOOKUPS, _literal

# Listed by name because several older check scripts read SDK internals.
EXAMPLES = ("trl_sft_lora", "axolotl_sft_lora", "llamafactory_sft", "fp8_check", "zero_manual_check")

SHORT = {"tensorquill.router_registry": "rr", "tensorquill.readers": "r", "tensorquill.integrations": "i",
         "tensorquill": "tq"}

PLANTED = {
    "from tensorquill.capture import _select_layers as choose": [(1, "tq.capture._select_layers")],
    "from tensorquill.distributed import unwrap_local as local": [(1, "tq.distributed.unwrap_local")],
    "from tensorquill.integrations import _progress as progress": [(1, "i._progress")],
    "import tensorquill.capture_options as options": [(1, "tq.capture_options")],
    "import tensorquill as quill\nquill.capture._select_layers(model, None)": [(2, "tq.capture._select_layers")],
    "from tensorquill import data as d\nd.batch_token_stats(batch)": [(2, "tq.data.batch_token_stats")],
    "from tensorquill import init as start\nwith start(model) as session:\n    session._closed": [(3, "s._closed")],
    "import tensorquill as quill\nsession = quill.init(model, undocumented=True)\nsession._closed": [
        (2, "tq.init.undocumented"), (3, "s._closed")],
    "import tensorquill as quill\ncapture = quill.capture\ncapture._select_layers(model, None)": [
        (2, "tq.capture"), (3, "tq.capture._select_layers")],
    "from tensorquill import init\nsession = init(model) if capture else None\ngetattr(session, '_closed')": [
        (3, "s._closed")],
    "from tensorquill import init\ndef train(session):\n    session._closed\nwith init(model) as session:\n"
    "    train(session)": [(3, "s._closed")],
    "from tensorquill.integrations.huggingface import TensorQuillCallback as Watch\nwatch = Watch()\n"
    "watch.session._closed": [(3, "i.huggingface.TensorQuillCallback.session._closed")],
    "from tensorquill.integrations.huggingface import TensorQuillCallback as Watch\n"
    "Watch(record_folder=True, every=1, undocumented=True)": [(2, "i.huggingface.TensorQuillCallback.undocumented")],
    "from tensorquill import init as start\ndef train(ctx):\n    ctx._closed\nwith start(model) as session:\n"
    "    train(session)": [(3, "s._closed")],
    "from tensorquill import tap_sampler as tap\nh = tap(sampler)\nh.pop_indices()\nh._fifo": [
        (4, "tq.tap_sampler._fifo")],
    "import tensorquill as quill\ndef train(loader, handle, ctx):\n    handle._fifo\n    ctx._closed\n"
    "with quill.init(model) as session:\n    train(loader, quill.tap_sampler(sampler), ctx=session)": [
        (3, "tq.tap_sampler._fifo"), (4, "s._closed")],
    "from tensorquill import init as begin\ns = begin(model)\ns.close(_seconds=0)\ns.close(_exception=error)": [
        (3, "s.close._seconds"), (4, "s.close._exception")],
    "from tensorquill import init as begin\nfrom tensorquill.integrations.huggingface import TensorQuillCallback\n"
    "begin(model, **{'undocumented': True})\nTensorQuillCallback(**{'every': 1, 'undocumented': True})": [
        (3, "tq.init.undocumented"), (4, "i.huggingface.TensorQuillCallback.undocumented")],
    "from tensorquill import __getattr__ as find": [(1, "tq.__getattr__")],
    "from tensorquill.integrations.huggingface import TensorQuillCallback\ndef build():\n"
    "    callback = TensorQuillCallback(run_id='example')\n    return trainer, callback\n"
    "trainer, watching = build()\nwatching._close()": [(6, "i.huggingface.TensorQuillCallback._close")],
    "import tensorquill as quill\ndef start(model):\n    return quill.init(model)\n"
    "live = start(model)\nlive._closed": [(5, "s._closed")],
    "from tensorquill import init\ndef train(ctx):\n    live = ctx\n    live._closed\nwith init(model) as session:\n"
    "    train(session)": [(4, "s._closed")],
    "from tensorquill import init\nclass Loop:\n    def __init__(self, ctx):\n        self.ctx = ctx\n"
    "    def run(self):\n        self.ctx._closed\nwith init(model) as session:\n    Loop(session).run()": [
        (6, "s._closed")],
    "from tensorquill.integrations.accelerator import watch_accelerator as watch\n"
    "handle = watch(session, accelerator=accelerator)\nhandle._accelerator": [
        (3, "i.accelerator.watch_accelerator._accelerator")],
    "import tensorquill as quill\nsession = quill.init(model)\nbatches = session.watch_loader(loader)\n"
    "batches._session": [(4, "s.watch_loader._session")],
    "from tensorquill import init\nlive = init(model)\nmarker = live.before_clip(params)\nmarker._session\n"
    "timed = live.time_data(loader)\ntimed._iterable\nwith live.not_a_step() as dry:\n    dry._begin()": [
        (4, "s.before_clip._session"), (6, "s.time_data._iterable"), (8, "s.not_a_step._begin")],
    "from tensorquill.integrations.huggingface import TensorQuillCallback as Watch\nclass Recipe(Watch):\n"
    "    def on_train_end(self, args, state, control, **kwargs):\n        self._close()\n"
    "recipe = Recipe(run_id='example')\nrecipe._trainer": [
        (4, "i.huggingface.TensorQuillCallback._close"), (6, "i.huggingface.TensorQuillCallback._trainer")],
    "from tensorquill import init\nclass Loop:\n    def run(self, ctx):\n        ctx._closed\n"
    "    def stop(self, ctx):\n        ctx._stopped\nwith init(model) as session:\n    Loop().run(session)\n"
    "    loop = Loop()\n    loop.stop(ctx=session)": [(4, "s._closed"), (6, "s._stopped")],
    "from tensorquill.integrations.huggingface import TensorQuillCallback as Watch\nwatch = Watch()\n"
    "watch.init_kwargs['undocumented'] = True": [(3, "i.huggingface.TensorQuillCallback.init_kwargs")],
    "from tensorquill.integrations.torchtitan import build_trainer as build\n"
    "build(config, run_id='example', record_folder=True, undocumented=True)": [
        (2, "i.torchtitan.build_trainer.undocumented")],
    "from tensorquill import init\nclass Loop:\n    @staticmethod\n    def run(ctx, trainer):\n        ctx._closed\n"
    "        trainer._signature_columns\nwith init(model) as session:\n    Loop.run(session, trainer)": [
        (5, "s._closed")],
    "from tensorquill import init\nclass Loop:\n    def __init__(self, model):\n        self.session = init(model)\n"
    "loop = Loop(model)\nloop.session._closed": [(6, "s._closed")],
    "from tensorquill.integrations.huggingface import TensorQuillCallback as Watch\nclass Recipe(Watch):\n"
    "    def _close(self):\n        pass": [(3, "i.huggingface.TensorQuillCallback._close")],
    "from contextlib import contextmanager\nfrom tensorquill import init\n@contextmanager\ndef capture(model):\n"
    "    with init(model) as session:\n        yield session\nwith capture(model) as live:\n    live._closed": [
        (8, "s._closed")],
}

DOCUMENTED = """
from contextlib import contextmanager
import tensorquill as quill
from llamafactory.train.tuner import run_exp
from tensorquill import init as start, router_registry as rr, tap_sampler as tap
from tensorquill.capture_updates import UpdateReader as Reader
from tensorquill.integrations.accelerator import watch_accelerator
from tensorquill.integrations.huggingface import TensorQuillCallback as Watch
from tensorquill.integrations.torchtitan import build_trainer
from trl import SFTTrainer

def train(ctx, handle):
    ctx.data(handle.pop_indices())
    live = ctx
    live.log({"loss": 1.0})
def columns(ctx):  # given the trainer, not train's session
    live = ctx
    return ctx._signature_columns, live._signature_columns
def build():
    callback = Watch(**{"run_id": "third"})
    return trainer, callback
def begin():
    return quill.init(model, **{"every": 1})
@contextmanager
def capture(model):
    with start(model) as session:
        yield session
class Loop:
    def __init__(self, ctx, trainer):
        self.ctx = ctx
        self.trainer = trainer
    def run(self):
        self.ctx.log({"loss": 1.0})
        return self.trainer._signature_columns
    def show(self, ctx):
        ctx.log({"loss": 1.0})
class Columns(SFTTrainer):  # the framework's class, given its trainer and not the session of Loop.show
    def show(self, ctx):
        return self._signature_columns, ctx._signature_columns
class Recipe(Watch):  # an option, an attribute and actions of its own beside the callback's public names
    def __init__(self, trainer, **options):
        super().__init__(**options)
        self.trainer = trainer
    def on_train_end(self, args, state, control, **kwargs):
        self.session.log({"columns": len(self.trainer._signature_columns)})
        self.close()
    def on_predict(self, args, state, control, metrics, **kwargs):
        self._report(metrics)
    def _report(self, metrics):
        print(metrics)
    def close(self):
        super().close()

run_exp(args, callbacks=[Watch(run_id="example", record_folder=True, every=1)])
with start(model, every=1, routers=rr.register(entry, entries=rr.ENTRIES)) as session:
    session.log({"loss": 1.0})
    train(session, tap(sampler))
columns(trainer)
quill.build_evidence(path)
watch = Watch(run_id="second")
watch.session.phase("eval")
watch.close()
trainer, watching = build()
watching.close()
opened = begin()
Loop(opened, trainer).run()
loop = Loop(opened, trainer)
loop.show(opened)
loop.ctx.log({"columns": len(loop.trainer._signature_columns)})
with capture(model) as held:
    held.log({"loss": 1.0})
Columns(model=model).show(trainer)
loader = opened.watch_loader(batches)
loader.batch_sampler
timed = opened.time_data(batches)
timed.batch_sampler
marker = opened.before_clip(params)
marker.record(norm)
dry = opened.not_a_step()
dry.end()
watched = watch_accelerator(opened, accelerator=accelerator)
watched.close()
opened.close()
Recipe(trainer=trainer, run_id="fourth").close()
titan = build_trainer(config, run_id="fifth", record_folder=True)  # returns the framework's own trainer
titan.engine._forward_backward_cuda_graph_enabled
print(quill.__file__, trainer._signature_columns)
"""


@pytest.fixture(scope="module")
def api():
    return inventory(PACKAGE)


def _named(node):
    """The targets a statement names, each with its value."""
    if isinstance(node, ast.Assign):
        return [(target, node.value) for target in node.targets]
    if isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
        return [(node.target, node.value)]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [(item.optional_vars, item.context_expr) for item in node.items]
    return []


def _pairs(target, value):
    """A target with its value. The parts of a tuple or list go by place, as in `build()[1]`."""
    if not target or not value:
        return []
    count = max(len(getattr(node, "elts", ())) for node in (target, value))
    if not count:
        return [(target, value)]
    parts = [getattr(node, "elts", None) or [ast.Subscript(node, ast.Constant(i), ast.Load()) for i in range(count)]
             for node in (target, value)]
    return [pair for part in zip(*parts) for pair in _pairs(*part)]


def _keywords(call):
    """The keywords a call gives by name, those of a literal `**{...}` included."""
    for option in call.keywords:
        if option.arg:
            yield option.arg, option.value
        elif isinstance(option.value, ast.Dict):
            for key, value in zip(option.value.keys, option.value.values):
                if name := _literal(key, {}):
                    yield name, value


# What these return is the SDK's own object. What build_trainer returns is the framework's trainer.
HANDLES = {"tap_sampler", "watch_accelerator", "watch_loader", "before_clip", "time_data", "not_a_step", "loader_pass"}


def _path(node, bound):
    """The SDK path an expression stands for, else None. An instance has its class's path, what one of `HANDLES`
    returns has the function's, a session is `s`. A path bound to None is a name the example added to a subclass."""
    if path := bound.get(ast.unparse(node)):
        return path
    name = None
    if isinstance(node, ast.IfExp):
        return _path(node.body, bound) or _path(node.orelse, bound)
    if isinstance(node, ast.Attribute):
        path, name = _path(node.value, bound), node.attr
    elif isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in _LOOKUPS and len(node.args) > 1:
        path, name = _path(node.args[0], bound), _literal(node.args[1], {})
    elif isinstance(node, ast.Call):
        called = _path(node.func, bound) or ""
        if called == "tensorquill.init":
            return "s"
        last = called.split(".")[-1]
        return called if last in HANDLES or last[:1].isupper() else None
    full = f"{path}.{name}"
    return bound.get(full, full) if path and name else None


def _short(path):
    for module, short in SHORT.items():
        if path == module or path.startswith(module + "."):
            return short + path[len(module):]
    return path


def _kept(known):
    """What an integration's class keeps on `self`, such as `init_kwargs`. Of these the README documents `session`."""
    _, cls = _resolve(_sources(PACKAGE), known.symbol, known.file)
    return _names(cls) - {name for name, _ in _definitions(cls)} - {"session"}


def _documented(name, api):
    """A documented name, a module that holds one, or a public attribute of what a documented name gives, except what
    an integration keeps for itself."""
    # Python's own names are fine, such as tensorquill.__file__. __dict__ and __getattr__ give access to any name.
    name = known = re.sub(r"\.__(?!dict__|getattr)\w+__.*", "", name)
    while known and known not in api:
        known = known.rpartition(".")[0]
    if known:
        rest = name[len(known):]
        kept = _kept(api[known]) if rest and api[known].category == "integration" else ()
        return "._" not in rest and rest[1:].split(".")[0] not in kept
    return any(key.startswith(name + ".") for key in api)


def _options(called, api):
    """The keywords a call may use when they reach `tensorquill.init`, directly or through an integration whose
    constructor or function, such as build_trainer, passes on what it does not name. None for any other call."""
    options = {key.removeprefix("tq.init.") for key in api if key.startswith("tq.init.")}
    if called == "tq.init":
        return options
    if called in api and api[called].category == "integration":
        _, made = _resolve(_sources(PACKAGE), api[called].symbol, api[called].file)
        init = made if isinstance(made, FUNCTION) else dict(_definitions(made)).get("__init__")
        # A function's `**init_kwargs` go to init. The `**kwargs` of load_accelerator_state go to Accelerate.
        if init and init.args.kwarg and (init is not made or init.args.kwarg.arg == "init_kwargs"):
            return options | {arg.arg for arg in init.args.args + init.args.kwonlyargs}
    return None


def _names(cls):
    """The names a class defines or sets on `self`."""
    return {name for name, _ in _definitions(cls)} | {
        node.attr for node in ast.walk(cls) if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Store) and ast.unparse(node.value) == "self"}


def _runs(call, made):
    """Which function of the file a call runs: `train`, `Loop` for the class's `__init__`, or `Loop.run` for a method.
    `made` has the class of each object the file makes."""
    if not isinstance(call.func, ast.Attribute):
        return ast.unparse(call.func)
    held = call.func.value
    return f"{made.get(ast.unparse(held.func if isinstance(held, ast.Call) else held))}.{call.func.attr}"


def undocumented(source, api):
    """The line and name of each SDK name in `source` missing from `api`, in the README's short form. A name or
    attribute that is given something of the SDK stands for it in the whole file. A parameter stands for what a call
    in the file hands it, as does a name given that parameter, in its own function only. The call stands for what
    the function returns. A class that extends one of the SDK's stands for it, except in the names it adds."""
    nodes = sorted((node for node in ast.walk(ast.parse(source)) if hasattr(node, "lineno")), key=lambda n: n.lineno)
    bound, used, found = {}, set(), set()
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not getattr(node, "level", 0):
            for part in node.names:
                path = part.name if isinstance(node, ast.Import) else f"{node.module}.{part.name}"
                if path.split(".")[0] == "tensorquill":
                    used.add((part.lineno, path))
                    whole = part.asname or isinstance(node, ast.ImportFrom)
                    bound[part.asname or part.name.split(".")[0]] = path if whole else "tensorquill"
    classes = [node for node in nodes if isinstance(node, ast.ClassDef)]
    methods = {item: cls.name for cls in classes for item in cls.body if isinstance(item, FUNCTION)}
    helpers = {node.name: node for node in nodes if isinstance(node, FUNCTION) and node not in methods}
    helpers |= {f"{name}.{item.name}".removesuffix(".__init__"): item for item, name in methods.items()}
    made = {cls.name: cls.name for cls in classes}
    made |= {ast.unparse(part): made[name] for node in nodes for pair in _named(node) for part, held in _pairs(*pair)
             if isinstance(held, ast.Call) and (name := ast.unparse(held.func)) in made}
    calls = {}
    for within, names in [(nodes, made), *((ast.walk(cls), made | {"self": cls.name}) for cls in classes)]:
        calls |= {node: helper for node in within if isinstance(node, ast.Call)
                  and (helper := helpers.get(_runs(node, names)))}
    inside = {call: ChainMap({}, bound) for call in calls}
    owners = {item: cls.name for cls in classes for item in ast.walk(cls) if isinstance(item, ast.Attribute)}
    reads = [(bound, nodes), *((inside[call], [*ast.walk(helper)]) for call, helper in calls.items())]
    for cls in classes:
        if path := next(filter(None, (_path(base, bound) for base in cls.bases)), None):
            known = api.get(_short(path))  # what its class has, such as `session`, stays the SDK's when set here
            theirs = _names(_resolve(_sources(PACKAGE), known.symbol, known.file)[1]) if known else set()
            used.update((item.lineno, f"{path}.{name}") for name, item in _definitions(cls)
                        if name in theirs and name.startswith("_"))
            bound |= {cls.name: path} | {f"{path}.{name}": None for name in _names(cls) - theirs}
            reads.append((ChainMap({"self": path, "super()": path}, bound), [*ast.walk(cls)]))
    for names, within in reads * 3:  # a function may stand below its call, or hand on what it was given
        for node in within:
            given = [(target, value, names, names) for target, value in _named(node)]
            if helper := calls.get(node):
                own = inside[node]
                params = [arg.arg for arg in helper.args.posonlyargs + helper.args.args]
                if helper in methods and not any(ast.unparse(d) == "staticmethod" for d in helper.decorator_list):
                    params = params[1:]
                handed = [*zip(params, node.args), *_keywords(node)]
                given += [(ast.Name(name), value, names, own) for name, value in handed]
                for item in _scope(helper):
                    if isinstance(item, ast.Return):
                        given.append((node, item.value, own, names))
                    elif isinstance(item, ast.Expr) and isinstance(item.value, ast.Yield):
                        given.append((node, item.value.value, own, names))
            for target, value, read, write in given:
                for part, held in _pairs(target, value):
                    if path := _path(held, read):
                        (bound if isinstance(part, ast.Attribute) else write)[ast.unparse(part)] = path
                        if part in owners and ast.unparse(part.value) == "self":
                            for instance, cls in made.items():
                                if cls == owners[part]:
                                    bound[f"{instance}.{part.attr}"] = path
    inner = {node.value for node in nodes if isinstance(node, ast.Attribute)}
    for names, within in reads:
        for node in within:
            if isinstance(node, (ast.Attribute, ast.Call)) and node not in inner and (path := _path(node, names)):
                used.add((node.lineno, path))
            if isinstance(node, ast.Call):
                called = _short(_path(node.func, names) or "").removesuffix(".__init__")
                options, helper = _options(called, api), calls.get(node)
                own = {arg.arg for arg in helper.args.args + helper.args.kwonlyargs} if helper else set()
                found.update((value.lineno, f"{called}.{name}") for name, value in _keywords(node) if called
                             and name not in own and (name.startswith("_") or options and name not in options))
    found.update((line, _short(path)) for line, path in used if not _documented(_short(path), api))
    return sorted(found)


def test_an_alias_does_not_hide_an_undocumented_name(api):
    assert {source: undocumented(source, api) for source in PLANTED} == PLANTED


def test_documented_names_and_framework_imports_are_allowed(api):
    assert undocumented(DOCUMENTED, api) == []


def test_the_listed_examples_use_only_documented_names(api):
    paths = (SDK / "examples" / f"{name}.py" for name in EXAMPLES)
    found = {path.name: undocumented(path.read_text(encoding="utf-8"), api) for path in paths}
    assert "trl_sft_lora.py" in found and not any(found.values()), found
