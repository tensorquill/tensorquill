"""Observe the installed fullgraph functions in an isolated Python 3.12 worker."""

import inspect
import logging
import types
import sys
from collections import Counter

import torch
from torchtitan.components.loss import cross_entropy_loss
from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.common.rope import ComplexRoPE


FUNCTIONS = {"loss": cross_entropy_loss, "rope": ComplexRoPE.forward,
             "fused_binary_activation": BinaryActivationFn.__call__}


class CompilerLog(logging.Handler):
    def __init__(self, trace):
        super().__init__()
        self.trace = trace
        self.records = []

    def emit(self, record):
        message = record.getMessage()
        if record.name.endswith((".__recompiles", ".__graph_breaks", ".__cudagraphs")):
            self.records.append((self.trace.phase, record.name, message.split("User stack trace:")[0].strip()))
        elif "recompile_limit" in message or "WON'T CONVERT" in message:
            self.records.append((self.trace.phase, "fallback", message))


class Trace:
    def __init__(self):
        self.sources = {inspect.unwrap(f).__code__: name for name, f in FUNCTIONS.items()}
        self.phase = "setup"
        self.events = []
        self.hooks = []
        self.layers = {}
        self.entries = {}
        self.frame = None
        self.objects = []
        self.caches = []
        self.bindings = {}
        self.compiler = CompilerLog(self)
        for logger in ("torch._dynamo", "torch._inductor"):
            logging.getLogger(logger).addHandler(self.compiler)
        self.tool = sys.monitoring.PROFILER_ID
        monitor = sys.monitoring
        monitor.use_tool_id(self.tool, "regional dispatch")
        monitor.register_callback(self.tool, monitor.events.CALL, self.call)
        monitor.register_callback(self.tool, monitor.events.PY_RETURN, self.returned)
        monitor.set_local_events(self.tool, cross_entropy_loss.__code__, monitor.events.CALL)
        for fn in (torch.nn.Module.register_forward_hook, torch.nn.Module.register_forward_pre_hook,
                   torch.utils.hooks.RemovableHandle.remove):
            monitor.set_local_events(self.tool, fn.__code__, monitor.events.PY_RETURN)
        from torchtitan.distributed.local_compile import local_compile

        def watch_binder(code):
            if code.co_name == "bind_local_compile":
                monitor.set_local_events(self.tool, code, monitor.events.CALL)
            for value in code.co_consts:
                if isinstance(value, types.CodeType):
                    watch_binder(value)

        watch_binder(local_compile.__code__)
        torch._dynamo.convert_frame.register_bytecode_hook(self.admit)
        self.boundary("setup")

    def snapshot(self):
        items = []
        for name, layer in self.layers.items():
            for kind, hooks in (("pre", layer._forward_pre_hooks), ("post", layer._forward_hooks)):
                for key, fn in hooks.items():
                    if getattr(fn, "__module__", "").startswith("tensorquill."):
                        items.append((name, kind, key, id(fn)))
        if not self.hooks or self.hooks[-1][1] != items:
            self.hooks.append((self.phase, items))

    def boundary(self, phase):
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list

        self.phase = phase
        self.snapshot()
        counts = {}
        for code, name in self.sources.items():
            cached = _debug_get_cache_entry_list(code)
            for entry in cached:
                assert self.entries[id(entry.code)][0] == name
            counts[name] = len(cached)
        self.caches.append((phase, counts))

    def admit(self, code, generated):
        from torch._dynamo.bytecode_transformation import is_compiled_fn_name

        name = self.sources.get(code, code.co_filename.rsplit("/", 1)[-1] + ":" + code.co_qualname)
        index = len(self.objects) if code in self.sources else None
        self.events.append((self.phase, name, "entry", index))
        if code in self.sources:
            self.objects.append(generated)
            keys = [k for k in generated.co_names if is_compiled_fn_name(k)]
            self.entries[id(generated)] = (name, keys, index)
            sys.monitoring.set_local_events(self.tool, generated,
                                            sys.monitoring.events.CALL | sys.monitoring.events.PY_RETURN)

    def call(self, code, offset, fn, arg):
        if code.co_name == "bind_local_compile":
            if fn is torch.compile and getattr(arg, "__code__", None) in self.sources:
                name = self.sources[arg.__code__]
                assert name not in self.bindings and self.phase == "setup"
                self.bindings[name] = sys._getframe(1).f_locals["compile_kwargs"].copy()
        elif code is cross_entropy_loss.__code__:
            original = getattr(inspect.unwrap(fn), "__code__", None)
            if original in self.sources:
                self.snapshot()
                values = sys._getframe(1).f_locals
                inputs = (*values["args"], *values["kwargs"].values())
                shapes = tuple((tuple(t.shape), str(t.dtype)) for t in inputs if isinstance(t, torch.Tensor))
                self.events.append((self.phase, self.sources[original], "dispatch", (torch.is_grad_enabled(), shapes)))
        else:
            name, keys, index = self.entries[id(code)]
            if any(FUNCTIONS[name].__wrapped__.__globals__.get(k) is fn for k in keys):
                assert self.frame is None
                self.frame = sys._getframe(1)
                self.events.append((self.phase, name, "call", index))

    def returned(self, code, offset, value):
        if id(code) in self.entries:
            assert self.frame is sys._getframe(1)
            self.frame = None
            name, _, index = self.entries[id(code)]
            self.events.append((self.phase, name, "return", index))
        elif self.layers:
            self.snapshot()

    def report(self):
        counters = torch._dynamo.utils.counters
        return {"events": self.events, "hooks": self.hooks, "bindings": self.bindings, "caches": self.caches,
                "compiler": self.compiler.records, "breaks": dict(counters["graph_break"]),
                "skips": counters["inductor"]["cudagraph_skips"]}


def check_hooks(run, blocks):
    changes = run["hooks"]
    assert changes[0] == ("setup", [])
    if run["arm"] in ("off", "repeat", "fault_off"):
        assert len(changes) == 1
        return
    kinds = ["post"] if run["arm"] not in ("plain_probe", "probe") else ["post", "pre", "post"]
    expected = Counter((f"layers.{i}", kind) for i in range(blocks) for kind in kinds)
    assert all(phase == "load" for phase, _ in changes[1:]), changes
    assert len(changes) == 1 + sum(expected.values())
    assert Counter((name, kind) for name, kind, _, _ in changes[-1][1]) == expected
    for (_, before), (_, after) in zip(changes, changes[1:]):
        assert len(after) == len(before) + 1 and set(before) < set(after)
    for phase, name, event, _ in run["events"]:
        assert phase not in ("setup", "load"), (phase, name, event)


def check_regions(run, blocks):
    check_hooks(run, blocks)
    options = {"max_pointwise_cat_inputs": 0, "max_complex_pointwise_cat_inputs": 0}
    assert run["bindings"] == {"loss": {}, "fused_binary_activation": {"recompile_limit": 16, "options": options},
                               "rope": {"options": {**options, "triton.autotune_pointwise": False}}}
    assert not run["breaks"] and not run["skips"]
    assert not [r for r in run["compiler"] if r[1] == "fallback"]
    admitted = {name: set() for name in FUNCTIONS}
    executed = Counter()
    eager = Counter()
    pending = active = None
    for phase, name, kind, detail in run["events"]:
        probe = phase.startswith("probe:")
        if kind == "entry":
            assert not probe
            if name in FUNCTIONS:
                assert pending == (phase, name) and detail not in admitted[name]
                admitted[name].add(detail)
        elif kind == "dispatch":
            grad, shapes = detail
            assert shapes and pending is None and active is None, (phase, name, "unmatched dispatch")
            if probe:
                assert not grad and name != "loss"
                eager[phase, name] += 1
            else:
                pending = phase, name
        elif kind == "call":
            assert pending == (phase, name) and detail in admitted[name] and active is None
            active = phase, name, detail
        else:
            assert kind == "return" and active == (phase, name, detail), (phase, name, "wrong return")
            executed[phase, name] += 1
            pending = active = None
    assert pending is None and active is None, "missing compiled call or return"
    for name in FUNCTIONS:
        assert admitted[name], name
        assert all(not counts[name] for phase, counts in run["caches"] if phase in ("setup", "load", "ready"))
        assert run["caches"][-1][1][name] == len(admitted[name])
    for n in run["steps"]:
        for group in (0, 1):
            assert executed[f"backward:{n}:{group}", "loss"] == 8, (n, group, "loss")
            for name in ("rope", "fused_binary_activation"):
                assert executed[f"train:{n}:{group}", name] == blocks, (n, group, name)
        for name in FUNCTIONS:
            expected = 8 if name == "loss" else blocks
            assert executed[f"eval:{n}", name] == (expected if n in run["validation"] else 0), (n, name)
    assert eager == Counter({(f"probe:{n}", name): blocks
                             for n in run["diagnostics"] for name in ("rope", "fused_binary_activation")})
