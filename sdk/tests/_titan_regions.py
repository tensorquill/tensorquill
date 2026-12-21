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
                    if fn.__module__.startswith("tensorquill."):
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
        self.events.append((self.phase, name, "entry"))
        if code in self.sources:
            self.objects.append(generated)
            self.entries[id(generated)] = (name, [k for k in generated.co_names if is_compiled_fn_name(k)])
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
                self.events.append((self.phase, self.sources[original], "dispatch"))
        else:
            name, keys = self.entries[id(code)]
            if any(FUNCTIONS[name].__wrapped__.__globals__.get(k) is fn for k in keys):
                self.events.append((self.phase, name, "call"))

    def returned(self, code, offset, value):
        if id(code) in self.entries:
            self.events.append((self.phase, self.entries[id(code)][0], "return"))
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
    for phase, name, event in run["events"]:
        assert phase not in ("setup", "load"), (phase, name, event)


def check_regions(run, blocks):
    check_hooks(run, blocks)
    options = {"max_pointwise_cat_inputs": 0, "max_complex_pointwise_cat_inputs": 0}
    assert run["bindings"] == {"loss": {}, "fused_binary_activation": {"recompile_limit": 16, "options": options},
                               "rope": {"options": {**options, "triton.autotune_pointwise": False}}}
    assert not run["breaks"] and not run["skips"]
    assert not [r for r in run["compiler"] if r[1] == "fallback"]
    events = Counter(run["events"])
    for name in FUNCTIONS:
        assert sum(n for (phase, region, kind), n in events.items() if region == name and kind == "entry") > 0, name
        assert all(not counts[name] for phase, counts in run["caches"] if phase in ("setup", "load", "ready"))
        assert run["caches"][-1][1][name] == sum(
            n for (_, region, kind), n in events.items() if region == name and kind == "entry")
    for phase, name, kind in events:
        if kind == "entry":
            assert not phase.startswith("probe")
        elif phase.startswith("probe"):
            assert kind == "dispatch" and name != "loss"
        else:
            assert events[phase, name, "call"] == events[phase, name, "return"] == events[phase, name, "dispatch"]
    for n in run["steps"]:
        for name in FUNCTIONS:
            phase = "backward" if name == "loss" else "train"
            assert events[f"{phase}:{n}", name, "return"] == (16 if name == "loss" else 2 * blocks), (n, name)
            expected = 8 if name == "loss" else blocks
            assert events[f"eval:{n}", name, "return"] == (expected if n in run["validation"] else 0), (n, name)
