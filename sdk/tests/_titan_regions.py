"""Observe the installed fullgraph functions in an isolated Python 3.12 worker."""

import inspect
import sys
from collections import Counter

import torch
from torchtitan.components.loss import cross_entropy_loss
from torchtitan.models.common.activation import BinaryActivationFn
from torchtitan.models.common.rope import ComplexRoPE


FUNCTIONS = {"loss": cross_entropy_loss, "rope": ComplexRoPE.forward,
             "fused_binary_activation": BinaryActivationFn.__call__}


class Trace:
    def __init__(self):
        self.sources = {inspect.unwrap(f).__code__: name for name, f in FUNCTIONS.items()}
        self.phase = "setup"
        self.events = []
        self.hooks = []
        self.layers = {}
        self.entries = {}
        self.objects = []
        self.tool = sys.monitoring.PROFILER_ID
        monitor = sys.monitoring
        monitor.use_tool_id(self.tool, "regional dispatch")
        monitor.register_callback(self.tool, monitor.events.CALL, self.call)
        monitor.register_callback(self.tool, monitor.events.PY_RETURN, self.returned)
        monitor.set_local_events(self.tool, cross_entropy_loss.__code__, monitor.events.CALL)
        for fn in (torch.nn.Module.register_forward_hook, torch.nn.Module.register_forward_pre_hook,
                   torch.utils.hooks.RemovableHandle.remove):
            monitor.set_local_events(self.tool, fn.__code__, monitor.events.PY_RETURN)
        torch._dynamo.convert_frame.register_bytecode_hook(self.admit)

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
        self.phase = phase
        self.snapshot()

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
        if code is cross_entropy_loss.__code__:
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
        return {"events": self.events, "hooks": self.hooks}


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
