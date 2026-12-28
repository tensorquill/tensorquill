"""Recognize prepared linear layers without importing the optional library."""

import sys
from functools import partial
from threading import Lock
from types import ModuleType


def _prepared_linear_type():
    """A prepared linear layer calls a child on its weight. Only the layer returns the activation."""
    api = sys.modules.get("torchao.quantization.qat")
    if type(api) is ModuleType:
        return vars(api).get("FakeQuantizedLinear")
    return None


_dispatch_lock = Lock()
_dispatch = None


def _prepared_linear_hook(hook):
    """Inline the hook in a traced forward. If the quantizer itself breaks the graph, run the
    standalone hook eagerly so a new output width cannot recompile it. Only the dispatcher,
    shared by all layers, goes into the compiler registry. Each module keeps its own hook."""
    global _dispatch
    with _dispatch_lock:
        if _dispatch is None:
            import torch

            def call(fn, module, args, output):
                return fn(module, args, output)

            eager = torch.compiler.disable(call)
            torch.compiler.substitute_in_graph(eager)(call)
            _dispatch = eager
    return partial(_dispatch, hook)
