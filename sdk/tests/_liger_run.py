"""Does the pinned Liger-Kernel run its kernels in a plain training loop of Hugging Face's Llama, and does the capture
leave that training as it was? Run by hand from sdk/, where the versions in `PINS` are installed, each time into a new
folder:

    PYTHONPATH=src python -B tests/_liger_run.py --cpu --out liger-cpu
    PYTHONPATH=src python -B tests/_liger_run.py --out liger-gpu

The first needs no GPU and runs no kernel: Liger's forward without labels, what its patch binds and that it stays in its
process, and what TRL does with the fused loss. The second does the same and then, on a CUDA device, takes the layer
kernels and the fused loss each by itself, eager and compiled: what was launched and what the device ran, the same with
one original put back, which must be refused, and the training without the capture, again without it, and with it, each
in a new process.

Nothing is skipped. It exits with 2 and names what is missing, or with 1 when a check refuses, and report.json has the
evidence and the reasons. `test_liger_kernel.py` holds the checks without these packages. Both cases at once, adapters,
sharding and other models are not looked at."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import traceback
import warnings
from collections import Counter
from contextlib import contextmanager, nullcontext
from importlib import metadata
from pathlib import Path

import torch

import tensorquill as tq

PINS = {"torch": "2.15.0+cu130", "liger-kernel": "0.8.5", "transformers": "5.27.0", "triton": "3.9.0", "trl": "1.19.0"}
FUSED = "fused_linear_cross_entropy"
PATHS = ("rope", "rms_norm", "swiglu", FUSED)
CASES = {"layers": {"rope": 2, "rms_norm": 5, "swiglu": 2}, "fused": {FUSED: 1}}  # applications in one forward
VOCAB, WIDTH = 4096, 256
CHUNKS = 16  # the fused loss takes the 256 tokens of a batch 16 at a time
KERNELS = {"_triton_rope": "rope", "_rms_norm_forward_kernel": "rms_norm", "_rms_norm_backward_kernel": "rms_norm",
           "_swiglu_forward_kernel": "swiglu", "_swiglu_backward_kernel": "swiglu",
           "liger_cross_entropy_kernel": FUSED, "element_mul_kernel": FUSED}
LAUNCHED = {  # by each phase. RoPE has one kernel for both; `element_mul_kernel` is for a loss whose gradient is not 1
    "forward": ("_triton_rope", "_rms_norm_forward_kernel", "_swiglu_forward_kernel", "liger_cross_entropy_kernel"),
    "backward": ("_triton_rope", "_rms_norm_backward_kernel", "_swiglu_backward_kernel")}
REASONS = {"rope": "torch.compiler.disable", FUSED: "Tensor.item"}  # what stops Dynamo there, in its own words
ARGUMENTS = {"rope": "q", "rms_norm": "X", "swiglu": "a", FUSED: "_input"}  # the tensor whose shape is looked at
SHAPES = {"rope": (2, 4, 128, 64), "rms_norm": (2, 128, 256), "swiglu": (2, 128, 512), FUSED: (256, 256)}
INSIDE = {"rms_norm": (256, 256), "swiglu": (256, 512)}  # the same in a compiled graph: one row for each token
POINTERS = {"_rms_norm_forward_kernel": ("rms_norm", "X_ptr"), "_swiglu_forward_kernel": ("swiglu", "a_ptr"),
            "liger_cross_entropy_kernel": (FUSED, "X_ptr")}  # the logits of a chunk, which are not the loss's input
SOURCES = {"rope": ("liger_kernel", "transformers", "rope.py"),  # the file in which Dynamo stops
           FUSED: ("liger_kernel", "ops", "fused_linear_cross_entropy.py")}
BLOCKS = ["model.layers.0", "model.layers.1"]
WATCHED = [*BLOCKS, "lm_head"]
MEASURED = ("positions", "norm", "mean", "log_z", "gap")  # what the probe measures of a head that was called
PHASES = ("forward", "backward", "optimizer")
MARK = "liger:"


def _version(name):
    return str(torch.__version__) if name == "torch" else metadata.version(name)


def preflight(version=_version, load=importlib.import_module, cuda=True):
    """What is missing here or has another version, one line each. Without `cuda` any build of that PyTorch will do."""
    problems = []
    if sys.version_info[:2] != (3, 12):
        problems.append(f"Python 3.12 is needed, and this is {sys.version.split()[0]}")
    if cuda and not torch.cuda.is_available():
        problems.append("a CUDA device is needed, and PyTorch finds none")
    for name, pin in PINS.items():
        try:
            found = version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name} {pin} is needed, and {name} is not installed")
            continue
        if not cuda:
            found, pin = found.split("+")[0], pin.split("+")[0]
        if found != pin:
            problems.append(f"{name} {pin} is needed, and this is {found}")
        if name != "torch":
            module = name.replace("-", "_")
            try:
                load(module)
            except ImportError as error:
                problems.append(f"{name}: {module} cannot be imported: {error}")
    return problems


# What is accepted. Each check raises AssertionError with a message that begins with what it refuses.


def _finite(value):
    """Whether this is a finite number. A bool is none, as in the SDK's evidence: a flag is no measurement."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _bound(counts):
    """How often each path is bound. RoPE is one name in the module, and the fused loss one forward."""
    return {path: min(counts.get(path, 0), 1) if path in REASONS else counts.get(path, 0) for path in PATHS}


def _times(path, n):
    """How often each phase launches the kernels of a path that the model applies `n` times. The fused loss makes its
    gradients in the forward, so its backward has nothing to launch."""
    return {"forward": CHUNKS * n, "backward": 0} if path == FUSED else {"forward": n, "backward": n}


def check_dispatch(update):
    """Each path of the case, and no other, was bound, launched as often as the model applies it (from Liger's own
    Python or from code Inductor made, as `mode` asks) and run by the device; and every parameter was trained. The
    compiled fused loss may launch its kernels from either: from generated code only when the graphs that ran hold all
    of them, and from Liger's own only when they hold none."""
    counts, compiled = CASES[update["case"]], update["mode"] == "inductor"
    for key in ("bindings", "nodes", "inputs", "launches", "timeline", "in_graphs", "outside", "compiled_calls"):
        assert update[key] is not None, f"{key}: no evidence"
    calls = update["compiled_calls"]
    assert (calls > 0) == compiled, f"{update['mode']}: {calls} calls of compiled code"
    flags = {path: path in counts for path in (*PATHS, "cross_entropy")}
    assert update["flags"] == flags, f"flags: {update['flags']}, not {flags}"
    for phase, path, *_ in (*update["launches"], *update["timeline"]):
        assert path in PATHS, f"{path}: not a kernel for the {phase}"
    for path, bound in _bound(counts).items():
        n, inside = counts.get(path, 0), compiled and path not in REASONS
        found = update["bindings"].get(path)
        assert found == bound, f"{path}: bound {found} times, not {bound}"
        found, nodes = update["nodes"].get(path), (0 if inside else n)
        assert found == nodes, f"{path}: {found} autograd nodes, not {nodes}"
        times = _times(path, n)
        held = update["in_graphs"].get(path, None if n else 0)
        origin = "generated" if inside or (compiled and path == FUSED and held) else "library"
        kernels = times["forward"] if origin == "generated" else 0
        assert held == kernels, f"{path}: {held} forward kernels in the graphs that ran, not {kernels}"
        found = Counter(launch for launch in update["launches"] if launch[1] == path)
        wanted = Counter({(phase, path, origin): count for phase, count in times.items()})
        assert found == wanted, f"{path}: launched {dict(found)}, not {dict(+wanted)}"
        found = Counter(entry for entry in update["timeline"] if entry[1] == path)
        wanted = Counter({(phase, path): count for phase, count in times.items()})
        assert found == wanted, f"{path}: the device ran {dict(found)}, not {dict(+wanted)}"
    outside = {path: REASONS[path] for path in counts if path in REASONS} if compiled else {}
    assert update["outside"] == outside, f"outside compiled code: {update['outside']}, not {outside}"
    shapes = {**SHAPES, **INSIDE} if compiled else SHAPES
    inputs = {path: [shapes[path]] * n for path, n in counts.items()}
    assert update["inputs"] == inputs, f"inputs: {update['inputs']}, not {inputs}"
    layers = update["case"] == "layers"
    assert update["head_calls"] == int(layers), f"head: called {update['head_calls']} times, not {int(layers)}"
    logits = (2, 128, VOCAB) if layers else None
    assert update["logits"] == logits, f"logits: {update['logits']}, not {logits}"
    assert "lm_head.weight" in update["parameters"], "parameters: the head has none"
    for name in update["parameters"]:
        gradient = update["gradients"].get(name)
        assert gradient is not None and 0 < gradient < math.inf, f"{name}: the norm of its gradient is {gradient}"
        assert name in update["moved"], f"{name}: the update left it where it was"


def check_unlabelled_eval(model, ids):
    """One forward without labels in eval mode gives logits for every position and no loss, calls the head once, and
    warns of nothing but deprecated names, which are given back."""
    said, training, logger, handler = [], model.training, logging.getLogger("transformers"), logging.Handler()
    handler.emit = lambda record: said.append(record.getMessage())
    logger.addHandler(handler)
    model.eval()
    try:
        with observe(model) as seen, warnings.catch_warnings(record=True) as caught, torch.no_grad():
            warnings.simplefilter("always")
            output = model(input_ids=ids)
    finally:
        model.train(training)
        logger.removeHandler(handler)
    said += [str(warning.message) for warning in caught]
    for text in said:
        assert "deprecated" in text, f"warning: {text}"
    assert output.loss is None, f"loss: {output.loss} without labels"
    logits = None if output.logits is None else tuple(output.logits.shape)
    wanted = (*ids.shape, len(model.lm_head.weight))
    assert logits == wanted, f"logits: {logits}, not {wanted}"
    calls = int(seen["head_calls"])
    assert calls == 1, f"head: called {calls} times, not once"
    return {"logits": logits, "head_calls": calls, "warnings": said}


def check_trl(trainer):
    """TRL refuses the fused loss when it is asked for, and turns it off when it is not. `trainer` makes a trainer with
    a Liger configuration and gives back the one it ends with."""
    try:
        ended = trainer({FUSED: True})
    except ValueError as error:
        assert FUSED in str(error), f"explicit {FUSED}: refused for something else: {error}"
    else:
        raise AssertionError(f"explicit {FUSED}: not refused, and the trainer ends with {ended}")
    for asked in (None, {"rope": True, "swiglu": False}):
        ended = trainer(asked)
        assert ended.get(FUSED) is False, f"{FUSED} is not off for {asked}: {ended}"
        rest = {key: value for key, value in ended.items() if key != FUSED}
        assert rest == (asked or {}), f"the rest of {asked} is not kept: {ended}"


def check_head(records, training, probed):
    """The records say of the head what happened: `training` calls in the training's forwards and `probed` in those of
    the probe, with real numbers where it was called and a named reason where it was not. Every probe called it once, or
    none did and each has the probe's own reason and nothing else: two calls in one record do not make up for none in
    another. Each record also holds what every update gives, called head or not: the largest output of both blocks and
    the norm of the gradient of the head's weight."""
    held = sum("lm_head" in record["layers"] for record in records)
    assert held == training, f"layers: {held} records hold the head, which the training called {training} times"
    assert probed in (0, len(records)), f"probe: {len(records)} records for {probed} calls of the head"
    unread = {"module": "lm_head", "found_by": "probe_head",
              "not_read": "the head was not called in the probe's forward"}
    for at, record in enumerate(records):
        read = {name: record["layers"].get(name, {}).get("abs_max") for name in (WATCHED if training else BLOCKS)}
        read["lm_head.weight"] = record["grad_norms"].get("lm_head.weight")
        for name, value in read.items():
            real = _finite(value) and value > 0
            assert real, f"{name}: record {at} has {value}, not a finite number above zero"
        head = record.get("probe", {}).get("head", {})
        if probed:
            calls = head.get("calls")
            once = _finite(calls) and (head.get("module"), calls) == ("lm_head", 1) and "not_read" not in head
            assert once, f"probe: record {at} does not have one call of the head: {head}"
            numbers = [head.get(key) for key in MEASURED]
            real = all(_finite(number) for number in numbers)
            assert real and min(numbers[:2]) > 0, f"probe: record {at} does not have the numbers of the head: {head}"
        else:
            assert head == unread, f"probe: record {at} has {head}, not {unread}"
    check_reason(records, training)


def check_reason(records, called):
    """The evidence gives no reason for a head that the training called. One that it did not call is named, alone, with
    that reason and partial coverage."""
    entries = [entry for entry in tq.build_evidence(records).get("not_checked", []) if entry.get("check") == "layers"]
    if called:
        assert not entries, f"reason: given for a head that was read: {entries}"
        return
    assert len(entries) == 1 and entries[0]["modules"] == ["lm_head"], f"reason: none for the head alone: {entries}"
    [entry] = entries
    assert entry["coverage"] == "partial" and "not called on any step" in entry["reason"], f"reason: {entry}"


def check_isolation(parent, child):
    """A patched process leaves another one unpatched, and neither has a hook left on its model or on Triton."""
    assert child["pid"] != parent["pid"], f"process: both are {child['pid']}"
    bound = [parent["bindings"].get(path) for path in PATHS]
    assert all(bound), f"parent: not patched, so nothing could cross: {parent['bindings']}"
    for path in PATHS:
        found = child["bindings"].get(path)
        assert found == 0, f"{path}: bound {found} times in a process nobody patched"
    for name, state in (("parent", parent), ("child", child)):
        assert not state["hooks"], f"hooks: left in the {name}: {state['hooks']}"


def check_ran(case, run, name):
    """The device ran each kernel of the case in every update of a training, as often as the model applies it, and no
    other of Liger's. A trace that lost some of them proves nothing, whatever it tells of the waits."""
    assert run["ran"] is not None, f"device: the trace of {name} has no kernel that ran there"
    found = Counter(run["ran"])
    wanted = Counter({(update, phase, path): count for update in range(len(run["losses"]))
                      for path, n in CASES[case].items() for phase, count in _times(path, n).items()})
    for entry in (*wanted, *found):
        update, phase, path = entry
        at = f"the {phase} of update {update} of {name}"
        assert found[entry] == wanted[entry], f"{path}: the device ran {found[entry]} in {at}, not {wanted[entry]}"


def check_values(run):
    """Each record of a captured training holds what was there in its update, as near as FP32 rounds it: the largest
    output of both blocks, which `train` finds again without the capture, the largest of the logits, which are the
    head's output, and the norm of the gradient that the head's weight was given. An update without logits did not call
    the head, and its record has no value for it."""
    updates = zip(run["records"], run["maxima"], run["gradients"], run["logits"], strict=True)
    for at, (record, maxima, given, logits) in enumerate(updates):
        real = {name: maxima[name] for name in BLOCKS}
        real["lm_head"] = None if logits is None else float(logits.abs().max())
        real["lm_head.weight"] = float(torch.linalg.vector_norm(given["lm_head.weight"], dtype=torch.float64))
        read = {name: record["layers"].get(name, {}).get("abs_max") for name in WATCHED}
        read["lm_head.weight"] = record["grad_norms"].get("lm_head.weight")
        for name, value in read.items():
            there = real[name]
            if None in (value, there):
                near = value is there
            else:
                near = _finite(value) and math.isclose(value, there, rel_tol=1e-5, abs_tol=1e-6)
            assert near, f"{name}: record {at} has {value}, and {there} was there"


def _same(one, two):
    return one is two if one is None or two is None else one.dtype == two.dtype and torch.equal(one, two)


def check_parity(off, again, on):
    """Training with the capture (`on`) is the training without it, which is the same twice: from the same weights and
    inputs, each loss, logit, gradient and weight to the bit, and as many graphs, graph breaks and waits in each phase
    of each update, the first too. Where Dynamo stops inside a block it compiles the capture's hook by itself: that one
    graph more is taken in the first forward of `on`, once, and only when `hook_graphs` has it. The records hold the
    values that were there, and the evidence says why it has none of a head that the training did not call."""
    updates = len(off["losses"])
    assert updates, "losses: no update"
    runs = {"the first run": off, "the second run": again, "the captured run": on}
    for name, run in runs.items():
        for key in ("initial", "inputs", "losses", "logits", "gradients", "weights"):
            count = 1 if key == "initial" else updates
            assert len(run[key]) == count, f"{key}: {len(run[key])} in {name}, not {count}"
            for update, pair in enumerate(zip(off[key], run[key], strict=True)):
                one, two = (value if isinstance(value, dict) else {"it": value} for value in pair)
                assert one.keys() == two.keys(), f"{key}: other names in update {update} of {name}"
                other = [at for at in one if not _same(one[at], two[at])]
                assert not other, f"{key}: {other} of update {update} differ in {name}"
    starts = [*off["initial"], *off["weights"][:-1]]
    for update, (before, after) in enumerate(zip(starts, off["weights"], strict=True)):
        still = [name for name in after if torch.equal(before[name], after[name])]
        assert not still, f"weights: update {update} left {still} where they were"
    assert off["records"] is None and again["records"] is None, "records: a run without the capture has some"
    held = len(on["records"] or ())
    assert held == updates, f"records: {held} in the captured run, not {updates}"
    told, losses = [tq.training_loss(record).get("value") for record in on["records"]], [float(x) for x in on["losses"]]
    assert told == losses, f"records: they hold the losses {told}, not {losses}"
    check_values(on)
    check_reason(on["records"], any(logits is not None for logits in on["logits"]))
    assert not off["backend"] or off["compiles"][0] > 0, "compiles: nothing was compiled"
    for name, run in runs.items():
        more = run["hook_graphs"]
        own = [(0, "forward", *run["hook"])] if run is on and run["hook"] else []
        assert more in ([], own), f"hook_graphs: {more} in {name}, where nothing but {own} may be"
        compiles = [off["compiles"][0] + len(more), *off["compiles"][1:]]
        assert run["compiles"] == compiles, f"compiles: {run['compiles']} in {name}, not {compiles}"
        assert len(run["phases"]) == updates, f"phases: {len(run['phases'])} in {name}, not {updates}"
        for update, phases in enumerate(off["phases"]):
            for phase in PHASES:
                at = f"update {update}, {phase}"
                for kind, count in phases[phase].items():
                    first = (update, phase) == (0, "forward") and kind in ("graphs", "lowered")
                    found, wanted = run["phases"][update][phase][kind], (count + len(more) if first else count)
                    assert found == wanted, f"{at}: {kind} are {found} in {name}, not {wanted}"
                known = run["device"] != "cuda" or phases[phase]["waits"] is not None
                assert known, f"{at}: the waits are not known"


# What is looked at. None of it stands in for a package or makes up a trace.


def bindings(model, modeling, library):
    """How often each of Liger's functions is where its patch puts it."""
    bound = [getattr(module.__dict__.get("forward"), "__func__", None) for module in model.modules()]
    return {path: int(modeling.apply_rotary_pos_emb is library[path]) if path == "rope"
            else sum(function is library[path] for function in bound) for path in PATHS}


def restore(model, modeling, library, path, original):
    """The deliberate break: the eager original of one path is back, and the flags that asked for Liger's stay."""
    if path == "rope":
        modeling.apply_rotary_pos_emb = original
        return
    for module in model.modules():
        if getattr(module.__dict__.get("forward"), "__func__", None) is library[path]:
            del module.__dict__["forward"]


@contextmanager
def observe(model):
    """Counts the head's calls, in a tensor: on a Python number compiled code would be guarded, and compile again."""
    calls = torch.zeros((), dtype=torch.int64, device=model.lm_head.weight.device)

    def called(module, args, output):
        calls.add_(1)

    handle = model.lm_head.register_forward_hook(called)
    try:
        yield {"head_calls": calls}
    finally:
        handle.remove()


@contextmanager
def launches(runtime, label=str):
    """The kernels launched, told by Triton's launch hook and named by `label`; one without a name is left out."""
    launched = []

    def entered(details):
        entry = label(details.get()["name"])
        if entry:
            launched.append(entry)

    runtime.launch_enter_hook.add(entered)
    try:
        yield launched
    finally:
        runtime.launch_enter_hook.remove(entered)


def _path(name, phase=None):
    """The path a kernel belongs to, or None when it is not Liger's. Inductor may number the kernels it writes. In a
    phase that does not launch it, a kernel of Liger's goes by its own name, which is no path."""
    name = re.sub(r"_\d+$", "", name)
    path = KERNELS.get(name)
    return name if path and phase and name not in LAUNCHED.get(phase, ()) else path


def _origin():
    """Whose code launches the kernel: the nearest caller that is code Inductor made, or Liger's own."""
    frame, generated = sys._getframe(1), os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    while frame:
        file = frame.f_code.co_filename
        if generated and file.startswith(generated):
            return "generated"
        if f"{os.sep}liger_kernel{os.sep}ops{os.sep}" in file:
            return "library"
        frame = frame.f_back
    return "unknown"


@contextmanager
def _entered(functions, at):
    """The shape each of Liger's autograd functions was given, as (update, path, shape), told by Python when it starts
    their own code. Compiled code does not run that code, and gives none."""
    monitor, tool, given = sys.monitoring, sys.monitoring.PROFILER_ID, []
    codes = {inspect.unwrap(function.forward).__code__: path for path, function in functions.items()}

    def started(code, offset):
        value = sys._getframe(1).f_locals[ARGUMENTS[codes[code]]]
        given.append((at[0], codes[code], tuple(value.shape)))

    monitor.use_tool_id(tool, "liger inputs")
    try:
        monitor.register_callback(tool, monitor.events.PY_START, started)
        for code in codes:
            monitor.set_local_events(tool, code, monitor.events.PY_START)
        yield given
    finally:
        for code in codes:
            monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, monitor.events.PY_START, None)
        monitor.free_tool_id(tool)


def _nodes(loss, functions):
    """The nodes of each of Liger's autograd functions in the graph of the loss, by path. They are told by their class:
    Liger's other backends have functions of the same names."""
    paths = {function._backward_cls: path for path, function in functions.items()}
    found, waiting, seen = {path: [] for path in PATHS}, [loss.grad_fn], set()
    while waiting:
        node = waiting.pop()
        if node is not None and node not in seen:
            seen.add(node)
            if type(node) in paths:
                found[paths[type(node)]].append(node)
            waiting += [following for following, _ in node.next_functions]
    return found


def _first_saved(nodes):
    """The shape of the first tensor that each node saved, or None where it saved none. The backward frees them."""
    firsts = [next(iter(node.saved_tensors), None) for node in nodes]
    return [None if first is None else tuple(first.shape) for first in firsts]


def _kernel_inputs(graph):
    """The path and the input shape of each of Liger's forward kernels in a graph that Inductor is about to compile."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table, triton_kernel_wrapper_functional

    given = []
    for node in graph.graph.find_nodes(op="call_function", target=triton_kernel_wrapper_functional):
        name = kernel_side_table.get_kernel(node.kwargs["kernel_idx"]).fn.__name__
        if name in POINTERS:
            path, pointer = POINTERS[name]
            given.append((path, tuple(node.kwargs["kwargs"][pointer].meta["val"].shape)))
    return given


class Inductor:
    """PyTorch's own backend, counting the graphs it compiles, backward ones too, and the calls of what it made. `given`
    gets the inputs of Liger's forward kernels in a graph each time that graph runs, and `breaks` what Dynamo tells of
    each graph break that ended one: the reason and the user's frames, the innermost last."""

    def __init__(self):
        self.graphs = self.calls = 0
        self.given, self.breaks = [], []

    def __call__(self, graph, inputs):
        from torch._inductor.compile_fx import compile_fx, compile_fx_inner

        held, ended = [], getattr(graph, "compile_subgraph_reason", None)
        if ended is not None and ended.graph_break:
            self.breaks.append(ended)

        def compiled(graph, *args, **kwargs):
            self.graphs += 1
            if not kwargs.get("is_backward"):
                held.extend(_kernel_inputs(graph))
            return compile_fx_inner(graph, *args, **kwargs)

        run = compile_fx(graph, inputs, inner_compile=compiled)

        def called(*args):
            self.calls += 1
            self.given += held
            return run(*args)

        return called


def explained(paths, breaks):
    """Why each of these paths ran outside compiled code: its `REASONS`, if Dynamo gave that for a break in the path's
    own file in `SOURCES`. The same words about any other code explain nothing."""
    told = [(Path(stop.user_stack[-1].filename).parts[-3:], stop.reason) for stop in breaks if stop.user_stack]
    return {path: REASONS[path] if any(file == SOURCES.get(path) and REASONS[path] in reason for file, reason in told)
            else "unexplained" for path in paths}


@contextmanager
def _compiler(mode):
    """The backend for `mode`, with nothing compiled left from the run before, so that each run compiles alike."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    if mode == "eager":
        yield None
        return
    from torch._inductor.utils import fresh_inductor_cache

    with fresh_inductor_cache():
        yield Inductor()


def _counts(backend):
    """What was compiled so far: Dynamo's graphs and graph breaks, and the graphs of a backend that counts them."""
    from torch._dynamo.utils import counters

    counts = {"graphs": counters["stats"]["unique_graphs"], "breaks": sum(counters["graph_break"].values())}
    return {**counts, "lowered": backend.graphs} if isinstance(backend, Inductor) else counts


def _alone(graph, hook):
    """Whether all the work in a graph of Dynamo's is that of `hook`, a file and a function, by the frames that Dynamo
    notes for each call, the outermost first: each call begins in the hook and stays in its file. Dynamo leaves out the
    frames in torch/nn/modules, so a call that has none may be the model's, and the graph is not the hook's alone."""
    calls = [node.meta.get("stack_trace") or "" for node in graph.graph.nodes if node.op.startswith("call_")]
    stacks = [re.findall(r'^  File "(.+)", line \d+, in (.+)$', call, re.MULTILINE) for call in calls]
    return bool(stacks) and all(stack[:1] == [hook] and {file for file, _ in stack} == {hook[0]} for stack in stacks)


def _profile():
    """PyTorch's profile of the host's calls and of what the device ran, with the stream that each wait was put on."""
    kinds = torch.profiler.ProfilerActivity
    waits = torch._C._profiler._ExperimentalConfig(enable_cuda_sync_events=True)
    return torch.profiler.profile(activities=[kinds.CPU, kinds.CUDA], experimental_config=waits)


def _timeline(events):
    """What a trace tells of the phases. `marks`: how often each, as (update, phase), is marked. `ran`: Liger's kernels
    on the device, as (update, phase, path) of the phase that launched each. `waits`: by (update, phase), how often a
    thread that trains waited for the device or put a wait on a stream that runs Liger's kernels; a phase is left out
    when the trace has no kernel that it launched, or has lost one, or when it put a wait on a stream where one of
    Liger's kernels may have run whose own stream the trace has lost. `elsewhere`: how often it put one on another
    stream, which holds no training up; a wait whose stream the trace does not name counts as the training's. None where
    it cannot tell, and for every phase when the device has a wait whose call is lost: it may have been in any."""
    spans, marks, threads, calls, kernels, waiting = {}, Counter(), set(), [], [], {}
    for event in events:
        kind, name, args = event.get("cat"), str(event.get("name")), event.get("args", {})
        if kind == "user_annotation" and name.startswith(MARK):
            update, phase = name[len(MARK):].split(":")
            spans[int(update), phase] = float(event["ts"]), float(event["ts"]) + float(event["dur"])
            marks[int(update), phase] += 1
            threads.add(event["tid"])
        elif name.startswith("autograd::engine::evaluate_function"):
            threads.add(event["tid"])
        elif kind in ("cuda_runtime", "cuda_driver"):
            calls.append((name, event["tid"], float(event["ts"]), args.get("correlation")))
        elif kind == "kernel":
            kernels.append((name, args.get("correlation"), args.get("stream")))
        elif kind == "cuda_sync":
            waiting[args.get("correlation")] = args.get("stream")

    def within(moment):
        return next((at for at, (start, end) in spans.items() if start <= moment <= end), (None, None))

    launched = {correlation: within(moment) for _, _, moment, correlation in calls}
    ran, streams = [], set()
    for name, correlation, stream in kernels:
        update, phase = launched.get(correlation, (None, None))
        path = _path(name, phase)
        if path:
            ran.append((update, phase, path))
            streams.add(stream)
    waits, elsewhere, unsure = Counter(), 0, set()
    for name, thread, moment, correlation in calls:
        if thread in threads and ("Synchronize" in name or "WaitEvent" in name):
            stream = waiting.get(correlation)
            if "WaitEvent" not in name or stream is None or stream in streams:
                waits[within(moment)] += 1
            elif None in streams:  # a kernel of Liger's that lost its stream may have run on this one
                unsure.add(within(moment))
            else:
                elsewhere += 1
    kept = {correlation for _, correlation, _ in kernels}
    lost = {launched[correlation] for name, _, _, correlation in calls
            if "LaunchKernel" in name and correlation not in kept}
    whole = {launched.get(correlation) for correlation in kept} - lost - unsure
    known = streams and waiting.keys() <= launched.keys() and any(thread in threads for _, thread, _, _ in calls)
    return {"marks": marks, "ran": ran if kernels else None,
            "waits": {at: waits[at] for at in whole} if known else None,
            "elsewhere": elsewhere if known and not unsure else None}


def _maxima(model, weights, batches):
    """The largest output of both blocks in each update, found without the capture when the training is over: the same
    forward again, eager, from the `weights` which that update began with. At the end, also after a failure, its own
    hooks are off and the last of the weights are back."""
    blocks, handles, found = {model.get_submodule(name): name for name in BLOCKS}, [], []

    def put(values):
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.copy_(values[name])

    def largest(module, args, output):
        found[-1][blocks[module]] = float(output.detach().abs().max())

    try:
        for block in blocks:
            handles.append(block.register_forward_hook(largest))
        for values, ids in zip(weights[:-1], batches, strict=True):
            put(values)
            found.append({})
            model(input_ids=ids, labels=ids)
    finally:
        for handle in handles:
            handle.remove()
        put(weights[-1])
    return found


def train(model, batches, sink=None, backend=None, trace=None, probe=None, watch=None, replay=True):
    """The plain loop: one optimizer update for each batch, captured when there is a sink and compiled with `backend`.
    Gives the weights it began with, its inputs, copies of each update's loss, logits, gradients and weights, the
    records, and what each phase compiled. `hook` is the file and the function of the capture's hook, read from those
    that `init` put on, and `hook_graphs` has (update, phase, file, function) for each graph that is this hook alone;
    the counts have it too. With `trace`, a file for the profile, also what the device ran and how often the training
    waited, which are None without. The waits are None as well unless the trace marks each phase of each update exactly
    once, and wherever `_timeline` cannot tell them.
    `watch(update, phase, output)` is called before each phase, with the forward's output once there is one. After a
    captured training come the `maxima` its records are held to, unless `replay` is False: that runs kernels again."""
    kept = {key: [] for key in ("losses", "logits", "gradients", "weights", "phases", "hook_graphs")}
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    lower = torch._dynamo.lookup_backend(backend) if isinstance(backend, str) else backend
    hook, at = None, [None, None]

    def compiled(graph, inputs):
        alone = hook is not None and _alone(graph, hook)  # asked first: the backend may change the graph
        made = lower(graph, inputs)
        if alone:
            kept["hook_graphs"].append((*at, *hook))
        return made

    @contextmanager
    def phase(name, output=None):
        at[:] = update, name
        if watch:
            watch(update, name, output)
        before = _counts(backend)
        with torch.profiler.record_function(f"{MARK}{update}:{name}"):
            yield
        after = _counts(backend)
        kept["phases"][-1][name] = {**{kind: after[kind] - before[kind] for kind in after}, "waits": None}

    asked = {} if probe is None else {"probe": probe, "probe_every": 1, "probe_head": "lm_head"}

    @contextmanager
    def started():
        """The session, the optimizer, the model to call and the profile. When one of them or the training raises, the
        session is closed all the same. `close` leaves the session's hooks on the model for a next one, so those that
        `init` put on are taken off here. All others stay, also one that was put on during the training."""
        nonlocal hook
        hooks = [(held, set(held)) for module in model.modules()
                 for held in (module._forward_pre_hooks, module._forward_hooks)]
        session = nullcontext() if sink is None else tq.init(model, sink=sink, every=1, layers=WATCHED, grads=True,
                                                             heartbeat_seconds=None, stack_seconds=None, **asked)
        hooks = [(held, set(held) - before) for held, before in hooks]  # from here on, the capture's alone
        try:
            with session:
                codes = [held[key].__code__ for held, own in hooks for key in own]
                places = {(code.co_filename, code.co_name) for code in codes}
                hook = places.pop() if len(places) == 1 else None  # a probe has hooks of its own: then none is named
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
                run = model if backend is None else torch.compile(model, backend=compiled)
                with (_profile() if trace else nullcontext()) as profile, session:  # closed inside the profile
                    yield session, optimizer, run, profile
        finally:
            for held, own in hooks:
                for key in own:
                    held.pop(key, None)

    with started() as (session, optimizer, run, profile):
        for update, ids in enumerate(batches):
            kept["phases"].append({})
            with phase("forward"):
                output = run(input_ids=ids, labels=ids)
            with phase("backward", output):
                output.loss.backward()
                if sink is not None:
                    session.record_training_loss(output.loss)
            kept["losses"].append(output.loss.detach().clone())
            kept["logits"].append(None if output.logits is None else output.logits.detach().clone())
            kept["gradients"].append({name: p.grad.detach().clone() for name, p in model.named_parameters()
                                      if p.grad is not None})
            with phase("optimizer", output):
                optimizer.step()
                optimizer.zero_grad()
            kept["weights"].append({name: p.detach().clone() for name, p in model.named_parameters()})
        if trace:
            torch.cuda.synchronize()
    told = {"ran": None, "waits": None, "elsewhere": None}
    if trace:
        profile.export_chrome_trace(str(trace))
        told = _timeline(json.loads(Path(trace).read_text(), strict=False)["traceEvents"])
        if told["marks"] != Counter((update, name) for update in range(len(batches)) for name in PHASES):
            told.update(waits=None, elsewhere=None)  # the marks tell which threads train, and in which phase
        if told["waits"] is not None:
            for update, phases in enumerate(kept["phases"]):
                for name, counts in phases.items():
                    counts["waits"] = told["waits"].get((update, name))
    maxima = _maxima(model, [initial, *kept["weights"]], batches) if sink is not None and replay else None
    return {**kept, "hook": hook, "initial": [initial], "inputs": list(batches), "maxima": maxima,
            "compiles": [sum(counts["graphs"] for counts in phases.values()) for phases in kept["phases"]],
            "records": None if sink is None else list(sink.records), "ran": told["ran"], "elsewhere": told["elsewhere"],
            "device": batches[0].device.type, "backend": backend is not None}


# The real packages, imported only here.


def _llama(device):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(42)
    config = LlamaConfig(vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=512, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, hidden_act="silu", max_position_embeddings=128,
                         attention_bias=False, mlp_bias=False, attention_dropout=0.0, pretraining_tp=1, use_cache=False,
                         tie_word_embeddings=False, attn_implementation="sdpa")
    return LlamaForCausalLM(config).to(device=device, dtype=torch.float32).train()


def _batches(device):
    generator = torch.Generator().manual_seed(42)
    return [torch.randint(0, VOCAB, (2, 128), generator=generator).to(device) for _ in range(6)]


def _library():
    """The functions Liger's patch puts in, by path."""
    from liger_kernel.transformers.model.llama import lce_forward
    from liger_kernel.transformers.rms_norm import LigerRMSNorm
    from liger_kernel.transformers.rope import liger_rotary_pos_emb
    from liger_kernel.transformers.swiglu import LigerSwiGLUMLP

    return {"rope": liger_rotary_pos_emb, "rms_norm": LigerRMSNorm.forward, "swiglu": LigerSwiGLUMLP.forward,
            FUSED: lce_forward}


def _functions():
    """Liger's autograd functions, whose forward and backward launch the kernels, by path."""
    from liger_kernel import ops

    return {"rope": ops.LigerRopeFunction, "rms_norm": ops.LigerRMSNormFunction, "swiglu": ops.LigerSiLUMulFunction,
            FUSED: ops.LigerFusedLinearCrossEntropyFunction}


@contextmanager
def _patched(paths, device, broken=None):
    """A new model that Liger patched with `paths` on and every other path off; `broken` is a path whose original is put
    back. Liger also replaces names in Transformers' module, for the whole process: those are put back at the end."""
    from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_llama
    from transformers.models.llama import modeling_llama

    held = {name: getattr(modeling_llama, name) for name in ("apply_rotary_pos_emb", "LlamaRMSNorm", "LlamaMLP")}
    flags = {path: path in paths for path in (*PATHS, "cross_entropy")}
    model = _llama(device)
    try:
        apply_liger_kernel_to_llama(**flags, model=model)
        if broken:
            restore(model, modeling_llama, _library(), broken, held["apply_rotary_pos_emb"])
        yield model, modeling_llama, flags
    finally:
        for name, original in held.items():
            setattr(modeling_llama, name, original)


def _state(model, modeling):
    """What `check_isolation` reads of this process."""
    import triton

    kinds = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
    hooks = [name or "the model" for name, module in model.named_modules()
             if any(getattr(module, kind) for kind in kinds)]
    hooks += [f"Triton launch: {hook}" for hook in triton.knobs.runtime.launch_enter_hook.calls]
    return {"pid": os.getpid(), "bindings": bindings(model, modeling, _library()), "hooks": hooks}


def _sft(config, folder):
    """The Liger configuration a real SFTTrainer ends with when it is made with `config`. Nothing is trained."""
    from datasets import Dataset
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from trl import SFTConfig, SFTTrainer

    words = Tokenizer(models.WordLevel({"<pad>": 0, "<eos>": 1}, unk_token="<pad>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=words, pad_token="<pad>", eos_token="<eos>")
    args = SFTConfig(output_dir=str(folder), use_cpu=True, bf16=False, gradient_checkpointing=False, max_length=32,
                     report_to="none", use_liger_kernel=True, liger_kernel_config=config)
    trainer = SFTTrainer(model=_llama("cpu"), args=args, processing_class=tokenizer,
                         train_dataset=Dataset.from_dict({"input_ids": [[3, 4, 5, 1], [6, 7, 8, 1]]}))
    return trainer.args.liger_kernel_config


def _dispatch(case, mode, trace, broken=None):
    """The second update of a captured run, as `check_dispatch` reads it. The first one compiles."""
    import triton

    functions, at, looked = _functions(), [None, None], {}

    def label(name):
        path = _path(name, at[1])
        return path and (*at, path, _origin())

    with _compiler(mode) as backend, _patched(CASES[case], "cuda", broken) as (model, modeling, flags):
        bound = bindings(model, modeling, _library())

        def watch(update, phase, output):
            at[:] = update, phase
            calls = backend.calls if backend else 0
            if phase == "forward":
                seen["head_calls"].zero_()
                looked["before"] = calls
                if backend:
                    backend.given.clear()  # so that it ends with those of the second update alone
            elif phase == "backward":
                nodes = _nodes(output.loss, functions)
                looked.update(head_calls=int(seen["head_calls"]), compiled_calls=calls - looked["before"],
                              nodes={path: len(nodes[path]) for path in PATHS}, saved=_first_saved(nodes[FUSED]))

        with observe(model) as seen, launches(triton.knobs.runtime, label) as told, _entered(functions, at) as given:
            run = train(model, _batches("cuda")[:2], tq.MemorySink(), backend, trace, watch=watch, replay=False)
    launched = [entry[1:] for entry in told if entry[0] == 1]
    held = backend.given if backend else []  # the forward kernels in the graphs that ran
    shapes = [entry[1:] for entry in given if entry[0] == 1] + [entry for entry in held if entry[0] != FUSED]
    if backend and FUSED not in dict(shapes):  # Dynamo ran code of its own: Liger saves a tensor made like the input
        shapes += [(FUSED, shape) for shape in looked["saved"]]
    outside = {launch[1] for launch in launched if launch[2] != "generated"}
    outside |= {path for path, count in looked["nodes"].items() if count}  # Python called its autograd function
    logits, (before, after) = run["logits"][1], run["weights"]
    return {
        "case": case, "mode": mode, "flags": flags, "bindings": bound, "nodes": looked["nodes"],
        "inputs": {path: [shape for name, shape in shapes if name == path] for path in CASES[case]},
        "launches": launched,
        "timeline": None if run["ran"] is None else [entry[1:] for entry in run["ran"] if entry[0] == 1],
        "in_graphs": {path: sum(name == path for name, _ in held) for path in CASES[case]},
        "compiled_calls": looked["compiled_calls"],
        "outside": explained(outside, backend.breaks) if backend else {},
        "head_calls": looked["head_calls"], "logits": None if logits is None else tuple(logits.shape),
        "parameters": [name for name, p in model.named_parameters() if p.requires_grad],
        "gradients": {name: float(gradient.norm()) for name, gradient in run["gradients"][1].items()},
        "moved": [name for name in after if not torch.equal(before[name], after[name])],
    }


# The steps. Each puts its evidence in `found` before it is checked.


def _unlabelled(found):
    """First of all, since Transformers says once in a process that a name is deprecated."""
    with _patched([FUSED], "cpu") as (model, _, _):
        found.update(check_unlabelled_eval(model, _batches("cpu")[0]))
    for name in ("use_return_dict", "past_key_values"):  # old names in Liger's forward, which Transformers still maps
        assert any(name in text for text in found["warnings"]), f"warning: none about {name}: {found['warnings']}"


def _bindings(found):
    for case, counts in CASES.items():
        for broken in (None, *counts):
            with _patched(counts, "cpu", broken) as (model, modeling, _):
                bound = found[f"{case}, {broken or 'nothing'} put back"] = bindings(model, modeling, _library())
            wanted = {**_bound(counts), **({broken: 0} if broken else {})}
            assert bound == wanted, f"{case}, {broken or 'nothing'} put back: bound {bound}, not {wanted}"


def _processes(found):
    import triton

    with _patched(PATHS, "cpu") as (model, modeling, _):
        with observe(model), launches(triton.knobs.runtime):
            pass
        found["parent"] = _state(model, modeling)
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child"], capture_output=True,
                               text=True, timeout=600)
    assert child.returncode == 0, f"process: the child ended with {child.returncode}: {child.stdout}{child.stderr}"
    found["child"] = json.loads(child.stdout.splitlines()[-1])
    check_isolation(found["parent"], found["child"])


def _trl(found, folder):
    check_trl(lambda config: _sft(config, folder))


def _tools(found):
    """What the CUDA run reads of PyTorch is there: Dynamo's words in `REASONS`, and the profiler's record of waits."""
    from torch._dynamo.utils import counters

    @torch.compiler.disable
    def apart(x):
        return x + 1

    def stops(x):
        return apart(x) * x.sum().item()

    torch._dynamo.reset()
    counters.clear()
    torch.compile(stops, backend="eager")(torch.ones(2))
    said = found["graph breaks"] = [str(reason) for reason in counters["graph_break"]]
    torch._dynamo.reset()
    for path, words in REASONS.items():
        assert any(words in reason for reason in said), f"{path}: Dynamo does not say {words} but {said}"
    torch._C._profiler._ExperimentalConfig(enable_cuda_sync_events=True)


def _dispatched(found, case, mode, out):
    def look(name, broken=None):
        update = _dispatch(case, mode, out / f"{case}-{mode}-{name}.json", broken)
        found[name] = dict(update)
        for key in ("launches", "timeline"):  # counted, which is easier to read
            if update[key] is not None:
                found[name][key] = Counter(" ".join(map(str, entry)) for entry in update[key])
        return update

    check_dispatch(look("patched"))
    for path in CASES[case]:
        update = look(f"without-{path}", path)
        left = [launch for launch in update["launches"] if launch[1] == path]
        assert update["flags"][path] and not left, f"{path}: the break did not take, with {len(left)} launches left"
        try:
            check_dispatch(update)
        except AssertionError as error:
            assert str(error).startswith(f"{path}:"), f"{path}: the break was refused for something else: {error}"
            found[f"without-{path}"]["refusal"] = str(error)
        else:
            raise AssertionError(f"{path}: accepted with its original back and its flag on")
    check_dispatch(look("restored"))


def _training(case, mode, name, folder):
    """One of the trainings of `_trained`, in the process that was started for it. What it gives goes to run.pt."""
    with _compiler(mode) as backend, _patched(CASES[case], "cuda") as (model, _, _):
        run = train(model, _batches("cuda"), tq.MemorySink() if name == "on" else None, backend, folder / "trace.json")
    torch.save({**run, "pid": os.getpid()}, folder / "run.pt")


def _trained(found, case, mode, out):
    """Each training is in a new process and has new caches, so that none finds what another one compiled."""
    runs, pids = [], [os.getpid()]
    for name in ("off", "again", "on"):
        folder = out / f"{case}-{mode}-{name}"
        with tempfile.TemporaryDirectory() as cache:
            caches = {key: os.path.join(cache, key) for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--out", str(folder),
                                    "--train", case, mode, name], env={**os.environ, **caches}, capture_output=True,
                                   text=True, timeout=1800)
        said = f"{child.stdout}{child.stderr}"
        assert child.returncode == 0, f"process: the training {name} ended with {child.returncode}: {said}"
        run = torch.load(folder / "run.pt", map_location="cpu", weights_only=False)
        found[name] = {key: run[key] for key in ("pid", "compiles", "phases", "hook", "hook_graphs", "elsewhere")}
        assert run["pid"] not in pids, f"process: the training {name} was in {run['pid']}, and so was another: {pids}"
        pids.append(run["pid"])
        check_ran(case, run, name)
        runs.append(run)
    check_parity(*runs)


def _heads(found, case):
    """A probe that calls the head and, for the fused loss, one that asks for no logits. Neither changes what the
    records hold of the training, which is what was there."""
    ids, kept = _batches("cuda")[0], []
    probes = {"ordinary": (lambda model: model(input_ids=ids), 6)}
    if case == "fused":
        probes["no logits"] = (lambda model: model(input_ids=ids, labels=ids, skip_logits=True), 0)
    for name, (probe, called) in probes.items():
        sink = tq.MemorySink()
        with _patched(CASES[case], "cuda") as (model, _, _):
            run = train(model, _batches("cuda"), sink, probe=probe)
        found[name] = [record.get("probe", {}).get("head") for record in sink.records]
        check_head(sink.records, 6 if case == "layers" else 0, called)
        check_values(run)
        kept.append([(record["layers"], record["grad_norms"]) for record in sink.records])
    assert all(held == kept[0] for held in kept), "probe: the training's own values differ between the two probes"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="a new folder for report.json and the traces")
    parser.add_argument("--cpu", action="store_true", help="only what needs no GPU; no kernel runs")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--train", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("the checks are asserts, which python -O leaves out")
    if args.out is None and not args.child:
        parser.error("--out is needed")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")  # read on import; no step needs the network
    problems = preflight(cuda=not (args.cpu or args.child))
    if args.out is not None and args.out.exists():
        problems.append(f"a new folder is needed, and {args.out} is there already")
    if problems:
        print("Nothing was checked:", *problems, sep="\n- ")
        return 2
    if args.child:
        from transformers.models.llama import modeling_llama

        print(json.dumps(_state(_llama("cpu"), modeling_llama)))
        return 0

    if not args.cpu:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True)
    if args.train:
        _training(*args.train, args.out)
        return 0

    steps = {"forward without labels": (_unlabelled,), "bindings": (_bindings,), "processes": (_processes,),
             "TRL": (_trl, args.out / "trl"), "compiler and profiler": (_tools,)}
    if not args.cpu:
        for case in CASES:
            for mode in ("eager", "inductor"):
                steps[f"{case}, {mode}, dispatch"] = _dispatched, case, mode, args.out
                steps[f"{case}, {mode}, training"] = _trained, case, mode, args.out
            steps[f"{case}, head"] = _heads, case
    report = {"python": sys.version.split()[0], "versions": {name: _version(name) for name in PINS},
              "device": None if args.cpu else torch.cuda.get_device_name(), "steps": {}}
    for name, (step, *rest) in steps.items():  # each by itself: one that refuses does not hide what the others find
        found = report["steps"][name] = {}
        try:
            step(found, *rest)
            found["refused"] = None
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            found["refused"] = f"{type(error).__name__}: {error}"
        print(f"{name}: {found['refused'] or 'ok'}", flush=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    refused = [name for name in steps if report["steps"][name]["refused"] is not None]
    if refused:
        print(f"Refused: {'; '.join(refused)}. The evidence is in {args.out / 'report.json'}")
        return 1
    print(f"All {len(steps)} steps passed. The evidence is in {args.out / 'report.json'}")
    if args.cpu:
        print("No kernel ran: this says nothing about Liger's dispatch, or about training with the capture.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
