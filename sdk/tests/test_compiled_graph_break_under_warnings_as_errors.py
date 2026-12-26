"""A compiled model that breaks its own graph trains under `python -W error` with capture on.

A graph break of the model's own inside a loop makes PyTorch's compiler give up the whole forward, and each of
capture's forward hooks is then compiled as a frame of its own, taking the block's output, a tensor that is not a
leaf and requires gradients. PyTorch 2.11 and later read `.grad` on such an input and hide their own warning in a
way that `-W error` does not honour, so the warning was raised into training. Each `init` now puts one warnings
filter in place when it is not there, scoped to PyTorch's compiler modules, that ignores that warning alone.

A warnings filter is process-wide, so each case runs in a fresh interpreter, under `-W error` unless it says not.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

SRC = str(Path(__file__).resolve().parents[1] / "src")
WERROR = ["-W", "error", "-W", "ignore:Failed to initialize NumPy"]
MESSAGE = r"The \.grad attribute of a Tensor that is not a leaf Tensor"

_TRAIN = r'''
import json
import sys
import warnings

import torch
from torch import nn
from torch._dynamo.utils import counters

import tensorquill

kind, drop, user_read, before = sys.argv[1], sys.argv[2] == "drop", sys.argv[3] == "read", sys.argv[4]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(4))

    def forward(self, x):
        for i, block in enumerate(self.blocks):
            if i == 2:
                torch._dynamo.graph_break()
            x = torch.relu(block(x))
        return x.pow(2).mean()


if before == "inside-catch-warnings":
    with warnings.catch_warnings():
        tensorquill.init(Model(), sink=tensorquill.MemorySink(), heartbeat_seconds=None, quiet=True).close()
elif before == "then-reset":
    tensorquill.init(Model(), sink=tensorquill.MemorySink(), heartbeat_seconds=None, quiet=True).close()
    warnings.resetwarnings()
    warnings.simplefilter("error")
torch._dynamo.reset()
counters.clear()
torch.manual_seed(0)
model = Model()
watched = ["blocks.0", "blocks.3"]
options = {"layers": watched}
if kind == "routers":
    options = {"layers": [], "routers": {name: 8 for name in watched}}
elif kind == "probe":
    options = {"layers": [], "probe": torch.randn(4, 8), "probe_every": 1}
sink = tensorquill.MemorySink()
session = tensorquill.init(model, sink=sink, every=1, heartbeat_seconds=None, quiet=True, **options)
if drop:
    warnings.filters[:] = [f for f in warnings.filters
                           if not (f[1] is not None and f[1].pattern.startswith("The \\.grad attribute"))]
compiled = torch.compile(model, backend="aot_eager")
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(4):
    loss = compiled(torch.randn(4, 8))
    opt.zero_grad()
    loss.backward()
    opt.step()
session.close()
kept = ("step", "layers", "moe", "moe_stats", "probe")
said = {
    "records": [{key: record[key] for key in kept if key in record} for record in sink.records],
    "graph_breaks": sum(counters["graph_break"].values()),
    "unique_graphs": counters["stats"].get("unique_graphs", 0),
    "recompiles": sum(counters["recompiles"].values()),
}
if user_read:
    y = torch.randn(2, requires_grad=True) * 2
    try:
        y.grad
        said["user_read"] = "silent"
    except UserWarning:
        said["user_read"] = "raised"
print("SAID " + json.dumps(said))
'''

_TWICE = r'''
import sys
import warnings

before = list(warnings.filters)
import tensorquill
assert "torch" not in sys.modules, "import tensorquill imported torch"
assert warnings.filters == before, "import tensorquill changed the warnings filters"

import torch
from torch import nn

def ours():
    return [f for f in warnings.filters
            if f[1] is not None and f[1].pattern == sys.argv[1] and f[0] == "ignore"]

model = nn.Linear(4, 4)
tensorquill.init(model, sink=tensorquill.MemorySink(), heartbeat_seconds=None, quiet=True).close()
assert len(ours()) == 1, ours()
tensorquill.init(model, sink=tensorquill.MemorySink(), heartbeat_seconds=None, quiet=True).close()
assert len(ours()) == 1, ours()
warnings.simplefilter("error")
before_second = list(warnings.filters)
tensorquill.init(model, sink=tensorquill.MemorySink(), heartbeat_seconds=None, quiet=True).close()
assert len(ours()) == 1, ours()
assert warnings.filters == before_second, "the second init changed the warnings filters"
print("SAID ok")
'''


def _child(tmp_path: Path, code: str, *args: str, werror: bool = True) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    env.pop("PYTHONWARNINGS", None)
    env["PYTHONPATH"] = SRC
    env["TENSORQUILL_DIR"] = str(tmp_path / "out")
    flags = WERROR if werror else []
    return subprocess.run([sys.executable, *flags, "-c", code, *args], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=300)


def _said(done: subprocess.CompletedProcess) -> dict:
    lines = [line for line in done.stdout.splitlines() if line.startswith("SAID ")]
    assert done.returncode == 0 and lines, f"exit {done.returncode}, standard error:\n{done.stderr[-4000:]}"
    return json.loads(lines[-1][len("SAID "):])


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Each hook kind trained twice: under `-W error`, and without it with capture's filter taken out after `init`,
    which is what training did before the filter."""
    done: dict = {}

    def run(kind: str) -> tuple[subprocess.CompletedProcess, dict]:
        if kind not in done:
            folder = tmp_path_factory.mktemp(f"break-{kind}")
            plain = _said(_child(folder, _TRAIN, kind, "drop", "-", "-", werror=False))
            done[kind] = (_child(folder, _TRAIN, kind, "keep", "-", "-"), plain)
        return done[kind]

    return run


@pytest.mark.parametrize("kind", ["layers", "routers", "probe"])
def test_a_compiled_model_that_breaks_its_own_graph_trains_under_w_error(trained, kind):
    strict, plain = trained(kind)
    said = _said(strict)
    assert len(said["records"]) == 4


@pytest.mark.parametrize("kind", ["layers", "routers", "probe"])
def test_the_records_hold_the_same_statistics_as_without_w_error(trained, kind):
    strict, plain = trained(kind)
    records = _said(strict)["records"]
    assert records == plain["records"]
    watched = "moe" if kind == "routers" else kind
    assert all(record.get(watched) for record in records), records
    if kind != "probe":  # the block watched before the break and the one after it
        assert all(set(record[watched]) == {"blocks.0", "blocks.3"} for record in records), records


@pytest.mark.parametrize("kind", ["layers", "routers", "probe"])
def test_the_graph_break_and_recompile_counts_are_those_without_the_filter(trained, kind):
    strict, plain = trained(kind)
    said = _said(strict)
    counted = ("graph_breaks", "unique_graphs", "recompiles")
    assert {key: said[key] for key in counted} == {key: plain[key] for key in counted}


def test_the_user_s_own_grad_read_of_a_tensor_that_is_not_a_leaf_still_raises(tmp_path):
    said = _said(_child(tmp_path, _TRAIN, "layers", "keep", "read", "-"))
    assert said["user_read"] == "raised"


@pytest.mark.parametrize("before", ["inside-catch-warnings", "then-reset"])
def test_a_second_session_trains_under_w_error_after_the_filters_were_put_back(tmp_path, before):
    """A first session made inside `warnings.catch_warnings()` (as in a test of a suite), or followed by
    `warnings.resetwarnings()` and `warnings.simplefilter("error")`, leaves a filter list without the entry: the
    second session's `init` puts it back, and its compiled model that breaks its own graph trains."""
    said = _said(_child(tmp_path, _TRAIN, "layers", "keep", "-", before))
    assert len(said["records"]) == 4


def test_init_twice_sets_one_filter_behind_a_later_one_of_the_user_s_and_import_alone_sets_none(tmp_path):
    done = _child(tmp_path, _TWICE, MESSAGE)
    assert done.returncode == 0 and "SAID ok" in done.stdout, f"exit {done.returncode}:\n{done.stderr[-4000:]}"


_FROM = r'''
import json
import sys
import warnings

from torch import nn

import tensorquill

tensorquill.init(nn.Linear(4, 4), sink=tensorquill.MemorySink(), heartbeat_seconds=None, quiet=True).close()
said = {}
for module, message in [(name, sys.argv[1]) for name in sys.argv[2:]] + [("torch._dynamo.utils", "Another warning")]:
    key = module + ": " + message.split(" of ")[0]
    try:
        exec("warnings.warn(message, UserWarning)", {"__name__": module, "warnings": warnings, "message": message})
        said[key] = "silent"
    except UserWarning:
        said[key] = "raised"
print("SAID " + json.dumps(said))
'''


def test_the_filter_ignores_that_message_from_the_compiler_s_modules_alone(tmp_path):
    modules = ["torch._dynamo.variables.builder", "torch._subclasses.meta_utils", "torch._functorch.aot_autograd",
               "torch._inductor.graph", "torch.nn.modules.module", "train"]
    said = _said(_child(tmp_path, _FROM, "The .grad attribute of a Tensor that is not a leaf Tensor is being accessed.",
                        *modules))
    assert said == {
        "torch._dynamo.variables.builder: The .grad attribute": "silent",
        "torch._subclasses.meta_utils: The .grad attribute": "silent",
        "torch._functorch.aot_autograd: The .grad attribute": "raised",
        "torch._inductor.graph: The .grad attribute": "raised",
        "torch.nn.modules.module: The .grad attribute": "raised",
        "train: The .grad attribute": "raised",
        "torch._dynamo.utils: Another warning": "raised",
    }
