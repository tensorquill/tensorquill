"""The package imports and its readers run without PyTorch (the packaging fix made before 0.1.0).

`import tensorquill` used to import `capture`, `data` and `distributed` and through them torch, about 1.45 s of
the package's 1.73 s import on Dec 10, 2026. The names that need torch now come from a module-level `__getattr__`
(PEP 562), so the readers (`build_evidence`, the command line, the MCP server) run where torch is not installed, and
asking for a name that needs it without torch raises one ImportError naming `pip install 'tensorquill[torch]'`.

Each test runs a fresh interpreter, because the package's own import is what is under test. A blocked torch is
`sys.modules["torch"] = None`, set before anything else, which makes every `import torch` raise.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
BLOCK = 'import sys\nsys.modules["torch"] = None\n'
TORCH_NAMES = {"RestoredProgress", "Router", "Session", "TensorReader", "init", "batch_hash", "checkpoint_manifest", "load_manifest",
               "compare_compiled", "UpdateRounding", "parameter_fingerprints",
               "replica_spread", "spread_from_fingerprints", "scan", "sampler_info", "tap_sampler"}
FORMERLY_BOUND = ["beatfile", "capture", "capture_files", "capture_options", "capture_routers", "capture_stats",
                  "capture_step", "capture_transfer", "data", "datawait", "distributed", "environment", "probe",
                  "router_registry", "system"]
READERS = ("evidence", "evidence_guidance", "evidence_guidance_common", "evidence_guidance_data",
           "evidence_guidance_distributed", "evidence_guidance_model", "evidence_guidance_numerical",
           "evidence_guidance_resume", "evidence_guidance_routing", "evidence_guidance_system", "evidence_provenance",
           "evidence_provenance_replica", "evidence_report", "judge", "mcp_server", "runs", "compare")
OPTIONAL = ("torch", "pyarrow", "numpy", "lightning", "pytorch_lightning", "transformers", "accelerate",
            "pynvml", "mcp", "pytest", "olmo_core", "torchtitan", "axolotl", "llamafactory", "torchao",
            "transformer_engine", "deepspeed", "liger_kernel", "cut_cross_entropy", "triton", "trl",
            "unsloth", "unsloth_zoo")
# Every optional package reads as not installed, and each attempt to import one is kept, a swallowed one too.
BLOCK_OPTIONAL = f"""
import sys
attempted = []
class Absent:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {OPTIONAL!r}:
            attempted.append(name)
            raise ModuleNotFoundError("No module named " + repr(name), name=name)
sys.meta_path.insert(0, Absent())
"""


def _run(tmp_path: Path, code: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if not key.startswith("TENSORQUILL")}
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, input=stdin, capture_output=True,
                          text=True, timeout=300)


def _records(tmp_path: Path) -> Path:
    """Forty steps of a small run, with a gradient spike at step 30 for the detectors to find."""
    path = tmp_path / "light.rank0.jsonl"
    lines = []
    for step in range(40):
        grad = 1000.0 if step == 30 else 1.0 + 0.01 * (step % 5)
        lines.append(json.dumps({
            "schema_version": 1, "run_id": "light", "rank": 0, "attempt": 1, "step": step, "ts": 1700000000.0 + step,
            "layers": {f"blocks.{i}": {"mean": 0.1, "std": 1.0, "abs_max": 3.0, "zero_frac": 0.0} for i in range(2)},
            "grad_norm": grad, "grad_norms": {"blocks.0.weight": grad * 0.6, "blocks.1.weight": grad * 0.8},
            "lr": [0.001], "scalars": {"loss": 2.0 - 0.01 * step}}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_the_readers_and_the_command_line_run_with_torch_blocked(tmp_path):
    records = _records(tmp_path)
    code = BLOCK + f"""
import json
import tensorquill
from tensorquill import evidence
evidence_doc = tensorquill.build_evidence({str(records)!r})
from pathlib import Path
second = Path({str(records)!r}).with_name("other.rank0.jsonl")
second.write_text(Path({str(records)!r}).read_text().replace("light", "other"))
result = tensorquill.compare_runs(Path({str(records)!r}), second)
assert result["setup"]["provenance"]["A"]["versions"]["python_version"]["reason_code"] == "manifest_missing"
sys.argv = ["tensorquill", {str(records)!r}]
evidence.main()
print(json.dumps({{"run_id": evidence_doc.get("run_id"), "kinds": sorted({{i.get("kind") for i in evidence_doc.get("incidents", [])}}),
                  "torch": sys.modules.get("torch", "absent")}}))
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0, done.stdout + done.stderr
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert found["run_id"] == "light" and found["torch"] is None, found
    assert "grad_spike" in found["kinds"], found
    written = tmp_path / "light.rank0.evidence.json"
    assert json.loads(written.read_text(encoding="utf-8"))["run_id"] == "light"


def test_the_report_of_a_rank_file_runs_offline_with_every_optional_package_blocked(tmp_path):
    """`tensorquill report` of one rank's records file, plain and gzip, with every optional package reading as not
    installed and every network connection refused: both reports are written and no optional package is tried."""
    records = _records(tmp_path)
    code = BLOCK_OPTIONAL + f"""
import json, socket
def refused(*args, **kwargs):
    raise OSError("network refused in this test")
socket.socket.connect = refused
socket.create_connection = refused
socket.getaddrinfo = refused
from pathlib import Path
from tensorquill import evidence_report, sink
plain = Path({str(records)!r})
packed = plain.with_name("other.rank0.jsonl.gz")
packed.write_bytes(sink.gzip_member(plain.read_bytes().replace(b'"light"', b'"other"')))
codes = [evidence_report._main([str(p), "-o", str(p.with_name(p.name.split(".")[0] + "-out"))]) for p in (plain, packed)]
print(json.dumps({{"codes": codes, "attempted": attempted, "loaded": [n for n in {OPTIONAL!r} if n in sys.modules]}}))
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0, done.stdout + done.stderr
    found = json.loads(done.stdout.strip().splitlines()[-1])
    assert found == {"codes": [0, 0], "attempted": [], "loaded": []}, found
    for stem in ("light", "other"):
        report = json.loads((tmp_path / f"{stem}-out.report.json").read_text(encoding="utf-8"))
        assert (report["snapshot"]["source_kind"], report["scope"]["run_id"]) == ("rank_file", stem)
        assert "grad_spike" in {incident["kind"] for incident in report["incidents"]}


def test_the_mcp_server_answers_with_torch_blocked(tmp_path):
    if importlib.util.find_spec("mcp") is None:
        pytest.skip("the mcp package is not installed")
    records = _records(tmp_path)
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "light", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_incidents", "arguments": {}}},
    ]
    code = BLOCK + f"""
from tensorquill import mcp_server
mcp_server.main([{str(records)!r}])
assert sys.modules["torch"] is None
"""
    done = _run(tmp_path, code, stdin="".join(json.dumps(m) + "\n" for m in messages))
    assert done.returncode == 0, done.stdout + done.stderr
    replies = {reply.get("id"): reply for reply in map(json.loads, done.stdout.splitlines())}
    tools = [tool["name"] for tool in replies[2]["result"]["tools"]]
    assert "get_series" in tools and "list_incidents" in tools, tools
    assert replies[3]["result"]["isError"] is False, replies[3]
    assert "grad_spike" in replies[3]["result"]["content"][0]["text"]


def test_a_plain_import_leaves_torch_unimported(tmp_path):
    done = _run(tmp_path, "import sys, tensorquill\nprint(sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.')))")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]", done.stdout


def test_a_plain_import_leaves_olmo_core_unimported_and_only_its_integration_imports_it(tmp_path):
    done = _run(tmp_path, "import sys, tensorquill\nprint(sorted(m for m in sys.modules if m.split('.')[0] == 'olmo_core'))")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]", done.stdout
    package = SRC / "tensorquill"
    importers = sorted(path.relative_to(package).as_posix() for path in package.rglob("*.py")
                       if re.search(r"^\s*(from|import)\s+olmo_core\b", path.read_text(encoding="utf-8"), re.M))
    assert importers == ["integrations/olmo_core.py"], importers


@pytest.mark.parametrize("package", ["tensorquill", "tensorquill.integrations", "tensorquill.readers"])
def test_the_package_and_its_integrations_and_readers_folders_import_no_optional_package(tmp_path, package):
    """`import tensorquill.integrations` and `import tensorquill.readers` import none of their modules: with the
    optional packages blocked, none of them is loaded or tried."""
    done = _run(tmp_path, BLOCK_OPTIONAL + f"""
import json
import {package}
loaded = [m for m in sys.modules if sys.modules[m] is not None]
print(json.dumps(sorted({{m.split(".")[0] for m in loaded + attempted}})))
""")
    assert done.returncode == 0, done.stdout + done.stderr
    loaded = json.loads(done.stdout.strip().splitlines()[-1])
    assert "tensorquill" in loaded, loaded
    forbidden = sorted(set(loaded) & set(OPTIONAL))
    assert not forbidden, " ".join(forbidden)  # a string, since pytest cuts a long list short


def test_an_optional_import_tried_at_load_is_reported_when_the_package_is_absent(tmp_path):
    """A swallowed ImportError leaves nothing in sys.modules. The stand-in package is found before the real one. The
    names are written out here, so one dropped from OPTIONAL goes unreported and fails."""
    names = ("accelerate axolotl cut_cross_entropy deepspeed liger_kernel lightning llamafactory mcp numpy olmo_core "
             "pyarrow pynvml pytest pytorch_lightning torch torchao torchtitan transformer_engine transformers triton "
             "trl unsloth unsloth_zoo").split()
    package = tmp_path / "tensorquill"
    package.mkdir()
    (package / "__init__.py").write_text(
        "".join(f"try:\n    import {name}\nexcept ImportError:\n    pass\n" for name in names))
    with pytest.raises(AssertionError) as reported:
        test_the_package_and_its_integrations_and_readers_folders_import_no_optional_package(tmp_path, "tensorquill")
    assert str(reported.value).splitlines()[0].split() == sorted(names)


MOVED = {
    "tensorquill.lightning": "tensorquill.integrations.lightning",
    "tensorquill.huggingface": "tensorquill.integrations.huggingface",
    "tensorquill.accelerator": "tensorquill.integrations.accelerator",
    "tensorquill.olmo_core": "tensorquill.integrations.olmo_core",
}


def test_the_old_paths_of_the_moved_modules_and_readers_are_gone_and_the_new_ones_found(tmp_path):
    """The four integrations sit under `tensorquill.integrations` and OLMo-core's readers in
    `tensorquill.readers.olmo_core`; no old path is kept, so importing one raises Python's own error naming it. Read
    in the tree beside this file, with torch blocked, so no framework and no torch is imported."""
    done = _run(tmp_path, BLOCK + f"""
import importlib, importlib.util, json
moved = {MOVED!r}
said = {{}}
for old in moved:
    try:
        importlib.import_module(old)
    except ModuleNotFoundError as error:
        said[old] = error.name
found = {{name: importlib.util.find_spec(name) is not None for name in [*moved, *moved.values(), "tensorquill.readers",
                                                                   "tensorquill.readers.olmo_core"]}}
print(json.dumps([said, found]))
""")
    assert done.returncode == 0, done.stdout + done.stderr
    said, found = json.loads(done.stdout.strip().splitlines()[-1])
    assert said == {old: old for old in MOVED}, said
    assert found == {**{old: False for old in MOVED}, **{new: True for new in MOVED.values()},
                     "tensorquill.readers": True, "tensorquill.readers.olmo_core": True}, found
    updates = ast.parse((SRC / "tensorquill" / "capture_updates.py").read_text(encoding="utf-8"))
    assert {"SGDReader", "UpdateReader"} <= {n.name for n in updates.body if isinstance(n, ast.ClassDef)}
    assert _ways_to_the_moved_readers(updates) == []
    readers = ast.parse((SRC / "tensorquill" / "readers" / "olmo_core.py").read_text(encoding="utf-8"))
    there = {n.name for n in readers.body if isinstance(n, ast.ClassDef)}
    assert {"OlmoCoreAttentionReader", "SkipStepAdamWReader"} <= there, there


def _ways_to_the_moved_readers(tree: ast.Module) -> list[str]:
    """What in capture_updates.py could still hand out the two names that left it: any mention of either name (a
    name, an attribute, an import, an alias, a string), an import of the readers package, or a module-level
    __getattr__, which could hand out any name. Read from the source, so it runs with torch blocked."""
    moved = {"SkipStepAdamWReader", "SKIP_STEP_REASONS"}
    found = []
    for node in ast.walk(tree):
        named = {getattr(node, "id", None), getattr(node, "attr", None)}
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            named.add(node.value)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            named.update(n for alias in node.names for n in (alias.name, alias.asname))
            if isinstance(node, ast.Import):
                paths = [alias.name for alias in node.names]
            else:
                base = "tensorquill" + (f".{node.module}" if node.module else "") if node.level else node.module or ""
                paths = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            if any(path == "tensorquill.readers" or path.startswith("tensorquill.readers.") for path in paths):
                found.append(f"line {node.lineno}: imports the readers package")
        if named & moved:
            found.append(f"line {node.lineno}: names {', '.join(sorted(named & moved))}")
    found += [f"line {n.lineno}: a module-level __getattr__" for n in tree.body
              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__getattr__"]
    return found


FIRST = ["readers.olmo_core", "capture_updates", "probe", "integrations.lightning", "integrations.huggingface",
         "integrations.accelerator", "integrations.olmo_core"]
FRAMEWORK = {"integrations.lightning": "lightning", "integrations.huggingface": "transformers",
             "integrations.accelerator": "accelerate", "integrations.olmo_core": "olmo_core"}


@pytest.mark.parametrize("first", FIRST)
def test_no_order_of_importing_the_moved_modules_is_circular(tmp_path, first):
    """Whichever module a fresh interpreter imports first, the readers' module, the update readers, the probe or an
    integration, the others import after it. An integration's row needs its framework."""
    pytest.importorskip("torch")
    if first in FRAMEWORK:
        pytest.importorskip(FRAMEWORK[first])
    rest = [name for name in FIRST if name != first and name not in FRAMEWORK]
    code = "\n".join(f"import tensorquill.{name}" for name in [first, *rest])
    done = _run(tmp_path, code + "\nfrom tensorquill.readers.olmo_core import OlmoCoreAttentionReader, SkipStepAdamWReader\n"
                                  "print('ok')")
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stdout + done.stderr


def test_a_name_that_needs_torch_without_it_raises_one_import_error_naming_the_extra(tmp_path):
    code = BLOCK + """
import json
import tensorquill
said = {}
for name in tensorquill.__all__:
    try:
        getattr(tensorquill, name)
    except ImportError as error:
        said[name] = [type(error).__name__, str(error), error.name, error.__cause__ is None, error.__suppress_context__]
try:
    from tensorquill import init
except ImportError as error:
    said["from-import"] = [type(error).__name__, str(error), error.name, error.__cause__ is None, error.__suppress_context__]
print(json.dumps(said))
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0, done.stdout + done.stderr
    said = json.loads(done.stdout.strip().splitlines()[-1])
    assert set(said) == TORCH_NAMES | {"from-import"}, sorted(said)
    for name, (kind, text, module, no_cause, suppressed) in said.items():
        assert kind == "ImportError" and module == "torch" and no_cause and suppressed, (name, said[name])
        assert "\n" not in text and "pip install 'tensorquill[torch]'" in text, text
    assert said["from-import"][1] == said["init"][1]
    assert "tensorquill.init needs PyTorch" in said["init"][1], said["init"][1]


def test_every_public_name_and_the_old_submodules_resolve_with_torch(tmp_path):
    pytest.importorskip("torch")
    code = """
import sys
import tensorquill
assert "torch" not in sys.modules
assert set(tensorquill.__all__) <= set(dir(tensorquill)), set(tensorquill.__all__) - set(dir(tensorquill))
missing = [name for name in tensorquill.__all__ if getattr(tensorquill, name, None) is None]
assert not missing, missing
import tensorquill.capture
from tensorquill import init, Session
assert init is tensorquill.capture.init and Session is tensorquill.capture.Session
assert tensorquill.batch_hash is tensorquill.data.batch_hash
assert tensorquill.replica_spread is tensorquill.distributed.replica_spread
import torch
session = tensorquill.init(torch.nn.Linear(2, 2), run_id="light", sink=tensorquill.MemorySink(), heartbeat_seconds=None,
                           stack_seconds=None)
try:
    assert isinstance(session, tensorquill.Session), type(session)
finally:
    session.close()
print("ok")
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stdout + done.stderr


@pytest.mark.parametrize("name", FORMERLY_BOUND)
def test_a_submodule_the_eager_import_bound_is_still_an_attribute_after_a_bare_import(tmp_path, name):
    """Examples call `tensorquill.capture._select_layers` after a bare `import tensorquill`: every submodule that
    import used to bind is still found as an attribute, imported on first use."""
    pytest.importorskip("torch")
    done = _run(tmp_path, f"import tensorquill, types\nassert isinstance(tensorquill.{name}, types.ModuleType)\n"
                          f"assert tensorquill.{name}.__name__ == 'tensorquill.{name}'\nprint('ok')")
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stdout + done.stderr


def test_with_torch_already_imported_the_capture_modules_load_at_the_import_and_not_at_init(tmp_path):
    """A training script imports torch first: the capture modules and torch's compiler are then loaded by
    `import tensorquill`, as before the names became lazy, so nothing of torch's is imported inside `init`. torch's
    compiler settings read the working folder when imported, and with the folder deleted before `init` that import
    raised out of `init` in three CI jobs on Dec 10, 2026 (`test_output_folder_fallback.py` holds the run itself)."""
    code = """
import sys
import torch
assert "torch._dynamo" not in sys.modules
import tensorquill
loaded = set(sys.modules)
assert {"tensorquill.capture", "tensorquill.data", "tensorquill.distributed", "tensorquill.preflight"} <= loaded
assert "torch._dynamo" in loaded
assert all(name in vars(tensorquill) for name in %r)
tensorquill.init(torch.nn.Linear(2, 1), run_id="bound", endpoint=None).close()
assert not [name for name in set(sys.modules) - loaded if name.startswith("torch._dynamo")]
print("ok")
""" % (sorted(TORCH_NAMES),)
    done = _run(tmp_path, code)
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stderr[-2000:]


def test_a_torch_that_fails_under_the_capture_modules_fails_at_first_use_not_at_the_import(tmp_path):
    """A torch in `sys.modules` that the capture modules cannot load from (here an empty module of that name): the
    binding at the import is given up without raising, the readers work, and the first use raises the failure."""
    code = """
import sys, types
sys.modules["torch"] = types.ModuleType("torch")
import tensorquill
assert "init" not in vars(tensorquill) and callable(tensorquill.build_evidence)
try:
    tensorquill.init
except Exception as error:
    print("raised", type(error).__name__)
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0 and done.stdout.startswith("raised "), done.stderr[-2000:]


def test_an_unknown_name_is_still_an_attribute_error(tmp_path):
    done = _run(tmp_path, "import tensorquill\nprint(hasattr(tensorquill, 'no_such_name'), 'lightning' in dir(tensorquill))")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "False False", done.stdout


def test_the_imports_a_type_checker_reads_name_exactly_the_lazy_names():
    """The names of `_LAZY` are bound at run time by `__getattr__`, which a type checker or an editor cannot follow:
    they read the imports under `TYPE_CHECKING` in `__init__.py`. A name added to one and not the other would be
    missing for one of the two readers (added at the join of the packaging lane, Dec 10, 2026)."""
    import ast

    import tensorquill

    tree = ast.parse(Path(tensorquill.__file__).read_text())
    blocks = [node for node in tree.body if isinstance(node, ast.If) and getattr(node.test, "id", "") == "_TYPE_CHECKING"]
    assert len(blocks) == 1
    seen = {alias.name: "." + node.module for node in blocks[0].body for alias in node.names}
    assert seen == tensorquill._LAZY


def test_the_readers_load_no_package_of_an_extra(tmp_path):
    """Importing the readers loads or tries neither torch nor pyarrow nor another package of an extra: each is loaded
    inside the function that needs it."""
    done = _run(tmp_path, BLOCK_OPTIONAL + f"""
import json
before = set(sys.modules)
for name in {READERS!r}:
    __import__("tensorquill." + name)
loaded = sorted({{m.split(".")[0] for m in [*set(sys.modules) - before, *attempted]}})
print(json.dumps(loaded))
""")
    assert done.returncode == 0, done.stdout + done.stderr
    loaded = json.loads(done.stdout.strip().splitlines()[-1])
    assert "tensorquill" in loaded, loaded
    forbidden = sorted(set(loaded) & set(OPTIONAL))
    assert not forbidden, " ".join(forbidden)


def test_attention_reader_imports_and_boundaries(tmp_path):
    done = _run(tmp_path, BLOCK + """
sys.modules['transformers'] = sys.modules['flash_attn'] = None
from tensorquill.readers.huggingface import HuggingFaceAttentionReader
from tensorquill.readers.flash_attn import FlashAttentionReader
assert 'torch' not in {k for k, v in sys.modules.items() if v is not None}
""")
    assert done.returncode == 0, done.stderr
    core = (SRC / "tensorquill" / "probe.py").read_text()
    for mark in ("_attn_implementation", "flash_attn", "_flash_fn", "flash_attention_", "FlashAttention",
                 "HuggingFaceAttentionReader", "olmo_core"):
        assert mark not in core


def test_checkpoint_reader_boundaries_without_torch(tmp_path):
    done = _run(tmp_path, BLOCK + """
sys.modules.update(dict.fromkeys(('lightning', 'peft', 'accelerate', 'transformers')))
from tensorquill.readers.huggingface import HuggingFaceCheckpointReader
from tensorquill.readers.accelerate import AccelerateCheckpointReader
from tensorquill.readers.lightning import LightningCheckpointReader
from tensorquill.readers.peft import PeftCheckpointReader
from tensorquill.data_checks import _layout
for reader, note, facts in (
    (LightningCheckpointReader, {'other':['pytorch-lightning_version']}, {'rng_optional':True}),
    (AccelerateCheckpointReader, {'components':{'rng':{'files':['random_states_0.pkl']}}}, {'data_optional':True}),
    (HuggingFaceCheckpointReader, {'components':{'data':{'files':['trainer_state.json']}},
                                   'counters':{'global_step':7}}, {'steps_completed':7}),
):
    assert reader.layout(note, read_json=None) == facts
    assert _layout(note) == facts
    assert _layout(dict(note, layout={})) == {}
assert PeftCheckpointReader.name == 'peft'
assert 'torch' not in {k for k, v in sys.modules.items() if v is not None}
""")
    assert done.returncode == 0, done.stderr
    for module in ("capture", "data", "data_checks"):
        core = (SRC / "tensorquill" / (module + ".py")).read_text()
        for mark in ("trainer_state.json", "pytorch-lightning_version", "adapter_config.json",
                     "peft_config", "active_adapter", "random_states_", '"loops"'):
            assert mark not in core


def test_dataset_and_loader_marks_belong_to_their_readers(tmp_path):
    code = BLOCK + """
for module in ("datasets", "torchdata", "transformers", "accelerate", "peft", "lightning"):
    sys.modules[module] = None
from types import SimpleNamespace
import tensorquill.readers
from tensorquill.readers.huggingface import HuggingFaceDatasetReader
from tensorquill.readers.torchdata import TorchDataCheckpointReader
from tensorquill import build_evidence
assert HuggingFaceDatasetReader.read(SimpleNamespace(_fingerprint="x"), fields=("revision",)) == {"revision": "x"}
assert TorchDataCheckpointReader.data_state({"_num_yielded": 1}) is True
assert "incidents" in build_evidence([{"rank":0,"attempt":1,"step":1,"checkpoint":{"load":{"components":{}}}}])
assert sys.modules["torch"] is None
"""
    done = _run(tmp_path, code)
    assert done.returncode == 0, done.stderr
    package = SRC / "tensorquill"
    tree = ast.parse((package / "data.py").read_text())
    marks = {"_fingerprint", "builder_name", "config_name", "_num_yielded", "_sampler_iter_yielded"}
    assert not [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and node.value in marks]
    # The child-name heuristic must not fetch a vocabulary of library counters.
    assert not any(isinstance(node, ast.Compare) and isinstance(node.left, ast.Name)
                   and node.left.id == "child_key" and isinstance(node.ops[0], ast.In)
                   for node in ast.walk(tree))
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "dataset_info")
    assert not [node for node in ast.walk(helper) if isinstance(node, ast.Constant)
                and node.value in {"dataset_name", "info"}]
    from types import SimpleNamespace
    from tensorquill.data import dataset_info

    decoy = SimpleNamespace(info=SimpleNamespace(builder_name="a", config_name="b"), dataset_name="c",
                            _fingerprint="d", split="e")
    assert dataset_info(decoy, dataset_readers=[]) is None
    assert dataset_info(decoy) == {"name": "a", "config": "b", "revision": "d", "split": "e", "origin": "observed"}


def test_torchtitan_imports_are_local_to_the_factory(tmp_path):
    done = _run(tmp_path, BLOCK + """
import tensorquill
from tensorquill.integrations.torchtitan import build_trainer
assert callable(build_trainer)
assert "torchtitan" not in sys.modules
""")
    assert done.returncode == 0, done.stdout + done.stderr
    package = SRC / "tensorquill"
    found = set()
    for path in package.rglob("*.py"):
        if "torchtitan" not in path.read_text():
            continue
        tree = ast.parse(path.read_bytes())
        inside = {node for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
                  for stmt in fn.body for node in ast.walk(stmt)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name.split(".")[0] == "torchtitan" for name in names):
                assert node in inside, (path, node.lineno)
                found.add(path.relative_to(package).as_posix())
    assert found == {"integrations/torchtitan.py"}


UNSLOTH_LIKE = """
from transformers import Trainer
from transformers.models.llama import modeling_llama
def _fast_inner_training_loop(self, *args, **kwargs):
    raise AssertionError("not run")
Trainer._inner_training_loop = _fast_inner_training_loop
modeling_llama.LlamaAttention.forward = lambda self, *args, **kwargs: None
"""


@pytest.mark.parametrize("planted", [pytest.param("", id="alone"), pytest.param("import unsloth\n", id="planted")])
def test_the_trainer_callback_neither_loads_nor_patches_unsloth(tmp_path, planted):
    """The callback's module and a callback made from it leave Unsloth unimported and untried, and the Trainer and
    Llama methods Unsloth replaces as they were. A stand-in `unsloth` that replaces two of them, as Unsloth does, is
    found first, so the planted import shows that both are seen."""
    for name in ("transformers", "accelerate"):  # what the callback's module imports
        if importlib.util.find_spec(name) is None:
            pytest.importorskip(name, reason=f"could not import '{name}': No module named '{name}'")
    (tmp_path / "unsloth").mkdir()
    (tmp_path / "unsloth" / "__init__.py").write_text(UNSLOTH_LIKE)
    done = _run(tmp_path, f"""
import json, sys
attempted = []
class Seen:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("unsloth", "unsloth_zoo"):
            attempted.append(name)
        return None
sys.meta_path.insert(0, Seen())
sys.path.insert(0, {str(tmp_path)!r})
from transformers import Trainer
from transformers.models.llama import modeling_llama
def names():
    return [Trainer._inner_training_loop.__qualname__, Trainer.training_step.__qualname__,
            modeling_llama.LlamaAttention.forward.__qualname__, modeling_llama.LlamaDecoderLayer.forward.__qualname__,
            modeling_llama.LlamaModel.forward.__qualname__, modeling_llama.LlamaForCausalLM.forward.__qualname__]
before = names()
import tensorquill
from tensorquill.integrations.huggingface import TensorQuillCallback
from tensorquill.integrations.unsloth import monitor
{planted}TensorQuillCallback(run_id="unsloth-guard").close()
with monitor(object(), enabled=False) as status:
    assert status == {{"attached": False, "reason": "disabled"}}
loaded = sorted(m for m in sys.modules if m.split(".")[0] in ("unsloth", "unsloth_zoo"))
print(json.dumps(dict(attempted=attempted, loaded=loaded, before=before, after=names())))
""")
    assert done.returncode == 0, done.stdout + done.stderr
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    if planted:
        assert seen["attempted"] and seen["loaded"] == ["unsloth"] and seen["after"] != seen["before"], seen
        return
    assert seen["attempted"] == [] and seen["loaded"] == [], seen
    assert seen["after"] == seen["before"], seen
