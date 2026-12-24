"""CPU contracts for the optional Axolotl CLI exercise in _axolotl_sft_probe.py."""

import copy
from importlib import import_module
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType

import pytest
import torch

import tensorquill as tq
from tensorquill.evidence import RankJudge, resolve_attempts

SDK = Path(__file__).resolve().parents[1]
EXAMPLE = SDK / "examples" / "axolotl_sft_lora.py"
PLAN = dict(microbatches=2, rows=2, updates=5, tail="flush", scope="rank")
FAULTS = {2: "nan", 5: "inf", 6: "-inf"}


def plugin(monkeypatch):
    """Read the actual constructor arguments without installing either framework."""
    base = ModuleType("axolotl.integrations.base")
    base.BasePlugin = object
    hf = ModuleType("tensorquill.integrations.huggingface")
    hf.TensorQuillCallback = dict
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setitem(sys.modules, hf.__name__, hf)
    monkeypatch.setenv("TQ_RECIPE_RUN_ID", "axolotl-check")
    instance = runpy.run_path(str(EXAMPLE))["TensorQuillPlugin"]()
    callback, = instance.add_callbacks_pre_trainer(None, None)
    return callback


def test_axolotl_plugin_is_opt_in(monkeypatch):
    assert plugin(monkeypatch) == dict(run_id="axolotl-check", batch_stats=True, shift_labels=True,
                                       batch_plan=PLAN, metrics=True, record_folder=True)
    yaml = EXAMPLE.with_suffix(".yaml").read_text()
    assert yaml.count("axolotl_sft_lora.TensorQuillPlugin") == 1
    assert "pad_to_sequence_len: false" in yaml and "torch_compile: true" in yaml


def test_axolotl_import_without_optional_packages():
    subprocess.run([sys.executable, "-I", "-S", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
import tensorquill
import tensorquill.readers.huggingface
import tensorquill.readers.peft
assert not {"torch", "axolotl", "transformers", "accelerate", "peft", "trl"} & sys.modules.keys()
""", str(SDK / "src")], check=True)


def steps(rows):
    return [r for r in rows if r.get("seq") is None]


def replay(rows):
    """Always give the judge all attempts, including superseded suffixes."""
    whole = tq.build_evidence(rows)
    for i in range(1, len(rows) + 1):
        judge = RankJudge()
        prefix = rows[:i]
        assert judge.feed_all(lambda: (prefix[k:k + 2] for k in range(0, i, 2))) == "ok"
        assert judge.evidence() == tq.build_evidence(prefix)
    return whole


def check_counts(rows):
    assert rows[0]["batch_plan"]["plan"] == PLAN
    for row in rows:
        group, = row["batch_units"]["groups"]
        assert row["microbatches"] == group["n"] == group["rows"] == 2
        assert group["examples"] is None
        data = row["data"]
        assert data["batches_counted"] == data["train_batches"] == 2
        assert data["batch_hash"] == tq.batch_hash([2*row["step"]], [2*row["step"]+1])
        assert data["label_convention"] == "causal_lm_shifted"
        assert (data["input_tokens"], data["pad_tokens"], data["loss_tokens"]) == (64, 0, 56)
        assert [(b["input_tokens"], b["loss_tokens"]) for b in data["microbatches"]] == [(24, 20), (40, 36)]


def check_terms(train, terms):
    assert len(terms) == 2 * len(train)
    for i, row in enumerate(train):
        value = terms[2*i] + terms[2*i+1]
        expected = value.item() if value.isfinite() else str(value.item())
        assert tq.training_loss(row) == dict(name="train/loss", contributions=2, value=expected)
        assert row["scalars"]["train/loss"] == expected


def check_dropped(rows):
    train = steps(rows)
    missing = train[1]
    assert missing["microbatches_noted"] == 1 and "microbatches" not in missing
    assert missing["batch_units"]["groups"] == []
    assert tq.training_loss(missing)["contributions"] == 2
    check_counts([train[0], *train[2:]])
    plan = tq.build_evidence(rows)["batch_plan"]
    for category in ("grouping", "units"):
        assert plan["categories"][category] == dict(state="unavailable", compared=4, not_checked=["batch_count_unknown"])
    assert plan["observed"]["rows"] is None and plan["observed"]["microbatches"] is None


def check_owner(trace):
    assert trace.get("owner_preserved") and trace.get("fresh_reuse")


def check_activation(layer, first, last):
    a, b = first.double(), last.double()
    expected = dict(mean=b.mean(), std=b.std(), abs_max=max(a.abs().amax(), b.abs().amax()),
                    zero_frac=(b == 0).double().mean())
    for key, value in expected.items():
        torch.testing.assert_close(layer[key], value.item(), atol=1e-6, rtol=1e-5)


def check_ranges(phases, start, stop, *, save_every=2):
    expected = {"initialization", "close", *(f"update-{i}" for i in range(start, stop))}
    expected.update(f"checkpoint-{i}" for i in range(start + 1, stop + 1) if i % save_every == 0 or i == 5)
    assert expected <= phases, expected - phases


def check_loss(rows, terms, faults):
    """Compare independent backward terms with durable records and receiver verdicts."""
    train = steps(rows)
    assert [r["step"] for r in train] == list(range(5))
    assert len(terms) == 10
    assert {i: str(t.item()) for i, t in enumerate(terms) if not t.isfinite()} == faults
    check_terms(train, terms)
    evidence = replay(rows)
    plain = tq.build_evidence(train)
    for key in ("training_loss", "kind_checks", "incidents"):
        assert evidence[key] == plain[key]
    assert evidence["kind_checks"]["non_finite"]["records"] == 5
    judge = RankJudge()
    assert judge.feed(rows) == "ok" and judge.max_step == 4
    late = next(r for r in rows if r.get("seq") is not None and "eval/loss" in r["scalars"])
    future = dict(late, step=1000, seq=1 + max(r["seq"] for r in rows if r.get("seq") is not None),
                  scalars={"forecast": "inf"})
    assert judge.feed([future]) == "ok" and judge.max_step == 4
    result = judge.evidence()
    assert result["training_loss"]["known"] == 5
    for key in ("training_loss", "kind_checks", "incidents"):
        assert result[key] == plain[key]
    hits = [i for i in evidence["incidents"] if i["kind"] == "non_finite"]
    if faults:
        first, = hits
        assert first["step"] == min(faults) // 2
        assert first["training_loss"] == tq.training_loss(train[first["step"]])
        assert first["gradients"] == first["layers"] == []
    else:
        assert not hits
    assert terms[-2].isfinite() and terms[-1].isfinite()


def check_restart(rows, start):
    train = steps(rows)
    assert [r["step"] for r in train] == [*range(5), *range(start, 5)]
    assert len({r["run_id"] for r in rows}) == 1
    a, b = train[0]["attempt"], train[5]["attempt"]
    assert a != b and [r["attempt"] for r in train] == [a]*5 + [b]*(5-start)
    assert [r for r in rows if "load" in r.get("checkpoint", {})] == [train[5]]
    assert not any({"save", "more_saves"} & r.get("checkpoint", {}).keys() for r in rows)
    assert [r for r in rows if "resume_position" in r] == [train[5]]
    assert tq.resume_position(train[5]) == dict(source="trainer", trainer_next_step=start, next_step=start)
    evidence = replay(rows)
    assert steps(resolve_attempts(rows)) == train[:start] + train[5:]
    assert evidence["training_loss"]["known"] == 5
    assert not any(hit["kind"] == "non_finite" for hit in evidence["incidents"])


def loop(options, *, start=0, folder=None, faults=None, notes=True, explicit=False, omit=None):
    from tensorquill.readers.huggingface import HuggingFaceCheckpointReader, HuggingFaceDatasetReader
    from tensorquill.readers.peft import PeftCheckpointReader

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    terms = []
    selection = dict(checkpoint_readers=[HuggingFaceCheckpointReader, PeftCheckpointReader],
                     dataset_readers=[HuggingFaceDatasetReader]) if explicit else {}
    if start:
        selection["resume_state"] = tq.RestoredProgress(trainer_next_step=start)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "loop.jsonl"
        with tq.init(model, sink=tq.JsonlSink(path), quiet=True, run_id=options["run_id"],
                     batch_plan=options["batch_plan"] if notes else None, **selection) as session:
            if start:
                session.checkpoint_files(folder, event="load", record_folder=options["record_folder"])
            fetched = [torch.arange(n)[None] for n in (24, 40)*6]
            for i in range(2*start, 10):
                ids = fetched[i]
                labels = ids.clone()
                labels[:, :4] = -100
                if i == omit:
                    session.record_microbatches("unknown")
                elif notes:
                    session.data([i], batch=dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids)),
                                 shift_labels=options["shift_labels"], batch_units={"rows": 1})
                term = model(ids.float().T).mean().square() / 2 + float((faults or {}).get(i, 0))
                term.backward()
                terms.append(term.detach())
                session.record_training_loss(term, log=True)
                if i % 2:
                    assert model.weight.grad.isfinite().all()
                    optimizer.step()
                    optimizer.zero_grad()
            session.log({"eval/loss": float("nan")}, step=0)
            session.log({"future": float("inf")}, step=999)
        return [json.loads(line) for line in path.read_text().splitlines()], terms


@pytest.mark.parametrize("faults", [{}, {2: "nan"}, {5: "inf"}, {6: "-inf"}, FAULTS])
def test_axolotl_filtered_loss(monkeypatch, faults):
    rows, terms = loop(plugin(monkeypatch), faults=faults)
    assert [r["step"] for r in rows if "seq" in r] == [0, 999]
    assert tq.training_loss(rows[-1])["reason"] == "scalar-only record"
    check_loss(rows, terms, faults)
    broken = copy.deepcopy(rows)
    broken[1]["training_loss"]["contributions"] = 1
    with pytest.raises(AssertionError):
        check_loss(broken, terms, faults)


def test_axolotl_batch_plan(monkeypatch):
    opts = plugin(monkeypatch)
    rows, _ = loop(opts)
    check_counts(steps(rows))
    plan = tq.build_evidence(rows)["batch_plan"]
    assert plan["observed"]["rows"] == plan["observed"]["microbatches"] == 10
    assert plan["updates"]["attempted"] == 5 and plan["updates"]["unknown"] == 5
    dropped, terms = loop(opts, omit=2)
    check_dropped(dropped)
    check_loss(dropped, terms, {})
    dropped, _ = loop(opts, notes=False)
    assert all("microbatches" not in r and tq.training_loss(r)["contributions"] == 2 for r in steps(dropped))
    old = dict(rows[0])
    del old["training_loss"]
    assert tq.training_loss(old) == dict(state="not_checked", reason="no identified training loss")


def checkpoint(folder, start):
    (folder / "trainer_state.json").write_text(json.dumps({"global_step": start}))
    (folder / "optimizer.pt").touch()


def test_axolotl_public_loop_parity(monkeypatch, tmp_path):
    opts = plugin(monkeypatch)
    checkpoint(tmp_path, 1)
    default = None
    for explicit in (False, True):
        rows, terms = loop(opts, start=1, folder=tmp_path, faults=FAULTS, explicit=explicit)
        train = steps(rows)
        check_counts(train)
        assert tq.resume_position(train[0])["source"] == "trainer"
        assert [r["step"] for r in train if "checkpoint" in r] == [1]
        assert train[0]["checkpoint"]["load"]["layout"]["steps_completed"] == 1
        assert [tq.training_loss(r)["value"] for r in train] == ["nan", "inf", "-inf", (terms[-1]+terms[-2]).item()]
        if explicit:
            assert train[0]["checkpoint"] == default
        else:
            default = train[0]["checkpoint"]


def test_axolotl_checkpoint_reader_refusal(tmp_path):
    from tensorquill.readers.huggingface import HuggingFaceCheckpointReader

    class Refuse:
        name = "restricted"

        @staticmethod
        def file_component(filename):
            return "unreadable counter" if filename == "trainer_state.json" else None

    checkpoint(tmp_path, 1)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), auto_step=False, sink=sink, quiet=True,
                 checkpoint_readers=[Refuse, HuggingFaceCheckpointReader]) as session:
        with pytest.warns(RuntimeWarning, match="checkpoint reader restricted"):
            session.checkpoint_files(tmp_path, event="load")
        session.step()
    note = sink.records[0]["checkpoint"]["load"]
    reason = "checkpoint reader restricted (file_component): unreadable counter"
    assert note["layout"] == {} and note["contents"] == dict(state="unavailable", why=reason)
    assert note["components"] == {"optimizer": {"files": ["optimizer.pt"]}}
    assert any(n["check"] == "resume_state" and n["reason"] == reason
               for n in tq.build_evidence(sink.records)["not_checked"])


@pytest.mark.parametrize("start", [4, 2, 1])
def test_axolotl_resume_and_rollback(monkeypatch, tmp_path, start):
    opts = plugin(monkeypatch)
    rows, old_terms = loop(opts, faults=FAULTS if start == 1 else None)
    checkpoint(tmp_path, start)
    suffix, terms = loop(opts, start=start, folder=tmp_path)
    check_restart(rows + suffix, start)
    check_terms(steps(suffix), terms)
    for fixture, reference in ((steps(suffix), terms), (steps(rows)[:2], old_terms[:4])):
        for key, value in [("contributions", 1), ("value", -5.)]:
            broken = copy.deepcopy(fixture)
            broken[0]["training_loss"][key] = value
            with pytest.raises(AssertionError):
                check_terms(broken, reference)


def test_axolotl_capture_lifecycle(monkeypatch):
    opts = plugin(monkeypatch)
    entered, release = Event(), Event()

    class Paused(tq.MemorySink):
        def write(self, records):
            entered.set()
            assert release.wait(10)
            super().write(records)

    model = torch.nn.Linear(1, 1)
    sink = Paused()
    session = tq.init(model, quiet=True, sink=sink, run_id=opts["run_id"], auto_step=False)
    hooks = tuple(model._forward_hooks)
    model(torch.ones(1, 1)).sum().backward()
    session.step()
    with ThreadPoolExecutor(2) as pool:
        flush = pool.submit(session.flush)
        try:
            assert entered.wait(5)
            close = pool.submit(session.close)
            other, _ = loop(opts)
            check_counts(steps(other))
        finally:
            release.set()
        flush.result(timeout=10)
        close.result(timeout=10)
    assert hooks and hooks == tuple(model._forward_hooks)
    assert [r["step"] for r in sink.records] == [0]


def check_returns(trace, *, padded=False):
    assert trace["dynamic"] is None
    compiled = trace["compiled"]
    assert compiled and all(i in (0, 1) for i in compiled), "new specialization"
    assert len(trace["regions"]) == len(compiled)
    observed = []
    for call, graph, shapes in trace["returned"]:
        assert 0 <= graph < len(compiled) and compiled[graph] <= call < 10, "call before compilation"
        ops = trace["regions"][graph]
        if (ops.count("linear"), ops.count("scaled_dot_product_attention"), ops.count("silu")) == (22, 2, 2):
            n = 64 if padded else (24, 40)[call % 2]
            assert [1, n, 128] in shapes, "missing compiled training shape"
            observed.append((call, ops))
    assert [i for i, _ in observed] == list(range(10)), "missing compiled training shape"
    assert all(ops == observed[0][1] for _, ops in observed), "different model regions"
    returned = {(call, graph) for call, graph, _ in trace["returned"]}
    assert all((call, graph) in returned for graph, call in enumerate(compiled)), "compiled graph did not return"


def check_frames(trace):
    frames = trace["frames"]
    failures = trace.get("suppressed", [])
    assert frames["total"] == frames["ok"] + len(failures) and frames["ok"] > 0, (
        "not all frames converted", frames)
    if not failures:
        return failures

    gradient = "requires_grad_() intermediate leaked as output"
    generator = "Attempt to trace generator"
    expected = [
        ("peft.peft_model", 2390, "forward", gradient),
        ("peft.peft_model", 1034, "_enable_peft_forward_hooks", generator),
        ("peft.tuners.lora.model", 557, "_enable_peft_forward_hooks", generator),
        ("transformers.utils.generic", 1157, "wrapper", gradient),
        ("transformers.utils.output_capturing", 326, "wrapper", "Reconstruction failure"),
    ]
    assert len(failures) == len(expected)
    for failure, (module, line, function, reason) in zip(failures, expected, strict=True):
        kind, cause, stack, source, first, name = failure
        assert (kind, source, first, name) == ("Unsupported", import_module(module).__file__, line, function)
        assert cause.partition("\n")[0] == reason
        if reason == "Reconstruction failure":
            assert "Developer debug context: DictIterator()" in cause
        assert stack.startswith(f"WON'T CONVERT {function} {source} line {line} ")
        assert "Traceback (most recent call last):" in stack and "tensorquill" not in (cause + stack).lower()
    return failures


def check_graphs(first, *controls):
    check_returns(first)
    failures = check_frames(first)
    if failures:
        assert len(controls) == 3, "native skips require two off runs, capture and restored shapes"
    for trace in controls:
        check_returns(trace)
        assert check_frames(trace) == failures
        assert trace["frames"] == first["frames"]
        assert trace["regions"] == first["regions"]


def graph_trace():
    return dict(dynamic=None, frames={"total": 2, "ok": 2}, compiled=[0, 1],
                regions=[("linear",) * 22 + ("scaled_dot_product_attention", "silu") * 2] * 2,
                returned=[(i, i % 2, [[1, n, 128]]) for i, n in enumerate((24, 40)*5)])


def test_axolotl_dynamic_compile_two_lengths():
    trace = graph_trace()
    check_graphs(trace)
    trace["returned"][0] = (0, 1, trace["returned"][0][2])
    with pytest.raises(AssertionError, match="before compilation"):
        check_graphs(trace)
    trace = graph_trace()
    trace["regions"][0] = ("attention_mask",)
    with pytest.raises(AssertionError, match="missing compiled training shape"):
        check_graphs(trace)
    trace = graph_trace()
    trace["frames"]["ok"] -= 1
    with pytest.raises(AssertionError, match="not all frames converted"):
        check_graphs(trace)
    trace = graph_trace()
    trace["compiled"].append(2)
    with pytest.raises(AssertionError, match="new specialization"):
        check_graphs(trace)


def test_contract_rejects_trace():
    trace = graph_trace()
    trace["returned"].pop()
    with pytest.raises(AssertionError, match="missing compiled training shape"):
        check_returns(trace)
    trace = graph_trace()
    for _, _, shapes in trace["returned"]:
        shapes[0][1] = 64
    with pytest.raises(AssertionError, match="missing compiled training shape"):
        check_graphs(trace)
    check_graphs(graph_trace())


def test_axolotl_only_identical_native_skips_are_accepted(monkeypatch, tmp_path):
    origins = [
        ("peft.peft_model", 2390, "forward", "requires_grad_() intermediate leaked as output"),
        ("peft.peft_model", 1034, "_enable_peft_forward_hooks", "Attempt to trace generator"),
        ("peft.tuners.lora.model", 557, "_enable_peft_forward_hooks", "Attempt to trace generator"),
        ("transformers.utils.generic", 1157, "wrapper", "requires_grad_() intermediate leaked as output"),
        ("transformers.utils.output_capturing", 326, "wrapper", "Reconstruction failure"),
    ]
    trace = graph_trace()
    trace["frames"] = {"total": 45, "ok": 40}
    trace["suppressed"] = []
    for name, line, function, reason in origins:
        module = ModuleType(name)
        module.__file__ = str(tmp_path / (name.replace(".", "/") + ".py"))
        monkeypatch.setitem(sys.modules, name, module)
        if line == 326:
            reason += "\n  Developer debug context: DictIterator()"
        stack = f"WON'T CONVERT {function} {module.__file__} line {line} \ndue to: \nTraceback (most recent call last):\n"
        trace["suppressed"].append(("Unsupported", reason, stack + reason, module.__file__, line, function))

    copies = [copy.deepcopy(trace) for _ in range(4)]
    check_graphs(*copies)
    for field, change in enumerate(["BackendCompilerFailed", "Unknown failure", "tensorquill/capture.py",
                                    "/shadow/peft/peft_model.py", 2391, "other"]):
        broken = copy.deepcopy(trace)
        row = list(broken["suppressed"][0])
        row[field] = change
        broken["suppressed"][0] = tuple(row)
        with pytest.raises(AssertionError):
            check_graphs(*(copy.deepcopy(broken) for _ in range(4)))
    for index in range(4):
        changed = copy.deepcopy(copies)
        row = list(changed[index]["suppressed"][0])
        row[2] += "\nextra frame"
        changed[index]["suppressed"][0] = tuple(row)
        with pytest.raises(AssertionError):
            check_graphs(*changed)
    for count in (4, 6):
        bad = copy.deepcopy(trace)
        bad["suppressed"] = (bad["suppressed"] * 2)[:count]
        bad["frames"]["total"] = 40 + count
        with pytest.raises(AssertionError):
            check_graphs(bad, bad, bad, bad)
    with pytest.raises(AssertionError):
        check_graphs(trace, trace, trace, graph_trace())


def test_axolotl_probe_imports_the_active_sdk(tmp_path):
    (tmp_path / "tensorquill.py").write_text("raise RuntimeError('shadowed SDK')")
    script = """
import runpy, sys
from pathlib import Path
probe = sys.argv[1]
sys.argv = [probe, "--help"]
try:
    runpy.run_path(probe, run_name="__main__")
except SystemExit as e:
    assert e.code == 0
import tensorquill
assert Path(tensorquill.__file__).resolve() == Path(probe).parents[1] / "src/tensorquill/__init__.py"
"""
    clean = tmp_path / "clean"
    clean.mkdir()
    for path in ("", str(tmp_path)):
        subprocess.run([sys.executable, "-c", script, str(Path(__file__).with_name("_axolotl_sft_probe.py"))],
                       cwd=clean, env=dict(os.environ, PYTHONPATH=path), check=True)


def test_axolotl_live_activation_and_owner_evidence():
    a = torch.tensor([1., -4.])
    b = torch.tensor([1., 0.])
    summary = dict(mean=.5, std=2**-.5, abs_max=4., zero_frac=.5)
    check_activation(summary, a, b)
    with pytest.raises(AssertionError):
        check_activation(summary, a+1, b)
    for field in ("owner_preserved", "fresh_reuse"):
        with pytest.raises(AssertionError):
            check_owner({field: True})


def test_axolotl_cuda_requires_observed_ranges():
    phases = {"initialization", "close", "checkpoint-2", "checkpoint-4", "checkpoint-5",
              *(f"update-{i}" for i in range(5))}
    check_ranges(phases, 0, 5)
    for phase in phases:
        with pytest.raises(AssertionError):
            check_ranges(phases - {phase}, 0, 5)
