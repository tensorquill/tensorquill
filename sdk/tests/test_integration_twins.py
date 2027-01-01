"""Integration parity (Dec 2026). Compare every CPU record with a public PyTorch loop."""

import json
import math
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest


def comparable_records(path):
    """Keep the order and every field, normalizing only clock readings after validating them."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows
    attempt = rows[0]["attempt"]
    assert type(attempt) is int and attempt > 0
    for row in rows:
        # attempt is the session start in Unix milliseconds. ts is the wall time of this record.
        assert type(row["attempt"]) is int and row["attempt"] == attempt
        assert type(row["ts"]) is float and math.isfinite(row["ts"]) and row["ts"] > 0
        row["attempt"] = row["ts"] = None
        # Loader fetch duration and elapsed training time vary with host scheduling.
        for key in ("data_wait", "step_time"):
            if key in row:
                assert type(row[key]) is float and math.isfinite(row[key]) and row[key] >= 0
                row[key] = None
    return rows


def exact(rows):
    """Each record's JSON text: comparing the dicts would accept true in place of 1."""
    return [json.dumps(row, sort_keys=True) for row in rows]


def assert_same_records(actual, plain):
    from tensorquill.evidence_provenance import provenance_summary

    rows = comparable_records(actual)
    expected = comparable_records(plain)
    assert len(rows) == len(expected)
    for index, (record, reference) in enumerate(zip(rows, expected)):
        # Comparing dicts directly would accept true in place of 1, even inside a batch reference.
        assert json.dumps(record, sort_keys=True) == json.dumps(reference, sort_keys=True), f"record {index}"
    found = provenance_summary(None, rows)
    reference = provenance_summary(None, expected)
    assert json.dumps(found, sort_keys=True) == json.dumps(reference, sort_keys=True)
    return rows


def assert_same_guidance(actual, plain):
    """A loss that is not finite on the last update gives the same guidance whichever loop wrote the record: the
    typed fields are all it reads. The attempt and the clock, which differ between two processes, are set alike."""
    from tensorquill import build_evidence
    from tensorquill import evidence_guidance

    found = []
    for path in (actual, plain):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for index, row in enumerate(rows):
            row["attempt"], row["ts"] = 1, float(index)
        last = [row for row in rows if "seq" not in row][-1]
        last["training_loss"]["value"] = "nan"
        guidance, = [g for g in evidence_guidance._read_guidance(build_evidence(rows), sanitize=str)
                     if g is not None and g["kind"] == "non_finite"]
        assert guidance["location"]["step"] == last["step"] and guidance["location"]["attempt"] == 1
        assert {f["source_field"]: f["value"] for f in guidance["observed"]["facts"]}["training_loss.value"] == "nan"
        found.append(json.dumps(guidance, sort_keys=True))
    assert found[0] == found[1]
    return json.loads(found[0])


def assert_same_training(actual, plain):
    rows = assert_same_records(actual, plain)
    assert_same_guidance(actual, plain)
    assert [row["step"] for row in rows] == [0, 1, 2]
    assert [r["training_loss"]["contributions"] for r in rows] == [2, 2, 2]
    for row in rows:
        assert row.get("seq") is None and row["layers"] and row["grad_norms"]
        assert row["clip_grad_norm"] > 0.05 and row["scalars"]["train/loss"] > 0
        assert row["lr"] == [0.01] and "data_wait" in row
        assert ("step_time" in row) == (row["step"] > 0)
    return rows


def assert_saved_metadata(path, *, auto_step=False, updates=False, data_wait=False, pinned_flush="default"):
    # Inspect the file directly so a reader cannot hide a leak shared by both loops.
    raw = path.with_name("twins.run.json").read_text()
    assert "private-" not in raw
    manifest = json.loads(raw)
    expected = {
        "run_id": "twins", "project": "language-models", "name": "https://example.org/run",
        "python_version": ".".join(map(str, sys.version_info[:3])),
        "pinned_flush": False,
        "readers": {
            "tensor": ["torchao", "transformer_engine"], "gradient": ["megatron"], "router": [], "attention": [], "update": [],
            "dataset": ["huggingface"], "checkpoint": ["huggingface", "accelerate", "lightning", "peft", "torchdata"],
        },
        "capture": {
            "mode": "full", "every": 2, "layers": "blocks", "grads": 1, "weights": 50,
            "updates": updates, "system": False, "data_wait": data_wait, "auto_step": auto_step,
            "probe": False, "probe_every": 1000, "replica": False, "replica_every": 50,
            "token_entropy": False, "frozen_check": False, "reader_matches": {}, "reader_overrides": [],
            "pinned_flush_requested": pinned_flush, "pinned_flush_resolved": False,
        },
        "group": "https://example.org/study", "tags": ["baseline", "https://example.org/tag"],
        "config": {
            "source": {"url": "https://example.org/data", "apiKey": {"_tq_redacted": "redacted_credential"},
                       "cache": {"_tq_redacted": "redacted_private_path"}},
            "matrix": {"_tq_truncated": True, "type": "list", "len": 256}, "seed": 2**127 + 1,
            "model": "org/model", "eos_token_id": 1, "max_tokens": 512, "lr": 0.01, "shuffle": True,
        },
    }
    assert json.dumps({key: manifest[key] for key in expected}, sort_keys=True) == json.dumps(expected, sort_keys=True)
    counts = {"redacted_signed_url": 4, "redacted_credential": 1, "redacted_private_path": 1,
              "field_truncated_size_limit": 1}
    from tensorquill.evidence_provenance import provenance_summary

    setup = provenance_summary(manifest)
    assert setup["versions"]["python_version"]["value"] == expected["python_version"]
    assert json.dumps(setup["config"]["value"], sort_keys=True) == json.dumps(expected["config"], sort_keys=True)
    capture = setup["capture"]
    assert capture["readers"]["value"] == expected["readers"]
    assert json.dumps({k: capture[k]["value"] for k in expected["capture"]}, sort_keys=True) == json.dumps(
        expected["capture"], sort_keys=True)
    assert len(raw.encode()) <= 60_000
    assert json.dumps(manifest["omissions_and_redactions"]["counts"], sort_keys=True) == json.dumps(counts, sort_keys=True)


def compare_training(tmp_path, integration, *, extra=False):
    """A fresh process keeps trainer seeds and Accelerate's precision settings local to the pair."""
    actual = tmp_path / "integration" / "twins.rank0.jsonl"
    plain = tmp_path / "plain" / "twins.rank0.jsonl"
    worker = Path(__file__).with_name("_integration_training.py").resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(worker.parents[1] / "src"), env.get("PYTHONPATH", "")])
    tmp_path.mkdir(exist_ok=True)
    args = [tmp_path / "save"] if extra else []
    subprocess.run([sys.executable, worker, integration, actual, plain, *args], cwd=tmp_path, env=env,
                   check=True, timeout=120)
    if not extra:
        # The accelerator watcher turns on batch timing after init.
        assert_saved_metadata(actual, auto_step=True, data_wait=integration != "accelerate")
        assert_saved_metadata(plain, auto_step=True, data_wait=True)
    if extra and integration != "lightning":
        resumed, = assert_same_records(actual.with_name("again.jsonl"), plain.with_name("again.jsonl"))
        assert resumed["step"] == (1 if integration == "accelerate" else 3)
        assert resumed["resume_position"]["source"] == "tensorquill"
        assert "load" in resumed["checkpoint"]
    return assert_same_records(actual, plain) if extra else assert_same_training(actual, plain)


def compare_weights(tmp_path, integration):
    """AdamW with its update sizes and a weight check at every step: a clean pair, a pair where each loop is refused
    the norm of `net.weight` at step 1, then a clean pair again, all in one process."""
    from tensorquill import build_evidence

    worker = Path(__file__).with_name("_weight_training.py").resolve()
    path = os.pathsep.join([str(worker.parents[1] / "src"), os.environ.get("PYTHONPATH", "")])
    tmp_path.mkdir()
    subprocess.run([sys.executable, worker, integration, tmp_path], cwd=tmp_path, env=dict(os.environ, PYTHONPATH=path),
                   check=True, timeout=120)
    files = {case: [tmp_path / case / side / "twins.rank0.jsonl" for side in ("integration", "plain")]
             for case in ("clean", "refused", "again")}
    clean, refused, again = (assert_same_training(*pair) for pair in files.values())
    assert exact(again) == exact(clean)
    for row in clean:
        assert set(row["weight_norms"]) == set(row["update_rms"]) == {"net.weight", "net.bias"}
        assert row["weight_dtypes"] == {"float32": 2} and "weights_not_read" not in row
    assert [row.get("weights_unchanged") for row in clean] == [None, [], []]
    # AdamW's first update moves every element by the learning rate.
    assert clean[0]["update_rms"] == pytest.approx({"net.weight": 0.01, "net.bias": 0.01}, rel=1e-4)

    # The refusal hides one norm, the one PyTorch still gives there, and changes nothing else in the three records.
    reason = "weight norm reduction raised NotImplementedError"
    norm = clean[1]["weight_norms"].pop("net.weight")
    hidden = json.loads((tmp_path / "refused.json").read_text())
    assert {side: set(norms) for side, norms in hidden.items()} == {"plain": {norm}, "integration": {norm}}
    clean[1]["weights_not_read"] = {"net.weight": reason}
    assert exact(refused) == exact(clean)

    for case, pair in files.items():
        for file in pair:
            evidence = build_evidence(file)
            check = evidence["kind_checks"]["stalled_weights"]
            gaps = [gap for gap in evidence.get("not_checked", []) if gap.get("check") == "weight_norms"]
            assert evidence["kind_checks"]["update_spike"]["value"] == "checked"
            if case != "refused":
                assert check["value"] == "checked" and not gaps
                continue
            gap, = gaps
            assert gap["step"] == 1 and gap["parameters"] == ["net.weight"] and reason in gap["reason"]
            assert check["value"] == "unavailable" and check["reason"] == gap["reason"]
            assert evidence["run_state"]["state"] == "degraded"


def test_lightning_records_match_the_plain_loop(tmp_path):
    if find_spec("lightning") is None:
        pytest.skip("Lightning is not installed")
    rows = compare_training(tmp_path, "lightning")
    assert all(r["microbatches"] == 2 and "step_skipped" not in r for r in rows)
    extra = compare_training(tmp_path / "extended", "lightning", extra=True)
    root = tmp_path / "extended"
    resumed, = assert_same_records(root / "integration/again.jsonl", root / "plain/again.jsonl")
    assert resumed["step"] == 3 and resumed["step_skipped"] is False and "microbatches" not in resumed
    assert resumed["checkpoint"]["load"]["folder"] == str(root / "save")
    assert [r["checkpoint"]["save"]["folder"] for r in extra if "checkpoint" in r] == [str(tmp_path / "extended" / "save")]
    assert [r["scalars"] for r in extra if "seq" in r] == [
        {"trainer/score": 1.}, {"trainer/score": 3.}, {"trainer/score": 5.}, {"trainer/validation": 2.5}]
    compare_weights(tmp_path / "weights", "lightning")


def test_accelerate_records_match_the_plain_loop(tmp_path):
    if find_spec("accelerate") is None:
        pytest.skip("Accelerate is not installed")
    extra = compare_training(tmp_path / "extended", "accelerate", extra=True)
    assert [r["scalars"]["score"] for r in extra if "seq" in r] == [1, 3, 5]
    assert [r["checkpoint"][key]["folder"] for r in extra if "checkpoint" in r
            for key in r["checkpoint"] if key in ("save", "load")] == [str(tmp_path / "extended" / "save")] * 2
    rows = [r for r in extra if "seq" not in r]
    assert all(r["microbatches"] == 2 and "step_skipped" not in r for r in rows)
    unbound = compare_training(tmp_path, "accelerate")
    assert all("microbatches" not in r and "step_skipped" not in r for r in unbound)
    compare_weights(tmp_path / "weights", "accelerate")


def test_hugging_face_trainer_records_match_the_plain_loop(tmp_path):
    if find_spec("transformers") is None or find_spec("accelerate") is None:
        pytest.skip("Trainer needs Transformers and Accelerate")
    rows = compare_training(tmp_path, "trainer")
    assert all(r["microbatches"] == 2 and "step_skipped" not in r for r in rows)
    assert [row["data"]["sampler_epoch"] for row in rows] == [0, 0, 0]
    for row in rows:
        assert row["data"]["input_tokens"] == row["data"]["loss_tokens"] == 16
        assert len(row["data"]["microbatches"]) == 2
    indices = [i for row in rows for mb in row["data"]["microbatches"] for i in mb["ref"]["indices"]]
    assert sorted(indices) == list(range(12))
    extra = compare_training(tmp_path / "extended", "trainer", extra=True)
    scalars = sorted((r for r in extra if "seq" in r), key=lambda r: r["seq"])
    assert [r["step"] for r in scalars] == [0, 0, 1, 2, 2]
    assert all("eval/loss" in r["scalars"] for r in (scalars[0], scalars[-1]))
    assert all("trainer/loss" in r["scalars"] for r in scalars[1:-1])
    steps = [r for r in extra if "seq" not in r]
    assert [r["microbatches"] for r in steps] == [2, 2, 1]
    assert steps[-1]["checkpoint"]["save"]["folder"] == str(tmp_path / "extended" / "save" / "checkpoint-3")
    compare_weights(tmp_path / "weights", "trainer")


def test_transformers_flash_binding(monkeypatch):
    """Probe a real Llama forward with a CPU stand-in for the FlashAttention kernel."""
    pytest.importorskip("transformers")
    import torch
    from transformers import LlamaConfig, LlamaModel, modeling_flash_attention_utils as utils

    import tensorquill as tq
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from test_flash_attention_reader import _dense, _package

    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, use_cache=False)
    cached = hasattr(utils, "_loaded_implementation")
    if not cached:
        # Transformers 4 chooses the attention class at construction. Bypass the CUDA availability check.
        config._attn_implementation = "flash_attention_2"
        config._attn_implementation_autoset = True
    model = LlamaModel(config)
    model.config._attn_implementation = "flash_attention_2"
    mod = _package(monkeypatch)
    mod.flash_attn_func = _dense
    if cached:
        monkeypatch.setattr(utils, "_loaded_implementation", "flash_attention_2")
        monkeypatch.setattr(utils, "_flash_fn", _dense)
        monkeypatch.setattr(utils, "_process_flash_kwargs_fn", utils._lazy_define_process_function(_dense))
    else:
        monkeypatch.setattr(utils, "flash_attn_func", _dense, raising=False)
        monkeypatch.setattr(utils, "_flash_supports_window_size", True, raising=False)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, probe=torch.arange(12).view(2, 6),
                 probe_every=1, attention_readers=[FlashAttentionReader()]) as session:
        session.step()
    probe = sink.records[0]["probe"]
    assert "error" not in probe and len(probe["attention"]) == 2, probe
    assert "attention_not_read" not in probe and "attention_note" not in probe
    assert model.config._attn_implementation == "flash_attention_2"
    if not cached:
        assert utils.flash_attn_func is _dense
        return
    assert utils._flash_fn is _dense

    for attr in ("_loaded_implementation", "_flash_fn", "_flash_varlen_fn", "_flash_with_kvcache_fn",
                 "_pad_fn", "_unpad_fn", "_process_flash_kwargs_fn", "_process_with_kvcache_kwargs_fn"):
        monkeypatch.setattr(utils, attr, None)
    monkeypatch.setattr(utils, "_lazy_imports", lambda *a, **kw: (mod.flash_attn_func, _dense, None, None, None))
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, probe=torch.arange(12).view(2, 6),
                 probe_every=1, attention_readers=[FlashAttentionReader()]) as session:
        for _ in range(2):
            session.step()
            assert utils._flash_fn is _dense
    assert [len(r["probe"]["attention"]) for r in sink.records] == [2, 2]


def _restore_with_readers(callback, folder, package):
    from types import SimpleNamespace

    import torch
    import tensorquill as tq

    assert Path(tq.__file__).resolve() == package
    model = torch.nn.Linear(2, 2)
    trainer = SimpleNamespace(precision_plugin=None, global_step=0, is_global_zero=True)
    callback.init_kwargs["sink"] = tq.MemorySink()
    callback.init_kwargs["probe"] = torch.ones(2, 2)
    callback.on_load_checkpoint(trainer, model, {"state_dict": model.state_dict(), "cursor": 1,
                                                 "loops": {}, "global_step": 4})
    callback.on_train_start(trainer, model)
    callback.session.step()
    callback.session.close()
    [row] = callback.init_kwargs["sink"].records
    assert row["step"] == 4
    assert row["checkpoint"]["load"]["components"]["data"]["keys"] == ["cursor"]
    folder.joinpath("readers.json").write_text(json.dumps(callback.session.manifest["readers"]))


def test_checkpoint_selection_survives_spawn(tmp_path):
    import copy
    import multiprocessing
    import pickle

    pytest.importorskip("lightning.pytorch")
    import tensorquill as tq
    from tensorquill.integrations.lightning import TensorQuillCallback
    from tensorquill.readers.flash_attn import FlashAttentionReader
    from test_checkpoint_readers import Position
    from test_router_readers import registry, _entry, _one_layer

    routers = registry.register(_entry(layers=_one_layer))
    callback = TensorQuillCallback(run_id="child", auto_step=False, checkpoint_readers=[Position],
                                   attention_readers=[FlashAttentionReader()], router_readers=routers)
    for restored in (copy.deepcopy(callback), pickle.loads(pickle.dumps(callback))):
        assert restored.init_kwargs["checkpoint_readers"] == [Position]
        assert restored.init_kwargs["router_readers"] == routers
        assert isinstance(restored.init_kwargs["attention_readers"][0], FlashAttentionReader)
    child = multiprocessing.get_context("spawn").Process(
        target=_restore_with_readers, args=(restored, tmp_path, Path(tq.__file__).resolve()))
    child.start()
    child.join(60)
    if child.is_alive():
        child.terminate()
        child.join(10)
        pytest.fail("the spawned callback did not return")
    assert child.exitcode == 0
    assert json.loads((tmp_path / "readers.json").read_text())["checkpoint"] == ["position"]


@pytest.mark.parametrize("freq", [1, 2, 99])
def test_torchtitan_records_match_the_plain_loop(tmp_path, freq):
    if find_spec("torchtitan") is None:
        pytest.skip("TorchTitan is not installed")
    worker = Path(__file__).with_name("_titan_cpu.py").resolve()
    env = dict(os.environ, PYTHONPATH=str(worker.parents[1] / "src"))
    subprocess.run([sys.executable, worker, tmp_path, str(freq)], cwd=tmp_path, env=env,
                   check=True, timeout=120)
    actual, plain = tmp_path / "integration" / "actual.jsonl", tmp_path / "plain.jsonl"
    # The trainer explicitly requests blocking transfers on CPU.
    assert_saved_metadata(actual, updates=True, pinned_flush=False)
    assert_saved_metadata(plain, updates=True)
    rows = assert_same_records(actual, plain)
    if freq == 1:  # the metrics interval plays no part in a weight check
        from _extra_weight_checks import check_refused_weight, titan_run

        check_refused_weight(tmp_path / "weights", "layers.0.weight", titan_run)
    steps = [r for r in rows if "seq" not in r]
    assert [r["step"] for r in steps] == [1, 2, 3]
    assert [r["scalars"]["train/loss"] for r in steps] == [2., 1.5, 1.125]
    assert [r["layers"]["layers.0"]["abs_max"] for r in steps] == [3., 2.25, 1.6875]
    assert [r["scalars"]["validation_metrics/loss"] for r in rows
            if "validation_metrics/loss" in r["scalars"]] == [6., 4.5]
    if freq == 2:
        check_torchtitan_plan(worker, env, tmp_path / "planned")


def check_torchtitan_plan(worker, env, root):
    """The same pair with a plan. Rows stay unknown in both, and the evidence of the plan is the same."""
    import tensorquill as tq

    root.mkdir()
    plan = {"microbatches": 2, "tail": "drop", "rows": 4, "updates": 3}
    subprocess.run([sys.executable, worker, root, "2", json.dumps(plan)], cwd=root, env=env,
                   check=True, timeout=120)
    steps = [r for r in assert_same_records(root / "actual.jsonl", root / "plain.jsonl") if "seq" not in r]
    assert [r["step"] for r in steps] == [1, 2, 3]
    assert [r["batch_plan"]["completed"] for r in steps if "batch_plan" in r] == [0]
    assert [r["batch_units"]["groups"] for r in steps] == [
        [{"pass": None, "n": 2, "rows": None, "examples": None, "indices": None}]] * 3
    # The records do not say how a run ended. The reader takes that from the marker beside each file.
    actual, plain = (tq.build_evidence(root / f"{name}.jsonl")["batch_plan"] for name in ("actual", "plain"))
    assert actual == plain
    assert {name: found["state"] for name, found in actual["categories"].items()} == {
        "grouping": "matched", "units": "unavailable", "total_updates": "matched", "plan_inconsistent": "matched"}
