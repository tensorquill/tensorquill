"""Exercise the published single-process SFT recipe offline, including its real checkpoint."""

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import tensorquill as tq
from tensorquill.evidence import RankJudge, resolve_attempts
from tensorquill.sink import read_end_marker

SDK = Path(__file__).resolve().parents[1]
EXAMPLE = SDK / "examples" / "trl_sft_lora.py"
RECORDS = "records/trl-sft-lora.rank0.jsonl"


def _dependencies():
    for name in ("trl", "peft", "datasets", "transformers", "accelerate"):
        if importlib.util.find_spec(name) is None:
            pytest.importorskip(name, reason=f"could not import '{name}': No module named '{name}'")
        importlib.import_module(name)


def _run(folder, script, *args, disabled=False):
    folder.mkdir(exist_ok=True, parents=True)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("TENSORQUILL_", "WANDB_", "MLFLOW_", "ACCELERATE_"))
           and key not in {"RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"}}
    env.update(PYTHONPATH=str(SDK / "src"), TENSORQUILL_DIR=str(folder / "records"),
               HF_HOME=str(folder / "cache"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    if script == DRIVER and os.environ.get("TRL_SFT_CUDA") == "1":
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    if disabled:
        env["TENSORQUILL_DISABLED"] = "1"
    done = subprocess.run([sys.executable, "-B", "-W", "error", script, *args], cwd=folder,
                          env=env, capture_output=True, text=True, timeout=180)
    if script == DRIVER:
        (folder / f"{args[1]}.log").write_text(f"{done.args}\n{done.stdout}\n{done.stderr}")
    assert done.returncode == 0, done.stdout[-1000:] + done.stderr[-3000:]


def _rows(folder):
    path = folder / RECORDS
    assert path.is_file(), "training completed without TensorQuill records"
    marker = read_end_marker(path)
    assert marker["state"] == marker["outcome"] == "closed"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert marker["attempt"] == rows[-1]["attempt"]
    return rows


def _steps(rows):
    return [row for row in rows if row.get("seq") is None]


def _check_resume(rows, selected):
    steps = _steps(rows)
    assert [r["step"] for r in steps] == [0, 1, 2, 3, 4, 5, 3, 4, 5]
    assert {r["run_id"] for r in rows} == {"trl-sft-lora"}
    assert not any({"save", "more_saves"}.intersection(r.get("checkpoint", {})) for r in rows)
    a, b = steps[0]["attempt"], steps[6]["attempt"]
    assert a != b and [r["attempt"] for r in steps] == [a] * 6 + [b] * 3
    assert [r for r in rows if "load" in r.get("checkpoint", {})] == [steps[6]]
    assert steps[6]["checkpoint"]["load"]["folder"] == str(selected)
    assert [r for r in rows if "resume_position" in r] == [steps[6]]
    assert steps[6]["resume_position"] == {"source": "trainer", "trainer_next_step": 3, "next_step": 3}
    assert _steps(resolve_attempts(rows)) == steps[:3] + steps[6:]
    evidence = tq.build_evidence(rows)
    assert not evidence["incidents"]
    assert evidence["kind_checks"]["resume_data_mismatch"]["value"] == "checked"
    assert not any(item["check"] == "resume_data" for item in evidence.get("not_checked", []))
    return a, b


def test_published_trl_recipe(tmp_path):
    _dependencies()
    for mode in ("on", "off", "disabled"):
        folder = tmp_path / mode
        first = folder / "first"
        selected = first / "checkpoint-3"
        flags = ["--no-capture"] if mode == "off" else []
        _run(folder, EXAMPLE, "--output-dir", first, *flags, disabled=mode == "disabled")
        assert json.loads((first / "checkpoint-6/trainer_state.json").read_text())["global_step"] == 6
        if mode == "on":
            rows = _rows(folder)
            steps = _steps(rows)
            assert [r["step"] for r in steps] == list(range(6))
            assert [tq.training_loss(r)["contributions"] for r in steps] == [2, 2, 2, 2, 2, 1]
            assert [step for step, _ in _metrics(rows, "eval/loss")] == [2, 5]
            assert [step for step, _ in _metrics(rows, "trainer/loss")] == list(range(6))
        else:
            with pytest.raises(AssertionError, match="training completed without TensorQuill records"):
                _rows(folder)
            assert not list((folder / "records").glob("*.jsonl"))
            if mode == "disabled":
                continue
        restarted = folder / "restarted"
        _run(folder, EXAMPLE, "--output-dir", restarted, "--resume-from-checkpoint", selected, *flags)
        assert json.loads((restarted / "checkpoint-6/trainer_state.json").read_text())["global_step"] == 6
        if mode == "on":
            _check_resume(_rows(folder), selected)
        else:
            assert not list((folder / "records").glob("*.jsonl"))


DRIVER = Path(__file__).with_name("_trl_sft_run.py")
ORDER = [6, 2, 8, 1, 7, 0, 5, 3, 4, 9, 10]
ADAPTERS = {f"base_model.model.model.layers.{block}.self_attn.{projection}_proj.lora_{matrix}.default.weight"
            for block in range(2) for projection in "qv" for matrix in "AB"}


def _trace(folder, mode, case):
    _run(folder, DRIVER, mode, case)
    trace = torch.load(folder / f"{case}.pt", map_location="cpu", weights_only=True)
    dtype = "torch.bfloat16" if os.environ.get("TRL_SFT_CUDA") == "1" else "torch.float32"
    assert trace["projections"] == [dtype] * (len(trace["batches"]) + len(trace["evaluations"]))
    for ids in trace["evaluations"]:
        assert ids.tolist() == [[3, 9, t, 4, 6, 7, 2] for t in (19, 20)]
    assert len(trace["evaluations"]) == (1 if case == "restarted" else 2)
    return trace


def _same(left, right):
    torch.testing.assert_close(left, right, atol=0, rtol=0, equal_nan=True)


def _check_training(trace, start, stop):
    assert trace["steps"] == list(range(start, stop + 1))
    assert set(trace["trainable"]) == ADAPTERS
    weights = trace["weights"]
    assert len(weights) == stop - start + 1
    assert sum(weights[0][key].numel() for key in ADAPTERS) == 896
    frozen = weights[0].keys() - ADAPTERS
    assert frozen
    for before, after, grads in zip(weights[:-1], weights[1:], trace["gradients"], strict=True):
        assert set(grads) == ADAPTERS
        assert all(torch.isfinite(g).all() for g in grads.values())
        assert any(g.any() for g in grads.values())
        assert all(torch.equal(before[k], after[k]) for k in frozen)
        assert any(not torch.equal(before[k], after[k]) for k in ADAPTERS), "LoRA did not update"
        assert all(torch.isfinite(after[k]).all() for k in ADAPTERS)
    assert all(not torch.equal(weights[0][k], weights[-1][k]) for k in ADAPTERS)
    indices = range(2 * start, min(2 * stop, len(ORDER)))
    for index, batch in zip(indices, trace["batches"], strict=True):
        t = ORDER[index]
        assert batch["ids"].tolist() == [[3, 8 + t // 8, 16 + t % 8, 4, 6, 7, 2]]
        assert batch["mask"].tolist() == [[1] * 7]
        assert batch["labels"].tolist() == [[-100] * 4 + [6, 7, 2]]
        assert batch["step"] == index // 2
        assert batch["count"] == (3 if index == 10 else 6)
        assert batch["targets"].tolist() == [[False] * 3 + [True] * 3]
        assert len(batch["backward"]) == 1 and batch["backward"][0] == 1
        expected = -batch["log_probs"][0, -3:].double().sum().item() / int(batch["count"])
        tol = 0.01 if batch["loss"].dtype == torch.bfloat16 else 1e-6
        assert batch["loss"].item() == pytest.approx(expected, abs=tol, rel=tol)


def _metrics(rows, name):
    return [(r["step"], r["scalars"][name]) for r in rows
            if r.get("seq") is not None and name in r["scalars"]]


def _check_checkpoint(folder, step, weights):
    from safetensors.torch import load_file

    checkpoint = folder / f"checkpoint-{step}"
    assert not (checkpoint / "tensorquill-progress.json").exists()
    assert json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] == step
    assert (checkpoint / "rng_state.pth").stat().st_size > 0
    assert (checkpoint / "adapter_config.json").is_file()
    scheduler = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=True)
    optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    assert scheduler["last_epoch"] == step
    assert len(optimizer["state"]) == len(ADAPTERS)
    assert all(int(state["step"]) == step for state in optimizer["state"].values())
    saved = load_file(checkpoint / "adapter_model.safetensors")
    _same(saved, {k.replace(".default.", "."): weights[k] for k in ADAPTERS})


def test_trl_lora_training_and_resume(tmp_path):
    _dependencies()

    pairs = []
    for mode in ("off", "on"):
        folder = tmp_path / mode
        first = _trace(folder, mode, "first")
        _check_training(first, 0, 6)
        for step in (3, 6):
            _check_checkpoint(folder / "first", step, first["weights"][step])
        if mode == "on":
            assert len(_steps(_rows(folder))) == 6
            (folder / "first.end.json").write_bytes((folder / RECORDS).with_suffix(".end.json").read_bytes())
        resumed = _trace(folder, mode, "restarted")
        _check_training(resumed, 3, 6)
        _check_checkpoint(folder / "restarted", 6, resumed["weights"][-1])
        for key, offset in (("weights", 3), ("gradients", 3), ("batches", 6)):
            _same(resumed[key], first[key][offset:])
        assert resumed["history"] == first["history"]
        pairs.append((first, resumed))
    for off, on in zip(*pairs, strict=True):
        for key in ("weights", "gradients", "batches", "history"):
            _same(off[key], on[key])
    assert not (tmp_path / "off" / RECORDS).exists()
    rows = _rows(tmp_path / "on")
    a, b = _check_resume(rows, tmp_path / "on/first/checkpoint-3")
    for attempt, start in ((a, 0), (b, 3)):
        part = [r for r in rows if r["attempt"] == attempt]
        assert _metrics(part, "eval/loss") == [(j, first["history"]["eval"][j // 3])
                                                for j in range(start + 2, 6, 3)]
        assert _metrics(part, "trainer/loss") == list(enumerate(first["history"]["loss"][start:], start))
        for row in _steps(part):
            j = row["step"]
            indices = range(2 * j, min(2 * j + 2, 11))
            data = row["data"]
            assert row["microbatches"] == data["batches_counted"] == len(indices)
            assert data["batch_hash"] == tq.batch_hash(*([i] for i in indices))
            assert (data["input_tokens"], data["loss_tokens"]) == (7 * len(indices), 3 * len(indices))
            value = sum(first["batches"][i]["loss"] for i in indices).item()
            assert tq.training_loss(row) == dict(name="train/loss", contributions=len(indices), value=value)
            assert row["scalars"]["train/loss"] == first["history"]["loss"][j] == value


@pytest.fixture(scope="module")
def clean_reference(tmp_path_factory):
    return _trace(tmp_path_factory.mktemp("clean"), "off", "clean")


@pytest.mark.parametrize("case", ["clean", "nan", "positive-inf", "negative-inf", "combined", "eval-nan"])
def test_trl_backward_loss(tmp_path, case, request):
    _dependencies()
    clean_reference = request.getfixturevalue("clean_reference")
    expected = {
        "clean": {}, "nan": {1: "nan"}, "positive-inf": {2: "inf"}, "negative-inf": {3: "-inf"},
        "combined": {1: "nan", 2: "inf", 3: "-inf"}, "eval-nan": {},
    }[case]
    off = clean_reference if case == "clean" else _trace(tmp_path / "off", "off", case)
    on = _trace(tmp_path / "on", "on", case)
    _check_training(clean_reference, 0, 5)
    for key in ("batches", "gradients", "weights", "history"):
        _same(off[key], on[key])
    for key in ("gradients", "weights"):
        _same(on[key], clean_reference[key])
    assert on["steps"] == list(range(6))
    assert all(len(b["backward"]) == 1 and b["backward"][0] == 1 for b in on["batches"])

    terms = [b["loss"] for b in clean_reference["batches"]]
    sums = [(a + b).item() for a, b in zip(terms[::2], terms[1::2], strict=True)]
    filtered = sums.copy()
    for step in expected:
        filtered[step] = {1: terms[3], 2: 2 * terms[4], 3: terms[7]}[step].item()
    assert on["history"]["loss"] == filtered
    assert all(map(math.isfinite, filtered))
    assert on["filtering"] and off["filtering"] and clean_reference["filtering"]
    for i, batch in enumerate(on["batches"]):
        step = i // 2
        if step in expected and i + 1 in (3, 6, 7):
            assert str(batch["loss"].item()) == expected[step]
        else:
            _same(batch["loss"], terms[i])

    rows = _rows(tmp_path / "on")
    assert _metrics(rows, "trainer/loss") == list(enumerate(filtered))
    evaluation = _metrics(rows, "eval/loss")
    assert [step for step, value in evaluation] == [2, 4]
    if case == "eval-nan":
        assert all(value == "nan" for step, value in evaluation)
        assert all(map(math.isnan, on["history"]["eval"]))
    else:
        assert [value for step, value in evaluation] == clean_reference["history"]["eval"]
    for r in rows:
        if r.get("seq") is not None:
            assert "training_loss" not in r
            assert tq.training_loss(r) == {"state": "not_checked", "reason": "scalar-only record"}
    steps = _steps(rows)
    assert [r["step"] for r in steps] == list(range(5))
    for step, r in enumerate(steps):
        value = expected.get(step, sums[step])
        assert tq.training_loss(r) == dict(name="train/loss", contributions=2, value=value)
        assert r["scalars"]["train/loss"] == value
        assert math.isfinite(r["grad_norm"]) and math.isfinite(r["clip_grad_norm"])
        assert len(r["layers"]) == 2 and all(math.isfinite(v["abs_max"]) for v in r["layers"].values())

    judge = RankJudge()
    for i, row in enumerate(rows, 1):
        assert judge.feed([row]) == "ok"
        result = judge.evidence()
        replay = tq.build_evidence(rows[:i])
        count = len(_steps(rows[:i]))
        training_only = tq.build_evidence(steps[:count])
        for key in ("training_loss", "incidents", "kind_checks"):
            assert result[key] == replay[key] == training_only[key]
        summary = result["training_loss"]
        assert (summary["known"], summary["missing"]) == (count, 0)
        last = count - 1
        assert summary["last"] == dict(attempt=steps[last]["attempt"], step=last, name="train/loss",
                                       contributions=2, value=expected.get(last, sums[last]))
        assert result["kind_checks"]["non_finite"]["records"] == count
        hits = [hit for hit in result["incidents"] if hit["kind"] == "non_finite"]
        if not expected or count <= min(expected):
            assert not hits and summary["first_non_finite"] is None
        else:
            step = min(expected)
            loss = dict(name="train/loss", contributions=2, value=expected[step])
            assert summary["first_non_finite"] == dict(attempt=steps[step]["attempt"], step=step, **loss)
            hit, = hits
            assert hit["class"] == "invariant" and hit["step"] == step
            assert hit["training_loss"] == loss and hit["gradients"] == hit["layers"] == []
            batch = hit["batch"]
            assert (batch["rank"], batch["attempt"], batch["step"]) == (0, steps[step]["attempt"], step)
            assert batch["microbatches"] == batch["train_batches"] == 2
            assert batch["step_skipped"] is None
            assert batch["batch_hash"] == tq.batch_hash([step * 2], [step * 2 + 1])
            assert "step_skipped" not in hit and "step_skipped" not in steps[step]


@pytest.mark.parametrize("layout", ["packed", "padding-free"])
def test_trl_reply_endings(layout):
    _dependencies()
    from datasets import Dataset
    from trl.data_utils import pack_dataset
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    from tensorquill.reply_endings import ReplyEndings, reply_ending_counts

    spec = ReplyEndings(2, reply_start=[4], require=True, pad_token_id=0)
    collate = DataCollatorForLanguageModeling(pad_token_id=0, padding_free=layout == "padding-free")
    for masked in (False, True):
        first = [3, 8, 16, 4, 6, 7, 2]
        second = [3, 8, 17, 4, 6, 2]
        examples = [
            {"input_ids": first, "labels": [-100] * 4 + [6, 7, 2]},
            {"input_ids": second, "labels": [-100] * 4 + [6, -100 if masked else 2]},
        ]
        if layout == "packed":
            examples = list(pack_dataset(Dataset.from_list(examples), seq_length=13, strategy="bfd"))
            assert examples[0]["seq_lengths"] == [7, 6]
        batch = collate(examples)
        assert batch["input_ids"].tolist() == [first + second]
        assert "seq_lengths" not in batch and "attention_mask" not in batch
        assert batch["position_ids"].tolist() == [list(range(7)) + list(range(6))]
        assert batch["labels"][0, [0, 7]].tolist() == [-100, -100]
        for key in ("cu_seq_lens_q", "cu_seq_lens_k"):
            assert batch[key].tolist() == [0, 7] + [13] * 14
        result = reply_ending_counts(batch, spec)
        assert result["unavailable"] is None
        counts = result["counts"]
        assert counts["replies"] == counts["eligible"] == 2
        assert (counts["supervised"], counts["masked"]) == ((1, 1) if masked else (2, 0))
        assert counts["missing"] == counts["truncated"] == counts["unknown"] == 0
        assert batch["labels"].ne(-100).sum() == (4 if masked else 5)


def test_trl_sink_failure_preserves_training(tmp_path):
    _dependencies()
    on = _trace(tmp_path / "on", "on", "broken-sink")
    marker = read_end_marker(tmp_path / "on" / RECORDS)
    assert marker["state"] == "capture_stopped" and marker["reason"] == "sink_error"
    assert not (tmp_path / "on" / RECORDS).with_suffix(".end.json").exists()
    assert on["steps"] == list(range(7))
    off = _trace(tmp_path / "off", "off", "first")
    _same(on["weights"], off["weights"])


def test_tensorquill_import_without_sft_packages(tmp_path):
    source = """
import importlib.util
import sys
import warnings

# The plain CPU jobs omit NumPy. Allow only PyTorch's own missing-NumPy warning.
if sys.argv[1] == "without-numpy":
    sys.modules["numpy"] = None
if importlib.util.find_spec("numpy") is None:
    warnings.filterwarnings("always", message="^Failed to initialize NumPy:",
                            category=UserWarning, module="^torch[.]_subclasses[.]functional_tensor$")

class Block:
    def find_spec(self, name, *args):
        if name in ("trl", "peft", "datasets"):
            raise AssertionError("unexpected optional import: " + name)
sys.meta_path.insert(0, Block())
import tensorquill
assert callable(tensorquill.init)
print(tensorquill.__file__)
"""
    for mode in ("default", "without-numpy"):
        result = subprocess.run([sys.executable, "-B", "-W", "error", "-c", source, mode], cwd=tmp_path,
                                capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(SDK / "src")))
        assert result.returncode == 0, result.stderr
        assert Path(result.stdout.strip()).resolve() == SDK / "src/tensorquill/__init__.py"
