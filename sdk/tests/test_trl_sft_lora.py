"""Exercise the published single-process SFT recipe offline, including its real checkpoint."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import tensorquill as tq
from tensorquill.evidence import resolve_attempts
from tensorquill.sink import read_end_marker

SDK = Path(__file__).resolve().parents[1]
EXAMPLE = SDK / "examples" / "trl_sft_lora.py"
RECORDS = "records/trl-sft-lora.rank0.jsonl"


def _dependencies():
    for name in ("trl", "peft", "datasets", "transformers", "accelerate"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"could not import '{name}': No module named '{name}'")


def _run(folder, script, *args, disabled=False):
    folder.mkdir(exist_ok=True, parents=True)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("TENSORQUILL_", "WANDB_", "MLFLOW_", "ACCELERATE_"))
           and key not in {"RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"}}
    env.update(PYTHONPATH=str(SDK / "src"), TENSORQUILL_DIR=str(folder / "records"),
               HF_HOME=str(folder / "cache"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    if disabled:
        env["TENSORQUILL_DISABLED"] = "1"
    done = subprocess.run([sys.executable, "-B", "-W", "error", script, *args], cwd=folder,
                          env=env, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stdout[-1000:] + done.stderr[-3000:]


def _rows(folder):
    path = folder / RECORDS
    assert path.is_file(), "training completed without TensorQuill records"
    assert read_end_marker(path)["state"] == "closed"
    return [json.loads(line) for line in path.read_text().splitlines()]


def _steps(rows):
    return [row for row in rows if row.get("seq") is None]


def test_published_trl_recipe(tmp_path):
    _dependencies()
    for mode in ("on", "off", "disabled"):
        folder = tmp_path / mode
        first = folder / "first"
        _run(folder, EXAMPLE, "--output-dir", first, *(["--no-capture"] if mode == "off" else []),
             disabled=mode == "disabled")
        assert json.loads((first / "checkpoint-6/trainer_state.json").read_text())["global_step"] == 6
        if mode != "on":
            with pytest.raises(AssertionError, match="training completed without TensorQuill records"):
                _rows(folder)
            assert not list((folder / "records").glob("*.jsonl"))
            continue
        rows = _rows(folder)
        steps = _steps(rows)
        assert [r["step"] for r in steps] == list(range(6))
        assert [tq.training_loss(r)["contributions"] for r in steps] == [2, 2, 2, 2, 2, 1]
        assert [r["step"] for r in rows if "eval/loss" in r.get("scalars", {})] == [2, 5]
        selected = first / "checkpoint-3"
        _run(folder, EXAMPLE, "--output-dir", folder / "restarted", "--resume-from-checkpoint", selected)
        history = _steps(_rows(folder))
        assert [r["step"] for r in history] == [0, 1, 2, 3, 4, 5, 3, 4, 5]
        assert [r["step"] for r in history if "load" in r.get("checkpoint", {})] == [3]
        assert _steps(resolve_attempts(history)) == history[:3] + history[6:]
