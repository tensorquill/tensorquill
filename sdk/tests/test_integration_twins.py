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


def assert_same_records(actual, plain):
    rows = comparable_records(actual)
    expected = comparable_records(plain)
    assert len(rows) == len(expected)
    for index, (record, reference) in enumerate(zip(rows, expected)):
        # Comparing dicts directly would accept true in place of 1, even inside a batch reference.
        assert json.dumps(record, sort_keys=True) == json.dumps(reference, sort_keys=True), f"record {index}"
    return rows


def assert_same_training(actual, plain):
    rows = assert_same_records(actual, plain)
    assert [row["step"] for row in rows] == [0, 1, 2]
    for row in rows:
        assert row.get("seq") is None and row["layers"] and row["grad_norms"]
        assert row["clip_grad_norm"] > 0.05 and row["scalars"]["train/loss"] > 0
        assert row["lr"] == [0.01] and "data_wait" in row
        assert ("step_time" in row) == (row["step"] > 0)
    return rows


def compare_training(tmp_path, integration):
    """A fresh process keeps trainer seeds and Accelerate's precision settings local to the pair."""
    actual = tmp_path / "integration" / "twins.rank0.jsonl"
    plain = tmp_path / "plain" / "twins.rank0.jsonl"
    worker = Path(__file__).with_name("_integration_training.py").resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(worker.parents[1] / "src"), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, worker, integration, actual, plain], cwd=tmp_path, env=env,
                   check=True, timeout=120)
    return assert_same_training(actual, plain)


def test_lightning_records_match_the_plain_loop(tmp_path):
    if find_spec("lightning") is None:
        pytest.skip("Lightning is not installed")
    compare_training(tmp_path, "lightning")


def test_accelerate_records_match_the_plain_loop(tmp_path):
    if find_spec("accelerate") is None:
        pytest.skip("Accelerate is not installed")
    compare_training(tmp_path, "accelerate")


def test_hugging_face_trainer_records_match_the_plain_loop(tmp_path):
    if find_spec("transformers") is None or find_spec("accelerate") is None:
        pytest.skip("Trainer needs Transformers and Accelerate")
    rows = compare_training(tmp_path, "trainer")
    assert [row["data"]["sampler_epoch"] for row in rows] == [0, 0, 0]
    for row in rows:
        assert row["data"]["input_tokens"] == row["data"]["loss_tokens"] == 16
        assert len(row["data"]["microbatches"]) == 2
    indices = [i for row in rows for mb in row["data"]["microbatches"] for i in mb["ref"]["indices"]]
    assert sorted(indices) == list(range(12))
