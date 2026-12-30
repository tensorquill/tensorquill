"""The cases of `CHECKPOINT_TENSOR_CONTRACT.md` (TrainCheck B14): whether a checkpoint holds the
model's tensors, and what a resume says of it.

A coverage case's `today` is what the manifest says without a model
(`checkpoint_manifest(state)`, as for a save), which the page
keeps as it was, so it is still run here as a pin of that rule. The records cases are built in the
Python detectors (lane AC1, Nov 21, 2026): each is held to its `expected`, and its `today`, what
the detector answered before, is kept in `cases.json` as the record of what changed; both are
checked, a pin's `today` included, in `test_checkpoint_tensors.py`, as each coverage case is run
there through a session against its `expected`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorquill.data import checkpoint_manifest, files_manifest

DOCUMENT = json.loads((Path(__file__).parent / "fixtures" / "checkpoint" / "cases.json").read_text())
CASES = DOCUMENT["cases"]
COVERAGE = [(name, body) for name, body in CASES.items() if body["group"] == "coverage"]


def test_the_generator_writes_the_file_as_it_is(tmp_path):
    """`make_cases.py` run again gives the document `cases.json` holds: the file is what its generator writes. Lane H1
    (Dec 5, 2026) found four records cases whose `today` a regeneration rewrote, though nothing of them had changed:
    `today` was the rule of the day the file was written, which reads the load's tensors since this contract."""
    import os
    import subprocess
    import sys

    here = Path(__file__).parent / "fixtures" / "checkpoint"
    (tmp_path / "sdk" / "tests" / "fixtures" / "checkpoint").mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    done = subprocess.run([sys.executable, str(here / "make_cases.py")], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    written = (tmp_path / "sdk" / "tests" / "fixtures" / "checkpoint" / "cases.json").read_text()
    assert json.loads(written) == DOCUMENT


def _tensors(entry):
    return {name: torch.zeros(shape) for name, shape in entry.items()}


def _manifest_today(given):
    if "folder" in given:
        return files_manifest(given["folder"])
    if "bare" in given:
        return checkpoint_manifest(_tensors(given["bare"]))
    return checkpoint_manifest({
        key: ({"state": {0: {"step": torch.tensor(9.0)}}, "param_groups": [{"lr": 1e-3}]}
              if isinstance(value, str) else _tensors(value))
        for key, value in given["checkpoint"].items()  # `loader` and `model_note` are not read today
    })


@pytest.mark.parametrize("name,body", COVERAGE, ids=[n for n, _ in COVERAGE])
def test_a_coverage_case_states_what_the_manifest_says_today(name, body):
    manifest = _manifest_today(body["given"])
    assert body["today"] == {"model_component": "model" in manifest["components"], "tensors": "tensors" in manifest}
    built = "tensors" in body["expected"] and body["today"]["tensors"]
    same = body["today"]["model_component"] == body["expected"]["model_component"] and (
        built or body["expected"].get("tensors_key") is False)
    assert same == (body["status"] == "pin")
