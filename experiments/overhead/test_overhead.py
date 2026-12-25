"""The overhead benchmark's script (`run.py`): what its summary may say, and that it runs on the CPU with toy models.

Run from `sdk/`, as CI runs the experiments' tests: `pytest -ra ../experiments/overhead/test_overhead.py`.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("overhead_run", HERE / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


def _run(verdict, status="passed", code=0):
    return {"exit": code, "status": status, "verdict": verdict, "median": 0.01, "interval": [0.0, 0.02], "rounds": 30,
            "memory_verdict": "met"}


def test_the_summary_is_met_only_when_every_configuration_is_met():
    """A configuration that cannot be told, is not met, failed or left no result is never summed into "met"."""
    met = {name: _run("met") for name in run.CONFIGS}
    assert run.summarize(met, limit=0.03, toy=False)["status"] == "met"
    assert run.summarize(met, limit=0.03, toy=False)["code"] == 0
    for worse, code, status in (
        (_run("cannot tell", "not_proven", 3), 3, "not_proven"),
        (_run("not met", "failed", 1), 1, "failed"),
        ({"exit": 0, "status": "no_result", "why": "FileNotFoundError"}, 1, "failed"),
        ({"exit": 2, "status": "no_result", "why": "usage"}, 2, "not_run"),
        (_run("reported"), 3, "not_proven"),
        ({**_run("met"), "memory_verdict": "cannot tell"}, 3, "not_proven"),
        ({**_run("met"), "memory_verdict": None}, 3, "not_proven"),
        ({k: v for k, v in _run("met").items() if k != "memory_verdict"}, 3, "not_proven"),
        ({**_run("met", "fail", 1), "memory_verdict": "not met"}, 1, "failed"),
        ({**_run("met"), "memory_verdict": "not met"}, 1, "failed"),
    ):
        summary = run.summarize({**met, "lora": worse}, limit=0.03, toy=False)
        assert (summary["code"], summary["status"]) == (code, status), worse
    assert run.summarize({}, limit=0.03, toy=False)["code"] == 2


def test_a_dry_run_and_a_configuration_not_built_are_never_read_as_met():
    dry = {name: {"exit": 0, "status": "dry_run", "verdict": "cannot tell"} for name in run.CONFIGS}
    summary = run.summarize(dry, limit=0.03, toy=True)
    assert (summary["status"], summary["code"]) == ("dry_run", 0)
    assert "rl" in summary["not_measured"] and "rl" not in summary["configurations"]
    part = run.summarize({"moe": _run("met")}, limit=0.03, toy=False)
    assert set(part["not_measured"]) == {"rl", "dense", "lora", "dense-1b"}
    text = run.table(part)
    assert "Not measured: rl" in text and "Not measured: dense" in text and "wasted" not in text


def test_every_configuration_times_the_default_capture_against_the_limit(tmp_path):
    for name in ("dense", "lora", "moe"):
        command = run.harness_command(name, tmp_path, toy=False, limit=0.03, resume=True, rest=["--rounds", "40"])
        arm = command[command.index("--arm") + 1]
        assert arm.startswith("default=") and json.loads(arm.split("=", 1)[1]) == {"init": {}, "limit": 0.03}
        assert command[command.index("--arm-set") + 1] == "none" and command[-2:] == ["--rounds", "40"]
        assert ("--lora" in command) == (name == "lora") and "--resume" not in command
    (tmp_path / "moe").mkdir()
    (tmp_path / "moe" / "plan.json").write_text("{}")
    assert "--resume" in run.harness_command("moe", tmp_path, toy=False, limit=0.03, resume=True, rest=[])


def test_options_the_script_sets_itself_and_unknown_configurations_are_refused(tmp_path, capsys):
    assert run.main(["--out", str(tmp_path / "a"), "--configs", "rl"]) == 2
    assert "no RL setup is recorded" in capsys.readouterr().err
    assert run.main(["--out", str(tmp_path / "a"), "--configs", "moe", "--toy", "--", "--model", "granite"]) == 2
    assert "--model is set by this script" in capsys.readouterr().err
    assert run.main(["--out", str(tmp_path), "--configs", "moe", "--toy"]) == 2
    assert not (tmp_path / "a").exists()


def _toy(tmp_path, configs):
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, str(HERE / "run.py"), "--out", str(out), "--toy", "--configs", configs, "--",
         "--rounds", "1", "--warmup", "50", "--steps", "50", "--compile", "none"],
        capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "dry_run" and summary["toy"] is True and "rl" in summary["not_measured"]
    return out, summary


def test_the_toy_run_of_the_moe_configuration_runs_on_the_cpu(tmp_path):
    out, summary = _toy(tmp_path, "moe")
    assert list(summary["configurations"]) == ["moe"]
    result = json.loads((out / "moe" / "result.json").read_text())
    assert [arm["name"] for arm in result["arms"]] == ["off", "off-again", "default"]
    assert result["rounds"]["default-r0"]["records"] == 100 and result["rounds"]["default-r0"]["routers"] > 0
    assert "Not measured: rl" in (out / "summary.txt").read_text()


def test_the_toy_run_of_dense_and_lora_trains_all_weights_and_only_the_adapter(tmp_path):
    pytest.importorskip("transformers", reason="transformers is not installed")
    pytest.importorskip("peft", reason="peft is not installed")
    out, summary = _toy(tmp_path, "dense,lora")
    dense, lora = summary["configurations"]["dense"], summary["configurations"]["lora"]
    assert dense["trainable"] == dense["parameters"] > 0
    assert 0 < lora["trainable"] < lora["parameters"] and lora["parameters"] > dense["parameters"]
    for name in ("dense", "lora"):
        rounds = json.loads((out / name / "result.json").read_text())["rounds"]
        assert rounds["default-r0"]["records"] == 100 and rounds["default-r0"]["loss_finite"] is True
        assert rounds["off-r0"]["records"] is None


def test_dense_1b_is_smollm2_1_7b_at_4_by_1024_over_ten_rounds_and_the_callers_options_come_last(tmp_path):
    """BF16 and Inductor are what the harness uses on CUDA for a Hugging Face model with `--compile default`."""
    command = run.harness_command("dense-1b", tmp_path, toy=False, limit=0.03, resume=False, rest=["--rounds", "12"])
    assert command[command.index("--model") + 1] == "HuggingFaceTB/SmolLM2-1.7B" and "--lora" not in command
    own = command[command.index("--limit") + 2:-2]
    assert own == ["--batch-size", "4", "--seq-len", "1024", "--rounds", "10", "--compile", "default"]
    assert command[-2:] == ["--rounds", "12"]  # argparse keeps the last one given
    toy = run.harness_command("dense-1b", tmp_path, toy=True, limit=0.03, resume=False, rest=[])
    assert "1024" not in toy and toy[toy.index("--model") + 1] == str(tmp_path / "toy-dense") and "cpu" in toy


def test_the_summary_carries_each_configurations_memory_verdict_and_never_reads_a_missing_one_as_met(tmp_path):
    folder = tmp_path / "dense"
    folder.mkdir()
    memory = {"verdict": "not met", "why": "round 1: 1 out-of-memory error",
              "ceilings": {"vram": {"verdict": "reported", "ceiling_mib": None, "worst_delta_mib": 9.2},
                           "host_pinned": {"verdict": "reported", "ceiling_mib": None, "worst_delta_mib": None}},
              "transfer": {"requested": "default", "resolved": True, "live": [True, True, True]}}
    (folder / "verdict.json").write_text(json.dumps({"status": "fail", "arms": {"default": {"verdict": "met", "memory": memory}}}))
    (folder / "result.json").write_text(json.dumps({"rounds": {}}))
    read = run.read_run(folder)
    assert read["memory_verdict"] == "not met" and read["memory_why"] == "round 1: 1 out-of-memory error"
    assert read["vram_delta_mib"] == 9.2 and read["host_pinned_delta_mib"] is None and read["transfer"]["resolved"] is True
    text = run.table(run.summarize({"dense": {"exit": 1, **read}}, limit=0.03, toy=False))
    assert "memory not met" in text and "+9.200 MiB" in text and "pinned host delta not read" in text
    (folder / "verdict.json").write_text(json.dumps({"status": "pass", "arms": {"default": {"verdict": "met"}}}))
    old = run.read_run(folder)
    assert old["memory_verdict"] is None
    assert run.summarize({"dense": {"exit": 0, **old}}, limit=0.03, toy=False)["status"] == "not_proven"


def test_the_toy_run_of_dense_1b_is_a_dry_run_that_tells_no_memory_verdict(tmp_path):
    pytest.importorskip("transformers", reason="transformers is not installed")
    out, summary = _toy(tmp_path, "dense-1b")
    entry = summary["configurations"]["dense-1b"]
    assert entry["memory_verdict"] == "cannot tell" and entry["verdict"] == "cannot tell" and entry["status"] == "dry_run"
    assert entry["vram_delta_mib"] is None and entry["transfer"]["resolved"] is False
    assert "--seq-len 32" in " ".join(entry["command"])
    memory = json.loads((out / "dense-1b" / "result.json").read_text())["rounds"]["default-r0"]["memory"]
    assert memory["device"]["available"] is False and memory["capture_buffers"]["worked_out"]["available"] is True


def test_opt_in_runs_the_harnesss_opt_in_set_and_its_arms_are_reported_beside_the_default_captures(tmp_path):
    command = run.harness_command("dense", tmp_path, toy=False, limit=0.03, resume=False, rest=[], opt_in=True)
    assert command[command.index("--arm-set") + 1] == "opt_in" and "--arm" not in command
    assert command[command.index("--limit") + 1] == "0.03"
    started = []
    original = run.subprocess.run
    run.subprocess.run = lambda command, **kwargs: started.append(command) or subprocess.CompletedProcess(command, 2)
    try:
        assert run.main(["--out", str(tmp_path / "a"), "--configs", "moe", "--toy", "--opt-in"]) == 2
        assert run.main(["--out", str(tmp_path / "b"), "--configs", "moe", "--toy"]) == 2
    finally:
        run.subprocess.run = original
    assert [command[command.index("--arm-set") + 1] for command in started] == ["opt_in", "none"]
    folder = tmp_path / "dense"
    folder.mkdir()
    arms = {"off-again": {"baseline": "off", "verdict": "agrees", "memory": {"verdict": "met"}},
            "default": {"baseline": "off", "verdict": "met", "median": 0.01, "memory": {"verdict": "met"}},
            "updates": {"baseline": "default", "verdict": "reported", "median": 0.5, "rounds": 10, "memory": {"verdict": "met"}},
            "probe": {"baseline": "default", "verdict": "reported", "median": 0.25, "rounds": 10,
                      "memory": {"verdict": "not met"}}}
    (folder / "verdict.json").write_text(json.dumps({"status": "pass", "code": 0, "arms": arms}))
    (folder / "result.json").write_text(json.dumps({"rounds": {}}))
    read = run.read_run(folder)
    assert read["median"] == 0.01 and read["opt_in"]["updates"]["median"] == 0.5
    assert read["opt_in"]["probe"] == {"baseline": "default", "median": 0.25, "interval": None, "rounds": 10,
                                       "memory_verdict": "not met"}
    summary = run.summarize({"dense": {"exit": 0, **read}}, limit=0.03, toy=False)
    assert summary["status"] == "met"  # the opt-in arms are reported: they do not move the default capture's verdict
    text = run.table(summary)
    assert "updates over default: median +50.00%" in text and "probe over default: median +25.00%" in text
    assert "10 rounds, memory not met (reported, not part of the default capture's figure)" in text


@pytest.mark.parametrize(("planted", "own", "rest"), [
    ({"off-again": {"retries": 1}}, [], []),
    ({"off-again": {"peak": 2 ** 21}}, [], ["--max-vram-delta-mib", "1"]),
    ({"updates": {"retries": 1}}, ["--opt-in"], []),
], ids=["twin_retry", "twin_peak_over_a_ceiling", "opt_in_updates_retry"])
def test_a_noisy_capture_off_twin_or_an_opt_in_arm_not_met_in_memory_does_not_fail_the_configuration(
        tmp_path, planted, own, rest):
    """The toy run of `moe` with the harness's counters planted: one retry more in the identical capture-off arm, its
    peak over a 1 MiB ceiling, or one retry more in the opt-in `updates` arm. The configuration is a dry run, not
    failed, and its memory verdict is the default capture's own, as the harness gave it."""
    out = tmp_path / "run"
    code = run.main(["--out", str(out), "--toy", "--configs", "moe", *own, "--", "--rounds", "1", "--warmup", "50",
                     "--steps", "150", "--compile", "none", "--memory-stand-in-for-test", json.dumps(planted), *rest])
    summary = json.loads((out / "summary.json").read_text())
    entry = summary["configurations"]["moe"]
    assert (code, summary["status"], entry["status"], entry["exit"]) == (0, "dry_run", "dry_run", 0), entry
    arms = json.loads((out / "moe" / "verdict.json").read_text())["arms"]
    assert entry["memory_verdict"] == arms["default"]["memory"]["verdict"] == ("met" if own else "cannot tell")
    if own:
        assert entry["opt_in"]["updates"]["memory_verdict"] == "not met"
    else:
        assert arms["off-again"]["memory"]["verdict"] == "not met"
