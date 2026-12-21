"""Run the CI commands against small collections without starting a hosted workflow."""
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SDK = Path(__file__).resolve().parents[1]
WORKFLOW = (SDK.parent / ".github/workflows/ci.yml").read_text(encoding="utf-8")
BASELINE = "tests/test_scalar_store_seams.py::test_hugging_face_s_eval_on_start_baseline_reaches_the_store_as_a_scalar_only_record"


def job(name):
    return re.split(r"\n  [\w-]+:\n", WORKFLOW.split(f"\n  {name}:\n", 1)[1], 1)[0]


def test_frameworks_runs_and_requires_the_real_trainer_baseline_against_the_built_server():
    steps = job("frameworks")
    assert "needs: [changes, server-binary]" in steps
    assert "name: tensorquill-server-debug" in steps
    assert "chmod +x ../server/target/debug/tensorquill-server" in steps
    assert "TENSORQUILL_SERVER_BIN: ${{ github.workspace }}/server/target/debug/tensorquill-server" in steps
    assert "pyarrow.flight" in steps and "protocol" in steps
    assert "CASES_GROUP: frameworks" in steps
    assert BASELINE in steps.split("--junitxml=")[1].split()


@pytest.mark.parametrize("name", ["cpu", "extras", "server", "frameworks", "olmo-core"])
def test_each_sdk_job_binds_its_report_to_the_execution_and_uploads_it_on_failure(name):
    steps = job(name)
    assert 'python -m pytest -p ci.pytest_outcomes --outcomes="$RUNNER_TEMP/outcomes.json" -ra' in steps
    assert "CHECK_RUN_ID: ${{ job.check_run_id }}" in steps
    if name in ("cpu", "extras", "server"):
        assert "CI_SHARD: ${{ matrix.shard }}" in steps
        assert 'ids/check.txt' in steps
    upload = steps.split("python -m pytest -p ci.pytest_outcomes")[1]
    assert "if: ${{ !cancelled() }}" in upload
    assert f"name: pytest-log-{name}" in upload
    assert "${{ runner.temp }}/outcomes.json" in upload


def test_coverage_runs_even_after_a_producer_failure_and_uses_all_attempts():
    check = job("shards-check")
    assert "needs: [changes, cpu, extras, server, frameworks, olmo-core, trackers]" in check
    assert "actions: read" in check and "actions/checkout@" in check
    assert "pattern: pytest-log-*" in check
    assert "--paginate --slurp" in check and "jobs?filter=all" in check
    assert "python sdk/ci/check_outcomes.py" in check
    assert "shards-check" in job("gate") and "always()" in job("gate")


@pytest.mark.parametrize("name", ["frameworks", "olmo-core"])
def test_targeted_junit_check_uses_the_same_reviewed_cases_and_rejects_every_unlisted_skip(tmp_path, name):
    import json
    import xml.etree.ElementTree as ET

    steps = job(name)
    assert f"CASES_GROUP: {name}" in steps
    script = textwrap.dedent(WORKFLOW.split("  CASES_CHECK: |\n", 1)[1].split("\njobs:", 1)[0])
    required = json.loads((SDK / "ci/required_cases.json").read_text())[name]
    allowed = steps.split("EXPECTED_SKIPS: |")[1].split("        run:")[0].split() if name == "frameworks" else []
    assert len(allowed) == (6 if name == "frameworks" else 0)
    path = tmp_path / "result.xml"
    env = dict(os.environ, CASES_GROUP=name, CASES_REPORT=str(path), EXPECTED_SKIPS="\n".join(allowed))
    suite = ET.Element("testsuite")
    for node in required + allowed:
        file, case = node.split("::", 1)
        element = ET.SubElement(suite, "testcase", file=file, name=case)
        if node in allowed:
            ET.SubElement(element, "skipped")
    for broken in (False, True):
        if broken:
            ET.SubElement(suite[0], "skipped")
            ET.SubElement(ET.SubElement(suite, "testcase", file="other.py", name="test_new"), "skipped")
        ET.ElementTree(suite).write(path)
        proc = subprocess.run([sys.executable, "-c", script], cwd=SDK, env=env, capture_output=True, text=True)
        assert proc.returncode == int(broken), proc.stdout + proc.stderr
        if broken:
            assert required[0] in proc.stdout and "other.py::test_new" in proc.stdout


def test_partition_rejects_duplicate_and_omitted_membership_even_with_same_totals(tmp_path):
    script = job("shards-check").split("      - name: Compare the shards' lists and runs")[1]
    script = textwrap.dedent(script.split("        run: |\n", 1)[1].split("      - name:")[0])
    env = dict(os.environ, CPU_MATRIX='{"include":[{"python":"3.11","torch":"2.6","shards":3}]}',
               SHARD_IDS=str(tmp_path / "ids"), SHARD_LOGS=str(tmp_path / "logs"))
    for cell, size in [("cpu-3.11-2.6", 3), ("extras", 2), ("server", 4)]:
        cases = [f"tests/test_one.py::test_part[{index}]\n" for index in range(size)]
        for index, case in enumerate(cases, 1):
            ids = tmp_path / "ids" / f"ids-{cell}-{index}"
            logs = tmp_path / "logs" / f"pytest-log-{cell}-{index}"
            ids.mkdir(parents=True)
            logs.mkdir(parents=True)
            (ids / "all.txt").write_text("".join(cases) + f"{size} tests collected\n")
            (ids / "shard.txt").write_text(case + "1 test collected\n")
            (logs / "pytest.log").write_text("=== 1 passed in 1.2s ===\n")
    for broken in (False, True):
        if broken:
            (ids / "shard.txt").write_text(cases[0] + "1 test collected\n")
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
        assert proc.returncode == int(broken), proc.stdout + proc.stderr
        if broken:
            assert "in no shard: " + cases[-1].strip() in proc.stdout
            assert "in more than one shard, or in no full list: " + cases[0].strip() in proc.stdout


@pytest.mark.parametrize("reason", ["pyarrow", "server binary", "TENSORQUILL_SERVER_BIN", "tensorquill-server", "no CUDA"])
def test_server_dependency_guard_rejects_only_missing_server_prerequisites(tmp_path, reason):
    guard = job("server").split("          if grep -E ", 1)[1].split("          fi\n", 1)[0]
    (tmp_path / "server-pytest.log").write_text(f"SKIPPED [1] tests/test_example.py:11: {reason}\n")
    done = subprocess.run(["bash", "-c", "if grep -E " + guard + "fi"], env=dict(os.environ, RUNNER_TEMP=str(tmp_path)))
    assert done.returncode == int(reason != "no CUDA")
