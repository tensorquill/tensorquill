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
    return re.split(r"\n  [\w-]+:\n", WORKFLOW.split(f"\n  {name}:\n", 1)[1], maxsplit=1)[0]


def test_frameworks_runs_and_requires_the_real_trainer_baseline_against_the_built_server():
    steps = job("frameworks")
    assert "needs: [changes, server-binary]" in steps
    assert "name: tensorquill-server-debug" in steps
    assert "chmod +x ../server/target/debug/tensorquill-server" in steps
    assert "TENSORQUILL_SERVER_BIN: ${{ github.workspace }}/server/target/debug/tensorquill-server" in steps
    assert "pyarrow.flight" in steps and "protocol" in steps
    assert "CASES_GROUP: frameworks" in steps
    assert BASELINE in steps.split("--junitxml=")[1].split()


@pytest.mark.parametrize("name", ["cpu", "extras", "server", "frameworks", "olmo-core", "trackers", "torchtitan"])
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
    assert "needs: [changes, cpu, extras, server, frameworks, olmo-core, trackers, torchtitan]" in check
    assert "actions: read" in check and "actions/checkout@" in check
    assert "pattern: pytest-log-*" in check
    assert "--paginate --slurp" in check and "jobs?filter=all" in check
    assert "python sdk/ci/check_outcomes.py" in check
    assert "shards-check" in job("gate") and "always()" in job("gate")


@pytest.mark.parametrize("name", ["frameworks", "olmo-core", "torchtitan"])
def test_targeted_junit_check_uses_the_same_reviewed_cases_and_rejects_every_unlisted_skip(tmp_path, name):
    import json
    import xml.etree.ElementTree as ET

    steps = job(name)
    assert f"CASES_GROUP: {name}" in steps
    script = textwrap.dedent(WORKFLOW.split("  CASES_CHECK: |\n", 1)[1].split("\njobs:", 1)[0])
    required = json.loads((SDK / "ci/required_cases.json").read_text())[name]
    allowed = steps.split("EXPECTED_SKIPS: |")[1].split("        run:")[0].split() if name == "frameworks" else []
    assert len(allowed) == (9 if name == "frameworks" else 0)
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


@pytest.mark.parametrize("name", ["frameworks", "olmo-core", "torchtitan"])
def test_every_required_case_of_a_targeted_job_is_one_its_pytest_command_runs(name):
    """A case the group requires and the job's command does not select is in no report, so the job fails on every
    commit. The command names the case's file, the case itself, or its function with every parameter."""
    import json
    import shlex

    command = next(line for line in job(name).splitlines() if "--junitxml=" in line)
    named = {word for word in shlex.split(command) if word.startswith("tests/")}
    required = json.loads((SDK / "ci/required_cases.json").read_text())[name]
    unrun = [case for case in required if not {case, case.split("[", 1)[0], case.split("::", 1)[0]} & named]
    assert not unrun, unrun


@pytest.mark.parametrize("cell", ["cpu-3.11-2.6", "cpu-3.14-2.15", "extras", "server"])
def test_the_shard_plan_has_a_measured_time_for_most_test_files_of_each_cell(cell):
    """The plan weighs a test file it has no measured time for by its size alone. On Dec 26, 2026 the times were five
    days old, 144 of 619 test files had none, those held a third of a cell's seconds, and one shard of three was stopped
    by its 45-minute limit at 94% of its tests with none failed. A cell with more than a tenth of its files unmeasured
    is refreshed from the reports of a run that passed."""
    import json

    measured = json.loads((SDK / "ci/shard_seconds.json").read_text())[cell]
    files = {path.relative_to(SDK).as_posix() for pattern in ("test_*.py", "*_test.py") for path in (SDK / "tests").rglob(pattern)}
    unmeasured = sorted(files - set(measured))
    assert len(unmeasured) * 10 <= len(files), f"{len(unmeasured)} of {len(files)} test files have no measured time, such as {unmeasured[:3]}"


def test_partition_rejects_duplicate_and_omitted_membership_even_with_same_totals(tmp_path):
    script = job("shards-check").split("      - name: Compare the shards' lists and runs")[1]
    script = textwrap.dedent(script.split("        run: |\n", 1)[1].split("      - name:")[0])
    env = dict(os.environ, CPU_MATRIX='{"include":[{"python":"3.11","torch":"2.6","shards":3}]}',
               SHARD_IDS=str(tmp_path / "ids"), SHARD_LOGS=str(tmp_path / "logs"))
    for cell, size in [("cpu-3.11-2.6", 3), ("extras", 4), ("server", 4)]:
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
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, cwd=tmp_path)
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


def plan(tmp_path, cell, times, count=2, index=1):
    import json

    folder = tmp_path / "ci"
    folder.mkdir(exist_ok=True)
    (folder / "shard_seconds.json").write_text(json.dumps(times))
    script = textwrap.dedent(WORKFLOW.split("  SHARD_PLAN: |\n")[1].split("  CASES_CHECK: |")[0])
    env = dict(os.environ, SHARD_TOTAL=str(count), SHARD_INDEX=str(index), SHARD_CELL=cell,
               SHARD_SECONDS_PER_BYTE="1", GITHUB_OUTPUT=str(tmp_path / "outputs"))
    return subprocess.run([sys.executable, "-c", script], env=env, cwd=tmp_path, capture_output=True, text=True)


def test_shards_use_their_own_costs(tmp_path):
    folder = tmp_path / "tests"
    folder.mkdir()
    for name in ("b", "c", "a"):
        (folder / f"test_{name}.py").write_text("pass")
    costs = {"extras": {"tests/test_b.py": 10}, "server": {"tests/test_c.py": 10}}
    for cell, first in [("extras", "b"), ("server", "c"), ("cpu-3.12-2.9", "a")]:
        run = plan(tmp_path, cell, costs)
        assert run.returncode == 0, run.stderr
        assert run.stdout.splitlines()[2] == f"  tests/test_{first}.py"
        assert plan(tmp_path, cell, costs).stdout == run.stdout


def test_new_files_and_renames_partition_once(tmp_path):
    import shlex

    folder = tmp_path / "tests"
    folder.mkdir()
    names = ["new_test.py", "test_b.py", "test_c.py", "test_d.py", "test_renamed.py"]
    for i, name in enumerate(names, 1):
        (folder / name).write_text(" " * i)
    costs = {"extras": {"tests/test_removed.py": 500, "tests/test_b.py": 8}}
    selected = []
    for index in range(1, 5):
        run = plan(tmp_path, "extras", costs, 4, index)
        assert run.returncode == 0, run.stderr
        options = (tmp_path / "outputs").read_text().splitlines()[-1].removeprefix("addopts=")
        excluded = {Path(arg.removeprefix("--ignore=")).name for arg in shlex.split(options)}
        assert excluded < set(names)
        selected.append(sorted(set(names) - excluded))
    assert selected == [["test_b.py"], ["test_renamed.py"], ["test_d.py"], ["new_test.py", "test_c.py"]]
    extras = job("extras")
    assert "shard: [1, 2, 3, 4]" in extras and "SHARD_TOTAL: 4" in extras
    assert "shard ${{ matrix.shard }} of 4" in extras
    assert '("extras", 4)' in job("shards-check")


def test_invalid_shard_inputs_fail(tmp_path):
    folder = tmp_path / "tests"
    folder.mkdir()
    (folder / "test_a.py").write_text("pass")
    for invalid in [0, -1, True, "five", None, float("nan"), float("inf")]:
        bad = plan(tmp_path, "server", {"server": {"tests/test_a.py": invalid}}, count=1)
        assert bad.returncode != 0 and "test_a.py" in bad.stderr
    for count, index in [(0, 1), (1, 0), (1, 2), (2, 2)]:
        bad = plan(tmp_path, "server", {}, count, index)
        assert bad.returncode != 0 and "shard" in bad.stderr


def test_experiment_outcomes_require_clean_pytest_phases_and_exact_ids(tmp_path):
    from test_ci_outcomes import record

    env = dict(os.environ, REQUIRED_CASES="test_sample.py::test_value", EXPECTED_SKIPS="")
    command = [sys.executable, str(SDK / "ci/check_experiment.py"), str(tmp_path / "report.json")]

    def check(source):
        record(tmp_path, source)
        return subprocess.run(command, cwd=SDK, env=env, text=True, capture_output=True)

    passing = "def test_value(): pass"
    assert check(passing).returncode == 0
    unexpected = check("import pytest\n@pytest.mark.xfail(reason='issue')\n" + passing)
    assert unexpected.returncode == 1 and "call xpassed" in unexpected.stdout
    moved = check("class TestOther:\n    def test_value(self): pass")
    assert moved.returncode == 1 and "test_sample.py::test_value" in moved.stdout
    assert check(passing).returncode == 0
    env.update(REQUIRED_CASES="", EXPECTED_SKIPS="test_sample.py::test_value")
    skip = "import pytest\n@pytest.mark.skip(reason='CUDA optimizer check requires a GPU')\n" + passing
    assert check(skip).returncode == 0
    assert check(skip.replace("CUDA optimizer check requires a GPU", "unknown")).returncode == 1
    for step in job("extras").split("          REQUIRED_CASES: |\n")[1:]:
        assert '-p ci.pytest_outcomes --outcomes="$CASES_REPORT.json"' in step
        assert 'python ci/check_experiment.py "$CASES_REPORT.json"' in step


NOTICE_STEP = "- name: THIRD-PARTY-LICENSES is what Cargo.lock gives"


def test_the_notice_step_regenerates_the_file_from_the_lock_with_the_one_cargo_about_the_file_names():
    """The step installs cargo-about at one exact version, the one the notice's first lines and its template name,
    fetches the crates and generates the notice from server/Cargo.lock offline, fails on any warning of cargo-about (a
    clarification whose file changed is only warned about, and its text left out), and fails with one line that says
    how to generate it again when any of the three copies differs by a byte."""
    step = job("server-rust").split(NOTICE_STEP, 1)[1].split("\n      - ", 1)[0]
    (version,) = re.findall(r"cargo install --locked cargo-about@(\S+) --features cli\n", step)
    assert re.fullmatch(r"\d+\.\d+\.\d+", version), f"cargo-about is installed as {version!r}, not one exact version"
    server = SDK.parent / "server"
    named = f"by cargo-about {version};"
    assert named in (server / "THIRD-PARTY-LICENSES").read_text(encoding="utf-8").split("\n\n", 1)[0]
    assert named in (server / "about.hbs").read_text(encoding="utf-8").split("\n\n", 1)[0]
    assert "shell: bash" in step and "working-directory: server" in step and "if: ${{ !cancelled() }}" in step
    assert "\n          cargo fetch --locked\n" in step
    generate = "cargo about generate --frozen -c about.toml about.hbs | tr -d '\\r'"
    generate_in_step = generate.replace(" |", ' 2> "$RUNNER_TEMP/about.err" |', 1)
    assert (f'\n          {generate_in_step} > "$RUNNER_TEMP/THIRD-PARTY-LICENSES" || '
            '{ cat "$RUNNER_TEMP/about.err"; exit 1; }\n') in step
    warned = re.findall(r'\n          if \[ -s "\$RUNNER_TEMP/about.err" \]; then\n'
                        r'            cat "\$RUNNER_TEMP/about.err"\n'
                        r'            echo "::error::cargo-about warned (.*)"\n'
                        r'            exit 1\n          fi\n', step)
    assert len(warned) == 1 and "server/about.toml" in warned[0] and "generate the file again" in warned[0], warned
    assert "for copy in THIRD-PARTY-LICENSES ../sdk/THIRD-PARTY-LICENSES ../THIRD-PARTY-LICENSES; do" in step
    (error,) = re.findall(r'cmp -s "\$RUNNER_TEMP/THIRD-PARTY-LICENSES" "\$copy" \|\| '
                          r'\{ echo "::error::(.*)"; exit 1; \}', step)
    assert f"run cargo fetch --locked && {generate} > THIRD-PARTY-LICENSES" in error, error


def test_the_lint_step_installs_the_ruff_that_the_dev_extra_pins():
    import tomllib

    dev = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["dev"]
    pinned = [spec for spec in dev if spec.startswith("ruff")]
    lint = job("package").split("- name: Lint with Ruff", 1)[1].split("\n      - ", 1)[0]
    assert len(pinned) == 1 and pinned[0].startswith("ruff=="), dev
    assert re.findall(r"ruff==[\w.]+", lint) == pinned, lint
    # The whole step: no `|| true`, no line taken out, the whole tree from the root (experiments/ too), and no
    # continue-on-error in the step or the job.
    assert lint == (" (lint only; no formatter)\n        working-directory: ${{ github.workspace }}\n        run: |\n"
                    f'          python -m pip install "{pinned[0]}"\n          ruff check --output-format=github .'), lint
    assert "continue-on-error" not in job("package")
