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


@pytest.mark.parametrize("cell", ["cpu-3.11-2.6", "cpu-3.14-2.16", "extras", "server"])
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


SCHEDULED_JOBS = {"torch-nightly": "nightly_jobs", "frameworks-floor": "nightly_jobs", "import-record": "nightly_jobs",
                  "codeql": "weekly_jobs", "three-seeds": "weekly_jobs", "three-seeds-compare": "weekly_jobs"}


def decide(tmp_path, **env):
    """The changes job's decision, run as the runner runs it, with the outputs it writes."""
    script = job("changes").split("        id: decide\n", 1)[1].split("        run: |\n", 1)[1]
    output = tmp_path / "decided"
    output.write_text("")
    base = {k: v for k, v in os.environ.items() if not k.endswith("_INPUT") and not k.startswith(("GH_", "GITHUB_"))}
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], cwd=tmp_path, capture_output=True, text=True,
                          env={**base, "GITHUB_OUTPUT": str(output), "RUN_NUMBER": "41", **env})
    return done, dict(line.split("=", 1) for line in output.read_text().splitlines())


def test_the_nightly_cells_hold_every_pytorch_minor_version_from_the_declared_floor_to_the_newest_named():
    import tomllib

    from test_docs_tested_versions import cell_lists

    project = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (floor,) = re.findall(r"^torch>=(\d+\.\d+)$", project["optional-dependencies"]["torch"][0])
    python_floor = project["requires-python"].removeprefix(">=")
    short, full = cell_lists()
    assert short == [{"python": python_floor, "torch": floor}, {"python": "3.14", "torch": "2.16"}], short
    assert all(cell in full for cell in short) and len(full) == len({tuple(cell.items()) for cell in full})
    minors = sorted({tuple(map(int, cell["torch"].split("."))) for cell in full})
    newest = max(minors)
    assert minors == [(newest[0], minor) for minor in range(int(floor.split(".")[1]), newest[1] + 1)], minors
    pythons = sorted({int(cell["python"].split(".")[1]) for cell in full})
    assert pythons == list(range(int(python_floor.split(".")[1]), pythons[-1] + 1)), pythons


@pytest.mark.parametrize("name", sorted(SCHEDULED_JOBS))
def test_a_scheduled_job_is_not_among_the_gate_s_needs_and_runs_only_on_the_schedule_or_by_hand(tmp_path, name):
    needed = job("gate").split("    needs: [")[1].split("]")[0].split(", ")
    assert name not in needed
    text = job(name)
    output = SCHEDULED_JOBS[name]
    (condition,) = re.findall(r"\n    if: (.*)", text)
    assert condition in (f"${{{{ needs.changes.outputs.{output} == 'true' }}}}",
                         f"${{{{ !cancelled() && needs.changes.outputs.{output} == 'true' }}}}"), condition
    assert re.findall(r"\n    needs: \[?changes[,\]\n]", text + "\n"), text.split("\n    if:")[0]
    for event in ("push", "pull_request"):
        done, outputs = decide(tmp_path, EVENT=event, NIGHTLY_JOBS_INPUT="true", WEEKLY_JOBS_INPUT="true", TODAY_UTC="2026-12-27")
        assert done.returncode == 0, done.stderr
        assert outputs[output] == "false" and outputs["seeds"] == "[]", (event, outputs)
    # Its artifacts are named apart from the ids-* and pytest-log-* that shards-check reads.
    artifacts = re.findall(r"\n          (?:name|pattern): (\S+)", text.split("\n    steps:\n", 1)[1])
    assert all(a.startswith("scheduled-") or a == "tensorquill-server-debug" for a in artifacts), artifacts


@pytest.fixture
def gate_history(tmp_path, monkeypatch):
    import json

    for key in list(os.environ):
        if key.startswith(("GIT_", "GH_", "GITHUB_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.org", *args],
                                       cwd=tmp_path, text=True).strip()

    git("init", "--template=", "-q")
    gh = tmp_path / "gh"
    gh.write_text("""#!/bin/sh
test "$*" = 'api repos/org/project/actions/workflows/ci.yml/runs?event=push&status=success&per_page=100' || exit 1
echo "$RESPONSE"
exit "${API_STATUS:-0}"
""")
    gh.chmod(0o755)

    def commit(*paths):
        for name in paths:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as out:
                out.write("change\n")
            git("add", "--", name)
        git("commit", "--allow-empty", "-qm", "change")
        return dict(head_sha=git("rev-parse", "HEAD"), head_branch="gate/green", event="push", status="completed",
                    conclusion="success", path=".github/workflows/ci.yml", head_repository={"full_name": "org/project"})

    def route(*runs, **env):
        inputs = dict(EVENT="push", GITHUB_REF="refs/heads/gate/test", GITHUB_SHA=git("rev-parse", "HEAD"),
                      GITHUB_REPOSITORY="org/project", GH_TOKEN="unused", PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
                      RESPONSE=json.dumps({"workflow_runs": runs}))
        done, outputs = decide(tmp_path, **(inputs | env))
        assert done.returncode == 0, done.stderr
        return outputs["docs_only"]

    return commit, route, git


def test_gate_push_can_run_docs_for_readmes_since_the_last_green_push(gate_history, tmp_path):
    commit, route, _ = gate_history
    paths = ("README.md", "server/README.md", "server/fuzz/README.md")
    older = commit(*paths, "sdk/README.md")
    green = commit("sdk/example.py")
    commit("README.md")
    commit(*paths[1:])
    assert route(older, green) == "true"
    assert route(green, GITHUB_REF="refs/heads/main") == "false"
    assert route(green, GITHUB_SHA=older["head_sha"]) == "false"
    assert route(green, API_STATUS="1") == "false"
    assert route(green, GH_TOKEN="") == "false"
    assert route(green, PATH=str(tmp_path)) == "false"
    assert route() == route(RESPONSE="invalid") == route(RESPONSE="{}") == "false"
    same_tree = commit()
    assert route(green) == "false"
    commit("sdk/README.md")
    assert route(same_tree) == "false"
    assert route(green) == "false"
    assert route(EVENT="pull_request", PR_BASE=same_tree["head_sha"]) == "true"


def test_gate_push_keeps_code_jobs_for_an_untested_parent_even_after_a_readme_edit(gate_history):
    commit, route, git = gate_history
    green = commit("README.md")
    parent = commit("sdk/example.py")
    sibling = git("commit-tree", "HEAD^{tree}", "-p", green["head_sha"], "-m", "sibling")
    commit("README.md")
    assert route(parent) == "true"
    for other in (dict(head_sha=sibling), dict(event="workflow_dispatch"), dict(event="pull_request"),
                  dict(conclusion="failure"), dict(status="in_progress"), dict(head_branch="work"),
                  dict(path=".github/workflows/other.yml"), dict(head_repository={"full_name": "fork/project"})):
        assert route(parent | other, green, BEFORE=parent["head_sha"]) == "false", other


@pytest.mark.parametrize("other", ["experiments/README.md", "guide.md", ".github/chart.svg", "sdk/code.py"])
def test_gate_push_requires_every_changed_file_to_be_a_supported_readme(gate_history, other):
    commit, route, git = gate_history
    green = commit("README.md", other)
    commit("README.md", other)
    assert route(green) == "false"
    git("update-ref", "refs/remotes/origin/main", green["head_sha"])
    expected = "true" if other == "guide.md" else "false"
    assert route(EVENT="pull_request", PR_BASE=green["head_sha"]) == expected
    assert route(EVENT="workflow_dispatch") == expected
    assert route(EVENT="workflow_dispatch", FULL_INPUT="true") == "false"
    assert route(EVENT="schedule") == "false"


def test_a_readme_rename_does_not_shorten_a_gate_push(gate_history):
    commit, route, git = gate_history
    green = commit("README.md", "server/example.py")
    git("mv", "README.md", "server/README.md")
    commit()
    assert route(green) == "false"


def test_a_push_decides_the_same_jobs_and_cells_as_before_and_starts_no_scheduled_job(tmp_path):
    import json

    done, outputs = decide(tmp_path, EVENT="push", TODAY_UTC="2026-12-27")
    assert done.returncode == 0, done.stderr
    cells = [{"python": "3.11", "torch": "2.6"}, {"python": "3.14", "torch": "2.16"}]
    assert outputs == {"docs_only": "false", "full": "false", "nightly_jobs": "false", "weekly_jobs": "false", "seeds": "[]",
                       "cpu_matrix": json.dumps({"include": [{**cell, "shard": s, "shards": 3} for cell in cells for s in (1, 2, 3)]})}


@pytest.mark.parametrize("day, inputs, nightly, weekly, seeds", [
    ("2026-12-27", {"EVENT": "schedule"}, "true", "true", "[411, 412, 413]"),
    ("2026-12-28", {"EVENT": "schedule"}, "true", "false", "[]"),
    ("2026-12-27", {"EVENT": "workflow_dispatch"}, "false", "false", "[]"),
    ("2026-12-28", {"EVENT": "workflow_dispatch", "NIGHTLY_JOBS_INPUT": "true"}, "true", "false", "[]"),
    ("2026-12-28", {"EVENT": "workflow_dispatch", "WEEKLY_JOBS_INPUT": "true"}, "false", "true", "[411, 412, 413]"),
    ("2026-12-28", {"EVENT": "workflow_dispatch", "WEEKLY_JOBS_INPUT": "true", "SEEDS_INPUT": "7, 8,9"}, "false", "true", "[7, 8, 9]"),
    ("2026-12-28", {"EVENT": "workflow_dispatch", "FULL_INPUT": "true"}, "false", "false", "[]"),
], ids=["schedule-on-a-sunday", "schedule-on-a-monday", "by-hand-with-no-input", "by-hand-with-nightly-jobs",
        "by-hand-with-weekly-jobs", "by-hand-with-weekly-jobs-and-seeds", "by-hand-with-full"])
def test_the_nightly_jobs_run_every_night_the_weekly_ones_on_sunday_and_each_by_its_input(tmp_path, day, inputs, nightly, weekly, seeds):
    done, outputs = decide(tmp_path, TODAY_UTC=day, **inputs)
    assert done.returncode == 0, done.stderr
    assert (outputs["nightly_jobs"], outputs["weekly_jobs"], outputs["seeds"]) == (nightly, weekly, seeds), done.stdout


@pytest.mark.parametrize("seeds", ["1,2", "1,1,2", "a,b,c", "1,2,-3", "1,2,4294967296"],
                         ids=["two", "one-twice", "not-integers", "negative", "past-the-hash-seed-range"])
def test_seeds_given_by_hand_are_three_different_integers_or_the_run_stops_with_why(tmp_path, seeds):
    done, _ = decide(tmp_path, EVENT="workflow_dispatch", WEEKLY_JOBS_INPUT="true", SEEDS_INPUT=seeds, TODAY_UTC="2026-12-28")
    assert done.returncode == 1 and "three-seeds needs three different seeds" in done.stderr, done.stderr


def test_every_action_a_scheduled_job_uses_is_pinned_by_its_full_commit_with_its_version():
    for name in SCHEDULED_JOBS:
        uses = re.findall(r"\n      - uses: (.*)", job(name))
        assert uses, name
        for line in uses:
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", line), (name, line)


def test_the_floor_run_installs_the_floors_sdk_pyproject_declares_and_runs_the_framework_job_s_own_cases():
    import tomllib

    extras = tomllib.loads((SDK / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    declared = [spec.replace(">=", "==") for extra in ("lightning", "huggingface") for spec in extras[extra]]
    assert all(re.fullmatch(r"[a-z]+==[\d.]+", spec) for spec in declared), declared
    done = subprocess.run([sys.executable, "packaging/framework_floors.py"], cwd=SDK, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.split() == declared, done.stdout + done.stderr
    floor = job("frameworks-floor")
    install = floor.split("      - name: Install\n", 1)[1].split("\n      - ", 1)[0]
    assert 'python packaging/framework_floors.py > "$RUNNER_TEMP/floors.txt"' in install
    (pinned,) = [line.strip() for line in job("frameworks").splitlines() if "-c packaging/framework-pins.txt" in line]
    left_out = "\n          LEFT_OUT_PACKAGES: trl peft"
    kept = " ".join(word for word in pinned.split(" ") if word not in ("trl", "peft"))
    assert kept.replace("-c packaging/framework-pins.txt", '-c "$RUNNER_TEMP/floors.txt"') in install, pinned
    assert not {"trl", "peft"} & set(re.split(r"[\s,;]+", install)), install
    libraries = r"(lightning|transformers|accelerate|trl|datasets|peft)"
    assert not re.findall(libraries + r"\s*[=<>~!]=", floor) and "framework-pins" not in floor, install
    cases = "      - name: The framework cases, offline, each required case run\n"
    step = floor.split(cases, 1)[1].split("\n      - ", 1)[0]
    assert step.count(left_out) == 1
    assert step.replace(left_out, "") == job("frameworks").split(cases, 1)[1].split("\n      - ", 1)[0]
    assert re.findall(r'pip install "torch==([\d.*]+)"', floor) == re.findall(r'pip install "torch==([\d.*]+)"', job("frameworks"))


def test_the_nightly_and_seeded_jobs_run_the_chosen_files_and_the_seed_as_the_scripts_say():
    nightly = job("torch-nightly")
    assert "pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cpu" in nightly
    assert 'python ci/compile_tests.py > "$RUNNER_TEMP/files.txt"' in nightly and "set -o pipefail" in nightly
    assert '$(cat "$RUNNER_TEMP/files.txt")' in nightly
    seeded = job("three-seeds")
    assert "seed: ${{ fromJSON(needs.changes.outputs.seeds) }}" in seeded and "fail-fast: false" in seeded
    assert "PYTHONHASHSEED: ${{ matrix.seed }}" in seeded
    assert '-p ci.pytest_outcomes --outcomes="$RUNNER_TEMP/outcomes.json" -p ci.pytest_file_order --file-order-seed="$SEED" --hypothesis-seed="$SEED"' in seeded
    assert "--ignore" not in seeded and "SHARD" not in seeded
    compare = job("three-seeds-compare")
    assert "needs: [changes, three-seeds]" in compare and "pattern: scheduled-seed-*" in compare
    assert 'python ci/compare_seeds.py ../seeds "$SEEDS"' in compare and "set -o pipefail" in compare
    record = job("import-record")
    assert "fetch-depth: 0" in record and 'git rev-parse -q --verify "refs/tags/v0.1.0"' in record
    assert "TENSORQUILL_BUILD_SKIP_SERVER: \"1\"" in record and "python sdk/ci/import_record.py" in record
    codeql = job("codeql")
    assert codeql.split("    permissions:\n", 1)[1].split("\n    steps:", 1)[0].split() == [
        "actions:", "read", "contents:", "read", "security-events:", "write"]
    assert "languages: python" in codeql and "build-mode: none" in codeql and "continue-on-error" not in codeql
    assert WORKFLOW.split("\npermissions:\n", 1)[1].split("\n\n", 1)[0].split() == ["contents:", "read"]


def _installed(name):
    """Every package and extra a job's Install step names, '.[a,b]' counted as its extras."""
    step = job(name).split("      - name: Install\n", 1)[1].split("\n      - ", 1)[0]
    found = set()
    for line in step.splitlines():
        line = line.split("  #", 1)[0].strip()
        if line.startswith(("pip install ", "python -m playwright install ")):
            for word in line.split()[2:]:
                word = word.strip("'\"")
                extras = re.fullmatch(r"\.\[([a-z,]+)\]", word)
                found.update(f"extra:{e}" for e in extras.group(1).split(",")) if extras else found.add(word)
    return found


def test_the_three_seed_run_installs_what_the_extras_and_server_jobs_install_and_fails_on_a_failed_pytest():
    assert _installed("three-seeds") == _installed("extras") | _installed("server"), (
        _installed("three-seeds") ^ (_installed("extras") | _installed("server")))
    tests = job("three-seeds").split("      - name: The whole suite, seeded\n", 1)[1].split("\n      - ", 1)[0]
    assert "set -o pipefail" in tests


def test_the_frameworks_extras_and_three_seed_jobs_install_the_framework_extras_under_the_framework_pins():
    """Each pip line of these jobs that installs the lightning or huggingface extra gives `-c` the framework pins, so
    each job tests the versions that file names and a new release of a library changes nothing they run. The floors
    job, which installs the declared floors in their place, is held apart (the floor test above)."""
    assert (SDK / "packaging/framework-pins.txt").is_file()
    for name in ("frameworks", "extras", "three-seeds"):
        install = job(name).split("      - name: Install\n", 1)[1].split("\n      - ", 1)[0]
        lines = [line.split("  #", 1)[0].strip() for line in install.splitlines()]
        framework = [line for line in lines
                     if line.startswith("pip install ") and re.search(r"\.\[[a-z,]*\b(lightning|huggingface)\b", line)]
        assert framework, name
        for line in framework:
            words = line.split()
            constraints = [words[i + 1] for i, word in enumerate(words[:-1]) if word == "-c"]
            assert "packaging/framework-pins.txt" in constraints, (name, line)


PINNED_BY_FILE = ("boto3", "build", "moto", "numpy", "twine")
CI_REQUIREMENTS = SDK / "packaging/ci-requirements.txt"


def test_every_job_that_installs_a_pytorch_minor_version_installs_the_newest_of_the_gate():
    """Each job that installs a released PyTorch as `torch==<minor>.*` installs the newest PyTorch of the gate's cells,
    so that moving the newest moves every such job. OLMo-core's job is apart (OLMo-core holds its users below a
    version), and TorchTitan's names one exact version."""
    from test_docs_tested_versions import cell_lists

    short, _ = cell_lists()
    newest = max((cell["torch"] for cell in short), key=lambda version: tuple(map(int, version.split("."))))
    names = re.findall(r"^  ([\w-]+):$", WORKFLOW.split("\njobs:\n", 1)[1], flags=re.M)
    found = {name: set(re.findall(r'pip install "torch==(\d+\.\d+)\.\*"', job(name))) for name in names}
    found = {name: versions for name, versions in found.items() if versions and name != "olmo-core"}
    assert {"docs", "extras", "frameworks", "trackers", "server", "frameworks-floor", "three-seeds"} <= set(found), found
    assert all(versions == {newest} for versions in found.values()), (newest, found)


def _steps(text):
    """(working directory, step) for each step of a workflow: the directory the step, its job or the workflow sets in
    `working-directory:` (a step's own line, a job's or the workflow's `defaults: run:`), else the repository's root,
    as GitHub chooses it; read as a path from the root, `${{ github.workspace }}` being the root itself."""
    head, jobs = text.split("\njobs:\n", 1)
    top = re.findall(r"\ndefaults:\n  run:\n    working-directory: (\S.*)\n", head)
    for body in re.split(r"\n  [\w-]+:\n", "\n" + jobs):
        own = re.findall(r"\n    defaults:\n      run:\n        working-directory: (\S.*)\n", body)
        for step in body.split("\n      - ")[1:]:
            where = (re.findall(r"\n        working-directory: (\S.*)", step) or own or top or ["."])[0]
            yield SDK.parent / ("." if where == "${{ github.workspace }}" else where), step


def _pip_lines(text):
    """(working directory, step, line, the packages the line names without a version, its -c file or None)."""
    for where, step in _steps(text):
        for line in step.splitlines():
            line = line.split("  #", 1)[0].strip()
            if not re.search(r"(^|[\s/])pip install ", line):
                continue
            words = line.split(" install ", 1)[1].split()
            bare = sorted(word.strip("'\"").split("[")[0] for i, word in enumerate(words)
                          if not word.startswith("-") and (i == 0 or words[i - 1] not in ("-c", "--index-url"))
                          and word.strip("'\"").split("[")[0] in PINNED_BY_FILE)
            constraint = words[words.index("-c") + 1].strip("'\"") if "-c" in words else None
            yield where, step, line, bare, constraint


def test_every_install_of_numpy_moto_boto3_build_or_twine_writes_its_version_or_takes_the_ci_requirements_file():
    """In ci.yml, server-wheels.yml and supply-chain.yml, a pip line that names one of the five without `==` beside it
    gives `-c` the one file that pins them, by a path that reaches it from where the line runs: relative to the step's
    working directory (no `cd` before it in the step), from $GITHUB_WORKSPACE, or, inside a container, the path a
    `docker run` of the same step mounts the file at."""
    found = []
    for name in ("ci.yml", "server-wheels.yml", "supply-chain.yml"):
        for where, step, line, bare, constraint in _pip_lines((SDK.parent / ".github/workflows" / name).read_text(encoding="utf-8")):
            if not bare:
                continue
            assert constraint and constraint.endswith("ci-requirements.txt"), (name, line)
            if constraint.startswith("$GITHUB_WORKSPACE/"):
                path = SDK.parent / constraint.removeprefix("$GITHUB_WORKSPACE/")
            elif constraint.startswith("/"):
                (source,) = re.findall(r'-v "\$PWD/([^:"]+):' + re.escape(constraint) + r':ro"', step)
                path = where / source
            else:
                assert "\n          cd " not in step.split(line, 1)[0], (name, line)
                path = where / constraint
            assert path.as_posix().endswith("packaging/ci-requirements.txt") and path.resolve() == CI_REQUIREMENTS, (name, line, path)
            found.append((name, tuple(bare)))
    assert sorted(found) == sorted([
        ("ci.yml", ("numpy",)), ("ci.yml", ("boto3", "moto")), ("ci.yml", ("build", "twine")), ("ci.yml", ("numpy",)),
        ("ci.yml", ("boto3", "moto")), ("server-wheels.yml", ("build", "twine")), ("server-wheels.yml", ("build",)),
        ("server-wheels.yml", ("build",))]), found


def test_the_ci_requirements_file_pins_exactly_the_five_each_to_one_full_version():
    lines = [line for line in CI_REQUIREMENTS.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    assert [line.split("==")[0] for line in lines] == list(PINNED_BY_FILE), lines
    assert all(re.fullmatch(r"[a-z0-9]+==\d+\.\d+\.\d+", line) for line in lines), lines


def test_dependabot_s_pip_entry_reads_the_ci_requirements_file():
    """Dependabot's pip entry for /sdk reads the .txt files of that folder and of each folder directly under it whose
    name holds "requirements", and leaves out only what its exclude-paths name: framework-pins.txt alone."""
    assert CI_REQUIREMENTS.is_file()
    from test_ci_supply_chain import load

    assert "requirements" in CI_REQUIREMENTS.name and CI_REQUIREMENTS.suffix == ".txt"
    assert CI_REQUIREMENTS.parent.parent == SDK
    updates = load((SDK.parent / ".github/dependabot.yml").read_text(encoding="utf-8"))["updates"]
    (pip,) = [entry for entry in updates if entry["package-ecosystem"] == "pip"]
    assert pip["directory"] == "/sdk" and pip["exclude-paths"] == ["packaging/framework-pins.txt"], pip


def test_each_install_step_that_takes_the_ci_requirements_file_ends_by_listing_what_pip_installed():
    ends = [step.rstrip().splitlines()[-1].strip() for _, step in _steps(WORKFLOW)
            if step.startswith("name: Install\n") and "ci-requirements.txt" in step]
    assert ends == ["python -m pip freeze"] * 3, ends
    after = job("package").split("python -m pip install build twine", 1)[1].splitlines()
    assert after[1].strip() == "python -m pip freeze", after[:2]
