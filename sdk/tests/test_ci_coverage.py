"""Exercise the coverage commands on small, independent reports."""
import json
import os
import subprocess
import sys
import textwrap

from test_ci_workflow import SDK, WORKFLOW, job


def junit(tmp_path, cases, required):
    xml = tmp_path / "cases.xml"
    xml.write_text("<testsuite>" + "".join(cases) + "</testsuite>")
    command = textwrap.dedent(WORKFLOW.split("  CASES_CHECK: |\n")[1].split("\njobs:")[0])
    env = dict(os.environ, CASES_REPORT=str(xml), REQUIRED_CASES=required)
    return subprocess.run([sys.executable, "-c", command], env=env, capture_output=True, text=True)


def test_experiment_reports_count_each_case_once(tmp_path):
    row = '<testcase file="one.py" name="test_one"/>'
    assert junit(tmp_path, [row], "one.py::test_one").returncode == 0
    duplicate = junit(tmp_path, [row, row], "one.py::test_one")
    assert duplicate.returncode == 1 and "one.py::test_one" in duplicate.stdout


def test_every_supported_execution_is_required(monkeypatch):
    monkeypatch.syspath_prepend(str(SDK / "ci"))
    import check_coverage as coverage

    cells = coverage.inventory()
    assert {name: len(passes) for name, (passes, _) in cells.items()} == {
        "cpu-3.11-2.6": 21926, "cpu-3.14-2.16": 22138, "extras": 22967,
        "server": 23463, "frameworks": 100, "olmo-core": 289, "trackers": 21, "torchtitan": 72}
    case = "tests/test_ui_page.py::test_the_page_s_pure_functions_pass_their_tests"
    assert case in cells["server"][0]
    expected = ({case}, {})
    rows = [{"phase": phase, "outcome": "passed"} for phase in ("setup", "call", "teardown")]
    assert not list(coverage.review("server", expected, {case: rows}, []))
    rows[1].update(outcome="skipped", reason="node unavailable")
    failure = list(coverage.review("server", expected, {case: rows}, []))
    assert any(case in line and "server" in line and "call skipped" in line for line in failure)
    assert any(case in line and "server" in line for line in coverage.review("server", expected, {}, []))


def test_only_reviewed_exceptions_and_collections_are_accepted(monkeypatch):
    monkeypatch.syspath_prepend(str(SDK / "ci"))
    import check_coverage as coverage

    case = "tests/test_device.py::test_update[gpu]"
    module = "tests/test_callback.py"
    expected = (set(), {case: ("call skipped", "needs GPU"), module: ("collection skipped", "needs library")})
    rows = [dict(phase=phase, outcome="passed") for phase in ("setup", "call", "teardown")]
    rows[1].update(outcome="skipped", reason="Skipped: needs GPU")
    collectors = [dict(id=module, outcome="skipped", reason="needs library")]

    def check(results, skipped):
        return "\n".join(coverage.review("extras", expected, results, skipped))

    assert not check({case: rows}, collectors)
    assert case in check({}, collectors)
    assert module in check({case: rows}, [])
    assert "test_new" in check({case: rows, "test_new": rows}, collectors)
    rows[1]["reason"] = "missing package"
    assert case in check({case: rows}, collectors)
    rows[1]["outcome"] = "passed"
    assert case in check({case: rows}, collectors)
    assert sum(len(exceptions) for _, exceptions in coverage.inventory().values()) == 3713 + 74 + 18 + 263 + 3 + 28 + 6 + 3 + 44 + 348 + 123 + 69 + 30 + 12 + 12 + 3 + 21 + 3 + 9 + 3 + 3 + 3 + 6 + 3 + 3 + 9 + 12 + 9 + 16 + 3 + 15 + 6 - 21 + 9 + 1 + 2 + 48 + 8 + 58 + 3 + 3 + 35 + 6 + 27 + 3 + 3 + 76 + 3 + 12 + 3 + 3 + 3 + 2 + 3 + 5 + 3 + 9 + 3 + 3 + 3 + 9 + 6 + 24 + 186 + 6 + 3 + 3 + 3 + 1 + 309 + 3 + 3 + 2 + 8 + 3 + 3 + 12 + 13 + 3 + 72 + 3 + 57 + 3 + 3 + 12 + 159 + 6 + 16 + 3 + 4 + 3 + 3 + 24 + 3 + 18 + 3 + 3 - 4 + 3 + 12 + 34 + 30 + 15 + 6 + 9 + 30 + 44 + 13 + 19 + 3 + 4 + 3


def test_the_gate_needs_every_coverage_job():
    gate = job("gate")
    needs = gate.split("    needs: [")[1].split("]")[0].split(", ")
    assert "    name: Gate for main\n" in gate
    assert WORKFLOW.rstrip().endswith(gate.rstrip())
    assert set(needs) == {"changes", "docs", "cpu", "extras", "server", "server-rust", "frameworks",
                          "olmo-core", "trackers", "torchtitan", "server-binary", "shards-check", "package"}
    assert ("python sdk/ci/check_outcomes.py | tee findings-outcomes.txt\n"
            "          python sdk/ci/check_coverage.py | tee findings-coverage.txt") in job("shards-check")
    assert "WANDB_MODE: offline" in job("trackers") and "fetch-depth: 0" in job("trackers")
    script = textwrap.dedent(gate.split("        run: |\n")[1])
    statuses = {name: {"result": "success"} for name in needs}
    statuses["changes"]["outputs"] = {"docs_only": "false"}
    statuses["docs"]["result"] = "skipped"
    for name in [None, "torchtitan", "trackers", "shards-check", "server-rust"]:
        if name:
            statuses[name]["result"] = "failure"
        done = subprocess.run([sys.executable, "-c", script], env=dict(os.environ, NEEDS=json.dumps(statuses)),
                              text=True, capture_output=True)
        assert done.returncode == int(name is not None), done.stdout + done.stderr
        if name:
            assert f"{name}: failure" in done.stdout
            statuses[name]["result"] = "success"

    statuses["changes"]["outputs"]["docs_only"] = "true"
    for name in needs:
        if name != "changes":
            statuses[name]["result"] = "skipped"
    for result in ("success", "failure", "cancelled", "skipped"):
        statuses["docs"]["result"] = result
        done = subprocess.run([sys.executable, "-c", script], env=dict(os.environ, NEEDS=json.dumps(statuses)),
                              text=True, capture_output=True)
        assert done.returncode == int(result != "success"), done.stdout + done.stderr


def test_native_runners_require_every_named_pass(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SDK / "ci"))
    import check_native as native

    xml = tmp_path / "suite.xml"
    row = '<testcase classname="server" name="writes"/>'
    xml.write_text(f"<testsuite>{row}</testsuite>")
    received = native.nextest(xml, "    SKIP [ ] (---) server benchmark\n")
    assert received == (["server writes"], ["server benchmark"])
    assert native.local("test writes ... ok\ntest benchmark ... ignored\n") == (["writes"], ["benchmark"])
    assert native.page("ok   writes\n1 passed, 0 failed\n") == ["writes"]
    for group, names in [("page", ["writes"]), ("default", ["server writes"]), ("local", ["writes"])]:
        assert not list(native.differences(group, names, names))
        for bad in ([], names * 2, ["other"]):
            assert any(names[0] in error for error in native.differences(group, names, bad))
    xml.write_text(f'<testsuite>{row.replace("/>", "><skipped/></testcase>")}</testsuite>')
    assert not native.nextest(xml, "")[0]
    assert "check_native.py default" in job("server-rust")
    assert "check_native.py local" in job("server-rust")


def test_experiments_require_their_exact_lists(tmp_path):
    one = '<testcase file="one.py" name="test_one"/>'
    assert junit(tmp_path, [one], "one.py::test_one").returncode == 0
    for rows in ([], [one.replace("/>", "><skipped/></testcase>")], [one, one.replace("test_one", "test_new")]):
        bad = junit(tmp_path, rows, "one.py::test_one")
        assert bad.returncode == 1 and "test_" in bad.stdout
    steps = job("extras").split("          REQUIRED_CASES: |\n")[1:]
    assert [len(step.split("        run:")[0].split("          EXPECTED_SKIPS:")[0].splitlines())
            for step in steps] == [13, 17, 18]
    for step in steps:
        assert '--junitxml="$CASES_REPORT"' in step and 'python -c "$CASES_CHECK"' in step
