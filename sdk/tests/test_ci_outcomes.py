"""Check the evidence produced by real pytest sessions and consumed by the coverage gate."""
import json
import os
from collections import Counter
import subprocess
import sys
from pathlib import Path

import pytest

SDK = Path(__file__).resolve().parents[1]
RUN_URL = "https://example.org/owner/repo/actions/runs/123"
CASE = "test_sample.py::TestGroup::test_value[a::b]"
SOURCE = """import pytest

class TestGroup:
    @pytest.mark.parametrize('value', ['a::b'])
    def test_value(self, value):
        assert value
"""


def record(folder, source=SOURCE, status=0):
    (folder / "test_sample.py").write_text(source, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(SDK), PYTEST_ADDOPTS="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               GITHUB_SHA="abc", GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="2", GITHUB_JOB="cpu",
               GITHUB_SERVER_URL="https://example.org", GITHUB_REPOSITORY="owner/repo",
               CHECK_RUN_ID="800", CI_SHARD="1")
    done = subprocess.run([sys.executable, "-m", "pytest", "-p", "ci.pytest_outcomes", "--outcomes=report.json"],
                          cwd=folder, env=env, capture_output=True, text=True)
    assert done.returncode == status, done.stdout + done.stderr
    return json.loads((folder / "report.json").read_text(encoding="utf-8"))


def test_report_identifies_the_actual_session_and_every_phase_of_a_parameter(tmp_path):
    report = record(tmp_path)
    assert report["collected"] == [CASE]
    assert report["sha"] == "abc" and report["run"] == 123 and report["attempt"] == 2
    assert report["check"] == 800 and report["job"] == "cpu" and report["shard"] == 1
    assert report["url"] == RUN_URL + "/job/800"
    assert report["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"
    assert report["torch"] and report["exit"] == 0
    phases = report["results"][CASE]
    assert [(row["phase"], row["outcome"]) for row in phases] == [
        ("setup", "passed"), ("call", "passed"), ("teardown", "passed")]
    assert report["seconds"][CASE] == sum(row["duration"] for row in phases) > 0
    assert report["files"]["test_sample.py"] == report["seconds"][CASE]


def test_collection_skip_has_its_own_path_and_reason(tmp_path):
    (tmp_path / "test_missing.py").write_text("import pytest\npytest.skip('missing framework', allow_module_level=True)")
    report = record(tmp_path)
    assert report["collected"] == [CASE]
    assert report["collectors"] == [{"id": "test_missing.py", "outcome": "skipped", "reason": "Skipped: missing framework"}]


def test_skip_xfail_xpass_and_strict_xpass_are_distinct(tmp_path):
    report = record(tmp_path, """import pytest
@pytest.mark.skip(reason="no device")
def test_skip(): pass
@pytest.mark.xfail(reason="known")
def test_bad(): assert False
@pytest.mark.xfail(reason="fixed")
def test_good(): pass
@pytest.mark.xfail(reason="strict", strict=True)
def test_strict(): pass
""", status=1)
    outcomes = {row["outcome"]: row["reason"] for rows in report["results"].values()
                for row in rows if row["outcome"] not in ("passed", "unexecuted")}
    assert "no device" in outcomes["skipped"]
    assert outcomes["xfailed"] == "known"
    assert outcomes["xpassed"] == "fixed"
    assert "XPASS(strict)" in outcomes["failed"]


def test_reviewed_inventory_assigns_both_plain_pairs_and_the_dependency_specific_cases():
    inventory = json.loads((SDK / "ci/required_cases.json").read_text())
    assert {group: len(set(ids)) for group, ids in inventory.items()} == {
        "cpu": 9017, "server": 93, "extras": 269, "frameworks": 100, "olmo-core": 289, "trackers": 21, "torchtitan": 72}
    assert all(len(ids) == len(set(ids)) for ids in inventory.values())
    assert ("tests/test_metadata_failures_never_stop_training.py::"
            "test_z6_an_end_marker_failure_is_still_a_runtime_warning_at_the_caller_of_close") in inventory["cpu"]
    assert "tests/test_import_without_torch.py::test_the_mcp_server_answers_with_torch_blocked" in inventory["extras"]
    assert any(case.endswith("[integrations.olmo_core]") for case in inventory["olmo-core"])
    assert "tests/test_scalar_store_seams.py::test_hugging_face_s_eval_on_start_baseline_reaches_the_store_as_a_scalar_only_record" in inventory["frameworks"]


FLOOR = "cpu-3.11-2.6"
LATEST = "cpu-3.14-2.16"
HF = "tests/test_scalar_store_seams.py::test_hugging_face_s_eval_on_start_baseline_reaches_the_store_as_a_scalar_only_record"


@pytest.fixture
def gate(tmp_path):
    """A complete push, with one sentinel case per shard plus the reviewed requirements."""
    inventory = json.loads((SDK / "ci/required_cases.json").read_text())
    matrix, jobs, reports = [], {}, {}
    from test_ci_workflow import job

    for group, python, torch, count in [
        ("cpu", "3.11", "2.6", 3),
        ("cpu", "3.14", "2.16", 3),
        ("extras", "3.12", "2.16", 4),
        ("server", "3.12", "2.16", 4),
        ("frameworks", "3.12", "2.16", 1),
        ("olmo-core", "3.12", "2.13", 1),
        ("trackers", "3.12", "2.16", 1),
        ("torchtitan", "3.12", "2.15", 1),
    ]:
        title = job(group).split("    name: ", 1)[1].splitlines()[0]
        for i in range(1, count + 1):
            name = title
            for key, value in dict(python=python, torch=torch, shard=i, shards=count).items():
                name = name.replace("${{ matrix." + key + " }}", str(value))
            label = group
            if group == "cpu":
                matrix.append(dict(python=python, torch=torch, shard=i, shards=count))
                label = f"cpu-{python}-{torch}"
            if count > 1:
                label += f"-{i}"
            check = len(jobs) + 100
            jobs[label] = dict(name=name,
                               id=check, run_id=123, run_attempt=1, head_sha="abc", status="completed",
                               conclusion="success", html_url=f"{RUN_URL}/job/{check}")
            cases = [f"tests/test_extra.py::test_other[{i}]"] + inventory.get(group, [])[i-1::count]
            if count > 1:
                ids = tmp_path / "ids" / f"ids-{label}"
                ids.mkdir(parents=True)
                (ids / "shard.txt").write_text("\n".join(cases) + "\n")
                (ids / "check.txt").write_text(str(check))
            results = {case: [dict(phase=phase, outcome="passed", duration=1.0)
                              for phase in ("setup", "call", "teardown")] for case in cases}
            reports[label] = dict(url=jobs[label]["html_url"], run=123, sha="abc", check=check, attempt=1, job=group, python=python, torch=torch,
                                  shard=i, exit=0, collected=cases, collectors=[], results=results,
                                  seconds=dict.fromkeys(cases, 3), files=Counter(case.split("::")[0] for case in cases for _ in range(3)))

    def run(history=None, success=False, raw_frameworks=None, attempt=2):
        for label, report in reports.items():
            folder = tmp_path / "logs" / f"pytest-log-{label}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "outcomes.json").write_text(json.dumps(report))
        if raw_frameworks is not None:
            (tmp_path / "logs/pytest-log-frameworks/outcomes.json").write_text(raw_frameworks)
        entries = list(jobs.values()) if history is None else history
        (tmp_path / "jobs.json").write_text(json.dumps([dict(total_count=len(entries), jobs=entries)]))
        env = dict(os.environ, CPU_MATRIX=json.dumps({"include": matrix}), GITHUB_SHA="abc", GITHUB_RUN_ID="123",
                   GITHUB_RUN_ATTEMPT=str(attempt), GITHUB_SERVER_URL="https://example.org", GITHUB_REPOSITORY="owner/repo")
        done = subprocess.run([sys.executable, str(SDK / "ci/check_outcomes.py")], cwd=tmp_path, env=env,
                              capture_output=True, text=True)
        assert done.returncode == (0 if success else 1), done.stdout + done.stderr
        return done.stdout

    return reports, jobs, run


def test_the_required_baseline_cannot_disappear_even_when_collection_and_execution_agree(gate):
    reports, jobs, run = gate
    run(success=True)
    report = reports["frameworks"]
    report["collected"].remove(HF)
    del report["results"][HF]
    output = run()
    assert HF in output and "frameworks" in output and "not collected" in output
    assert jobs["frameworks"]["html_url"] in output


@pytest.mark.parametrize("phase,outcome,reason", [
    ("setup", "skipped", "missing pyarrow"),
    ("setup", "skipped", "missing executable"),
    ("call", "skipped", "missing transformers"),
    ("call", "skipped", "missing accelerate"),
    ("call", "xfailed", "expected bug"),
    ("call", "xpassed", "unexpected recovery"),
    ("setup", "failed", "fixture failed"),
    ("call", "failed", "assertion failed"),
    ("teardown", "failed", "cleanup failed"),
])
def test_baseline_needs_a_clean_pass_in_every_phase(gate, phase, outcome, reason):
    reports, _, run = gate
    rows = reports["frameworks"]["results"][HF]
    next(row for row in rows if row["phase"] == phase).update(outcome=outcome, reason=reason)
    if phase == "setup":
        rows.pop(1)
    output = run()
    assert all(part in output for part in (HF, phase, outcome, reason))


@pytest.mark.parametrize("label", [FLOOR + "-1", LATEST + "-1", "extras-1", "olmo-core"])
def test_a_pass_elsewhere_cannot_cover_a_skipped_module(gate, label):
    reports, jobs, run = gate
    report = reports[label]
    case = report["collected"][1]
    module = case.split("::")[0]
    report["collectors"].append(dict(id=module, outcome="skipped", reason="missing dependency"))
    for node in list(report["collected"]):
        if node.startswith(module + "::"):
            report["collected"].remove(node)
            del report["results"][node]
    output = run()
    assert all(part in output for part in (case, label, "not collected", "missing dependency", jobs[label]["html_url"]))


@pytest.mark.parametrize("fault", ["duplicate", "omit", "substitute", "no call", "no results", "bad exit",
                                   "wrong stamp", "missing report", "no timing", "missing file time"])
def test_incomplete_reports_and_wrong_shard_membership_fail_with_context(gate, tmp_path, fault):
    reports, jobs, run = gate
    label = FLOOR + "-2"
    report = reports[label]
    case = report["collected"][1]
    ids = tmp_path / "ids" / f"ids-{label}"
    if fault == "duplicate":
        report["collected"].append(case)
    elif fault == "omit":
        (ids / "shard.txt").write_text("tests/test_other.py::test_one")
    elif fault == "substitute":
        report["collected"][1] = "tests/test_other.py::test_one"
    elif fault == "no call":
        report["results"][case].pop(1)
    elif fault == "no results":
        del report["results"]
    elif fault == "bad exit":
        report["exit"] = 2
    elif fault == "wrong stamp":
        (ids / "check.txt").write_text("9999")
    elif fault == "missing report":
        del reports[label]
    elif fault == "no timing":
        del report["seconds"][case]
    else:
        del report["files"]
    output = run()
    assert label in output and jobs[label]["html_url"] in output
    if fault == "bad exit":
        assert "pytest exit 2" in output and "not collected" not in output
    else:
        assert case in output
    if fault == "duplicate":
        assert f"{label} {jobs[label]['html_url']}: duplicate collected ID" in output


@pytest.mark.parametrize("field,value", [
    ("sha", "wrong"), ("run", 124), ("job", "extras"), ("shard", 2), ("check", 500),
    ("attempt", 2), ("python", "3.11"), ("torch", "2.6"),
])
def test_wrong_producer_cannot_supply_a_pass(gate, field, value):
    reports, jobs, run = gate
    label = LATEST + "-1"
    reports[label][field] = value
    output = run()
    assert label in output and field in output and jobs[label]["html_url"] in output
    assert reports[label]["collected"][1] in output


@pytest.mark.parametrize("conclusion", ["success", "cancelled", "failure", "skipped", None])
def test_only_the_retried_job_needs_new_evidence_regardless_of_completion_order(gate, tmp_path, conclusion):
    reports, jobs, run = gate
    label = FLOOR + "-2"
    previous = jobs[label]
    retry = dict(previous, id=650, run_attempt=2, html_url=RUN_URL + "/job/650",
                 conclusion=conclusion, status="completed" if conclusion else "in_progress")
    history = [retry, *reversed(jobs.values())]
    output = run(history)
    assert retry["html_url"] in output and label in output
    previous["conclusion"] = "failure"
    reports[label].update(check=650, attempt=2, url=retry["html_url"])
    (tmp_path / "ids" / f"ids-{label}" / "check.txt").write_text("650")
    if conclusion == "success":
        run(history, success=True)
        run(history[::-1], success=True)
    else:
        output = run(history[::-1])
        assert retry["html_url"] in output and (conclusion or "in_progress") in output


def test_a_partial_rerun_keeps_only_the_evidence_of_unchanged_executions(gate):
    reports, jobs, run = gate
    label = FLOOR + "-1"
    original = jobs[label]
    original.update(created_at="2026-01-01T01:00:00Z", started_at="2026-01-01T01:00:10Z",
                    completed_at="2026-01-01T01:10:00Z", runner_id=7,
                    steps=[dict(name="Run tests", conclusion="success")])
    # GitHub copies untouched jobs with new IDs but the original runner, times and steps.
    copy = dict(original, id=700, run_attempt=2, html_url=RUN_URL + "/job/700", created_at="2026-01-01T02:00:00Z")
    again = dict(copy, id=800, run_attempt=3, html_url=RUN_URL + "/job/800", created_at="2026-01-01T03:00:00Z")
    history = [again, *jobs.values(), copy]
    run(history, success=True, attempt=3)

    case = reports[label]["collected"][1]
    for change in (dict(runner_id=8), dict(steps=[]), dict(started_at="2026-01-01T01:00:11Z"),
                   dict(created_at="2026-01-01T01:00:00Z"), dict(conclusion="cancelled")):
        output = run([*jobs.values(), dict(copy, **change)])
        assert label in output and case in output and copy["html_url"] in output
    # A later copy must not bypass a different, intervening execution.
    output = run([again, *jobs.values(), dict(copy, conclusion="cancelled")], attempt=3)
    assert label in output and case in output


@pytest.mark.parametrize("fault", ["missing", "duplicate", "other run", "future attempt", "different head"])
def test_the_checker_cannot_guess_which_job_passed(gate, fault):
    _, jobs, run = gate
    job = jobs["frameworks"]
    history = list(jobs.values())
    if fault == "missing":
        history.remove(job)
    elif fault == "duplicate":
        history.insert(0, dict(job, id=900))
    elif fault == "other run":
        job["run_id"] = 999
    elif fault == "future attempt":
        history.append(dict(job, id=901, run_attempt=3))
    else:
        job["head_sha"] = "another"
    output = run(history)
    assert "frameworks" in output and "https://" in output and HF in output


def test_incomplete_history_cannot_hide_a_newer_attempt(gate, tmp_path):
    _, jobs, run = gate
    run(success=True)
    path = tmp_path / "jobs.json"
    pages = json.loads(path.read_text())
    pages[0]["total_count"] += 1
    path.write_text(json.dumps(pages))
    env = dict(os.environ, GITHUB_SHA="abc", GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="2",
               CPU_MATRIX='{"include":[]}')
    done = subprocess.run([sys.executable, str(SDK / "ci/check_outcomes.py")], cwd=tmp_path, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 1 and "incomplete job history" in done.stdout


@pytest.mark.parametrize("fault", ["absent duration", "invalid duration", "duplicate result", "skipped collector",
                                   "extra report", "missing collector", "empty report"])
def test_even_a_pass_requires_complete_unambiguous_evidence(gate, tmp_path, fault):
    reports, _, run = gate
    target = reports["frameworks"]
    if fault == "absent duration":
        del target["results"][HF][1]["duration"]
    elif fault == "invalid duration":
        target["seconds"][HF] = -1
    elif fault == "duplicate result":
        target["results"][HF].append(target["results"][HF][1])
    elif fault == "skipped collector":
        target["collectors"] = [dict(id=HF.split("::")[0], outcome="skipped", reason="incompatible")]
    elif fault == "extra report":
        reports["frameworks-copy"] = target
    elif fault == "missing collector":
        del target["collectors"]
    else:
        reports["frameworks"] = None
    output = run()
    assert "frameworks" in output and (fault == "extra report" or HF in output)


def test_missing_collector_is_detected_even_if_the_list_of_test_ids_matches(gate, tmp_path):
    reports, _, run = gate
    label = LATEST + "-2"
    path = tmp_path / "ids" / f"ids-{label}" / "shard.txt"
    with path.open("a") as out:
        out.write("SKIPPED [1] tests/test_other.py:2: needs another device\n")
    assert "collection skip" in run()
    reports[label]["collectors"].append(dict(id="tests/test_other.py", outcome="skipped", reason="needs another device"))
    report = reports[label]
    other = report["collected"][0]
    for outcome in ("skipped", "xfailed", "xpassed"):
        report["results"][other][1].update(outcome=outcome, reason="other device")
        run(success=True)


def test_setup_skip_marks_the_call_as_unexecuted(tmp_path, gate):
    report = record(tmp_path, "import pytest\n@pytest.mark.skip(reason='missing binary')\ndef test_example(): pass")
    rows = report["results"]["test_sample.py::test_example"]
    assert [(r["phase"], r["outcome"]) for r in rows] == [
        ("setup", "skipped"), ("call", "unexecuted"), ("teardown", "passed")]
    assert rows[1]["duration"] == 0 and "missing binary" in rows[0]["reason"]

    reports, _, run = gate
    target = reports["server-1"]
    case = target["collected"][0]
    target["results"][case] = rows
    target["seconds"][case] = target["files"][case.split("::")[0]] = sum(r["duration"] for r in rows)
    run(success=True)
    rows[1]["outcome"] = "passed"
    diagnostic = run()
    assert case in diagnostic and "call after skipped setup" in diagnostic


def test_failed_job_reports_the_failed_case_without_accusing_passing_cases(gate):
    reports, jobs, run = gate
    label = FLOOR + "-2"
    report = reports[label]
    failed, passed = report["collected"][1:3]
    jobs[label]["conclusion"] = "failure"
    report["exit"] = 1
    report["results"][failed][1].update(outcome="failed", reason="broken contract")
    output = run()
    assert failed in output and "broken contract" in output and jobs[label]["html_url"] in output
    assert passed not in output and "not collected" not in output


def test_job_link_must_belong_to_this_run_and_check(gate):
    reports, jobs, run = gate
    jobs["frameworks"]["html_url"] = "https://example.org/owner/repo/actions/runs/812/job/911"
    output = run()
    assert HF in output and reports["frameworks"]["url"] in output


@pytest.mark.parametrize("field,replacement", [("id", "tests/test_other.py"), ("reason", "wrong reason")])
def test_same_count_cannot_conceal_a_substituted_collection_skip(gate, tmp_path, field, replacement):
    reports, _, run = gate
    label = "server-1"
    with (tmp_path / "ids" / "ids-server-1" / "shard.txt").open("a") as out:
        out.write("SKIPPED [1] tests/test_missing.py:2: needs accelerator\n")
    skip = dict(id="tests/test_missing.py", outcome="skipped", reason="Skipped: needs accelerator")
    reports[label]["collectors"].append(skip)
    run(success=True)
    skip[field] = replacement
    assert "collection skip" in run()


@pytest.mark.parametrize("field", ["phase", "outcome", "reason"])
def test_observational_cases_can_skip_but_need_a_complete_record(gate, field):
    reports, _, run = gate
    report = reports["server-1"]
    case = report["collected"][0]
    row = report["results"][case][1]
    row.update(outcome="skipped", reason="platform-specific")
    run(success=True)
    del row[field]
    assert case in run()


@pytest.mark.parametrize("phase", ["setup", "call", "teardown"])
def test_real_fixture_and_call_failures_reach_the_checker(gate, tmp_path, phase):
    reports, jobs, run = gate
    source = f"""import pytest
@pytest.fixture
def resource():
    assert '{phase}' != 'setup', 'resource unavailable'
    yield
    assert '{phase}' != 'teardown', 'bad cleanup'
def test_case(resource):
    assert '{phase}' != 'call', 'bad result'
"""
    session = record(tmp_path, source, status=1)
    report = reports["frameworks"]
    report["results"][HF] = session["results"]["test_sample.py::test_case"]
    report["seconds"][HF] = report["files"][HF.split("::")[0]] = session["seconds"]["test_sample.py::test_case"]
    report["exit"] = 1
    jobs["frameworks"]["conclusion"] = "failure"
    output = run()
    assert HF in output and f"{phase} failed" in output
    assert "not collected" not in output


@pytest.mark.parametrize("missing,phase", [("pyarrow", "setup"), ("binary", "setup"),
                                           ("transformers", "call"), ("accelerate", "call")])
def test_real_trainer_baseline_skip_fails_the_gate(gate, tmp_path, missing, phase):
    reports, jobs, run = gate
    target = reports["frameworks"]
    path = tmp_path / "outcomes.json"
    env = dict(os.environ, PYTHONPATH=str(SDK / "src"), PYTEST_ADDOPTS="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               GITHUB_SHA="abc", GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="1", GITHUB_JOB="frameworks",
               GITHUB_SERVER_URL="https://example.org", GITHUB_REPOSITORY="owner/repo",
               CHECK_RUN_ID=str(jobs["frameworks"]["id"]), CI_SHARD="1",
               TENSORQUILL_SERVER_BIN=str(tmp_path / "absent" if missing == "binary" else path))
    path.touch()
    script = """
import pytest, sys, types
if sys.argv[1] == "accelerate":
    sys.modules["transformers"] = types.ModuleType("transformers")
if sys.argv[1] != "binary":
    sys.modules[sys.argv[1]] = None
raise SystemExit(pytest.main(["-p", "ci.pytest_outcomes", "--outcomes", sys.argv[2], sys.argv[3]]))
"""
    done = subprocess.run([sys.executable, "-c", script, missing, str(path), HF], cwd=SDK, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    session = json.loads(path.read_text())
    target["results"][HF] = session["results"][HF]
    target["seconds"][HF] = target["files"][HF.split("::")[0]] = session["seconds"][HF]
    output = run()
    assert HF in output and f"{phase} skipped" in output and missing in output


def test_timing_comparison_accepts_the_rounding_of_another_python_version(gate):
    reports, _, run = gate
    target = reports["frameworks"]
    for row, value in zip(target["results"][HF], [0.1, 0.2, 0.3]):
        row["duration"] = value
    target["seconds"][HF] = target["files"][HF.split("::")[0]] = 0.1 + 0.2 + 0.3
    run(success=True)
    target["seconds"][HF] = target["files"][HF.split("::")[0]] = 0.6
    run(success=True)


def test_missing_report_is_distinct_from_a_deleted_test(gate):
    reports, jobs, run = gate
    del reports["frameworks"]
    output = run()
    assert HF in output and jobs["frameworks"]["html_url"] in output
    assert "missing or invalid report" in output and "not collected" not in output


def test_duplicate_json_keys_cannot_replace_a_failed_result_with_a_pass(gate):
    reports, _, run = gate
    raw = json.dumps(reports["frameworks"])
    duplicate = json.dumps(HF) + ': [{"phase":"call","outcome":"failed"}], '
    output = run(raw_frameworks=raw.replace('"results": {', '"results": {' + duplicate))
    assert HF in output and "duplicate" in output


@pytest.mark.parametrize("group,case", [
    ("frameworks", "tests/test_integration_twins.py::test_lightning_records_match_the_plain_loop"),
    ("frameworks", "tests/test_integration_twins.py::test_accelerate_records_match_the_plain_loop"),
    ("frameworks", "tests/test_integration_twins.py::test_hugging_face_trainer_records_match_the_plain_loop"),
    ("olmo-core", "tests/test_olmo_core_callback.py::test_olmo_core_records_match_the_plain_loop"),
    *(("torchtitan", f"tests/test_integration_twins.py::test_torchtitan_records_match_the_plain_loop[{freq}]")
      for freq in (1, 2, 99)),
])
def test_each_integration_twin_must_run_and_pass_in_its_framework_job(gate, group, case):
    """Integration parity (Dec 2026). A skip fails coverage in the job assigned to each twin."""
    from test_ci_workflow import job

    reports, _, run = gate
    report = reports[group]
    assert case in report["collected"]
    target = case.split("[")[0] if group == "torchtitan" else case.split("::")[0]
    assert target in job(group).split("--junitxml=")[1].split()
    report["results"][case][1].update(outcome="skipped", reason="missing framework")
    output = run()
    assert all(detail in output for detail in (case, group, "skipped", "missing framework"))
