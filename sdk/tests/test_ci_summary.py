"""The run's summary: each failing case once with every job it failed in, the jobs without a report of their own
execution, every skip reason, the attempt each producer's evidence comes from, and whether the checks found more than
the producers that did not succeed; and the gate's sentence for a job that failed only after one it needs. Every input
here is made in a temporary folder; no report of a real run is read."""
import json
import os
import re
import subprocess
import sys
import textwrap

from test_ci_outcomes import FLOOR, LATEST, RUN_URL, SDK, gate  # noqa: F401  the fixture is used by name
from test_ci_workflow import job

CASE = "tests/test_extra.py::test_shared_cause"


def add(reports, jobs, tmp_path, label, case, rows):
    """Add a case to a producer's report with the given phase rows, and to its shard's list."""
    report = reports[label]
    report["collected"].append(case)
    report["results"][case] = rows
    report["seconds"][case] = sum(row["duration"] for row in rows)
    path = case.split("::", 1)[0]
    report["files"][path] = report["files"].get(path, 0) + report["seconds"][case]
    shard = tmp_path / "ids" / f"ids-{label}" / "shard.txt"
    if shard.exists():
        with shard.open("a") as out:
            out.write(case + "\n")


def fail(reports, jobs, tmp_path, label, reason="AssertionError: the same cause\nsecond line", case=CASE):
    """Add a case to a producer's report as a failed call, and mark the job failed."""
    add(reports, jobs, tmp_path, label, case, [dict(phase="setup", outcome="passed", duration=1.0),
                                               dict(phase="call", outcome="failed", duration=1.0, reason=reason),
                                               dict(phase="teardown", outcome="passed", duration=1.0)])
    reports[label]["exit"] = 1
    jobs[label]["conclusion"] = "failure"


def summarize(tmp_path, findings="", attempt=2, files=("findings.txt",)):
    (tmp_path / "findings.txt").write_text(findings)
    (tmp_path / "output.txt").write_text("")
    env = dict(os.environ, CPU_MATRIX=json.dumps({"include": []}), GITHUB_SHA="abc", GITHUB_RUN_ID="123",
               GITHUB_RUN_ATTEMPT=str(attempt), GITHUB_SERVER_URL="https://example.org",
               GITHUB_REPOSITORY="owner/repo", GITHUB_OUTPUT=str(tmp_path / "output.txt"))
    done = subprocess.run([sys.executable, str(SDK / "ci/summary.py"), *files], cwd=tmp_path, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout, (tmp_path / "output.txt").read_text()


def span(text):
    return f"` {text} `"


def entry(text, case):
    """The lines of the failing-case entry that names case, up to the next entry or heading."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith(f"- {span(case)}")]
    assert len(starts) == 1, text
    end = next((i for i in range(starts[0] + 1, len(lines)) if not lines[i].startswith("  ")), len(lines))
    return lines[starts[0]:end]


def test_a_case_that_fails_in_several_jobs_is_listed_once_with_a_link_to_each(gate, tmp_path):  # noqa: F811
    reports, jobs, run = gate
    for label in (FLOOR + "-1", LATEST + "-2", "server-4"):
        fail(reports, jobs, tmp_path, label)
    run()
    text, _ = summarize(tmp_path)
    lines = entry(text, CASE)
    assert lines[0].endswith(": call failed: " + span("AssertionError: the same cause")) and "second line" not in text
    assert [line.split()[1:] for line in lines[1:]] == [
        [FLOOR + "-1", jobs[FLOOR + "-1"]["html_url"]], [LATEST + "-2", jobs[LATEST + "-2"]["html_url"]],
        ["server-4", jobs["server-4"]["html_url"]]]
    assert "Failing cases: 1, in 3 jobs." in text
    assert f"Revision abc, run {RUN_URL} attempt 2." in text


def gate_script():
    return textwrap.dedent(job("gate").split("        run: |\n")[1])


def statuses(**changed):
    needs = job("gate").split("    needs: [")[1].split("]")[0].split(", ")
    found = {name: {"result": "success"} for name in needs}
    found["changes"]["outputs"] = {"docs_only": "false"}
    found["docs"]["result"] = "skipped"
    found["shards-check"]["outputs"] = {"own_findings": "0"}
    for name, value in changed.items():
        found[name.replace("_", "-")].update(value)
    return found


def judge(found):
    done = subprocess.run([sys.executable, "-c", gate_script()], env=dict(os.environ, NEEDS=json.dumps(found)),
                          text=True, capture_output=True)
    return done.returncode, done.stdout


def test_a_failed_job_whose_report_never_arrived_is_named_and_the_run_still_fails(gate, tmp_path):  # noqa: F811
    reports, jobs, run = gate
    jobs["server-1"]["conclusion"] = "failure"
    del reports["server-1"], reports["server-2"]
    run()
    text, output = summarize(tmp_path, f"::error::server-1 {jobs['server-1']['html_url']}: missing or invalid report\n")
    assert (f"- server-1 {jobs['server-1']['html_url']}: failure, and no report: its failing cases are in its log only"
            in text)
    assert f"- server-2 {jobs['server-2']['html_url']}: success, and no report\n" in text
    assert "Jobs without a report of their own execution: 2." in text and "Failing cases: 0, in 0 jobs." in text
    row = next(line for line in text.splitlines() if line.startswith("| server-1 |"))
    assert row.endswith("| failure | attempt 1 | no report |")
    assert output == "own_findings=0\n"
    code, said = judge(statuses(server={"result": "failure"}, shards_check={"result": "failure",
                                                                          "outputs": {"own_findings": "0"}}))
    assert code == 1 and "::error::server: failure, where this run needed it to succeed" in said
    assert "::error::shards-check: failure, only after server (failure)" in said
    for own in ("0", "2", "unknown", None):
        found = statuses(server={"result": "failure"},
                         shards_check={"result": "failure", "outputs": {"own_findings": own}})
        assert judge(found)[0] == 1, own


def test_the_report_of_an_earlier_attempt_is_not_read_as_the_rerun_s(gate, tmp_path):  # noqa: F811
    reports, jobs, run = gate
    label = FLOOR + "-2"
    fail(reports, jobs, tmp_path, label)
    retry = dict(jobs[label], id=650, run_attempt=2, html_url=RUN_URL + "/job/650", conclusion="failure")
    run([retry, *jobs.values()])
    text, _ = summarize(tmp_path)
    assert CASE not in text
    assert (f"- {label} {retry['html_url']}: failure, and its report is from job {span(jobs[label]['id'])} at attempt "
            f"{span(1)}, not from this execution") in text


def test_each_producer_names_the_attempt_its_evidence_comes_from(gate, tmp_path):  # noqa: F811
    reports, jobs, run = gate
    label = FLOOR + "-1"
    original = jobs[label]
    original.update(created_at="2026-01-01T01:00:00Z", started_at="2026-01-01T01:00:10Z",
                    completed_at="2026-01-01T01:10:00Z", runner_id=7, steps=[dict(name="Tests", conclusion="success")])
    copy = dict(original, id=700, run_attempt=2, html_url=RUN_URL + "/job/700", created_at="2026-01-01T02:00:00Z")
    again = dict(copy, id=800, run_attempt=3, html_url=RUN_URL + "/job/800", created_at="2026-01-01T03:00:00Z")
    run([again, *jobs.values(), copy], success=True, attempt=3)
    text, _ = summarize(tmp_path, attempt=3)
    row = next(line for line in text.splitlines() if line.startswith(f"| {label} |"))
    assert f"| {original['html_url']} | success | attempt 1, kept through attempt 3 |" in row
    other = next(line for line in text.splitlines() if line.startswith("| server-2 |"))
    assert "| success | attempt 1 |" in other
    assert "Failing cases: 0" in text and "without a report" not in text


def test_findings_that_name_only_failed_producers_make_the_check_downstream(gate, tmp_path):  # noqa: F811
    reports, jobs, run = gate
    jobs["server-1"]["conclusion"] = "failure"
    del reports["server-1"]
    run()
    about = [f"::error::server-1 {jobs['server-1']['html_url']}: missing or invalid report",
             "::error::server: tests/test_a.py::test_b no valid report, server-1 x",
             "::error::server: shard 1 left 0 run logs, not 1"]
    text, output = summarize(tmp_path, "\n".join(about) + "\n")
    assert output == "own_findings=0\n" and "of failed producers only (3); the checks' own (0)" in text
    own = "::error::extras: tests/test_c.py::test_d expected unreviewed, got ('call skipped', 'no GPU')"
    text, output = summarize(tmp_path, "\n".join([*about, own]) + "\n")
    assert output == "own_findings=1\n"
    assert "- " + span("extras: tests/test_c.py::test_d expected unreviewed, got ('call skipped', 'no GPU')") in text


def test_every_skip_reason_is_kept_with_the_jobs_that_gave_it(gate, tmp_path):  # noqa: F811
    reports, jobs, run = gate

    def skip(label, case, reason, phase="call"):
        rows = [dict(phase="setup", outcome="passed", duration=1.0), dict(phase="call", outcome="passed", duration=1.0),
                dict(phase="teardown", outcome="passed", duration=1.0)]
        if phase == "setup":
            rows[0].update(outcome="skipped", reason=reason)
            rows[1].update(outcome="unexecuted", duration=0)
        else:
            rows[1].update(outcome="skipped", reason=reason)
        add(reports, jobs, tmp_path, label, case, rows)

    skip(FLOOR + "-1", "tests/test_s.py::test_one", "Skipped: Transformers is not installed")
    skip(FLOOR + "-2", "tests/test_s.py::test_two", "Skipped: Transformers is not installed", phase="setup")
    skip("extras-1", "tests/test_s.py::test_three", "Skipped: needs a GPU")
    reports["server-3"]["collectors"].append(dict(id="tests/test_m.py", outcome="skipped",
                                                  reason="Skipped: Transformers is not installed"))
    with (tmp_path / "ids" / "ids-server-3" / "shard.txt").open("a") as out:
        out.write("SKIPPED [1] tests/test_m.py:2: Transformers is not installed\n")
    run(success=True)
    text, _ = summarize(tmp_path)
    assert "Skip reasons: 2," in text
    assert (f"- {span('Skipped: Transformers is not installed')}: 3, in {FLOOR}-1 (1), {FLOOR}-2 (1), server-3 (1)"
            in text)
    assert f"- {span('Skipped: needs a GPU')}: 1, in extras-1 (1)" in text
    rows = {line.split(" | ")[0][2:]: line for line in text.splitlines() if line.startswith("| ")}
    for label, skipped, modules in ((FLOOR + "-1", 1, 0), (FLOOR + "-2", 1, 0), ("server-3", 0, 1), ("extras-2", 0, 0)):
        assert rows[label].endswith(f" passed, 0 failed, {skipped} skipped, 0 xfailed, 0 xpassed, "
                                    f"{modules} modules skipped at collection |"), rows[label]


def outside_code(line):
    """A line of Markdown with its code spans taken out."""
    return re.sub(r"(`+) .*? \1", "", line)


def test_text_from_a_report_cannot_make_markup_a_link_or_a_table_cell(gate, tmp_path):  # noqa: F811
    reports, jobs, run = gate
    reason = ("AssertionError: **bold** [here](https://example.org/x) <img src=x onerror=1> | cell `tick` ``two`` "
              + "x" * 300 + "\n## a heading on the second line")
    odd = "tests/test_extra.py::test_odd[a|b<i>`c`]"
    fail(reports, jobs, tmp_path, FLOOR + "-1", reason=reason, case=odd)
    fail(reports, jobs, tmp_path, "server-2", reason=reason, case=odd)
    short = "tests/test_extra.py::test_short"
    fail(reports, jobs, tmp_path, "extras-1", reason="AssertionError: short\n[a link](https://example.org/y) on line 2",
         case=short)
    marked = "tests/test_extra.py::test_phase"
    fail(reports, jobs, tmp_path, "extras-3", reason="AssertionError: phase", case=marked)
    reports["extras-3"]["results"][marked][1]["phase"] = "[call](https://example.org/z) <b>x</b>"
    reports["extras-2"]["collectors"].append(dict(id="tests/test_m.py", outcome="skipped",
                                                  reason="Skipped: see <a href='https://example.org'>this</a> | x"))
    with (tmp_path / "ids" / "ids-extras-2" / "shard.txt").open("a") as out:
        out.write("SKIPPED [1] tests/test_m.py:2: see <a href='https://example.org'>this</a> | x\n")
    run()
    text, _ = summarize(tmp_path, "::error::extras: <script>x</script> [y](https://example.org) | z\n")
    first = reason.splitlines()[0][:200]
    assert f"- `` {odd} ``: call failed: " in text
    assert f": call failed: ``` {first} ```" in text and "heading" not in text and "x" * 201 not in text
    assert f"- {span(short)}: call failed: {span('AssertionError: short')}\n" in text and "line 2" not in text
    for line in text.splitlines():
        bare = outside_code(line)
        assert not re.search(r"<|>|\]\(|\*\*|^#{1,6} (?!Evidence of the SDK jobs$)", bare), line
        if line.startswith("|"):
            assert line.count("|") == 6, line


def test_what_cannot_be_read_is_said_and_the_summary_still_ends_well(gate, tmp_path):  # noqa: F811
    reports, jobs, run = gate
    skipped = [dict(phase="setup", outcome="passed", duration=1.0),
               dict(phase="call", outcome="skipped", duration=1.0, reason="Skipped: \ud800 is no character"),
               dict(phase="teardown", outcome="passed", duration=1.0)]
    add(reports, jobs, tmp_path, "extras-1", "tests/test_s.py::test_lone", skipped)
    run(success=True)
    assert "Skipped: \\ud800 is no character" in summarize(tmp_path)[0]
    (tmp_path / "logs" / "pytest-log-extras-3" / "outcomes.json").write_text('{"results": ')
    text, output = summarize(tmp_path, files=("findings.txt", "absent.txt"))
    assert f"- extras-3 {jobs['extras-3']['html_url']}: success, and its report could not be read (" in text
    assert "Could not read ` absent.txt `: " in text and output == "own_findings=0\n"
    (tmp_path / "jobs.json").write_text(json.dumps([{"jobs": [dict(name=jobs["server-1"]["name"], run_attempt=None),
                                                               dict(name=jobs["server-1"]["name"], run_attempt=1)]}]))
    text, output = summarize(tmp_path)
    assert "The summary could not be made: ` TypeError(" in text and output == "own_findings=unknown\n"
    (tmp_path / "jobs.json").write_text("[{")
    text, output = summarize(tmp_path, "::error::server: shard 1 left 0 run logs, not 1\n")
    assert "The job history could not be read (" in text and output == "own_findings=unknown\n"
    assert "- " + span("server: shard 1 left 0 run logs, not 1") in text
    code, said = judge(statuses(shards_check={"result": "failure", "outputs": {"own_findings": "unknown"}}))
    assert code == 1 and "::error::shards-check: failure, where this run needed it to succeed" in said


def test_the_gate_says_which_jobs_failed_only_after_a_job_they_need():
    failed = {"result": "failure"}
    code, out = judge(statuses(server_binary=failed, server={"result": "skipped"}, frameworks={"result": "skipped"},
                               olmo_core={"result": "skipped"}, shards_check=failed))
    assert code == 1
    assert "::error::server-binary: failure, where this run needed it to succeed" in out
    for name in ("frameworks", "olmo-core", "server"):
        assert f"::error::{name}: skipped, only after server-binary (failure)" in out
    assert ("::error::shards-check: failure, only after frameworks (skipped), olmo-core (skipped), server (skipped)"
            in out)
    code, out = judge(statuses(cpu=failed, shards_check=dict(failed, outputs={"own_findings": "2"})))
    assert code == 1 and "::error::shards-check: failure, where this run needed it to succeed" in out
    assert "::error::cpu: failure, where this run needed it to succeed" in out
    code, out = judge(statuses(shards_check=failed))
    assert code == 1 and "::error::shards-check: failure, where this run needed it to succeed" in out
    code, out = judge(statuses())
    assert code == 0
    # The sentence never excuses a job: one whose need is missing from the gate's own needs still fails the gate.
    found = statuses(frameworks=failed)
    del found["server-binary"]
    code, out = judge(found)
    assert code == 1 and out.count("::error::") == 1
    assert "::error::frameworks: failure, only after server-binary (None)" in out


def test_the_gate_s_list_of_what_each_job_needs_is_the_workflow_s():
    script = gate_script()
    after = eval(script.split("AFTER = ", 1)[1].split("\n\n", 1)[0])
    needed = job("gate").split("    needs: [")[1].split("]")[0].split(", ")
    for name in needed:
        text = job(name)
        needs = text.split("    needs: ", 1)[1].splitlines()[0].strip("[]").split(", ") if "    needs: " in text else []
        assert sorted(set(needs) - {"changes"}) == sorted(after.get(name, [])), name
    assert set(after) <= set(needed)


def test_a_reviewed_optional_skip_beside_an_unapproved_required_skip_gives_one_rejection(monkeypatch):
    monkeypatch.syspath_prepend(str(SDK / "ci"))
    import check_coverage as coverage

    optional, required = "tests/test_device.py::test_update[gpu]", "tests/test_twins.py::test_trainer_matches"
    expected = ({required}, {optional: ("call skipped", "needs a GPU")})

    def skipped(reason):
        return [dict(phase="setup", outcome="passed"), dict(phase="call", outcome="skipped", reason=reason),
                dict(phase="teardown", outcome="passed")]

    found = list(coverage.review("extras", expected, {optional: skipped("Skipped: needs a GPU"),
                                                      required: skipped("Transformers is not installed")}, []))
    assert len(found) == 1 and required in found[0] and "call skipped: Transformers is not installed" in found[0]


def test_the_summary_runs_after_the_checks_whatever_they_found_and_keeps_what_it_read():
    check = job("shards-check")
    steps = check.split("      - name: ")
    order = [step.splitlines()[0] for step in steps[1:]]
    assert order[-3:] == ["Compare the shards' lists and runs", "Require each named pass in its designated job",
                          "The run's evidence, each failing case once"]
    assert "set -eo pipefail" in steps[-2] and "check_outcomes.py | tee findings-outcomes.txt" in steps[-2]
    assert steps[-2].index("check_outcomes.py") < steps[-2].index("check_coverage.py | tee findings-coverage.txt")
    summary = steps[-1]
    assert summary.split("        run: |")[0].endswith(
        "        id: summary\n        if: ${{ !cancelled() }}\n        env:\n"
        "          CPU_MATRIX: ${{ needs.changes.outputs.cpu_matrix }}\n")
    assert "summary.py findings-partition.txt findings-outcomes.txt findings-coverage.txt" in summary
    assert '>> "$GITHUB_STEP_SUMMARY"' in summary and "name: run-summary" in summary and "jobs.json" in summary
    assert "retention-days: 7" in summary.split("name: run-summary", 1)[1]
    assert 'pathlib.Path("findings-partition.txt")' in steps[-3]
    assert "own_findings: ${{ steps.summary.outputs.own_findings }}" in check


PAGE = ("tests/test_page_first_run_commands.py::"
        "test_the_page_s_two_commands_give_a_served_store_that_lists_both_runs_judged")


def test_the_page_s_first_run_commands_must_run_and_pass_in_the_frameworks_job(gate):  # noqa: F811
    """The one job with the program, pyarrow and Transformers. A skip or an omission there fails the check."""
    reports, jobs, run = gate
    report = reports["frameworks"]
    assert PAGE in job("frameworks").split("--junitxml=")[1].split()
    run(success=True)
    rows = report["results"][PAGE]
    rows[0].update(outcome="skipped", reason="tensorquill-server is not built")
    rows[1].update(outcome="unexecuted", duration=0)
    output = run()
    assert PAGE in output and "frameworks" in output and "setup skipped: tensorquill-server is not built" in output
    rows[0].update(outcome="passed"), rows[1].update(outcome="passed", duration=1.0), rows[0].pop("reason")
    run(success=True)
    report["collected"].remove(PAGE)
    del report["results"][PAGE]
    output = run()
    assert PAGE in output and "not collected" in output and jobs["frameworks"]["html_url"] in output
