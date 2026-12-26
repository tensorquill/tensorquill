"""Summarize one workflow run's SDK evidence for the release owner, after the checks: each failing case once with a
link to every job it failed in, the failed jobs that left no report of their own execution, every skip reason with
the jobs that gave it, the attempt each producer's evidence comes from, and the checks' findings, split into those
that name a producer or cell that did not succeed and the checks' own.

It decides nothing: the checks and the gate keep their results, and this exits 0 on every input, saying what it could
not read. Text from a report or a finding (a test's id, a reason, a finding's line) is written as code, a reason cut
to its first line and 200 characters, so that it cannot make a link, a heading, markup or a table cell. Its one
output, own_findings, is the count of the checks' own findings ("unknown" when the job history could not be read),
which the gate reads to say whether this job failed only after producers that did not succeed."""
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from check_outcomes import cells, original_execution, read_json


def producers():
    for job, python, torch, count, name in cells():
        cell = f"cpu-{python}-{torch}" if job == "cpu" else job
        for shard in range(1, count + 1):
            title = name if count == 1 else f"{name}, shard {shard} of {count}"
            yield cell, (cell if count == 1 else f"{cell}-{shard}"), title


def code(text, cut=None):
    """Text as an inline code span: one line, cut where asked, fenced by more backticks than it holds."""
    lines = str(text).strip().splitlines()
    line = lines[0] if lines else ""
    if cut is not None:
        line = line[:cut]
    fence = "`" * (max((len(run) for run in re.findall(r"`+", line)), default=0) + 1)
    return f"{fence} {line} {fence}"


def word(text):
    """A value GitHub gives as one lowercase word (a conclusion or a status), else as code."""
    return text if isinstance(text, str) and re.fullmatch(r"[a-z_]+", text) else code(text)


def summary(findings, unread):
    env = os.environ
    run_url = f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"
    out = ["## Evidence of the SDK jobs", "",
           f"Revision {env['GITHUB_SHA']}, run {run_url} attempt {env['GITHUB_RUN_ATTEMPT']}.", ""]
    out += [f"Could not read {code(name)}: {code(error, 200)}." for name, error in unread]
    history = defaultdict(list)
    try:
        for page in read_json(Path("jobs.json")):
            for job in page["jobs"]:
                history[job["name"]].append(job)
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as error:
        out += [f"The job history could not be read ({code(error, 200)}), so no report is matched to a job.", "",
                f"Findings of the checks ({len(findings)}):", *[f"- {code(line)}" for line in findings]]
        return "\n".join(out) + "\n", "unknown"
    failing, skips, absent, rows, unsuccessful = defaultdict(list), defaultdict(Counter), [], [], set()
    for cell, label, title in producers():
        candidates = history[title]
        latest = max((row.get("run_attempt", 0) for row in candidates), default=0)
        matches = [row for row in candidates if row.get("run_attempt", 0) == latest]
        if len(matches) != 1:
            unsuccessful.update((label, cell))
            absent.append(f"- {label} {run_url}: no single execution in the job history")
            continue
        last = matches[0]
        try:
            execution = original_execution(last, candidates, run_url) or last
        except (KeyError, TypeError):
            execution = last
        url = f"{run_url}/job/{last.get('id')}"
        conclusion = word(last.get("conclusion") or last.get("status"))
        if conclusion != "success":
            unsuccessful.update((label, cell))
        source = f"attempt {execution.get('run_attempt')}"
        if execution.get("id") != last.get("id"):
            source += f", kept through attempt {last.get('run_attempt')}"
        path = Path("logs") / f"pytest-log-{label}" / "outcomes.json"
        if not path.exists():
            absent.append(f"- {label} {url}: {conclusion}, and no report"
                          + (": its failing cases are in its log only" if conclusion != "success" else ""))
            rows.append(f"| {label} | {url} | {conclusion} | {source} | no report |")
            continue
        try:
            report = read_json(path)
            if (report.get("check"), report.get("attempt"), report.get("sha"), report.get("run")) != (
                    execution.get("id"), execution.get("run_attempt"), env["GITHUB_SHA"], int(env["GITHUB_RUN_ID"])):
                absent.append(f"- {label} {url}: {conclusion}, and its report is from job {code(report.get('check'))} "
                              f"at attempt {code(report.get('attempt'))}, not from this execution")
                rows.append(f"| {label} | {url} | {conclusion} | {source} | stale report |")
                continue
            link = f"{run_url}/job/{execution['id']}"
            counts, broken_cases, skipped = Counter(), {}, Counter()
            for case, phases in report["results"].items():
                broken = [row for row in phases if row["outcome"] == "failed"]
                if broken:
                    broken_cases[case] = f"{word(broken[0]['phase'])} failed: {code(broken[0].get('reason', ''), 200)}"
                    counts["failed"] += 1
                    continue
                outcome = next((row for row in phases if row["outcome"] not in ("passed", "unexecuted")), None)
                counts[outcome["outcome"] if outcome else "passed"] += 1
                if outcome and outcome["outcome"] == "skipped":
                    skipped[outcome.get("reason", "")] += 1
            for collector in report["collectors"]:
                skipped[collector["reason"]] += 1
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as error:
            absent.append(f"- {label} {url}: {conclusion}, and its report could not be read ({code(error, 200)})")
            rows.append(f"| {label} | {url} | {conclusion} | {source} | unreadable report |")
            continue
        for case, said in broken_cases.items():
            failing[case].append((label, link, said))
        for reason, count in skipped.items():
            skips[reason][label] += count
        rows.append(f"| {label} | {link} | {conclusion} | {source} | " + ", ".join(
            f"{counts[key]} {key}" for key in ("passed", "failed", "skipped", "xfailed", "xpassed"))
            + f", {len(report['collectors'])} modules skipped at collection |")
    about, own = [], []
    for line in findings:
        named = line.split(" ", 1)[0].removesuffix(":")
        (about if named in unsuccessful else own).append(line)
    jobs = {label for entries in failing.values() for label, _, _ in entries}
    out.append(f"Failing cases: {len(failing)}, in {len(jobs)} jobs.")
    for case in sorted(failing):
        out.append(f"- {code(case)}: {failing[case][0][2]}")
        out += [f"  - {label} {link}" for label, link, _ in failing[case]]
    if absent:
        out += ["", f"Jobs without a report of their own execution: {len(absent)}.", *absent]
    out += ["", f"Findings of the checks of failed producers only ({len(about)}); the checks' own ({len(own)}):"]
    out += [f"- {code(line)}" for line in own]
    out += ["", f"Skip reasons: {len(skips)}, each with the jobs that gave it and how many tests or modules."]
    for reason in sorted(skips, key=lambda r: (-sum(skips[r].values()), r)):
        out.append(f"- {code(reason, 200)}: {sum(skips[reason].values())}, in "
                   + ", ".join(f"{label} ({count})" for label, count in skips[reason].items()))
    out += ["", "| Producer | Job | Conclusion | Evidence from | Outcomes |", "|---|---|---|---|---|", *rows]
    return "\n".join(out) + "\n", str(len(own))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    lines, unread = [], []
    for name in sys.argv[1:]:
        try:
            lines += [line.removeprefix("::error::").strip() for line in Path(name).read_text(encoding="utf-8")
                      .splitlines() if line.removeprefix("::error::").strip()]
        except (OSError, ValueError) as error:
            unread.append((name, error))
    try:
        text, own = summary(lines, unread)
    except Exception as error:  # the summary decides nothing, so no input of the run may stop the job here
        text, own = f"The summary could not be made: {code(repr(error), 200)}.\n", "unknown"
    print(text)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write(f"own_findings={own}\n")
