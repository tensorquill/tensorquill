"""Check pytest evidence from the SDK jobs of one workflow run."""
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


REQUIRED = read_json(Path(__file__).with_name("required_cases.json"))


def problems(report, case):
    rows = report["results"].get(case, [])
    for row in rows:
        if row["outcome"] != "passed":
            yield f"{row['phase']} {row['outcome']}: {row.get('reason', '')}"
    if [row["phase"] for row in rows] != ["setup", "call", "teardown"]:
        yield "missing or duplicate phase"


PLAIN = {("3.11", "2.6"), ("3.14", "2.15")}


def cells():
    matrix = json.loads(os.environ["CPU_MATRIX"])["include"]
    pairs = {(cell["python"], cell["torch"]) for cell in matrix}
    for python, torch in sorted(pairs | PLAIN):
        yield "cpu", python, torch, 3, f"CPU, Python {python}, PyTorch {torch}"
    yield "extras", "3.12", "2.15", 4, "CPU with Lightning and Hugging Face"
    yield "server", "3.12", "2.15", 4, "Ingest server and end-to-end streaming"
    yield "frameworks", "3.12", "2.15", 1, "CPU framework cases with Transformers, Accelerate, Lightning, TRL, Datasets and PEFT"
    yield "torchtitan", "3.12", "2.15", 1, "CPU TorchTitan 0.4.0 with PyTorch 2.15"
    yield "trackers", "3.12", "2.15", 1, "Offline trackers and historical records"
    yield "olmo-core", "3.12", "2.11", 1, "CPU OLMo-core cases with OLMo-core 2.6.0 and PyTorch 2.11"


def validate(report, label, sharded):
    ids = report["collected"]
    if len(ids) != len(set(ids)):
        yield "duplicate collected ID"
    if sharded:
        folder = Path("ids") / f"ids-{label}"
        if int((folder / "check.txt").read_text()) != report["check"]:
            yield "collection from another check run"
        lines = (folder / "shard.txt").read_text(encoding="utf-8").splitlines()
        skips = Counter()
        for line in lines:
            match = re.match(r"SKIPPED \[(\d+)\] (.+?):\d+: (.*)", line)
            if match:
                skips[match[2], match[3]] += int(match[1])
        actual = Counter((row["id"], row["reason"].removeprefix("Skipped: ")) for row in report["collectors"])
        if skips != actual:
            yield f"collection skips differ: missing {dict(skips - actual)}, extra {dict(actual - skips)}"
        listed = Counter(line for line in lines if line.startswith("tests/") and "::" in line)
        for case in sorted(listed.keys() | set(ids)):
            if listed[case] != 1 or case not in report["results"]:
                yield f"{case} differs from the shard list"
    if set(ids) != report["results"].keys() or set(ids) != report["seconds"].keys():
        yield "incomplete results or timings"
    files = Counter()
    for case in ids:
        rows = report["results"][case]
        if [row.get("phase") for row in rows] != ["setup", "call", "teardown"]:
            yield f"{case} missing or duplicate phase"
        elif rows[0]["outcome"] != "passed" and rows[1]["outcome"] != "unexecuted":
            yield f"{case} call after {rows[0]['outcome']} setup"
        for row in rows:
            outcome = row.get("outcome")
            if outcome in ("skipped", "failed", "xfailed", "xpassed"):
                if not isinstance(row.get("reason"), str):
                    yield f"{case} missing {outcome} reason"
            elif outcome != "passed" and not (outcome == "unexecuted" and row["phase"] == "call"
                                              and rows[0]["outcome"] != "passed"):
                yield f"{case} invalid outcome {outcome!r}"
        durations = [row["duration"] for row in rows]
        if not durations or any(d < 0 or not math.isfinite(d) for d in durations) or not math.isclose(sum(durations), report["seconds"][case]):
            yield f"{case} invalid timing"
        files[case.split("::", 1)[0]] += report["seconds"][case]
    if files.keys() != report["files"].keys() or any(not math.isclose(t, report["files"][p]) for p, t in files.items()):
        yield "incomplete file timings"
    for collector in report["collectors"]:
        if collector["outcome"] != "skipped" or collector["id"] in files:
            yield f"{collector['id']} {collector['outcome']}: {collector['reason']}"


def original_execution(execution, candidates, run_url):
    # On a partial rerun GitHub gives retained jobs new IDs after their work
    # finished. Follow only exact copies of the preceding successful execution.
    while (execution["status"] == "completed" and execution["conclusion"] == "success"
           and execution.get("completed_at") and execution.get("created_at")
           and execution["completed_at"] < execution["created_at"]):
        previous = [row for row in candidates if row["run_attempt"] == execution["run_attempt"] - 1]
        if (len(previous) != 1 or previous[0]["run_attempt"] < 1
                or execution["html_url"] != f"{run_url}/job/{execution['id']}"
                or not all(execution.get(key) for key in ("started_at", "runner_id", "steps"))):
            return None
        fields = ("run_id", "head_sha", "status", "conclusion", "runner_id", "started_at", "completed_at", "steps")
        if any(execution[key] != previous[0].get(key) for key in fields):
            return None
        execution = previous[0]
    return execution


def check_cell(history, reports, job, python, torch, count, name):
    cell = f"cpu-{python}-{torch}" if job == "cpu" else job
    required = set(REQUIRED.get(job, []))
    if job == "cpu" and (python, torch) not in PLAIN:
        required.clear()
    env = os.environ
    run_url = f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"
    links, skipped, collected = [], {}, set()
    received = 0
    seen = set()
    for shard in range(1, count + 1):
        label = cell if count == 1 else f"{cell}-{shard}"
        path = reports.pop(label, None)
        title = name if count == 1 else f"{name}, shard {shard} of {count}"
        candidates = history[title]
        latest = max((row["run_attempt"] for row in candidates), default=0)
        matches = [row for row in candidates if row["run_attempt"] == latest]
        if len(matches) != 1 or not 1 <= latest <= int(os.environ["GITHUB_RUN_ATTEMPT"]):
            links.append(f"{label} {run_url}")
            yield f"{links[-1]}: missing or ambiguous job history for {title}"
            continue
        execution = original_execution(matches[0], candidates, run_url)
        if execution is None:
            links.append(f"{label} {run_url}/job/{matches[0]['id']}")
            yield f"{links[-1]}: cannot verify the original execution of {title}"
            continue
        url = f"{run_url}/job/{execution['id']}"
        link = f"{label} {url}"
        links.append(link)
        if execution["html_url"] != url:
            yield f"{link}: mismatched job URL {execution['html_url']}"
            continue
        if (execution["run_id"] != int(os.environ["GITHUB_RUN_ID"])
                or execution["head_sha"] not in {os.environ["GITHUB_SHA"], os.environ.get("PR_HEAD", os.environ["GITHUB_SHA"])}):
            yield f"{link}: job from a different run or commit"
            continue
        if execution["status"] != "completed" or execution["conclusion"] != "success":
            yield f"{link}: {execution['status']} {execution['conclusion']}"
        try:
            if path is None:
                yield f"{link}: missing or invalid report"
                continue
            report = read_json(path)
            expected = dict(url=url, job=job, python=python, torch=torch, shard=shard, sha=os.environ["GITHUB_SHA"],
                            run=int(os.environ["GITHUB_RUN_ID"]), check=execution["id"], attempt=execution["run_attempt"])
            mismatch = [f"{key} {report.get(key)!r}, expected {value!r}" for key, value in expected.items()
                        if report.get(key) != value]
            if mismatch:
                yield f"{link}: {', '.join(mismatch)}"
                continue
            for collector in report["collectors"]:
                skipped[collector["id"]] = f"{link} {collector['outcome']}: {collector['reason']}"
            own = set(report["collected"])
            received += 1
            seen.update(own)
            for case in sorted(required & own):
                for issue in problems(report, case):
                    yield f"{link}: {case} {issue}"
            if report["exit"] != 0:
                yield f"{link}: pytest exit {report['exit']}"
            faults = list(validate(report, label, count > 1))
            if faults:
                for fault in faults:
                    yield f"{link}: {fault}"
                continue
            for case in sorted(collected & own):
                yield f"{link}: {case} on multiple shards"
            collected.update(own)
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as error:
            yield f"{link}: missing or invalid report ({error})"
    for case in sorted(required - collected):
        context = skipped.get(case.split("::", 1)[0], ", ".join(links))
        status = "not collected" if received == count and case not in seen else "no valid report"
        yield f"{cell}: {case} {status}, {context}"


def check():
    history = defaultdict(list)
    pages = read_json(Path("jobs.json"))
    jobs = [job for page in pages for job in page["jobs"]]
    if not jobs or any(page["total_count"] != len(jobs) for page in pages) or len({job["id"] for job in jobs}) != len(jobs):
        yield "incomplete job history"
        return
    for job in jobs:
        history[job["name"]].append(job)
    reports = {folder.name.removeprefix("pytest-log-"): folder / "outcomes.json"
               for folder in Path("logs").glob("pytest-log-*")}
    for cell in cells():
        yield from check_cell(history, reports, *cell)
    for path in reports.values():
        yield f"unexpected report: {path}"


if __name__ == "__main__":
    errors = list(check())
    for error in errors:
        message = error.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error::{message}")
    raise SystemExit(1 if errors else 0)
