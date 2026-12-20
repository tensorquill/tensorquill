"""Check pytest evidence from the SDK jobs of one workflow run."""
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED = json.loads(Path(__file__).with_name("required_cases.json").read_text(encoding="utf-8"))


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
    yield "extras", "3.12", "2.15", 2, "CPU with Lightning, Hugging Face and Rerun"
    yield "server", "3.12", "2.15", 4, "Ingest server and end-to-end streaming"
    yield "frameworks", "3.12", "2.15", 1, "CPU framework cases with Transformers, Accelerate, Lightning, TRL, Datasets and PEFT"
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
        skips = sum(int(m[1]) for line in lines if (m := re.match(r"SKIPPED \[(\d+)\]", line)))
        if skips != len(report["collectors"]):
            yield f"expected {skips} collection skips, found {len(report['collectors'])}"
        listed = Counter(line for line in lines if line.startswith("tests/") and "::" in line)
        for case in sorted(listed.keys() | set(ids)):
            if listed[case] != 1 or case not in report["results"]:
                yield f"{case} differs from the shard list"
    if report["exit"] != 0:
        yield f"pytest exit {report['exit']}"
    if set(ids) != report["results"].keys() or set(ids) != report["seconds"].keys():
        yield "incomplete results or timings"
    files = Counter()
    for case in ids:
        durations = [row["duration"] for row in report["results"][case]]
        if not durations or any(d < 0 or not math.isfinite(d) for d in durations) or sum(durations) != report["seconds"][case]:
            yield f"{case} invalid timing"
        files[case.split("::", 1)[0]] += sum(durations)
    if dict(files) != report["files"]:
        yield "incomplete file timings"
    for collector in report["collectors"]:
        if collector["outcome"] != "skipped" or collector["id"] in files:
            yield f"{collector['id']} {collector['outcome']}: {collector['reason']}"


def check_cell(history, job, python, torch, count, name):
    cell = f"cpu-{python}-{torch}" if job == "cpu" else job
    required = set(REQUIRED.get(job, []))
    if job == "cpu" and (python, torch) not in PLAIN:
        required.clear()
    links, skipped, collected = [], {}, set()
    for shard in range(1, count + 1):
        label = cell if count == 1 else f"{cell}-{shard}"
        title = name if count == 1 else f"{name}, shard {shard} of {count}"
        candidates = history[title]
        latest = max((row["run_attempt"] for row in candidates), default=0)
        matches = [row for row in candidates if row["run_attempt"] == latest]
        if len(matches) != 1 or not 1 <= latest <= int(os.environ["GITHUB_RUN_ATTEMPT"]):
            run_url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
            links.append(f"{label} {run_url}")
            yield f"{links[-1]}: missing or ambiguous job history for {title}"
            continue
        execution = matches[0]
        link = f"{label} {execution['html_url']}"
        links.append(link)
        if (execution["run_id"] != int(os.environ["GITHUB_RUN_ID"])
                or execution["head_sha"] not in {os.environ["GITHUB_SHA"], os.environ.get("PR_HEAD", os.environ["GITHUB_SHA"])}):
            yield f"{link}: job from a different run or commit"
            continue
        if execution["status"] != "completed" or execution["conclusion"] != "success":
            yield f"{link}: {execution['status']} {execution['conclusion']}"
        try:
            report = json.loads(Path(f"logs/pytest-log-{label}/outcomes.json").read_text())
            expected = dict(job=job, python=python, torch=torch, shard=shard, sha=os.environ["GITHUB_SHA"],
                            run=int(os.environ["GITHUB_RUN_ID"]), check=execution["id"], attempt=execution["run_attempt"])
            mismatch = [f"{key} {report.get(key)!r}, expected {value!r}" for key, value in expected.items()
                        if report.get(key) != value]
            if mismatch:
                yield f"{link}: {', '.join(mismatch)}"
                continue
            for collector in report["collectors"]:
                skipped[collector["id"]] = f"{link} {collector['outcome']}: {collector['reason']}"
            own = set(report["collected"])
            for case in sorted(required & own):
                for issue in problems(report, case):
                    yield f"{link}: {case} {issue}"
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
        yield f"{cell}: {case} not collected, {context}"


def check():
    history = defaultdict(list)
    pages = json.loads(Path("jobs.json").read_text())
    jobs = [job for page in pages for job in page["jobs"]]
    if not jobs or any(page["total_count"] != len(jobs) for page in pages) or len({job["id"] for job in jobs}) != len(jobs):
        yield "incomplete job history"
        return
    for page in pages:
        for job in page["jobs"]:
            history[job["name"]].append(job)
    expected = set()
    for cell in cells():
        job, python, torch, count, _ = cell
        label = f"cpu-{python}-{torch}" if job == "cpu" else job
        for i in range(1, count + 1):
            expected.add(label if count == 1 else f"{label}-{i}")
        yield from check_cell(history, *cell)
    for folder in Path("logs").glob("pytest-log-*"):
        if folder.name.removeprefix("pytest-log-") not in expected:
            yield f"unexpected report: {folder}"


if __name__ == "__main__":
    errors = list(check())
    for error in errors:
        print(f"::error::{error}")
    raise SystemExit(1 if errors else 0)
