"""CI-only pytest plugin. Durations sum the phases executed by each item, excluding collection."""
import json
import os
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

results = defaultdict(list)
collectors = []


def pytest_addoption(parser):
    parser.addoption("--outcomes")


def reason(report):
    return report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longreprtext


def pytest_collectreport(report):
    if not report.passed:
        collectors.append({"id": report.nodeid, "outcome": report.outcome, "reason": reason(report)})


def pytest_runtest_logreport(report):
    row = {"phase": report.when, "outcome": report.outcome, "duration": report.duration}
    if hasattr(report, "wasxfail"):
        row.update(outcome="xfailed" if report.skipped else "xpassed", reason=report.wasxfail)
    elif not report.passed:
        row["reason"] = reason(report)
    results[report.nodeid].append(row)
    if report.when == "setup" and not report.passed:
        results[report.nodeid].append({"phase": "call", "outcome": "unexecuted", "duration": 0})


def pytest_sessionfinish(session, exitstatus):
    seconds = {case: sum(row["duration"] for row in rows) for case, rows in results.items()}
    files = Counter()
    for case, duration in seconds.items():
        files[case.split("::", 1)[0]] += duration
    env = os.environ
    run_url = f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"
    data = {
        "url": f"{run_url}/job/{env['CHECK_RUN_ID']}",
        "sha": env["GITHUB_SHA"], "run": int(env["GITHUB_RUN_ID"]), "attempt": int(env["GITHUB_RUN_ATTEMPT"]),
        "job": env["GITHUB_JOB"], "shard": int(env.get("CI_SHARD", 1)), "check": int(env["CHECK_RUN_ID"]),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}", "torch": ".".join(version("torch").split(".")[:2]),
        "exit": int(exitstatus), "collectors": collectors, "collected": [item.nodeid for item in session.items],
        "results": results, "seconds": seconds, "files": files,
    }
    Path(session.config.getoption("outcomes")).write_text(json.dumps(data), encoding="utf-8")
