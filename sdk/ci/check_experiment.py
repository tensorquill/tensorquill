"""JUnit can report an unexpected pass as success and omit the test class."""
import os
import sys
from pathlib import Path

from check_outcomes import problems, read_json, validate


def check(report):
    required = set(os.environ["REQUIRED_CASES"].strip().splitlines())
    skips = set(os.environ.get("EXPECTED_SKIPS", "").strip().splitlines())
    yield from validate(report, "experiments", False)
    if report["exit"] or report["collectors"]:
        yield "experiment failed or skipped collection"
    for case in sorted(set(report["collected"]) ^ (required | skips)):
        yield f"{case} differs from the experiment list"
    for case in sorted(required):
        for issue in problems(report, case):
            yield f"{case} {issue}"
    for case in sorted(skips & report["results"].keys()):
        outcomes = [row["outcome"] for row in report["results"][case]]
        reason = ("no nanochat clone beside the project (set NANOCHAT_PATH)" if "/test_nanochat_" in case
                  else "CUDA optimizer check requires a GPU")
        if outcomes != ["skipped", "unexecuted", "passed"] or report["results"][case][0]["reason"] != "Skipped: " + reason:
            yield f"{case} expected skip changed"


if __name__ == "__main__":
    errors = list(check(read_json(Path(sys.argv[1]))))
    for error in errors:
        print(error)
    raise SystemExit(bool(errors))
