"""Compare the three-seeds job's three outcome files (ci/pytest_outcomes.py writes one a run) and list every test whose
outcome is not the same in all three, with the three outcomes and their seeds. A test's outcome is `passed` when each
of its phases passed, else its phases that did not pass (`call failed`, `setup error`, `call skipped`); a module that
could not be collected reads `collection failed` or `collection skipped`; a test a run did not report reads `absent`
there. It exits with 1 when the list is not empty and when an outcome file is missing or cannot be read.

Usage: python ci/compare_seeds.py FOLDER SEEDS
FOLDER holds scheduled-seed-<seed>/outcomes.json for each seed; SEEDS is the changes job's JSON list, as [11, 12, 13].
"""
import json
import sys
from pathlib import Path


def outcomes(report):
    found = {}
    for case, rows in report["results"].items():
        bad = [f"{row['phase']} {row['outcome']}" for row in rows if row["outcome"] != "passed"]
        found[case] = ", ".join(bad) if bad else "passed"
    for collector in report.get("collectors", []):
        found[collector["id"]] = f"collection {collector['outcome']}"
    return found


def compare(folder, seeds):
    wrong, runs = [], {}
    for seed in seeds:
        path = Path(folder) / f"scheduled-seed-{seed}" / "outcomes.json"
        try:
            runs[seed] = outcomes(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as error:
            wrong.append(f"seed {seed}: the outcome file {path} is missing or cannot be read ({error!r})")
    differ = {}
    if not wrong:
        for case in sorted(set().union(*runs.values())):
            seen = [runs[seed].get(case, "absent") for seed in seeds]
            if len(set(seen)) > 1:
                differ[case] = seen
    return wrong, differ, runs


def main(argv):
    folder, seeds = argv[1], json.loads(argv[2])
    if len(seeds) != 3 or len(set(seeds)) != 3:
        print(f"::error::three different seeds are needed, not {seeds!r}")
        return 1
    wrong, differ, runs = compare(folder, seeds)
    for line in wrong:
        print(f"::error::{line}")
    if wrong:
        return 1
    print(f"Seeds {', '.join(map(str, seeds))}: " + "; ".join(f"seed {seed} reported {len(runs[seed])} tests" for seed in seeds)
          + f". {len(differ)} tests whose outcome is not the same in all three.")
    for case, seen in differ.items():
        print(f"- {case}: " + "; ".join(f"seed {seed} {outcome}" for seed, outcome in zip(seeds, seen)))
    if differ:
        print(f"::error::{len(differ)} tests have an outcome that is not the same for the three seeds (listed above)")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
