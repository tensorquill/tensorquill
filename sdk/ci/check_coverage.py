"""Check the reviewed push inventory after check_outcomes has validated each producer."""
from pathlib import Path

from check_outcomes import PLAIN, REQUIRED, cells as producers, problems, read_json


def inventory():
    groups = {f"cpu-{python}-{torch}": "cpu" for python, torch in PLAIN}
    groups.update({name: name for name in ("extras", "server", "frameworks", "olmo-core", "trackers", "torchtitan")})
    cells = {cell: (set(REQUIRED[group]), {}) for cell, group in groups.items()}
    data = read_json(Path(__file__).with_name("coverage.json"))
    for names, ids in data["passes"].items():
        for name in names.split():
            passes, _ = cells[name]
            for case in ids:
                if case in passes:
                    raise ValueError(f"{name}: duplicate requirement {case}")
                passes.add(case)
    for row in data["exceptions"]:
        name = row["cell"]
        passes, exceptions = cells[name]
        if not row["reason"] or row["status"] not in ("call skipped", "setup skipped", "call xfailed", "collection skipped"):
            raise ValueError(f"{name}: invalid exception for {row['ids']}")
        for case in row["ids"]:
            if case in passes or case in exceptions:
                raise ValueError(f"{name}: conflicting exception {case}")
            exceptions[case] = row["status"], row["reason"]
    return cells


def review(cell, expected, results, collectors):
    passes, exceptions = expected
    for case in sorted(passes - results.keys()):
        yield f"{cell}: {case} not collected"
    for case in sorted(passes & results.keys()):
        for issue in problems({"results": results}, case):
            yield f"{cell}: {case} {issue}"
    observed = {}
    for row in collectors:
        case = row["id"]
        if case in observed:
            yield f"{cell}: duplicate collector {case}"
        observed[case] = ("collection skipped", row["reason"].removeprefix("Skipped: "))
    for case in results.keys() - passes:
        if case in observed:
            yield f"{cell}: collected and skipped {case}"
        faults = [(row["phase"] + " " + row["outcome"], row.get("reason", "").removeprefix("Skipped: "))
                  for row in results[case] if row["outcome"] not in ("passed", "unexecuted")]
        observed[case] = faults[0] if len(faults) == 1 else ("passed" if not faults else "multiple failures", "")
    for case in sorted(observed.keys() | exceptions.keys()):
        if observed.get(case) != exceptions.get(case):
            yield f"{cell}: {case} expected {exceptions.get(case, 'unreviewed')}, got {observed.get(case, 'missing')}"


def check():
    reviewed = inventory()
    for group, python, torch, count, _ in producers():
        cell = f"cpu-{python}-{torch}" if group == "cpu" else group
        if group == "cpu" and (python, torch) not in PLAIN:
            continue
        results, collectors = {}, []
        for shard in range(1, count + 1):
            label = cell if count == 1 else f"{cell}-{shard}"
            report = read_json(Path("logs") / f"pytest-log-{label}" / "outcomes.json")
            results.update(report["results"])
            collectors.extend(report["collectors"])
        yield from review(cell, reviewed.pop(cell), results, collectors)
    for cell in reviewed:
        yield f"{cell}: missing producer"


if __name__ == "__main__":
    errors = list(check())
    for error in errors:
        print(error)
    raise SystemExit(bool(errors))
