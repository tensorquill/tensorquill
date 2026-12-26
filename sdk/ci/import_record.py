"""Record a wheel's size and what `import tensorquill` costs, and hold them to the tag v0.1.0's record once there is one
(the import-record job of .github/workflows/ci.yml).

Measured: the wheel's size in bytes; the time of `import tensorquill` in a fresh process of the given interpreter, by a
clock (time.perf_counter) around the import statement alone, the median of RUNS such processes; the number of modules
the import adds to sys.modules; and whether it loads `torch`. The record is written as JSON to --out and as a table to
the job's summary when GITHUB_STEP_SUMMARY is set.

It exits with 1 when a number cannot be measured or the import loads torch, and, with --against a record of the tag
measured the same way on the same runner, when a number is past its bound below.

Usage: python ci/import_record.py WHEEL --python INTERPRETER --out RECORD.json [--against TAG.json]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

RUNS = 9
# Chosen with this job on Dec 26, 2026, not measured: a wheel more than 10 percent larger than the tag's fails.
WHEEL_GROWTH = 1.10
# Chosen with this job on Dec 26, 2026, not measured: an import whose median time is more than 1.5 times the tag's fails.
IMPORT_SLOWDOWN = 1.5
# Chosen with this job on Dec 26, 2026, not measured: an import that loads more than 10 percent more modules fails.
MODULE_GROWTH = 1.10

PROBE = """
import sys, time
before = set(sys.modules)
start = time.perf_counter()
import tensorquill
seconds = time.perf_counter() - start
added = len(set(sys.modules) - before)
torch = sorted(name for name in sys.modules if name == "torch" or name.startswith("torch."))
import json
print(json.dumps({"seconds": seconds, "modules": added, "torch": torch[:5], "file": tensorquill.__file__}))
"""


def measure(wheel, python):
    wrong = []
    record = {"wheel": Path(wheel).name, "python": python}
    try:
        record["wheel_bytes"] = Path(wheel).stat().st_size
    except OSError as error:
        wrong.append(f"the wheel's size could not be read ({error!r})")
    runs = []
    with tempfile.TemporaryDirectory() as fresh:
        for _ in range(RUNS):
            done = subprocess.run([python, "-c", PROBE], cwd=fresh, capture_output=True, text=True)
            try:
                runs.append(json.loads(done.stdout.strip().splitlines()[-1]))
            except (IndexError, ValueError):
                wrong.append(f"`import tensorquill` could not be measured (exit {done.returncode}): {done.stderr.strip()[-2000:]}")
                break
    if len(runs) == RUNS:
        record["import_seconds"] = [run["seconds"] for run in runs]
        record["import_seconds_median"] = statistics.median(record["import_seconds"])
        record["modules"] = max(run["modules"] for run in runs)
        record["torch_imported"] = any(run["torch"] for run in runs)
        record["imported_from"] = runs[0]["file"]
        if record["torch_imported"]:
            wrong.append(f"`import tensorquill` loaded torch ({', '.join(next(run['torch'] for run in runs if run['torch']))}), "
                         "which it must not: the capture names are bound on first use")
    return record, wrong


def against(record, tag):
    wrong = []
    for key, bound, what in (("wheel_bytes", WHEEL_GROWTH, "the wheel's size in bytes"),
                             ("import_seconds_median", IMPORT_SLOWDOWN, "the import's median time in seconds"),
                             ("modules", MODULE_GROWTH, "the modules the import loads")):
        if key not in record or key not in tag:
            wrong.append(f"{what}: not in both records, so not compared")
        elif record[key] > tag[key] * bound:
            wrong.append(f"{what} is {record[key]:.6g}, more than {bound} times the tag's {tag[key]:.6g}")
    return wrong


def table(record, tag):
    rows = [("Wheel size (bytes)", "wheel_bytes"), ("Import time, median of 9 (s)", "import_seconds_median"),
            ("Modules the import loads", "modules"), ("Imports torch", "torch_imported")]
    head = "| | this tree | v0.1.0 |\n| --- | --- | --- |\n" if tag else "| | this tree |\n| --- | --- |\n"
    lines = [f"| {label} | {record.get(key, 'not measured')}" + (f" | {tag.get(key, 'not measured')} |" if tag else " |")
             for label, key in rows]
    return f"### Import time and wheel size ({record['wheel']})\n\n" + head + "\n".join(lines) + "\n"


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--out", required=True)
    parser.add_argument("--against")
    args = parser.parse_args(argv[1:])
    record, wrong = measure(args.wheel, args.python)
    tag = None
    if args.against:
        try:
            tag = json.loads(Path(args.against).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            wrong.append(f"the tag's record {args.against} could not be read ({error!r})")
        else:
            wrong += against(record, tag)
    Path(args.out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(table(record, tag))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(table(record, tag) + "\n")
    for line in wrong:
        print(f"::error::{line}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
