"""What the one-look readers read at the end of a records file, and which rank the command reads.

- A whole last record with no newline is read by `compare` and by `--rank all` of a records folder, also when
  another line of the file was left out: one torn line earlier in the file never hides a NaN on the last step.

Needs nothing beyond the SDK and pytest.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from tensorquill.compare import compare_runs

TORN = '{"schema_version": 1, "torn'  # what a killed attempt leaves on a line of its own


def step_rows(run: str, steps: range, nan_at: int | None = None, rank: int = 0) -> list[dict[str, Any]]:
    return [{"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": s, "ts": 1000.0 + s,
             "grad_norm": "nan" if s == nan_at else 1.0 + 0.001 * (s % 7), "scalars": {"train/loss": 1.0 / (s + 1)}}
            for s in steps]


def write(path: Path, rows: list[dict[str, Any]], *, torn_before: int | None = None, last_newline: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in rows]
    if torn_before is not None:
        lines.insert(torn_before, TORN)
    path.write_text("\n".join(lines) + ("\n" if last_newline else ""))
    return path


def _cli(*args: Any, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "tensorquill", *map(str, args)], capture_output=True, text=True,
                          cwd=cwd, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, timeout=120)


def test_compare_reads_a_whole_last_record_with_no_newline_after_a_torn_line(tmp_path):
    other = write(tmp_path / "ref" / "zz.rank0.jsonl", step_rows("zz", range(40)))
    read = {}
    for name, newline in (("ended", True), ("cut", False)):
        path = write(tmp_path / name / "ra.rank0.jsonl", step_rows("ra", range(40), nan_at=39), torn_before=5,
                     last_newline=newline)
        read[name] = compare_runs(str(path), str(other))["runs"][0]
    assert read["cut"]["last_step"] == 39
    assert (read["cut"]["run_state"], read["cut"]["incidents"]) == ("unhealthy", 1)
    assert read["cut"]["read_from"]["unfinished_lines_left_out"] is True
    for key in ("run_state", "incidents", "last_step"):
        assert read["cut"][key] == read["ended"][key], key


def test_part_four_of_compare_reads_the_last_record_the_opening_read(tmp_path):
    """The last step's value differs from the other run's: with that record left out, part 4 said the two runs
    recorded exactly the same value at every common step."""
    other = write(tmp_path / "ref" / "zz.rank0.jsonl", step_rows("zz", range(40)))
    rows = step_rows("ra", range(40))
    rows[39]["scalars"]["train/loss"] = 50.0
    found = {}
    for name, newline in (("ended", True), ("cut", False)):
        path = write(tmp_path / name / "ra.rank0.jsonl", rows, torn_before=5, last_newline=newline)
        found[name] = compare_runs(str(path), str(other))["divergence"]
    assert found["cut"]["runs"]["a"] == {"run_id": "ra", "records": 40, "first_step": 0, "last_step": 39}
    assert found["cut"]["first_exact_difference"] == {"step": 39, "series": 1}
    assert found["cut"]["unfinished_lines_left_out"] == {"A": [0]}
    assert found["cut"] == found["ended"]


def test_the_all_ranks_view_of_a_records_folder_reads_a_whole_last_record_after_a_torn_line(tmp_path):
    views = {}
    for name, newline in (("ended", True), ("cut", False)):
        folder = tmp_path / name
        write(folder / "ra.rank0.jsonl", step_rows("ra", range(40), nan_at=39), torn_before=5, last_newline=newline)
        done = _cli(folder, "--rank", "all", "-o", folder / "all.json", cwd=tmp_path)
        assert done.returncode == 0, done.stderr
        views[name] = json.loads((folder / "all.json").read_text())
    cut = views["cut"]
    assert cut["last_step"] == {"min": 39, "max": 39}
    assert cut["run_state"]["state"] == "unhealthy"
    assert [group["kind"] for group in cut["incident_groups"]] == ["non_finite"]
    assert cut["incident_groups"] == views["ended"]["incident_groups"]
