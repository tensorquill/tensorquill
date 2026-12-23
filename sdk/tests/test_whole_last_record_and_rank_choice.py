"""What the one-look readers read at the end of a records file, and which rank the command reads.

- A whole last record with no newline is read by `compare` and by `--rank all` of a records folder, also when
  another line of the file was left out: one torn line earlier in the file never hides a NaN on the last step.
- `--rank N` for a rank the input does not hold, or for N below 0, is a usage error: the command ends with
  status 2 and writes nothing, so the evidence file an earlier look wrote stays as it was.

Needs nothing beyond the SDK and pytest; the store cases need pyarrow.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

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


def _cli(*args: Any, cwd: Path, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "tensorquill", *map(str, args)], capture_output=True, text=True,
                          cwd=cwd, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, timeout=timeout)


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


def _first_look(folder: Path) -> tuple[Path, Path, bytes]:
    """A records file of rank 0 with a NaN at step 20, and the evidence file one look at it wrote."""
    records = write(folder / "ra.rank0.jsonl", step_rows("ra", range(30), nan_at=20))
    done = _cli(records, cwd=folder)
    assert done.returncode == 0, done.stderr
    written = folder / "ra.rank0.evidence.json"
    assert [i["kind"] for i in json.loads(written.read_text())["incidents"]] == ["non_finite"]
    return records, written, written.read_bytes()


def test_a_rank_the_records_file_does_not_hold_is_refused_and_the_evidence_file_is_kept(tmp_path):
    records, written, before = _first_look(tmp_path)
    done = _cli(records, "--rank", "5", cwd=tmp_path)
    assert done.returncode == 2, done.stdout
    assert f"{records} has records of rank 0, not of rank 5" in done.stderr
    assert "wrote evidence" not in done.stdout
    assert written.read_bytes() == before
    again = _cli(records, "--rank", "0", cwd=tmp_path)
    assert again.returncode == 0, again.stderr
    assert written.read_bytes() == before


def store_run(root: Path, run: str, ranks: dict[int, int | None]) -> Path:
    """A run folder as tensorquill-server lays it out, `runs/<run>/rank=<n>/attempt=1/part-*.parquet`: 30 steps
    for each rank of `ranks`, with a NaN at the step it maps to."""
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from tensorquill.flight import records_to_batch

    folder = root / "store" / "runs" / run
    for rank, nan_at in ranks.items():
        attempt = folder / f"rank={rank}" / "attempt=1"
        attempt.mkdir(parents=True)
        rows = step_rows(run, range(30), nan_at=nan_at, rank=rank)
        pq.write_table(pa.Table.from_batches([records_to_batch(rows)]), attempt / "part-00000000-00000029.parquet")
    return folder


def _first_store_look(root: Path) -> tuple[Path, Path, bytes]:
    """A store's run folder with ranks 1 and 2, a NaN on rank 1, and the evidence file a look at rank 1 wrote."""
    run = store_run(root, "r1", {1: 20, 2: None})
    done = _cli(run, "--rank", "1", cwd=root)
    assert done.returncode == 0, done.stderr
    written = root / "r1.evidence.json"
    assert [i["kind"] for i in json.loads(written.read_text())["incidents"]] == ["non_finite"]
    return run, written, written.read_bytes()


@pytest.mark.parametrize("given", [("--rank", "-1"), ("--rank=-1",), ("--rank", "-1", "--watch")])
@pytest.mark.parametrize("source", ["file", "records folder", "store"])
def test_a_rank_below_zero_is_a_usage_error_for_every_input_and_nothing_is_written(tmp_path, source, given):
    if source == "store":
        target, written, before = _first_store_look(tmp_path)
    else:
        records, written, before = _first_look(tmp_path)
        target = records if source == "file" else tmp_path
    done = _cli(target, *given, cwd=tmp_path, timeout=30)  # a watcher that started would never return
    assert done.returncode == 2, done.stdout
    assert "argument --rank: '-1' is not a rank: a rank is 0 or more, or 'all'" in done.stderr
    assert done.stdout == ""
    assert written.read_bytes() == before


def test_a_rank_the_stores_run_folder_does_not_have_is_refused_and_the_evidence_file_is_kept(tmp_path):
    run, written, before = _first_store_look(tmp_path)
    done = _cli(run, "--rank", "7", cwd=tmp_path)
    assert done.returncode == 2, done.stdout
    assert f"{run} has ranks 1-2, not rank 7: choose a rank it has with --rank N" in done.stderr
    assert done.stdout == ""
    assert written.read_bytes() == before
    inside = _cli(run / "rank=1", "--rank", "2", cwd=tmp_path)
    assert inside.returncode == 2, inside.stdout
    assert f"{run / 'rank=1'} has rank 1, not rank 2" in inside.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r1.evidence.json", "store"]


def test_a_rank_the_stores_status_names_is_read_before_its_first_part_is_stored(tmp_path):
    """Rank 3 stopped capture before anything of it was stored and rank 4 never connected: the status names both,
    so a look at either says what the status says. Rank 7 is beyond the job's five ranks and is refused."""
    run = store_run(tmp_path, "r1", {1: 20, 2: None})
    entry = {"attempt": 1, "phase": "train", "severity": None, "stream": "open"}
    (run / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": "r1", "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": 5, "missing_ranks": [4], "pauses": {},
        "recommended_silent_seconds": None, "incidents": [],
        "ranks": [{**entry, "rank": 1, "last_step": 29, "state": "active"},
                  {**entry, "rank": 2, "last_step": 29, "state": "active"},
                  {**entry, "rank": 3, "last_step": None, "state": "capture_stopped",
                   "capture_stopped": {"reason": "sink_error", "seconds": 2, "step": 7}}]}))
    for rank in (3, 4, 0):
        done = _cli(run, "--rank", rank, "-o", tmp_path / f"rank{rank}.json", cwd=tmp_path)
        assert done.returncode == 0, done.stderr
        assert "rank 3: sink_error, after committing step 7" in done.stdout
        assert json.loads((tmp_path / f"rank{rank}.json").read_text())["rank"] == rank
    beyond = _cli(run, "--rank", "7", "-o", tmp_path / "rank7.json", cwd=tmp_path)
    assert beyond.returncode == 2, beyond.stdout
    assert f"{run} has ranks 0-4, not rank 7" in beyond.stderr
    assert not (tmp_path / "rank7.json").exists()


def test_a_stores_run_folder_with_no_rank_zero_reads_its_lowest_rank_and_says_so(tmp_path):
    run = store_run(tmp_path, "r1", {1: 20, 2: None})
    done = _cli(run, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0] == ("several ranks here and nothing is stored of rank 0; reading rank 1, the lowest "
                                           "stored (choose another with --rank N, or every rank with --rank all)")
    assert "No incidents detected" not in done.stdout
    written = json.loads((tmp_path / "r1.evidence.json").read_text())
    assert written["rank"] == 1
    assert [i["kind"] for i in written["incidents"]] == ["non_finite"]


def test_a_stores_run_folder_with_one_rank_or_with_rank_zero_is_read_as_before(tmp_path):
    alone = store_run(tmp_path / "alone", "r2", {1: 20})
    done = _cli(alone, cwd=tmp_path / "alone")
    assert done.returncode == 0, done.stderr
    assert "several ranks" not in done.stdout
    written = json.loads((tmp_path / "alone" / "r2.evidence.json").read_text())
    assert (written["rank"], [i["kind"] for i in written["incidents"]]) == (1, ["non_finite"])
    both = store_run(tmp_path / "both", "r3", {0: None, 1: 20})
    done = _cli(both, cwd=tmp_path / "both")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0] == ("several ranks here; reading rank 0 (choose another with --rank N, or every rank "
                                           "with --rank all)")
    assert json.loads((tmp_path / "both" / "r3.evidence.json").read_text())["rank"] == 0
