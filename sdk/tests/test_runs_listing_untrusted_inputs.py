"""What the runs listing, `compare` and the MCP server's `list_runs` and `compare_runs` say of files they did not
write: an evidence file from an earlier version or another tool, a run manifest with fields of the wrong type, a
run folder reached through a symbolic link, and run text that holds terminal control characters.

- An evidence file whose `run_state` is absent or not whole is never listed as healthy, and its incidents stay
  on the row.
- A manifest field of the wrong type is read as absent, and the other runs are listed.
- A run folder is named as it was given, whatever a link in its path points to.
- Text printed for a terminal has its control characters escaped; the JSON forms keep every value as it is.

They need what the SDK needs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tensorquill
from tensorquill import evidence as ev
from tensorquill.mcp_server import Source, call_tool

OLDER = Path(__file__).resolve().parent / "fixtures" / "older_evidence" / "update-size-left-out.json"


def records(run: str, rank: int = 0, steps: int = 120) -> list[dict]:
    return [{"schema_version": 1, "run_id": run, "rank": rank, "step": step, "ts": 1_000.0 + step,
             "grad_norm": 1.0, "grad_norms": {"w": 1.0}, "lr": [0.1], "layers": {}} for step in range(steps)]


def write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def good_run(folder: Path, run: str = "good") -> Path:
    capture = write(folder / f"{run}.rank0.jsonl", records(run))
    ev.write_evidence(ev.build_evidence(capture), capture.with_suffix(".evidence.json"))
    return capture


def older_evidence(run: str, rank: int = 0, **changed) -> dict:
    """The shipped evidence file of Nov 13, 2026, which has no `run_state` and holds a `non_finite` invariant and a
    `grad_spike` observation, as this run's and rank's."""
    return {**json.loads(OLDER.read_text(encoding="utf-8")), "run_id": run, "rank": rank, **changed}


def put_evidence(capture: Path, document: dict) -> None:
    capture.with_suffix(".evidence.json").write_text(json.dumps(document), encoding="utf-8")


def rows_of(folder: Path) -> dict[str, dict]:
    return {row["run_id"]: row for row in tensorquill.list_runs(folder)}


def command(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "tensorquill", *arguments], capture_output=True, text=True, timeout=120)


def tool(source: Source, name: str, arguments: dict | None = None) -> dict:
    reply = call_tool(source, 1, {"name": name, "arguments": arguments or {}})
    assert not reply["result"].get("isError"), reply["result"]["content"][0]["text"]
    return json.loads(reply["result"]["content"][0]["text"])


def test_an_older_evidence_file_with_an_invariant_is_not_listed_healthy_and_keeps_its_incidents(tmp_path):
    good_run(tmp_path)
    capture = write(tmp_path / "old.rank0.jsonl", records("old"))
    put_evidence(capture, older_evidence("old"))
    rows = rows_of(tmp_path)
    assert rows["good"]["run_state"] == "healthy"
    old = rows["old"]
    assert old["run_state"] == "unhealthy"
    assert old["incidents"] == {"invariant": 1, "observation": 1}
    assert old["first_incident"] == {"kind": "non_finite", "step": 30}
    assert old["evidence"]["state"] == "current"
    assert "no whole run_state" in old["evidence"]["detail"]


NOT_WHOLE = [
    None,
    {},
    {"state": "healthy"},
    {"reasons": []},
    {"state": "bogus", "reasons": []},
    {"state": "healthy", "reasons": "none"},
    {"state": "healthy", "reasons": 7},
    {"state": "healthy", "reasons": [7]},
    {"state": "healthy", "reasons": [{"code": "observations"}]},
    {"state": "healthy", "reasons": [{"state": "fine", "code": "observations"}]},
]


@pytest.mark.parametrize("run_state", NOT_WHOLE, ids=lambda value: json.dumps(value))
def test_a_run_state_that_is_not_whole_is_unknown_with_no_incident_and_never_healthy(tmp_path, run_state):
    capture = write(tmp_path / "old.rank0.jsonl", records("old"))
    put_evidence(capture, older_evidence("old", incidents=[], run_state=run_state))
    old = rows_of(tmp_path)["old"]
    assert old["run_state"] == "unknown"
    assert old["incidents"] == {} and old["first_incident"] is None


def test_an_evidence_file_with_no_run_state_key_and_no_incident_is_unknown(tmp_path):
    capture = write(tmp_path / "old.rank0.jsonl", records("old"))
    document = older_evidence("old", incidents=[])
    assert "run_state" not in document
    put_evidence(capture, document)
    assert rows_of(tmp_path)["old"]["run_state"] == "unknown"


@pytest.mark.parametrize("run_state", [
    {"state": "unhealthy"},
    {"state": "unhealthy", "reasons": []},
    {"state": "unhealthy", "reasons": [{"state": "healthy", "code": "observations", "detail": "one listed"}]},
    {"state": "healthy", "reasons": [{"state": "unhealthy", "code": "incidents", "detail": "one listed"}]},
    {"reasons": [{"state": "unhealthy", "code": "incidents", "detail": "one listed"}]},
], ids=lambda value: json.dumps(value))
def test_a_stated_unhealthy_is_kept_whatever_else_the_run_state_lacks(tmp_path, run_state):
    capture = write(tmp_path / "old.rank0.jsonl", records("old"))
    put_evidence(capture, older_evidence("old", incidents=[], run_state=run_state))
    assert rows_of(tmp_path)["old"]["run_state"] == "unhealthy"


def test_a_whole_run_state_reads_as_the_worst_of_its_state_and_its_reasons(tmp_path):
    capture = write(tmp_path / "old.rank0.jsonl", records("old"))
    put_evidence(capture, older_evidence("old", incidents=[], run_state={
        "state": "unknown", "reasons": [{"state": "degraded", "code": "not_checked", "detail": "not checked: x"}]}))
    old = rows_of(tmp_path)["old"]
    assert old["run_state"] == "unknown"
    assert "detail" not in old["evidence"]


def test_a_run_of_several_ranks_with_older_evidence_files_is_not_listed_healthy(tmp_path):
    good_run(tmp_path)
    for run, incidents in (("clean", {"incidents": []}), ("broken", {})):
        for rank in (0, 1):
            capture = write(tmp_path / f"{run}.rank{rank}.jsonl", records(run, rank))
            put_evidence(capture, older_evidence(run, rank, **incidents))
    rows = rows_of(tmp_path)
    assert rows["good"]["run_state"] == "healthy"
    assert rows["clean"]["run_state"] == "unknown"
    assert rows["clean"]["evidence"]["judged_ranks"] == 2
    assert "no whole run_state" in rows["clean"]["evidence"]["detail"]
    assert rows["broken"]["run_state"] == "unhealthy"
    assert rows["broken"]["incidents"] == {"invariant": 1, "observation": 1}
    assert rows["broken"]["ranks_with_incidents"] == [0, 1]


def test_one_rank_with_an_older_evidence_file_keeps_a_run_of_several_from_healthy(tmp_path):
    for rank in (0, 1):
        capture = write(tmp_path / f"two.rank{rank}.jsonl", records("two", rank))
        if rank == 0:
            ev.write_evidence(ev.build_evidence(capture), capture.with_suffix(".evidence.json"))
        else:
            put_evidence(capture, older_evidence("two", rank, incidents=[]))
    two = rows_of(tmp_path)["two"]
    assert two["run_state"] == "unknown"
    assert "rank 1" in two["evidence"]["detail"]


def test_a_rank_whose_evidence_states_unhealthy_with_no_reasons_keeps_a_run_of_several_unhealthy(tmp_path):
    for rank in (0, 1):
        capture = write(tmp_path / f"two.rank{rank}.jsonl", records("two", rank))
        put_evidence(capture, older_evidence("two", rank, incidents=[], run_state={"state": "unhealthy"}))
    assert rows_of(tmp_path)["two"]["run_state"] == "unhealthy"


def test_the_command_line_and_the_mcp_server_list_an_older_evidence_file_as_the_listing_does(tmp_path):
    good_run(tmp_path)
    capture = write(tmp_path / "old.rank0.jsonl", records("old"))
    put_evidence(capture, older_evidence("old"))

    printed = command("runs", str(tmp_path))
    assert printed.returncode == 0, printed.stderr
    line = next(line for line in printed.stdout.splitlines() if line.lstrip().startswith("old "))
    assert line.split()[:3] == ["old", "old", "unhealthy"]
    assert "1 invariant, 1 observation" in line and "non_finite at step 30" in line
    assert any(note.startswith("old: ") and "no whole run_state" in note for note in printed.stdout.splitlines())

    as_json = command("runs", str(tmp_path), "--json")
    assert as_json.returncode == 0, as_json.stderr
    listed = {row["run_id"]: row for row in json.loads(as_json.stdout)}
    assert (listed["old"]["run_state"], listed["old"]["incidents"]) == ("unhealthy", {"invariant": 1, "observation": 1})
    assert listed["good"]["run_state"] == "healthy"

    answer = {row["run_id"]: row for row in tool(Source(tmp_path / "good.rank0.jsonl"), "list_runs")["runs"]}
    assert (answer["old"]["run_state"], answer["old"]["incidents"]) == ("unhealthy", {"invariant": 1, "observation": 1})
    assert answer["old"]["first_incident"] == {"kind": "non_finite", "step": 30}
    assert answer["good"]["run_state"] == "healthy"

    put_evidence(capture, older_evidence("old", incidents=[]))
    printed = command("runs", str(tmp_path))
    line = next(line for line in printed.stdout.splitlines() if line.lstrip().startswith("old "))
    assert line.split()[:3] == ["old", "old", "unknown"]
    answer = {row["run_id"]: row for row in tool(Source(tmp_path / "good.rank0.jsonl"), "list_runs")["runs"]}
    assert answer["old"]["run_state"] == "unknown"
