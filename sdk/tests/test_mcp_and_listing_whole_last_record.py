"""What the MCP server and the run listing read at the end of a records file one line of which was torn.

A whole last record with no newline is read by the MCP server's capture (`Source.capture`) and by the listing's
read of a rank's several files (`runs_ranks._file_lines`), also when another line of the file was left out: as
`read_jsonl` reads the file, which the single-file command judges. Until Dec 23, 2026 both read the file a second
way after any left-out line, up to its last newline only, so one torn line earlier in the file dropped the last
step and a NaN on it read as healthy.

Needs nothing beyond the SDK and pytest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import tensorquill
from tensorquill import evidence, mcp_server, runs, runs_ranks

TORN = '{"schema_version": 1, "torn'  # what a killed attempt leaves on a line of its own
PARTIAL = '{"schema_version": 1, "run_id": "'  # a last line still being written


def step_rows(run: str, steps: range, nan_at: int | None = None) -> list[dict[str, Any]]:
    return [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": s, "ts": 1000.0 + s,
             "grad_norm": "nan" if s == nan_at else 1.0 + 0.001 * (s % 7), "scalars": {"train/loss": 1.0 / (s + 1)}}
            for s in steps]


def scalar_row(run: str, step: int, seq: int, value: float) -> dict[str, Any]:
    return {"schema_version": 2, "record": "scalars", "run_id": run, "rank": 0, "attempt": 1, "step": step,
            "seq": seq, "ts": 2000.0 + seq, "scalars": {"eval/loss": value}}


def write(path: Path, rows: list[dict[str, Any]], *, torn_before: int | None = None, end: str = "\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in rows]
    if torn_before is not None:
        lines.insert(torn_before, TORN)
    path.write_text("\n".join(lines) + end)
    return path


def tool(source: mcp_server.Source, called: str, **arguments: Any) -> tuple[bool, Any]:
    reply = mcp_server.call_tool(source, 1, {"name": called, "arguments": arguments})["result"]
    text = reply["content"][0]["text"]
    return reply["isError"], (text if reply["isError"] else json.loads(text))


# ---- the MCP server's capture -----------------------------------------------------------------


def test_the_mcp_server_reads_a_whole_last_record_with_no_newline_after_a_torn_line(tmp_path):
    read = {}
    for name, end in (("ended", "\n"), ("cut", "")):
        path = write(tmp_path / name / "ra.rank0.jsonl", step_rows("ra", range(40), nan_at=39), torn_before=5, end=end)
        error, got = tool(mcp_server.Source(path), "list_incidents")
        assert not error, got
        one = evidence.build_evidence(path)  # what `python -m tensorquill <file>` judges
        assert got["incident_count"] == len(one["incidents"]) == 1, name
        assert got["run_state"]["state"] == one["run_state"]["state"] == "unhealthy", name
        assert got["source"]["lines_left_out"] == one["lines_left_out"] == 1, name
        read[name] = got
    cut, ended = read["cut"], read["ended"]
    assert cut["source"]["steps"] == {"first": 0, "last": 39, "records": 40}
    assert [i["kind"] for i in cut["incidents"]] == ["non_finite"]
    for key in ("incident_count", "run_state", "incidents"):
        assert cut[key] == ended[key], key


@pytest.mark.parametrize("torn_before, end, records, left_out", [
    (5, "", 40, 1),                     # torn line, whole last record with no newline: the fix
    (5, "\n", 40, 1),                   # torn line, file ends in a newline
    (5, "\n" + PARTIAL, 40, 2),         # torn line and a last line still being written: both left out
    (None, "", 40, 0),                  # no torn line, whole last record with no newline
    (None, "\n" + PARTIAL, 40, 1),      # only a last line still being written
    (5, "\n\n", 40, 1),                 # a blank line is no line left out
])
def test_the_capture_s_records_and_left_out_lines_are_the_single_file_command_s(tmp_path, torn_before, end, records, left_out):
    path = write(tmp_path / "ra.rank0.jsonl", step_rows("ra", range(40)), torn_before=torn_before, end=end)
    found, skipped = mcp_server.Source(path).capture(path)
    assert ([r["step"] for r in found], skipped) == (list(range(records)), left_out)
    assert (found, skipped) == evidence.read_jsonl(path)
    assert evidence.build_evidence(path).get("lines_left_out", 0) == left_out


def test_a_scalar_only_last_record_with_no_newline_is_in_its_series_after_a_torn_line(tmp_path):
    rows = [scalar_row("ra", 0, 0, 3.0), *step_rows("ra", range(6)), scalar_row("ra", 5, 1, 1.25)]
    path = write(tmp_path / "ra.rank0.jsonl", rows, torn_before=3, end="")
    source = mcp_server.Source(path)
    found, skipped = source.capture(path)
    assert (found, skipped) == (rows, 1)  # the scalar-only records among them, in their place
    error, got = tool(source, "get_series", name="eval/loss", kind="scalar")
    assert not error, got
    assert (got["steps"], got["values"]["value"]) == ([0, 5], [3.0, 1.25])


def test_a_record_that_is_not_valid_still_refuses_the_capture_by_its_line(tmp_path):
    """The identity check is the one `read_jsonl` makes, on every line, the last one with no newline too."""
    rows = step_rows("ra", range(6))
    for at, end in ((4, "\n"), (5, "")):
        bad = [dict(row) for row in rows]
        bad[at]["step"] = -1
        path = write(tmp_path / f"bad{at}" / "ra.rank0.jsonl", bad, torn_before=2, end=end)
        error, text = tool(mcp_server.Source(path), "list_incidents")
        assert error and f"line {at + 2}" in text and "step is -1" in text, text


def test_the_watcher_still_waits_for_the_newline_of_a_last_line(tmp_path):
    """The live watcher (`evidence._Tail`) reads a line once it ends: the job may still be writing it."""
    path = write(tmp_path / "ra.rank0.jsonl", step_rows("ra", range(40), nan_at=39), torn_before=5, end="")
    tail = evidence._Tail(path, 0)
    tail.poll()
    assert [r["step"] for r in tail.records] == list(range(39))
    with path.open("a") as file:
        file.write("\n")
    tail.poll()
    assert [r["step"] for r in tail.records] == list(range(40))


def test_the_mcp_server_reads_the_capture_again_once_the_last_line_ends(tmp_path):
    path = write(tmp_path / "ra.rank0.jsonl", step_rows("ra", range(40)), torn_before=5, end="\n" + PARTIAL)
    source = mcp_server.Source(path)
    error, got = tool(source, "list_incidents")
    assert not error and got["run_state"]["state"] == "healthy", got
    assert (got["source"]["steps"]["last"], got["source"]["lines_left_out"]) == (39, 2)
    path.write_text(path.read_text()[: -len(PARTIAL)] + json.dumps(step_rows("ra", range(40, 41), nan_at=40)[0]))
    error, got = tool(source, "list_incidents")
    assert not error and got["run_state"]["state"] == "unhealthy", got
    assert (got["source"]["steps"]["last"], got["source"]["lines_left_out"]) == (40, 1)


# ---- the listing's read of a rank's several files ---------------------------------------------


@pytest.mark.parametrize("torn_before, end, last", [
    (5, "", 39),                        # torn line, whole last record with no newline: the fix
    (5, "\n", 39),
    (5, "\n" + PARTIAL, 39),            # a last line still being written is no record
    (None, "", 39),
    (None, "\n" + PARTIAL, 39),
])
def test_file_lines_gives_every_line_that_is_a_record_as_read_jsonl_does(tmp_path, torn_before, end, last):
    path = write(tmp_path / "ra.rank0.jsonl", step_rows("ra", range(40)), torn_before=torn_before, end=end)
    found = list(runs._file_lines(path))
    assert [record for _, record in found] == evidence.read_jsonl(path)[0]
    assert found[-1][1]["step"] == last
    assert all(json.loads(line) == record for line, record in found)


def test_the_listing_of_a_rank_in_several_files_reads_a_whole_last_record_after_a_torn_line(tmp_path):
    rows = {}
    for name, end in (("ended", "\n"), ("cut", "")):
        folder = tmp_path / name
        one = write(folder / "one.jsonl", step_rows("ra", range(0, 20)))
        two = write(folder / "two.jsonl", step_rows("ra", range(20, 40)), torn_before=5, end=end)
        assert runs_ranks._rank_across_files([one, two], 0, "ra")["last_step"] == 39, name
        (row,) = tensorquill.list_runs(folder)
        error, got = tool(mcp_server.Source(one), "list_runs")
        assert not error, got
        (listed,) = got["runs"]
        assert row["last_step"] == listed["last_step"] == 39, name
        rows[name] = row
    assert rows["cut"]["last_step"] == rows["ended"]["last_step"]
