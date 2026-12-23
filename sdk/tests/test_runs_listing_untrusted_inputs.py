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


def listed_state(folder: Path, ranks: int, **changed) -> tuple:
    """The state and the incidents of a run of `ranks` ranks whose every evidence file is the older one with
    `changed`."""
    for rank in range(ranks):
        capture = write(folder / f"old.rank{rank}.jsonl", records("old", rank))
        put_evidence(capture, older_evidence("old", rank, **changed))
    row = rows_of(folder)["old"]
    return row["run_state"], row["incidents"]


def reason(state: str, code: str) -> dict:
    return {"state": state, "code": code, "detail": "as the file says"}


OBSERVATION = [i for i in json.loads(OLDER.read_text(encoding="utf-8"))["incidents"] if i["kind"] == "grad_spike"]
BOTH = {"invariant": 1, "observation": 1}

# What every rank's evidence file holds, and the state and incidents the row has for one rank and for two.
FILES = [
    ("a whole healthy beside an invariant", {"run_state": {"state": "healthy", "reasons": []}}, ("unhealthy", BOTH)),
    ("a whole healthy beside its observation reason and an invariant",
     {"run_state": {"state": "healthy", "reasons": [reason("healthy", "observations")]}}, ("unhealthy", BOTH)),
    ("a whole healthy beside an observation alone",
     {"run_state": {"state": "healthy", "reasons": [reason("healthy", "observations")]}, "incidents": OBSERVATION},
     ("healthy", {"observation": 1})),
    ("a whole healthy with nothing listed", {"run_state": {"state": "healthy", "reasons": []}, "incidents": []},
     ("healthy", {})),
    ("a whole degraded", {"run_state": {"state": "degraded", "reasons": [reason("degraded", "not_checked")]},
                          "incidents": []}, ("degraded", {})),
    ("a whole unknown", {"run_state": {"state": "unknown", "reasons": [reason("unknown", "report_not_current")]},
                         "incidents": []}, ("unknown", {})),
    ("a whole unhealthy with nothing listed",
     {"run_state": {"state": "unhealthy", "reasons": [reason("unhealthy", "incidents")]}, "incidents": []},
     ("unhealthy", {})),
    ("reasons that are a number", {"run_state": {"state": "healthy", "reasons": 7}, "incidents": []}, ("unknown", {})),
    ("reasons that are a number beside an invariant", {"run_state": {"state": "healthy", "reasons": 7}},
     ("unhealthy", BOTH)),
    ("reasons that are text", {"run_state": {"state": "healthy", "reasons": "none"}, "incidents": []}, ("unknown", {})),
    ("a reason that is a number", {"run_state": {"state": "healthy", "reasons": [7]}, "incidents": []}, ("unknown", {})),
    ("no run_state", {"incidents": []}, ("unknown", {})),
    ("no run_state beside an invariant", {}, ("unhealthy", BOTH)),
    ("a stated unhealthy with no reasons", {"run_state": {"state": "unhealthy"}, "incidents": []}, ("unhealthy", {})),
]


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("changed,listed", [case[1:] for case in FILES], ids=[case[0] for case in FILES])
def test_a_run_of_one_rank_and_of_two_reads_its_evidence_files_run_state_alike(tmp_path, ranks, changed, listed):
    assert listed_state(tmp_path, ranks, **changed) == listed


HEALTHY, NUMBER = {"state": "healthy", "reasons": []}, {"state": "healthy", "reasons": 7}
NO_STEPS = [reason("unknown", "no_steps")]

# What every rank's evidence file holds, what is beside it (a stop notice, or records newer than the file), and the
# row's state, incidents and freshness reason for one rank and for two.
BESIDE = [
    ("a whole healthy beside an invariant, capture stopped", {"run_state": HEALTHY}, "stop", ("unhealthy", BOTH, None)),
    ("reasons that are a number beside an invariant, capture stopped", {"run_state": NUMBER}, "stop",
     ("unhealthy", BOTH, None)),
    ("reasons that are a number, capture stopped", {"run_state": NUMBER, "incidents": []}, "stop", ("unknown", {}, None)),
    ("a whole healthy with nothing listed, capture stopped", {"run_state": HEALTHY, "incidents": []}, "stop",
     ("unknown", {}, None)),
    ("a whole healthy beside an invariant, records newer", {"run_state": HEALTHY}, "newer",
     ("unhealthy", BOTH, "records_newer")),
    ("reasons that are a number beside an invariant, records newer", {"run_state": NUMBER}, "newer",
     ("unhealthy", BOTH, "records_newer")),
    ("reasons that are a number, records newer", {"run_state": NUMBER, "incidents": []}, "newer",
     ("unknown", {}, "records_newer")),
    ("a whole healthy with nothing listed, records newer", {"run_state": HEALTHY, "incidents": []}, "newer",
     ("healthy", {}, "records_newer")),
    ("a whole run_state that judged no step", {"run_state": {"state": "unknown", "reasons": NO_STEPS}}, None,
     ("unknown", None, "nothing_judged")),
    ("a run_state with no state that judged no step", {"run_state": {"reasons": NO_STEPS}}, None,
     ("unknown", None, "nothing_judged")),
]


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("changed,beside,listed", [case[1:] for case in BESIDE], ids=[case[0] for case in BESIDE])
def test_a_stop_notice_and_newer_records_are_still_told_beside_such_an_evidence_file(tmp_path, ranks, changed, beside,
                                                                                     listed):
    from tensorquill import sink

    for rank in range(ranks):
        capture = write(tmp_path / f"old.rank{rank}.jsonl", records("old", rank))
        if beside == "stop":
            assert sink.write_stop_notice(capture, run_id="old", rank=rank, attempt=1, reason="sink_error", step=119)
        put_evidence(capture, older_evidence("old", rank, **changed))
        if beside == "newer":
            os.utime(capture, (capture.stat().st_atime, capture.stat().st_mtime + 60))
    before = {path.name: path.read_bytes() for path in tmp_path.glob("*.evidence.json")}
    row = rows_of(tmp_path)["old"]
    assert (row["run_state"], row["incidents"], (row.get("freshness") or {}).get("why")) == listed
    assert row["end"].get("capture_stopped_ranks") == (list(range(ranks)) if beside == "stop" else None)
    assert row["last_step"] == 119
    assert {path.name: path.read_bytes() for path in tmp_path.glob("*.evidence.json")} == before


def test_two_ranks_of_evidence_written_here_are_still_listed_healthy(tmp_path):
    for rank in (0, 1):
        capture = write(tmp_path / f"two.rank{rank}.jsonl", records("two", rank))
        ev.write_evidence(ev.build_evidence(capture), capture.with_suffix(".evidence.json"))
    two = rows_of(tmp_path)["two"]
    assert (two["run_state"], two["incidents"], two["evidence"]["state"]) == ("healthy", {}, "current")
    assert "detail" not in two["evidence"]


def test_a_whole_healthy_beside_an_invariant_is_unhealthy_in_the_command_line_and_the_mcp_server(tmp_path):
    good_run(tmp_path)
    capture = write(tmp_path / "old.rank0.jsonl", records("old"))
    put_evidence(capture, older_evidence("old", run_state={"state": "healthy", "reasons": []}))
    printed = command("runs", str(tmp_path))
    assert printed.returncode == 0, printed.stderr
    line = next(line for line in printed.stdout.splitlines() if line.lstrip().startswith("old "))
    assert line.split()[:3] == ["old", "old", "unhealthy"] and "1 invariant, 1 observation" in line
    answer = {row["run_id"]: row for row in tool(Source(tmp_path / "good.rank0.jsonl"), "list_runs")["runs"]}
    assert (answer["old"]["run_state"], answer["old"]["incidents"]) == ("unhealthy", BOTH)
    assert answer["good"]["run_state"] == "healthy"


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


def manifest_of(run: str, **changed) -> dict:
    return {"schema_version": 1, "run_id": run, "project": "p", "name": run, "created_at": "2026-01-01T00:00:00Z",
            "tags": ["kept"], **changed}


def local_pair(folder: Path, changed: dict) -> Path:
    """Two runs of one project as local files: `good`, and `bad` whose manifest has `changed`."""
    for run in ("good", "bad"):
        write(folder / f"{run}.rank0.jsonl", records(run, steps=5))
        (folder / f"{run}.run.json").write_text(json.dumps(manifest_of(run, **(changed if run == "bad" else {}))),
                                                encoding="utf-8")
    return folder


def store_pair(folder: Path, changed: dict) -> Path:
    """The same two runs as run folders of a server's store."""
    for run in ("good", "bad"):
        (folder / "runs" / run / "rank=0").mkdir(parents=True)
        (folder / "runs" / run / "run.json").write_text(
            json.dumps(manifest_of(run, **(changed if run == "bad" else {}))), encoding="utf-8")
    return folder


WRONG_TYPES = [
    ("tags", 7, "tags", []),
    ("tags", 1.5, "tags", []),
    ("tags", True, "tags", []),
    ("tags", "abc", "tags", []),
    ("tags", {"a": 1}, "tags", []),
    ("tags", ["a", 1, None, ["x"], {"k": "v"}, "b"], "tags", ["a", "b"]),
    ("tags", None, "tags", []),
    ("group", ["a"], "group", None),
    ("group", 3, "group", None),
    ("group", "sweep-1", "group", "sweep-1"),
]


@pytest.mark.parametrize("pair", [local_pair, store_pair])
@pytest.mark.parametrize("field,value,cell,read", WRONG_TYPES, ids=lambda value: json.dumps(value))
def test_a_manifest_field_of_the_wrong_type_is_read_as_absent_and_every_run_is_listed(tmp_path, pair, field, value, cell, read):
    rows = rows_of(pair(tmp_path, {field: value}))
    assert sorted(rows) == ["bad", "good"]
    assert rows["bad"][cell] == read
    assert (rows["bad"]["has_manifest"], rows["bad"]["project"], rows["bad"]["name"]) == (True, "p", "bad")
    assert (rows["good"]["tags"], rows["good"]["started"]) == (["kept"], "2026-01-01T00:00:00Z")


@pytest.mark.parametrize("created_at", [1_700_000_000, 1.5, True, ["2026-01-01T00:00:00Z"], {"at": 1}, ""],
                         ids=lambda value: json.dumps(value))
def test_a_start_time_that_is_not_text_is_not_the_run_s_start_and_the_runs_are_still_ordered(tmp_path, created_at):
    local = rows_of(local_pair(tmp_path / "local", {"created_at": created_at}))
    assert sorted(local) == ["bad", "good"]
    assert local["bad"]["started"] == "1970-01-01T00:16:40Z"
    stored = rows_of(store_pair(tmp_path / "store", {"created_at": created_at}))
    assert sorted(stored) == ["bad", "good"]
    assert stored["bad"]["started"] is None
    assert [row["run_id"] for row in tensorquill.list_runs(tmp_path / "store")] == ["good", "bad"]


@pytest.mark.parametrize("text", ["not json", "[1, 2]", "7", ""])
def test_a_manifest_that_is_no_json_object_leaves_its_run_listed_without_one(tmp_path, text):
    local_pair(tmp_path, {})
    (tmp_path / "bad.run.json").write_text(text, encoding="utf-8")
    rows = rows_of(tmp_path)
    assert sorted(rows) == ["bad", "good"]
    assert (rows["bad"]["has_manifest"], rows["bad"]["project"]) == (False, "uncategorized")
    assert rows["good"]["has_manifest"] is True


@pytest.mark.parametrize("pair", [local_pair, store_pair])
@pytest.mark.parametrize("changed", [{"tags": 7}, {"created_at": 1_700_000_000}], ids=lambda value: json.dumps(value))
def test_the_command_line_and_the_mcp_server_list_every_run_beside_such_a_manifest(tmp_path, pair, changed):
    folder = pair(tmp_path, changed)
    printed = command("runs", str(folder))
    assert printed.returncode == 0, printed.stderr
    assert "Traceback" not in printed.stderr
    assert "project p (2 runs)" in printed.stdout
    as_json = command("runs", str(folder), "--json")
    assert as_json.returncode == 0, as_json.stderr
    assert sorted(row["run_id"] for row in json.loads(as_json.stdout)) == ["bad", "good"]
    started = tmp_path / "good.rank0.jsonl" if pair is local_pair else tmp_path / "runs" / "good"
    answer = tool(Source(started), "list_runs")
    assert sorted(row["run_id"] for row in answer["runs"]) == ["bad", "good"]
    assert answer["projects"] == {"p": 2}


def test_the_mcp_server_compares_a_run_whose_manifest_has_fields_of_the_wrong_type(tmp_path):
    local_pair(tmp_path, {"tags": 7, "created_at": 1_700_000_000, "group": ["a"]})
    answer = tool(Source(tmp_path / "good.rank0.jsonl"), "compare_runs", {"runs": ["good", "bad"]})
    assert [run["run_id"] for run in answer["runs"]] == ["good", "bad"]


def server_report(run: str) -> dict:
    """Rank 0's `incidents.json` as `read_server_report` accepts it, with no incident (as `test_mcp_server.report`)."""
    thresholds = {name.lower(): value for name, value in vars(ev).items()
                  if name.isupper() and isinstance(value, (int, float)) and not isinstance(value, bool)}
    thresholds["below_precision"] = ev.BELOW_PRECISION_SHOWN
    return {"schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": 0, "attempt": 1,
            "last_step": 59, "steps": 60, "rebuilds": 0, "checked": list(ev.SERVER_KINDS), "thresholds": thresholds,
            "moe_flagged": {"samples": 0, "last_step": None}, "incidents": [], "not_checked": []}


def store_run(folder: Path, run: str, name: str | None = None) -> Path:
    """A run folder as the server leaves it, written by hand: one rank with a current report, the status and the
    manifest."""
    parts = folder / "rank=0" / "attempt=1"
    parts.mkdir(parents=True)
    (parts / "part-0-59.parquet").write_bytes(b"")
    (folder / "rank=0" / "incidents.json").write_text(json.dumps(server_report(run)), encoding="utf-8")
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "summary": "finished", "world_size": 1,
        "ranks": [{"rank": 0, "state": "finished", "last_step": 59}]}), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps(manifest_of(run, name=name or run)), encoding="utf-8")
    return folder


@pytest.fixture
def linked_store(tmp_path) -> Path:
    """`store/runs` with the runs `a` and `b`, and `c`, a link to a run folder kept in another folder beside a run
    that is not the store's."""
    runs = tmp_path / "store" / "runs"
    for run in ("a", "b"):
        folder = store_run(runs / run, run)
        look = ev.read_server_report(folder / "rank=0")
        assert look["state"] == "current", f"update `server_report` in this file: read_server_report says {look['reason']}"
    store_run(tmp_path / "elsewhere" / "c", "c")
    store_run(tmp_path / "elsewhere" / "stray", "stray")
    os.symlink(tmp_path / "elsewhere" / "c", runs / "c")
    return runs


def test_the_mcp_server_started_on_a_linked_run_folder_lists_and_compares_the_runs_beside_the_link(linked_store):
    source = Source(linked_store / "c")
    assert source.runs_folder() == linked_store
    assert source.locate() == ("store", linked_store / "c", None)
    listed = tool(source, "list_runs")
    assert listed["folder"] == str(linked_store)
    assert [row["run_id"] for row in listed["runs"]] == ["a", "b", "c"]
    compared = tool(source, "compare_runs", {"runs": ["a", "c"]})
    assert [run["run_id"] for run in compared["runs"]] == ["a", "c"]
    assert tool(source, "list_incidents")["source"]["run_id"] == "c"


def test_a_rank_folder_under_a_linked_run_folder_is_that_run_s_and_its_runs_are_the_link_s(linked_store):
    source = Source(linked_store / "c" / "rank=0")
    assert source.locate() == ("store", linked_store / "c", 0)
    assert source.runs_folder() == linked_store
    assert [row["run_id"] for row in tool(source, "list_runs")["runs"]] == ["a", "b", "c"]


def test_a_rank_folder_that_is_a_link_is_read_by_the_name_it_has_in_its_run_folder(linked_store, tmp_path):
    moved = tmp_path / "elsewhere" / "blob17"
    (linked_store / "a" / "rank=0").rename(moved)
    os.symlink(moved, linked_store / "a" / "rank=0")
    source = Source(linked_store / "a" / "rank=0")
    assert source.locate() == ("store", linked_store / "a", 0)
    assert source.runs_folder() == linked_store
    assert [row["run_id"] for row in tool(source, "list_runs")["runs"]] == ["a", "b", "c"]


def test_a_link_to_a_rank_folder_under_another_name_is_still_read_as_that_rank(linked_store, tmp_path):
    os.symlink(linked_store / "a" / "rank=0", tmp_path / "shortcut")
    source = Source(tmp_path / "shortcut")
    assert source.locate() == ("store", (linked_store / "a").resolve(), 0)
    assert source.runs_folder() == linked_store.resolve()


@pytest.mark.parametrize("inside,given", [("b", "."), ("b/rank=0", "."), ("b/rank=0", ".."), ("b", "../b/rank=0")])
def test_a_run_folder_given_by_a_relative_path_is_read_as_before(linked_store, monkeypatch, inside, given):
    monkeypatch.chdir(linked_store / inside)
    source = Source(given)
    assert source.runs_folder().resolve() == linked_store.resolve()
    assert [row["run_id"] for row in tool(source, "list_runs")["runs"]] == ["a", "b", "c"]


def test_a_linked_run_folder_has_the_run_id_the_store_lists_it_under_when_it_is_opened_alone(tmp_path):
    runs = tmp_path / "store" / "runs"
    store_run(runs / "a", "a")
    store_run(tmp_path / "elsewhere" / "kept-as", "c", name="see")
    os.symlink(tmp_path / "elsewhere" / "kept-as", runs / "c")
    from_store = {row["run_id"]: row for row in tensorquill.list_runs(tmp_path / "store")}
    assert (from_store["c"]["name"], from_store["c"]["has_manifest"]) == ("see", True)
    alone = tensorquill.list_runs(runs / "c")
    assert [(row["run_id"], row["name"], row["has_manifest"]) for row in alone] == [("c", "see", True)]
    printed = command("runs", str(runs / "c"), "--json")
    assert printed.returncode == 0, printed.stderr
    assert [(row["run_id"], row["name"]) for row in json.loads(printed.stdout)] == [("c", "see")]
    assert [row["run_id"] for row in tool(Source(runs / "c"), "list_runs")["runs"]] == ["a", "c"]


EVIL = "evil\x1b[31mRED\x1b[0m\nproject fake (1 run)\r"
EVIL_SHOWN = "evil\\x1b[31mRED\\x1b[0m\\nproject fake (1 run)\\r"


def raw_controls(text: str) -> list[str]:
    """The characters of printed text a terminal would act on: every one that is not printable, but the line ends."""
    return sorted({character for character in text if character != "\n" and not character.isprintable()})


def evil_folder(folder: Path) -> Path:
    """`wire`, whose manifest names it with colour codes, a line break that starts a forged project heading and a
    carriage return, beside `twin`."""
    for run in ("wire", "twin"):
        write(folder / f"{run}.rank0.jsonl", records(run, steps=30))
    (folder / "wire.run.json").write_text(json.dumps(manifest_of("wire", name=EVIL)), encoding="utf-8")
    (folder / "twin.run.json").write_text(json.dumps(manifest_of("twin")), encoding="utf-8")
    return folder


def test_runs_prints_a_name_s_control_characters_as_escapes_and_no_forged_line(tmp_path):
    printed = command("runs", str(evil_folder(tmp_path)))
    assert printed.returncode == 0, printed.stderr
    assert raw_controls(printed.stdout) == []
    lines = printed.stdout.splitlines()
    assert [line for line in lines if line.startswith("project ")] == ["project p (2 runs)"]
    header, row = lines[1], next(line for line in lines if "wire" in line.split("  ")[-1] or EVIL_SHOWN in line)
    assert row.startswith("  " + EVIL_SHOWN)
    assert row.index("  wire  ") + 2 == header.index("run ID")


def test_the_json_listing_and_the_mcp_server_keep_the_name_as_it_is_written(tmp_path):
    evil_folder(tmp_path)
    as_json = command("runs", str(tmp_path), "--json")
    assert as_json.returncode == 0, as_json.stderr
    assert raw_controls(as_json.stdout) == []
    assert {row["run_id"]: row["name"] for row in json.loads(as_json.stdout)} == {"twin": "twin", "wire": EVIL}
    answer = tool(Source(tmp_path / "twin.rank0.jsonl"), "list_runs")
    assert {row["run_id"]: row["name"] for row in answer["runs"]} == {"twin": "twin", "wire": EVIL}
    assert {row["run_id"]: row["name"] for row in tensorquill.list_runs(tmp_path)} == {"twin": "twin", "wire": EVIL}


def poisoned(value):
    """`value` with every text in it ending in control characters: colour, a line break, a carriage return, a bell,
    a C1 control and a mark that turns the reading direction."""
    if isinstance(value, str):
        return value + "\x1b[31m\nproject fake (9 runs)\r\x07\x9b\u202e"
    if isinstance(value, dict):
        return {key: poisoned(item) for key, item in value.items()}
    if isinstance(value, list):
        return [poisoned(item) for item in value]
    return value


def test_every_text_of_a_row_is_printed_with_its_control_characters_escaped(tmp_path):
    good_run(tmp_path)
    for rank in (0, 1):
        write(tmp_path / f"two.rank{rank}.jsonl", records("two", rank))
    capture = write(tmp_path / "old.rank0.jsonl", records("old"))
    put_evidence(capture, older_evidence("old"))
    stale = good_run(tmp_path, "stale")
    write(stale, records("stale", steps=140))
    os.utime(stale, (stale.stat().st_atime, stale.stat().st_mtime + 60))
    store_run(tmp_path / "runs" / "kept", "kept")
    rows = tensorquill.list_runs(tmp_path)
    clean = tensorquill.runs.listing_text(rows, tmp_path)
    assert len({row["run_id"] for row in rows}) == 5 and raw_controls(clean) == []
    text = tensorquill.runs.listing_text([poisoned(row) for row in rows], tmp_path)
    assert raw_controls(text) == []
    assert len(text.split("\n")) == len(clean.split("\n"))
    assert not any(line.startswith("project fake") for line in text.splitlines())


def test_a_records_file_named_with_an_escape_character_is_listed_with_it_escaped(tmp_path):
    write(tmp_path / "es\x1bc.rank0.jsonl", records("es\x1bc", steps=5))
    assert [row["run_id"] for row in tensorquill.list_runs(tmp_path)] == ["es\x1bc"]
    printed = command("runs", str(tmp_path))
    assert printed.returncode == 0, printed.stderr
    assert raw_controls(printed.stdout) == []
    assert "es\\x1bc: no evidence file beside es\\x1bc.rank0.jsonl" in printed.stdout


def test_compare_prints_a_name_s_control_characters_as_escapes_and_keeps_the_name_in_what_it_writes(tmp_path):
    evil_folder(tmp_path)
    output = tmp_path / "out" / "compare.json"
    printed = command("compare", "wire", "twin", "--source", str(tmp_path), "-o", str(output))
    assert printed.returncode == 0, printed.stderr
    assert raw_controls(printed.stdout) == []
    lines = printed.stdout.splitlines()
    assert lines[1].startswith(f"  A  {EVIL_SHOWN} (run ID wire, project p)")
    assert lines[2].startswith("  B  twin (run ID twin, project p)")
    assert not any(line.startswith("project fake") for line in lines)
    written = json.loads(output.read_text(encoding="utf-8"))
    assert [run["name"] for run in written["runs"]] == [EVIL, "twin"]
    assert raw_controls(written["summary"]) == []


def test_the_mcp_server_s_comparison_keeps_the_name_and_its_summary_holds_no_control_character(tmp_path):
    evil_folder(tmp_path)
    answer = tool(Source(tmp_path / "twin.rank0.jsonl"), "compare_runs", {"runs": ["wire", "twin"]})
    assert [(run["run_id"], run["name"]) for run in answer["runs"]] == [("wire", EVIL), ("twin", "twin")]
    assert raw_controls(answer["summary"]) == []
    assert EVIL_SHOWN in answer["summary"]
