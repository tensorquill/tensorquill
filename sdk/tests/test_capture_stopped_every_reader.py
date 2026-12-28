"""A rank whose capture stopped, read through every reader of a run: one fact, the same numbers everywhere.

The store: two ranks, rank 1's capture stopped at step 7 (its status entry holds `capture_stopped`, with its liveness
reading `capture_stopped`, `lost`, `unresponsive` or `reconnecting`); variant X has a NaN on rank 1 at step 5,
variant Y no incident. The fact is decided in one function (`evidence.capture_stopped_in`, Dec 4, 2026): the rank is
judged on the steps it stored and its incidents count, and from the stop on it is unknown: in the run state's
`ranks_unknown` and the view's `unknown_ranks`, never judged as current, never clean, and named with its stop
(`capture_stopped`, worded by `evidence.capture_stopped_words`). Every reader is held to it: the run's command line
(`--rank all`, its text and its evidence file), the watcher's line, `runs` (text and `--json`), `compare` (text and
JSON, the run as A and as B) and the MCP tools `list_runs`, `get_all_ranks_status` and `list_incidents`. A healthy run
of two ranks reads as it did. Before, `compare` called both ranks judged and `runs` said "0 of its ranks have no
current report (2 judged)" while the run state named rank 1 under `ranks_unknown`.

The reports and the status are written by hand and no part is read, so none needs `pyarrow` or the server binary.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import evidence_report, mcp_server

NAN = {"kind": "non_finite", "step": 5, "layers": ["a"], "grads": []}
STOPPED_WORDS = "rank 1's capture stopped while training went on (sink_error, after committing step 7)"
STATES = ("capture_stopped", "lost", "unresponsive", "reconnecting")


def _report(run: str, rank: int, last: int, incidents: list[dict]) -> dict:
    return {"schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": rank, "attempt": 1,
            "last_step": last, "steps": last + 1, "incidents": incidents, "checked": list(ev.SERVER_KINDS),
            "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, last + 1), []),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN}}


def _run(store: Path, run: str, variant: str, state: str = "capture_stopped", *, stopped_ranks=(1,), ranks=(0, 1),
         resumed: bool = False) -> Path:
    """`variant`: X (rank 1 stopped at step 7, a NaN on it at step 5), Y (stopped, no incident) or H (healthy).
    `stopped_ranks` are the ranks whose capture stopped (the NaN is on the highest), `ranks` the run's. `resumed`: the
    stopped ranks' status is of attempt 2, started again with nothing stored and its capture stopped before any step,
    while their report is still attempt 1's."""
    folder = store / "runs" / run
    entries = []
    for rank in ranks:
        stopped = rank in stopped_ranks and variant in ("X", "Y")
        last = 7 if stopped else 9
        attempt = folder / f"rank={rank}" / "attempt=1"
        attempt.mkdir(parents=True)
        (attempt / f"part-00000000-{last:08d}.parquet").write_bytes(b"")
        (attempt.parent / "incidents.json").write_text(json.dumps(
            _report(run, rank, last, [NAN] if stopped and variant == "X" and rank == max(stopped_ranks) else [])))
        entry = {"rank": rank, "attempt": 1, "last_step": last, "phase": "train", "state": "active", "severity": None,
                 "stream": "open"}
        if stopped:
            entry.update(state=state, capture_stopped={"reason": "sink_error", "seconds": 2, "step": 7})
            if resumed:
                entry.update(attempt=2, last_step=None, attempt_without_steps=True,
                             capture_stopped={"reason": "sink_error", "seconds": 2, "step": None})
        entries.append(entry)
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": len(ranks), "missing_ranks": [], "ranks": entries,
        "pauses": {}, "recommended_silent_seconds": None, "incidents": []}))
    return folder


def _command(monkeypatch, capsys, *args: str) -> str:
    """`python -m tensorquill ...` in this process: what it printed."""
    monkeypatch.setattr(sys, "argv", ["tensorquill", *args])
    capsys.readouterr()
    ev.main()
    return capsys.readouterr().out


def _expected(variant: str) -> dict:
    return {"state": "unhealthy" if variant == "X" else "unknown", "incidents": 1 if variant == "X" else 0}


def _counts(judged, unknown, clean=None) -> None:
    """Rank 0 judged and clean, rank 1 unknown: one of each, two in all."""
    assert (list(judged), list(unknown)) == ([0], [1]), (judged, unknown)
    if clean is not None:
        assert list(clean) == [0], clean


def _stop(said: dict) -> None:
    """The stop as every JSON reader carries it: rank 1, its reason and step 7."""
    assert {str(k): v for k, v in said.items()} == {"1": {"reason": "sink_error", "step": 7}}, said


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("variant", ["X", "Y"])
def test_every_reader_says_the_same_of_a_stopped_rank(tmp_path, monkeypatch, capsys, variant, state):
    store = tmp_path / "store"
    run = _run(store, "stopped", variant, state)
    healthy = _run(store, "healthy", "H")
    want = _expected(variant)

    # The run's command line: the all-ranks view, its text and its evidence file.
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    assert view["run_state"]["state"] == want["state"]
    codes = [r["code"] for r in view["run_state"]["reasons"]]
    assert ("incidents" in codes) is (variant == "X") and "ranks_unknown" in codes and "capture_stopped" in codes
    assert [r["ranks"] for r in view["run_state"]["reasons"] if r["code"] == "ranks_unknown"] == [[1]]
    _counts(view["judged_ranks"], view["unknown_ranks"], view["clean_ranks"])
    assert view["capture_stopped_ranks"] == [1] and view["rank_count"] == 2
    _stop(view["capture_stopped"])
    # The single-run report of that evidence file.
    report = evidence_report._summary(view, generated_at_utc="2026-12-23T19:15:00Z")
    _stop({s["rank"]: {"reason": s["reason"], "step": s["step"]} for s in report["progress"]["capture_stopped"]})
    assert (report["scope"]["ranks_stopped"], report["scope"]["ranks_covered"]) == ([1], [0, 1])
    assert [(g["kind"], g["ranks"]) for g in view["incident_groups"]] == ([("non_finite", [1])] if variant == "X" else [])
    assert "1 of 2 ranks are judged from tensorquill-server's current reports" in text and "1 is unknown" in text
    assert STOPPED_WORDS in text and "every rank's report" not in text and "is current" not in text, text
    assert ("NaN or Inf at step 5" in text) is (variant == "X")
    assert "kinds checked on the 1 judged rank of 2 (rank 1 unknown since its capture stopped, so not counted)" in text
    assert f"Run state: {want['state']}" in text

    # The watcher's line: what --watch prints at each write.
    lines: list[str] = []
    ev.watch(run, tmp_path / "watched.json", interval=0.0, polls=1, rank="all",
             on_update=lambda evidence, path: lines.append(ev.incident_summary(evidence) + "\n" + ev.run_state_line(evidence)))
    assert lines and lines[-1].split("\n")[0] == text.split("\n")[0], (lines, text)
    assert f"Run state: {want['state']}" in lines[-1]

    # `runs`, text and JSON.
    listed = _command(monkeypatch, capsys, "runs", str(store))
    row_line = next(line for line in listed.splitlines() if line.strip().startswith("stopped"))
    assert want["state"] in row_line.split(), row_line
    note = next(line for line in listed.splitlines() if line.startswith("stopped: 1 of its ranks"))
    assert note.startswith("stopped: 1 of its ranks have no current report (1 judged); " + STOPPED_WORDS), note
    rows = json.loads(_command(monkeypatch, capsys, "runs", str(store), "--json"))
    row = next(r for r in rows if r["run_id"] == "stopped")
    assert row["run_state"] == want["state"] and row["evidence"]["state"] == "ranks_unknown"
    assert (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)
    _stop(row["evidence"]["capture_stopped"])

    # `compare`, the stopped run as A and as B: text and JSON.
    for order, label in (((run, healthy), "A"), ((healthy, run), "B")):
        result = tmp_path / f"compare-{label}.json"
        said = _command(monkeypatch, capsys, "compare", str(order[0]), str(order[1]), "-o", str(result))
        line = next(entry for entry in said.splitlines() if entry.startswith(f"  {label}  stopped"))
        assert f": {want['state']}," in line and f"{want['incidents']} incident" in line, line
        assert f"1 of 2 ranks ({STOPPED_WORDS}" in line, line
        other = next(entry for entry in said.splitlines() if entry.startswith(f"  {'B' if label == 'A' else 'A'}  healthy"))
        assert ": healthy," in other and "all 2 ranks" in other, other
        assert "incidents on other ranks were not compared" not in said, said
        found = json.loads(result.read_text())
        mine = next(r for r in found["runs"] if r["label"] == label)
        assert mine["run_state"] == want["state"] and mine["incidents"] == want["incidents"]
        _counts(mine["read_from"]["judged_ranks"], mine["read_from"]["unknown_ranks"])
        _stop(mine["read_from"]["capture_stopped"])
        # Its current report stands: its parts are not judged again here.
        assert "judged_here" not in mine["read_from"]
        assert mine["read_from"]["unknown_why"] == {"1": f"capture_stopped: {STOPPED_WORDS}: nothing is judged there since"}

    # The MCP tools.
    runs_answer = mcp_server.list_runs(mcp_server.Source(run), {})  # the runs beside the run folder
    row = next(r for r in runs_answer["runs"] if r["run_id"] == "stopped")
    assert row["run_state"] == want["state"] and (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)
    _stop(row["evidence"]["capture_stopped"])
    status = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})
    incidents = mcp_server.list_incidents(mcp_server.Source(run), {})
    for answer in (status, incidents):
        assert answer["run_state"]["state"] == want["state"]
        counts = answer["ranks"]
        assert [counts[key]["count"] for key in ("judged", "unknown", "clean")] == [1, 1, 1], counts
        assert counts["judged"]["count"] + counts["unknown"]["count"] == counts["count"] == 2
        assert counts["capture_stopped"]["ranks"] == "1" and counts["capture_stopped"]["said"].startswith(STOPPED_WORDS)
    assert incidents["incident_count"] == want["incidents"]
    assert [item["rank"] for item in status["per_rank"] if item["judged"]] == [0]
    one = mcp_server.list_incidents(mcp_server.Source(run), {"rank": 1})
    assert one["rank"]["note"].startswith(STOPPED_WORDS) and one["incident_count"] == want["incidents"]
    summary = mcp_server.get_run_summary(mcp_server.Source(run), {})
    assert summary["progress"]["run_state"]["state"] == want["state"] and summary["incident_count"] == want["incidents"]
    assert STOPPED_WORDS in json.dumps(summary["progress"])


def test_a_healthy_run_of_two_ranks_reads_as_before(tmp_path, monkeypatch, capsys):
    store = tmp_path / "store"
    run = _run(store, "healthy", "H")
    other = _run(store, "other", "H")
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    assert text.startswith("No incidents detected on any of the 2 ranks: every rank's report from tensorquill-server is"
                           " current through step 9."), text
    assert "kinds checked on both ranks" in text, text
    assert (view["judged_ranks"], view["unknown_ranks"], view["clean_ranks"]) == ([0, 1], [], [0, 1])
    assert "capture_stopped_ranks" not in view and "capture_stopped" not in view and view["run_state"]["state"] == "healthy"
    listed = _command(monkeypatch, capsys, "runs", str(store))
    assert "no current report" not in listed and "capture stopped" not in listed
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(store), "--json")) if r["run_id"] == "healthy")
    assert row["run_state"] == "healthy" and row["evidence"]["state"] == "current" and "capture_stopped" not in row["evidence"]
    assert (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (2, 0)
    said = _command(monkeypatch, capsys, "compare", str(run), str(other), "-o", str(tmp_path / "compare.json"))
    assert "healthy, last step 9, 0 incidents; all 2 ranks from" in said, said
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]
    assert [counts[key]["count"] for key in ("judged", "unknown", "clean")] == [2, 0, 2] and "capture_stopped" not in counts


# --- Every rank stopped, one rank read, a resumed rank, and local files (the readers' other paths) ------------------


def _all_stopped_checks(text: str, view: dict, want: dict) -> None:
    assert view["run_state"]["state"] == want["state"] and view["last_step"]["max"] == 7, view["last_step"]
    assert view["judged_ranks"] == [] and view["judged_to_stop_ranks"] == view["unknown_ranks"]
    first = text.splitlines()[0]
    assert "stored steps through step 7 were judged" in first or "through step 7, " in first, first
    assert "kinds read from step records checked" in first, first
    assert "nothing judged" not in text and "kinds checked on the steps stored before the capture stopped" in text, text


@pytest.mark.parametrize("variant", ["X", "Y"])
@pytest.mark.parametrize("ranks", [(0, 1), (0,)], ids=["both ranks stopped", "a run of one rank"])
def test_when_every_rank_stopped_its_stored_steps_are_still_judged(tmp_path, monkeypatch, capsys, variant, ranks):
    """With no rank current, the run keeps its last step (7) and what was checked on the steps stored; before, `runs`
    showed `?` for both, the all-ranks line said nothing judged yet beside a listed NaN, and compare gave no last step."""
    store = tmp_path / "store"
    run = _run(store, "stopped", variant, stopped_ranks=ranks, ranks=ranks)
    healthy = _run(store, "healthy", "H")
    want = _expected(variant)
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    _all_stopped_checks(text, json.loads(out.read_text()), want)
    assert ("NaN or Inf at step 5" in text) is (variant == "X")
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(store), "--json")) if r["run_id"] == "stopped")
    assert row["last_step"] == 7 and row["kinds_checked"] is not None and row["run_state"] == want["state"], row
    assert row["incidents"] is not None and ("rank_incidents_not_known" not in row), row
    listed = _command(monkeypatch, capsys, "runs", str(store))
    line = next(entry for entry in listed.splitlines() if entry.strip().startswith("stopped"))
    assert " 7 " in line and " of 44 " in line, line  # its last step and kinds checked (the start time is not known)
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    line = next(entry for entry in said.splitlines() if entry.startswith("  A  stopped"))
    assert f": {want['state']}, last step 7, {want['incidents']} incident" in line, line
    assert "(sink_error, after committing step 7)" in line and "stopped while training went on" in line, line
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]
    assert (counts["judged"]["count"], counts["unknown"]["count"]) == (0, len(ranks)) and counts["capture_stopped"]


@pytest.mark.parametrize("variant", ["X", "Y"])
def test_compare_of_the_stopped_rank_alone_names_its_stop(tmp_path, monkeypatch, capsys, variant):
    """`compare --rank 1` on the stopped rank: its line names the stop with its step, and its JSON carries it."""
    store = tmp_path / "store"
    run = _run(store, "stopped", variant)
    healthy = _run(store, "healthy", "H")
    want = _expected(variant)
    result = tmp_path / "c.json"
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "--rank", "1", "-o", str(result))
    line = next(entry for entry in said.splitlines() if entry.startswith("  A  stopped"))
    assert f": {want['state']}," in line and f"{want['incidents']} incident" in line and f"({STOPPED_WORDS}" in line, line
    mine = json.loads(result.read_text())["runs"][0]
    assert mine["read_from"]["rank"] == 1 and mine["read_from"]["unknown_ranks"] == [1]
    _stop(mine["read_from"]["capture_stopped"])


def test_a_resumed_rank_whose_new_attempt_stopped_is_named_by_every_reader(tmp_path, monkeypatch, capsys):
    """The status (attempt 2, started again with nothing stored) records rank 1's stop while its report is still attempt
    1's: the rank is not judged (an earlier attempt's report), and every reader names the stop, not only "not judged"."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y", resumed=True)
    healthy = _run(store, "healthy", "H")
    words = "rank 1's capture stopped while training went on (sink_error, before committing any step)"
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    assert (view["judged_ranks"], view["unknown_ranks"], view["capture_stopped_ranks"]) == ([0], [1], [1])
    assert "judged_to_stop_ranks" not in view and words in text, text
    assert view["run_state"]["state"] == "unknown"
    listed = _command(monkeypatch, capsys, "runs", str(store))
    assert f"stopped: 1 of its ranks have no current report (1 judged); {words}" in listed, listed
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    line = next(entry for entry in said.splitlines() if entry.startswith("  A  stopped"))
    assert words in line, line
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]
    assert [counts[key]["count"] for key in ("judged", "unknown", "clean")] == [1, 1, 1]
    assert counts["capture_stopped"]["said"].startswith(words)


def _local_run(folder: Path, run: str, stopped: bool) -> None:
    """Two ranks of local files, each with its evidence file written as `python -m tensorquill <file>` writes it; with
    `stopped`, rank 1's capture stopped at step 7 (its stop notice beside the file, `sink.write_stop_notice`)."""
    from tensorquill import sink

    for rank in (0, 1):
        last = 7 if stopped and rank == 1 else 9
        path = folder / f"{run}.rank{rank}.jsonl"
        path.write_text("".join(json.dumps({"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": step,
                                            "ts": float(step), "grad_norm": 1.0 + (step % 3) / 100}) + "\n"
                                for step in range(last + 1)))
        if stopped and rank == 1:
            assert sink.write_stop_notice(path, run_id=run, rank=rank, attempt=1, reason="sink_error", step=7)
        ev.write_evidence(ev.build_evidence(str(path)), folder / f"{run}.rank{rank}.evidence.json")


def test_a_local_run_whose_rank_stopped_reads_the_same_in_every_reader(tmp_path, monkeypatch, capsys):
    """A run kept as local files: the stop notice beside rank 1's file is the same fact (`capture_stopped_in` reads the
    files' ends). compare called the run healthy with both ranks judged, while `runs` and the single-file reader called
    it unknown."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_run(folder, "locY", stopped=True)
    _local_run(folder, "locH", stopped=False)
    for order, label in ((("locY", "locH"), "A"), (("locH", "locY"), "B")):
        result = tmp_path / f"c-{label}.json"
        said = _command(monkeypatch, capsys, "compare", *order, "--source", str(folder), "-o", str(result))
        line = next(entry for entry in said.splitlines() if entry.startswith(f"  {label}  locY"))
        assert ": unknown," in line and "last step 9" in line and f"1 of 2 ranks ({STOPPED_WORDS}" in line, line
        other = next(entry for entry in said.splitlines() if entry.startswith(f"  {'B' if label == 'A' else 'A'}  locH"))
        assert ": healthy," in other and "all 2 ranks" in other, other
        mine = next(r for r in json.loads(result.read_text())["runs"] if r["label"] == label)
        assert mine["run_state"] == "unknown"
        _counts(mine["read_from"]["judged_ranks"], mine["read_from"]["unknown_ranks"])
        _stop(mine["read_from"]["capture_stopped"])
    listed = _command(monkeypatch, capsys, "runs", str(folder))
    assert f"locY: 1 of its ranks have no current report (1 judged); {STOPPED_WORDS}" in listed, listed
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "locY")
    assert row["run_state"] == "unknown" and (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)
    _stop(row["evidence"]["capture_stopped"])
    healthy_row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json"))
                       if r["run_id"] == "locH")
    assert healthy_row["run_state"] == "healthy" and "capture_stopped" not in healthy_row["evidence"]
    one = _command(monkeypatch, capsys, str(folder / "locY.rank1.jsonl"), "-o", str(tmp_path / "one.json"))
    assert "Run state: unknown (capture stopped on 1 rank while training went on (rank 1: sink_error" in one, one
    # The single-run report of rank 1's records file.
    report, _ = evidence_report._rank_file_report(folder / "locY.rank1.jsonl", generated_at_utc="2026-12-25T00:00:00Z")
    _stop({s["rank"]: {"reason": s["reason"], "step": s["step"]} for s in report["progress"]["capture_stopped"]})
    assert report["progress"]["run_state"]["state"] == "unknown" and report["scope"]["ranks_covered"] == [1]
    assert report["scope"]["single_rank_disclaimer"]
    # The single-run report of the run chosen from the folder, every rank read.
    from tensorquill import evidence_report_runs

    chosen, runs = evidence_report_runs._choose(folder, "locY")
    report, _ = evidence_report_runs._folder_report(folder, chosen, runs, generated_at_utc="2026-12-25T00:00:00Z")
    _stop({s["rank"]: {"reason": s["reason"], "step": s["step"]} for s in report["progress"]["capture_stopped"]})
    assert report["progress"]["run_state"]["state"] == "unknown" and report["scope"]["ranks_stopped"] == [1]
    assert [(s["rank"], s["state"]) for s in report["scope"]["rank_states"]] == [(0, "current"), (1, "capture_stopped")]
    answer = mcp_server.list_runs(mcp_server.Source(folder / "locY.rank0.jsonl"), {})
    row = next(r for r in answer["runs"] if r["run_id"] == "locY")
    assert row["run_state"] == "unknown" and (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)


# --- One rank of a local run, stop notices with bad fields, ranks with no evidence file, and what was judged -------


def _local_files(folder: Path, run: str, ranks, stopped_ranks, *, evidence: bool = True, notice=None) -> None:
    """Local files of `ranks`, each with steps 0-9, or 0-7 for a stopped rank, whose stop notice beside its file is
    `sink.write_stop_notice`'s, or `notice` written as is (a notice with bad fields); with `evidence`, each rank's
    evidence file as `python -m tensorquill <file>` writes it."""
    from tensorquill import sink

    for rank in ranks:
        stopped = rank in stopped_ranks
        last = 7 if stopped else 9
        path = folder / f"{run}.rank{rank}.jsonl"
        path.write_text("".join(json.dumps({"schema_version": 1, "run_id": run, "rank": rank, "attempt": 1, "step": step,
                                            "ts": float(step), "grad_norm": 1.0 + (step % 3) / 100}) + "\n"
                                for step in range(last + 1)))
        if stopped and notice is None:
            assert sink.write_stop_notice(path, run_id=run, rank=rank, attempt=1, reason="sink_error", step=7)
        elif stopped:
            sink.stop_notice_path(path).write_text(json.dumps({
                "marker": sink.STOP_MARKER, "version": 1, "run_id": run, "rank": rank, "attempt": 1,
                "records_bytes": path.stat().st_size, **notice}))
        if evidence:
            ev.write_evidence(ev.build_evidence(str(path)), folder / f"{run}.rank{rank}.evidence.json")


def test_one_rank_of_a_local_run_read_alone_reads_its_stop(tmp_path, monkeypatch, capsys):
    """`compare --rank 1` of a local run whose rank 1 stopped, and compare of a one-rank local run whose only rank
    stopped, read the rank's end as the single-file reader does: unknown, the stop named (before: healthy)."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "locY", (0, 1), (1,))
    _local_files(folder, "locH", (0, 1), ())
    _local_files(folder, "solo", (0,), (0,))
    _local_files(folder, "soloH", (0,), ())
    for args, run, rank in ((("locY", "locH", "--rank", "1"), "locY", 1), (("solo", "soloH"), "solo", 0)):
        result = tmp_path / f"c-{run}.json"
        said = _command(monkeypatch, capsys, "compare", *args, "--source", str(folder), "-o", str(result))
        line = next(entry for entry in said.splitlines() if entry.startswith(f"  A  {run}"))
        assert ": unknown, last step 7, 0 incidents" in line, line
        assert f"rank {rank}'s capture stopped while training went on (sink_error, after committing step 7)" in line, line
        mine = json.loads(result.read_text())["runs"][0]
        assert mine["run_state"] == "unknown" and mine["read_from"]["unknown_ranks"] == [rank]
        assert mine["read_from"]["capture_stopped"] == {str(rank): {"reason": "sink_error", "step": 7}}
        other = next(entry for entry in said.splitlines() if entry.startswith("  B  "))
        assert ": healthy," in other, other


BAD_NOTICES = {
    "a negative step": ({"reason": "sink_error", "step": -3}, "sink_error"),
    "a step that is text": ({"reason": "sink_error", "step": "7"}, "sink_error"),
    "a reason that is a number": ({"reason": 5, "step": "x"}, "unknown"),
    "an empty reason": ({"reason": "", "step": -1}, "unknown"),
    "no step key": ({"reason": "sink_error"}, "sink_error"),
}


@pytest.mark.parametrize("notice, reason", list(BAD_NOTICES.values()), ids=list(BAD_NOTICES))
def test_a_stop_notice_with_bad_fields_says_its_step_is_not_readable(tmp_path, monkeypatch, capsys, notice, reason):
    """A readable notice whose step is not one reads unknown and says the step is not readable from the notice, with
    the file's last stored step (before: "before committing any step" over a file holding steps 0 to 7)."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "bad", (0, 1), (1,), notice=notice)
    _local_files(folder, "locH", (0, 1), ())
    words = f"rank 1's capture stopped while training went on ({reason}, its step not readable from the stop notice;" \
            " the file's last stored step is 7)"
    one = _command(monkeypatch, capsys, str(folder / "bad.rank1.jsonl"), "-o", str(tmp_path / "one.json"))
    assert "Run state: unknown" in one and "before any step" not in one and "before committing" not in one, one
    for line in ("Run end:", "Run state:"):  # each line that words the stop
        said = next(entry for entry in one.splitlines() if entry.startswith(line))
        assert "its step not readable from the stop notice; the file's last stored step is 7" in said, said
    listed = _command(monkeypatch, capsys, "runs", str(folder))
    assert words in listed and "before committing any step" not in listed, listed
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "bad")
    assert row["evidence"]["capture_stopped"] == {"1": {"reason": reason, "step_not_read": True, "last_stored_step": 7}}
    said = _command(monkeypatch, capsys, "compare", "bad", "locH", "--source", str(folder), "-o", str(tmp_path / "c.json"))
    assert words in said and "before committing any step" not in said, said


def test_a_stop_reason_is_capped_where_it_is_printed_and_returned(tmp_path, monkeypatch, capsys):
    """The writer caps a reason at 40 characters, and so does the server; a notice holding 100,000 is read capped."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "long", (0, 1), (1,), notice={"reason": "r" * 100_000, "step": 7})
    _local_files(folder, "locH", (0, 1), ())
    capped = "r" * 40
    one = _command(monkeypatch, capsys, str(folder / "long.rank1.jsonl"), "-o", str(tmp_path / "one.json"))
    listed = _command(monkeypatch, capsys, "runs", str(folder))
    said = _command(monkeypatch, capsys, "compare", "long", "locH", "--source", str(folder), "-o", str(tmp_path / "c.json"))
    for text in (one, listed, said):
        assert capped in text and "r" * 41 not in text, len(text)
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "long")
    assert row["evidence"]["capture_stopped"]["1"]["reason"] == capped and row["end"]["capture_stopped"]["1"]["reason"] == capped
    assert json.loads((tmp_path / "c.json").read_text())["runs"][0]["read_from"]["capture_stopped"]["1"]["reason"] == capped
    # A status that holds a longer one (a server that did not cap it) is read capped too.
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y")
    status = json.loads((run / "watchdog.json").read_text())
    status["ranks"][1]["capture_stopped"]["reason"] = "r" * 100_000
    (run / "watchdog.json").write_text(json.dumps(status))
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    view = json.loads((tmp_path / "all.json").read_text())
    assert capped in text and "r" * 41 not in text and view["capture_stopped"]["1"]["reason"] == capped
    assert "r" * 41 not in json.dumps(view["run_state"])


def test_a_stopped_rank_with_no_evidence_file_is_named_from_its_notice(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "noev", (0, 1), (1,), evidence=False)
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "noev")
    _stop(row["evidence"]["capture_stopped"])
    answer = mcp_server.list_runs(mcp_server.Source(folder / "noev.rank0.jsonl"), {})
    _stop(next(r for r in answer["runs"] if r["run_id"] == "noev")["evidence"]["capture_stopped"])


def test_a_local_run_whose_every_rank_stopped_keeps_its_last_step_and_kinds(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "allstop", (0, 1), (0, 1))
    _local_files(folder, "locH", (0, 1), ())
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "allstop")
    assert row["last_step"] == 7 and row["kinds_checked"] is not None and row["incidents"] is not None, row
    assert row["run_state"] == "unknown" and (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (0, 2)
    said = _command(monkeypatch, capsys, "compare", "allstop", "locH", "--source", str(folder), "-o", str(tmp_path / "c.json"))
    line = next(entry for entry in said.splitlines() if entry.startswith("  A  allstop"))
    assert ": unknown, last step 7, 0 incidents; 0 of 2 ranks" in line and "were judged" in line, line
    mine = json.loads((tmp_path / "c.json").read_text())["runs"][0]
    assert mine["last_step"] == 7 and {n: (v["through_step"], v["incidents"]) for n, v in
                                       mine["read_from"]["judged_to_stop"].items()} == {"0": (7, 0), "1": (7, 0)}


@pytest.mark.parametrize("variant", ["X", "Y"])
def test_what_was_judged_of_a_stopped_rank_s_stored_steps_is_said(tmp_path, monkeypatch, capsys, variant):
    """A stopped rank's stored steps were judged: every reader says through which step and with how many incidents,
    where "nothing is said about incidents on them" said less than is true."""
    store = tmp_path / "store"
    run = _run(store, "stopped", variant)
    healthy = _run(store, "healthy", "H")
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    found = view["judged_to_stop"]["1"]
    kinds = len(ev.KIND_INPUTS)
    assert (found["through_step"], found["incidents"], found["kinds"]) == (7, 1 if variant == "X" else 0, kinds), found
    assert 0 < found["kinds_checked"] <= kinds, found  # the rank's own kinds checked, from its report
    judged = (f"rank 1's stored steps through step 7 were judged, {found['kinds_checked']} of the {kinds} kinds read from"
              f" step records checked: {'1 incident' if variant == 'X' else 'no incident'}")
    assert judged in text.splitlines()[0], text
    reason = next(r for r in view["run_state"]["reasons"] if r["code"] == "ranks_unknown")
    assert judged in reason["detail"] and "nothing is said about incidents on them" not in reason["detail"], reason
    assert judged in _command(monkeypatch, capsys, "runs", str(store))
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    assert judged in next(entry for entry in said.splitlines() if entry.startswith("  A  stopped")), said
    assert mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]["capture_stopped"]["judged"] == judged


def test_a_resumed_rank_says_nothing_of_steps_its_new_attempt_did_not_store(tmp_path, monkeypatch, capsys):
    """The resumed rank's report is its earlier attempt's, which is not counted: nothing says its stored steps were
    judged."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "X", resumed=True)
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    view = json.loads((tmp_path / "all.json").read_text())
    assert "judged_to_stop" not in view and "stored steps" not in text and "were judged:" not in text, text


# --- What was checked of a stopped rank, the compared rank, scalar rows, and an evidence file older than its stop ------


def _all_unavailable(run: Path, rank: int, kinds) -> None:
    """Rank `rank`'s report with `kinds` (of the kinds read from step records) unavailable."""
    path = run / f"rank={rank}" / "incidents.json"
    report = json.loads(path.read_text())
    report["kind_checks"] = ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 8), [
        {"check": "probe", "kinds": list(kinds), "reason": "the probe failed at every step"}])
    path.write_text(json.dumps(report))


@pytest.mark.parametrize("unavailable", ["every kind", "some kinds"])
def test_what_was_checked_of_a_stopped_rank_is_said_with_its_count(tmp_path, monkeypatch, capsys, unavailable):
    """With every kind on the stopped rank unavailable its words never say "no incident": "nothing could be checked";
    with some, the number checked."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y")
    healthy = _run(store, "healthy", "H")
    record_kinds = list(ev.KIND_INPUTS)
    _all_unavailable(run, 1, record_kinds if unavailable == "every kind" else record_kinds[:5])
    words = ("rank 1's stored steps through step 7: nothing could be checked" if unavailable == "every kind" else
             f"rank 1's stored steps through step 7 were judged, {len(record_kinds) - 5} of the {len(record_kinds)} kinds"
             " read from step records checked: no incident")
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    view = json.loads((tmp_path / "all.json").read_text())
    reason = next(r for r in view["run_state"]["reasons"] if r["code"] == "ranks_unknown")
    listed = _command(monkeypatch, capsys, "runs", str(store))
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]["capture_stopped"]["judged"]
    for found in (text.splitlines()[0], reason["detail"], listed, said, counts):
        assert words in found, found
        if unavailable == "every kind":
            assert "no incident" not in found.split("rank 1's stored steps")[1].split(";")[0], found


@pytest.mark.parametrize("where", ["local", "store"])
def test_the_compared_rank_is_never_listed_as_not_compared(tmp_path, monkeypatch, capsys, where):
    """`compare --rank 1` of a run whose rank 1 stopped with a NaN on it compares that rank's NaN, and lists only the
    other ranks as not compared; a run of one rank lists none of its own."""
    if where == "local":
        folder = tmp_path / "out"
        folder.mkdir()
        _local_files(folder, "nanstop", (0, 1), (1,))
        path = folder / "nanstop.rank1.jsonl"
        lines = path.read_text().splitlines()
        nan = json.loads(lines[5])
        nan["grad_norm"] = float("nan")
        lines[5] = json.dumps(nan)
        path.write_text("\n".join(lines) + "\n")
        from tensorquill import sink

        assert sink.write_stop_notice(path, run_id="nanstop", rank=1, attempt=1, reason="sink_error", step=7)
        _local_files(folder, "locH", (0, 1), ())
        _local_files(folder, "solo", (0,), (0,))
        _local_files(folder, "soloH", (0,), ())
        args = [("nanstop", "locH", "--rank", "1", "--source", str(folder)), ("solo", "soloH", "--source", str(folder))]
    else:
        store = tmp_path / "store"
        run = _run(store, "stopped", "X")
        healthy = _run(store, "healthy", "H")
        args = [(str(run), str(healthy), "--rank", "1")]
    for given in args:
        said = _command(monkeypatch, capsys, "compare", *given, "-o", str(tmp_path / "c.json"))
        if given[0] in ("nanstop", str(tmp_path / "store" / "runs" / "stopped")):
            assert "A only: non_finite" in said, said
            other = next(line for line in said.splitlines() if "incidents on other ranks were not compared" in line)
            assert "A ranks 0;" in other and "A ranks 0, 1" not in other, other
        else:
            assert "incidents on other ranks were not compared" not in said, said


def test_a_scalar_row_after_the_last_step_is_not_the_last_stored_step(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "bad", (0, 1), (1,), notice={"reason": "sink_error", "step": -3}, evidence=False)
    from tensorquill import sink

    path = folder / "bad.rank1.jsonl"
    with path.open("a") as file:
        file.write(json.dumps({"schema_version": 2, "record": "scalars", "run_id": "bad", "rank": 1, "attempt": 1,
                               "step": 5000, "seq": 0, "scalars": {"loss": 1.0}}) + "\n")
    notice = json.loads(sink.stop_notice_path(path).read_text())
    notice["records_bytes"] = path.stat().st_size
    sink.stop_notice_path(path).write_text(json.dumps(notice))
    assert sink.read_end_marker(path)["last_stored_step"] == 7


def test_the_mcp_status_caps_a_stop_reason_in_each_rank_s_entry(tmp_path):
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y")
    status = json.loads((run / "watchdog.json").read_text())
    status["ranks"][1]["capture_stopped"]["reason"] = "r" * 100_000
    (run / "watchdog.json").write_text(json.dumps(status))
    answer = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})
    assert [item["capture_stopped"]["reason"] for item in answer["per_rank"] if "capture_stopped" in item] == ["r" * 40]
    assert "r" * 41 not in json.dumps(answer)


@pytest.mark.parametrize("ranks", [(0, 1), (0,)], ids=["two ranks", "one rank"])
def test_an_evidence_file_older_than_its_rank_s_stop_notice_reads_the_stop(tmp_path, monkeypatch, capsys, ranks):
    """The evidence file was written before the stop notice: runs reads the file's end as it is now, as compare does."""
    from tensorquill import sink

    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "pre", ranks, ())
    _local_files(folder, "locH", ranks, ())
    last = max(ranks)
    assert sink.write_stop_notice(folder / f"pre.rank{last}.jsonl", run_id="pre", rank=last, attempt=1, reason="sink_error",
                                  step=9)
    row = next(r for r in json.loads(_command(monkeypatch, capsys, "runs", str(folder), "--json")) if r["run_id"] == "pre")
    assert row["run_state"] == "unknown", row
    said = _command(monkeypatch, capsys, "compare", "pre", "locH", "--source", str(folder), "-o", str(tmp_path / "c.json"))
    assert json.loads((tmp_path / "c.json").read_text())["runs"][0]["run_state"] == "unknown", said
    if len(ranks) > 1:
        assert (row["evidence"]["judged_ranks"], row["evidence"]["unknown_ranks"]) == (1, 1)


def test_every_rank_stopped_with_one_report_behind_says_each_rank_s_own_step(tmp_path, monkeypatch, capsys):
    """Rank 0's report covers steps through 5 of the 7 it stored: it is not judged up to its stop, and the line says
    through which step each rank judged up to its stop was judged, never 7 for rank 0."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y", stopped_ranks=(0, 1))
    path = run / "rank=0" / "incidents.json"
    report = json.loads(path.read_text())
    report.update(last_step=5, steps=6)
    path.write_text(json.dumps(report))
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    first = text.splitlines()[0]
    assert "rank 1's stored steps through step 7 were judged" in first and "nothing is said about incidents on rank 0" \
        in first and "the stored steps of ranks 0" not in first, first


# --- A notice with no step key, what was checked not stated, and a step row whose seq is null -------------------------


def _without_kind_checks(run: Path, rank: int) -> None:
    path = run / f"rank={rank}" / "incidents.json"
    report = json.loads(path.read_text())
    del report["kind_checks"]
    path.write_text(json.dumps(report))


@pytest.mark.parametrize("variant", ["X", "Y"])
def test_a_stopped_rank_whose_report_does_not_say_what_was_checked_never_reads_no_incident(tmp_path, monkeypatch, capsys,
                                                                                          variant):
    """Its report has no kind_checks: the words say the incidents found, if any, and that what was checked is not
    stated, never "no incident" (before: "what was checked not stated: no incident")."""
    store = tmp_path / "store"
    run = _run(store, "stopped", variant)
    healthy = _run(store, "healthy", "H")
    _without_kind_checks(run, 1)
    words = ("rank 1's stored steps through step 7 were judged, "
             + ("1 incident found, what was checked not stated" if variant == "X" else "what was checked not stated"))
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(tmp_path / "all.json"))
    listed = _command(monkeypatch, capsys, "runs", str(store))
    said = _command(monkeypatch, capsys, "compare", str(run), str(healthy), "-o", str(tmp_path / "c.json"))
    counts = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})["ranks"]["capture_stopped"]["judged"]
    for found in (text.splitlines()[0], listed, said, counts):
        assert words in found, found
        assert "no incident" not in found.split("rank 1's stored steps")[1].split(";")[0], found


def test_the_words_for_ranks_judged_to_their_stop_without_kinds_never_say_no_incident():
    """The same of several ranks, and of a rank whose count of incidents is not given."""
    words = ev.judged_to_stop_words({"1": {"through_step": 7, "incidents": 0}, "2": {"through_step": 5, "incidents": 2},
                                     "3": {"through_step": 4}})
    assert words == ("the stored steps of ranks 1 (through step 7, what was checked not stated); 2 (through step 5, "
                     "2 incidents found, what was checked not stated); 3 (through step 4, what was checked not stated) "
                     "were judged"), words


@pytest.mark.parametrize("extra", [{"seq": None}, {"seq": 5}, {"record": "scalars"}],
                         ids=["a null seq", "a seq of 5", "record scalars"])
def test_a_step_record_with_a_seq_or_record_key_is_the_last_stored_step(tmp_path, extra):
    """A record of schema version 1 carrying `"seq"` (null or a number) or `"record": "scalars"` is a step, as every
    reader takes it (`identity.is_scalar_record`: a scalar-only record is version 2): the stop notice's last stored step
    is its step, not the one before (before: any record with a `seq` key or `"record": "scalars"` was passed over)."""
    folder = tmp_path / "out"
    folder.mkdir()
    _local_files(folder, "bad", (0, 1), (1,), notice={"reason": "sink_error", "step": -3}, evidence=False)
    from tensorquill import sink

    path = folder / "bad.rank1.jsonl"
    with path.open("a") as file:
        file.write(json.dumps({"schema_version": 1, "run_id": "bad", "rank": 1, "attempt": 1, "step": 8, **extra,
                               "ts": 8.0, "grad_norm": 1.0}) + "\n")
    notice = json.loads(sink.stop_notice_path(path).read_text())
    notice["records_bytes"] = path.stat().st_size
    sink.stop_notice_path(path).write_text(json.dumps(notice))
    assert sink.read_end_marker(path)["last_stored_step"] == 8


def test_a_stop_notice_with_a_null_step_over_a_file_with_no_step_still_says_before_any_step(tmp_path):
    """The writer writes `"step": null` when no step was committed: that is still read as before any step."""
    from tensorquill import sink

    path = tmp_path / "early.rank0.jsonl"
    path.write_text("")
    assert sink.write_stop_notice(path, run_id="early", rank=0, attempt=1, reason="sink_error", step=None)
    end = sink.read_end_marker(path)
    assert end["step"] is None and "step_not_read" not in end, end
    assert ev.capture_stopped_words({0: ev.capture_stopped_in(None, None, {0: end})[0]}) == (
        "rank 0's capture stopped while training went on (sink_error, before committing any step): nothing is judged "
        "there since")


def _whole_block(status: dict) -> dict:
    """The judge's `replica.whole_norms` for this store's ranks: `w` sharded over ranks 0 and 1 (3 and 4, whole 5),
    rank 0 through step 9 and rank 1 through step 7, made with the stops the status gives."""
    label = {"v": 1, "launch": "e" * 32}
    held = {}
    for rank, last, local, value in ((0, 9, 8, 3.0), (1, 7, 4, 4.0)):
        held[rank] = ev.RankSlices(rank)
        held[rank].feed([{"run_id": "stopped", "rank": rank, "attempt": 1, "step": step, "grad_norms": {"w": value},
                          "grad_norm": value, **({"slices": {**label, "params": {"w": {"local": local, "whole": 12,
                                                                                         "ranks": [0, 1]}}}}
                                                 if step == 0 else {})} for step in range(last + 1)])
    return ev.newest_whole(held, stops=ev.stops_from_status(status), ended=ev.ended_from_status(status))


@pytest.mark.parametrize("state", STATES)
def test_every_reader_of_the_whole_norms_names_the_stopped_rank_and_shows_no_value_made_without_it(
        tmp_path, monkeypatch, capsys, state):
    """The whole values are the judge's (`replica.whole_norms` in the status) and the view opens no part: through rank 1's
    stop (after step 7) the newest step both ranks wrote is combined, and from step 8 on the value is not checked with
    rank 1 named and why, in the view's file, its printed lines and MCP's all-ranks status. No reader adds the entry
    to the run's not_checked: the run state reads as it does without the block."""
    store = tmp_path / "store"
    run = _run(store, "stopped", "Y", state)
    before = json.loads(json.dumps(ev.all_ranks_evidence(run)["run_state"]))
    status_path = run / "watchdog.json"
    status = json.loads(status_path.read_text())
    status["replica"] = {"v": 1, "tolerance": 1e-6, "steps": [], "replica_drift": [], "whole_norms": _whole_block(status)}
    status_path.write_text(json.dumps(status))

    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(run), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    block = view["whole_norms"]
    assert block["groups"][0]["step"] == 7 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 5.0
    gaps = [(e["why"], e["ranks"], e["from_step"]) for e in block["not_checked"]]
    assert gaps == [("capture_stopped", [1], 8)], block["not_checked"]
    assert "whole_norms" not in {item.get("check") for item in view.get("not_checked") or ()}
    assert view["run_state"]["state"] == before["state"]
    assert [r["code"] for r in view["run_state"]["reasons"]] == [r["code"] for r in before["reasons"]]
    assert "Whole norms (ranks 0, 1, slices combined): step 7, whole gradient norm 5" in text, text
    assert ("Whole norms not checked at step 9 (rank 1): rank 1's capture stopped before step 8, so from that step on"
            " the slices it holds are missing") in text, text
    answer = mcp_server.get_all_ranks_status(mcp_server.Source(run), {})
    assert answer["whole_norms"] == block


def test_the_all_ranks_view_of_a_records_folder_names_the_stopped_rank_as_every_reader_does(tmp_path, monkeypatch, capsys):
    """The all-ranks view of a folder of records files every rank writes to (each rank judged here from its records)
    reads rank 1's stop notice as the other readers do: rank 0 judged and clean, rank 1 unknown and named with its
    stop, in the view's file, its printed lines and MCP's all-ranks status; the whole values through step 7 are
    combined and from step 8 on are not checked, with rank 1 named."""
    from tensorquill import sink

    folder = tmp_path / "out"
    folder.mkdir()
    label = {"v": 1, "launch": "e" * 32}
    for rank, last, local, value in ((0, 9, 8, 3.0), (1, 7, 4, 4.0)):
        (folder / f"stopped.rank{rank}.jsonl").write_text("".join(json.dumps({
            "schema_version": 1, "run_id": "stopped", "rank": rank, "attempt": 1, "step": step, "ts": float(step),
            "grad_norms": {"w": value}, "grad_norm": value,
            **({"slices": {**label, "params": {"w": {"local": local, "whole": 12, "ranks": [0, 1]}}}} if step == 0 else {}),
        }) + "\n" for step in range(last + 1)))
    assert sink.write_stop_notice(folder / "stopped.rank1.jsonl", run_id="stopped", rank=1, attempt=1,
                                  reason="sink_error", step=7)
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, str(folder), "--rank", "all", "-o", str(out))
    view = json.loads(out.read_text())
    _counts(view["judged_ranks"], view["unknown_ranks"], view["clean_ranks"])
    _stop(view["capture_stopped"])
    assert view["run_state"]["state"] == "unknown" and STOPPED_WORDS in text, text
    block = view["whole_norms"]
    assert block["groups"][0]["step"] == 7 and block["groups"][0]["params"]["w"]["grad_norm"]["whole"] == 5.0
    assert [(e["why"], e["ranks"], e["from_step"]) for e in block["not_checked"]] == [("capture_stopped", [1], 8)]
    answer = mcp_server.get_all_ranks_status(mcp_server.Source(folder), {})
    assert answer["whole_norms"] == block and answer["run_state"]["state"] == "unknown"


def test_a_single_rank_cli_shows_the_stop_alongside_an_unhealthy_incident(tmp_path, monkeypatch, capsys):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tensorquill.flight import records_to_batch

    run = _run(tmp_path, "stopped", "X")
    rows = [{"schema_version": 1, "run_id": "stopped", "rank": 1, "attempt": 1, "step": i,
             "ts": float(i), "grad_norm": "nan" if i == 5 else 1.0} for i in range(8)]
    part = next((run / "rank=1/attempt=1").glob("*.parquet"))
    pq.write_table(pa.Table.from_batches([records_to_batch(rows)]), part)
    out = _command(monkeypatch, capsys, str(run), "--rank", "1", "-o", str(tmp_path / "rank.json"))
    assert "Run state: unhealthy" in out and "NaN or Inf at step 5" in out
    assert "capture stopped" in out and "rank 1: sink_error, after committing step 7" in out
    status = run / "watchdog.json"
    saved = json.loads(status.read_text())
    saved["ranks"][1]["capture_stopped"]["reason"] = "failure\n\x1b[31m\u202e"
    status.write_text(json.dumps(saved))
    out = _command(monkeypatch, capsys, str(run), "--rank", "1", "-o", str(tmp_path / "rank.json"))
    assert r"failure\n\x1b[31m\u202e" in out and "\x1b" not in out


def _rank_in_two_files(folder: Path, further: str, case: str) -> None:
    """Run `j` of two ranks: rank 0's first session wrote `j.rank0.jsonl` (steps 0..5), the job started again wrote
    its own `further` file (steps 6..8, a newer attempt); rank 1 wrote `j.rank1.jsonl` (steps 0..8). In `closed`, an
    end marker stands beside `j.rank0.jsonl` (the older file) and `j.rank1.jsonl`; in `stopped`, a stop notice
    (queue_full, after step 8) stands beside `further`, the file of rank 0's newest attempt."""
    from tensorquill import manifest, sink

    def rows(rank: int, attempt: int, steps) -> list[dict]:
        return [{"schema_version": 1, "run_id": "j", "rank": rank, "attempt": attempt, "step": s, "ts": 1.7e9 + s,
                 "microbatches": 1, "grad_norm": 1.0, "step_skipped": False} for s in steps]

    for name, records in (("j.rank0.jsonl", rows(0, 1_700_000_000_000, range(6))),
                          (further, rows(0, 1_800_000_000_000, range(6, 9))),
                          ("j.rank1.jsonl", rows(1, 1_700_000_000_000, range(9)))):
        writer = sink.JsonlSink(folder / name)
        writer.write(records)
        writer.close()
    if case == "closed":
        sink.write_end_marker(folder / "j.rank0.jsonl", run_id="j", rank=0, attempt=1_700_000_000_000, last_step=5)
        sink.write_end_marker(folder / "j.rank1.jsonl", run_id="j", rank=1, attempt=1_700_000_000_000, last_step=8)
    else:
        sink.write_stop_notice(folder / further, run_id="j", rank=0, attempt=1_800_000_000_000, reason="queue_full",
                               step=8)
    manifest.write_manifest(folder / "j.run.json", {"run_id": "j", "world_size": 2})


@pytest.mark.parametrize("further", ["again.jsonl", "later.jsonl"], ids=["sorts-before", "sorts-after"])
@pytest.mark.parametrize("case", ["closed", "stopped"])
def test_a_rank_in_two_files_reads_the_same_in_every_reader(tmp_path, monkeypatch, capsys, further, case):
    """A rank whose attempts lie in two files reads as the same attempts in one file: its stop and its ending are
    those of the file of its newest attempt, whichever name sorts first. In `closed`, the end marker of the older file
    says nothing of the rank's ending: no reader says the run closed. In `stopped`, every reader names rank 0's stop
    (queue_full, after step 8) and the run is unknown: the report of the folder, of rank 0 of the folder, the evidence
    of every rank and the report of that saved evidence, the JSON and the Markdown alike."""
    folder, out = tmp_path / "out", tmp_path / "reports"
    folder.mkdir()
    out.mkdir()
    _rank_in_two_files(folder, further, case)
    for name, args in (("folder", [str(folder)]), ("rank0", [str(folder), "--rank", "0"])):
        assert evidence_report._main([*args, "-o", str(out / name)]) == 0
    _command(monkeypatch, capsys, str(folder), "--rank", "all", "-o", str(out / "all.json"))
    assert evidence_report._main([str(out / "all.json"), "-o", str(out / "saved")]) == 0
    evidence = json.loads((out / "all.json").read_text())
    reports = {name: json.loads((out / f"{name}.report.json").read_text()) for name in ("folder", "rank0", "saved")}
    stops = {name: [(s["rank"], s["reason"], s["step"]) for s in r["progress"]["capture_stopped"]]
             for name, r in reports.items()}
    states = {name: r["progress"]["run_state"]["state"] for name, r in reports.items()}
    if case == "stopped":
        assert stops == {name: [(0, "queue_full", 8)] for name in reports}
        assert states == {name: "unknown" for name in reports} and evidence["run_state"]["state"] == "unknown"
        assert evidence["capture_stopped_ranks"] == [0]
        assert [(e["rank"], e["detection"]["state"]) for e in evidence["ranks"]] == [(0, "capture_stopped"),
                                                                                    (1, "current")]
        for name in reports:
            markdown = (out / f"{name}.report.md").read_text(encoding="utf-8")
            assert "- **Capture stopped:** rank `0` at " in markdown and "(`queue_full`)" in markdown
    else:
        assert stops == {name: [] for name in reports} and not evidence.get("capture_stopped_ranks")
        assert [r["snapshot"]["run_closed_at_snapshot"] for r in reports.values()] == [None, False, None]
        assert reports["rank0"]["progress"]["run_end"]["state"] == "not_closed"
        for name in reports:
            assert "Run closed cleanly at snapshot:** Yes" not in (out / f"{name}.report.md").read_text(encoding="utf-8")


def test_a_stop_notice_beside_an_older_file_of_a_rank_reads_as_it_does_in_one_file(tmp_path, monkeypatch, capsys):
    """The first session's capture stopped after step 5 (its stop notice), the job was started again and wrote on.
    Written to one file, the notice is one the file has grown past, and it is no notice: the rank is not stopped.
    Written to two files, the notice beside the older file says the same: the rank is not stopped, whichever name
    sorts first (`again.jsonl` before `o.rank0.jsonl`, `resumed.jsonl` after it), in the evidence of every rank and in
    the report of the folder."""
    from tensorquill import manifest, sink

    def rows(attempt: int, steps) -> list[dict]:
        return [{"schema_version": 1, "run_id": "o", "rank": 0, "attempt": attempt, "step": s, "ts": 1.7e9 + s,
                 "microbatches": 1, "grad_norm": 1.0, "step_skipped": False} for s in steps]

    said = {}
    for layout in ("one-file", "again.jsonl", "resumed.jsonl"):
        folder = tmp_path / layout / "out"
        folder.mkdir(parents=True)
        first = folder / "o.rank0.jsonl"
        for path, records in ((first, rows(1_700_000_000_000, range(6))),
                              (first if layout == "one-file" else folder / layout, rows(1_800_000_000_000, range(6, 9)))):
            writer = sink.JsonlSink(path)
            writer.write(records)
            writer.close()
            if records[0]["attempt"] == 1_700_000_000_000:
                assert sink.write_stop_notice(first, run_id="o", rank=0, attempt=1_700_000_000_000,
                                              reason="queue_full", step=5)
        manifest.write_manifest(folder / "o.run.json", {"run_id": "o", "world_size": 1})
        _command(monkeypatch, capsys, str(folder), "--rank", "all", "-o", str(tmp_path / layout / "all.json"))
        evidence = json.loads((tmp_path / layout / "all.json").read_text())
        assert evidence_report._main([str(folder), "-o", str(tmp_path / layout / "folder")]) == 0
        report = json.loads((tmp_path / layout / "folder.report.json").read_text())
        said[layout] = (evidence.get("capture_stopped_ranks") or [], evidence["run_state"]["state"],
                        report["progress"]["capture_stopped"], report["progress"]["run_state"]["state"])
    assert said["one-file"][0] == [] and said["one-file"][2] == []
    assert said["again.jsonl"] == said["resumed.jsonl"] == said["one-file"]


def _rank_in_several_files(folder: Path, further: str, case: str) -> None:
    """Run `j` of one rank, with a learning rate on every row: its first session wrote `j.rank0.jsonl` (steps 0..5),
    the job started again wrote `further` (steps 6..8, a newer attempt), and run `k` (one rank, closed) stands beside
    it. `newest`: a stop notice (queue_full, after step 8) beside `further`. `older`: the first session's stop notice
    (queue_full, after step 5) beside `j.rank0.jsonl`, and `further` closed. `empty`: `further` holds no record and a
    stop notice of a newer session that recorded none (queue_full, no step) stands beside it, `j.rank0.jsonl` closed.
    `empty-older`: the same with the notice of a session older than every recorded one."""
    from tensorquill import manifest, sink

    def rows(run: str, attempt: int, steps) -> list[dict]:
        return [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": attempt, "step": s, "ts": 1.7e9 + s,
                 "microbatches": 1, "grad_norm": 1.0, "step_skipped": False, "lr": [0.001]} for s in steps]

    def write(path: Path, records: list[dict]) -> None:
        writer = sink.JsonlSink(path)
        writer.write(records)
        writer.close()

    first, later = 1_700_000_000_000, 1_800_000_000_000
    write(folder / "j.rank0.jsonl", rows("j", first, range(6)))
    if case in ("empty", "empty-older"):
        (folder / further).write_bytes(b"")
        sink.write_end_marker(folder / "j.rank0.jsonl", run_id="j", rank=0, attempt=first, last_step=5)
        assert sink.write_stop_notice(folder / further, run_id="j", rank=0, reason="queue_full", step=None,
                                      attempt=later if case == "empty" else 1_650_000_000_000)
    else:
        write(folder / further, rows("j", later, range(6, 9)))
    if case == "newest":
        assert sink.write_stop_notice(folder / further, run_id="j", rank=0, attempt=later, reason="queue_full", step=8)
    if case == "older":
        assert sink.write_stop_notice(folder / "j.rank0.jsonl", run_id="j", rank=0, attempt=first, reason="queue_full",
                                      step=5)
        sink.write_end_marker(folder / further, run_id="j", rank=0, attempt=later, last_step=8)
    manifest.write_manifest(folder / "j.run.json", {"run_id": "j", "world_size": 1})
    write(folder / "k.rank0.jsonl", rows("k", 1_600_000_000_000, range(6)))
    sink.write_end_marker(folder / "k.rank0.jsonl", run_id="k", rank=0, attempt=1_600_000_000_000, last_step=5)
    manifest.write_manifest(folder / "k.run.json", {"run_id": "k", "world_size": 1})


@pytest.mark.parametrize("further", ["again.jsonl", "later.jsonl"], ids=["sorts-before", "sorts-after"])
@pytest.mark.parametrize("case", ["newest", "older", "empty", "empty-older"])
def test_every_reader_of_a_folder_reads_a_rank_in_several_files_alike(tmp_path, monkeypatch, capsys, further, case):
    """A rank whose sessions wrote several files reads alike in every reader of the folder, whichever name sorts
    first: the evidence command for that rank and for every rank, the report of the folder, of its `--rank 0` and of
    the saved evidence, compare, the watch of every rank and the MCP server's status of every rank. `newest`: every
    reader names the stop of the newest session and reads the run unknown. `older`: a later session of the rank
    recorded after the first session's stop, which no reader names, as when both sessions write one file. `empty`:
    the stop notice of a newer session that recorded nothing is placed by the run, rank and attempt it holds, and
    every reader names it, with the sentence that the file holds no record. `empty-older`: the notice of an older
    session beside a file with no record says nothing of the rank's ending. Each further file's name names no rank:
    a file named as a second process writes it is another writer (the collision rows below)."""
    from tensorquill import evidence_watch, mcp_protocol
    from tensorquill.mcp_source import Source

    folder, out = tmp_path / "out", tmp_path / "reports"
    folder.mkdir()
    out.mkdir()
    _rank_in_several_files(folder, further, case)
    said: dict[str, tuple] = {}
    _command(monkeypatch, capsys, str(folder), "--rank", "0", "-o", str(out / "rank0.json"))
    one = json.loads((out / "rank0.json").read_text())
    end = one.get("run_end") or {}
    said["evidence of rank 0"] = (one["run_state"]["state"], [(0, end.get("reason"), end.get("step"))]
                                  if end.get("state") == "capture_stopped" else [])
    _command(monkeypatch, capsys, str(folder), "--rank", "all", "-o", str(out / "all.json"))
    every = json.loads((out / "all.json").read_text())
    stops = every.get("capture_stopped") or {}
    said["evidence of every rank"] = (every["run_state"]["state"],
                                      [(int(n), s.get("reason"), s.get("step")) for n, s in stops.items()])
    for name, args in (("folder", [str(folder), "--run", "j"]), ("rank 0", [str(folder), "--run", "j", "--rank", "0"]),
                       ("saved", [str(out / "all.json")])):
        assert evidence_report._main([*args, "-o", str(out / name)]) == 0
        report = json.loads((out / f"{name}.report.json").read_text())
        said[f"report of {name}"] = (report["progress"]["run_state"]["state"],
                                     [(s["rank"], s["reason"], s["step"]) for s in report["progress"]["capture_stopped"]])
        markdown = (out / f"{name}.report.md").read_text(encoding="utf-8")
        assert ("- **Capture stopped:** rank `0`" in markdown) == bool(said[f"report of {name}"][1]), name
    _command(monkeypatch, capsys, "compare", "j", "k", "--source", str(folder), "-o", str(out / "compare.json"))
    compared = next(r for r in json.loads((out / "compare.json").read_text())["runs"] if r["run_id"] == "j")
    said["compare"] = (compared["run_state"], [(int(n), s.get("reason"), s.get("step")) for n, s in
                                               (compared["read_from"].get("capture_stopped") or {}).items()])
    evidence_watch.watch_all_ranks(folder, out / "watch.json", interval=0, polls=1)
    watched = json.loads((out / "watch.json").read_text())
    said["watch of every rank"] = (watched["run_state"]["state"], [(int(n), s.get("reason"), s.get("step")) for n, s in
                                                                   (watched.get("capture_stopped") or {}).items()])
    reply = mcp_protocol.call_tool(Source(folder), 1, {"name": "get_all_ranks_status", "arguments": {}})
    status = json.loads(reply["result"]["content"][0]["text"])
    said["MCP status of every rank"] = (status["run_state"]["state"], [
        (int(n), s.get("reason"), s.get("step"))
        for n, s in ((status["ranks"].get("capture_stopped") or {}).get("stops") or {}).items()])
    want = {"newest": ("unknown", [(0, "queue_full", 8)]), "older": ("healthy", []),
            "empty": ("unknown", [(0, "queue_full", None)]), "empty-older": ("healthy", [])}[case]
    assert said == {reader: want for reader in said}
    if case == "empty":
        assert "holds no record, so nothing that session recorded can be read" in json.dumps(one)


def test_a_newest_file_that_cannot_be_read_leaves_the_ending_of_a_rank_not_known(tmp_path, monkeypatch):
    """The report of one rank of a folder whose newest file cannot be read: the first session's end marker does not
    say the run closed ("Not known"), and the file is named as a source limitation, as in the report of the folder.
    The run may be missing records and its state is unknown."""
    import builtins
    import io

    folder, out = tmp_path / "out", tmp_path / "reports"
    folder.mkdir()
    out.mkdir()
    _rank_in_several_files(folder, "zz.jsonl", "older")
    (folder / "j.rank0.stop.json").unlink()
    from tensorquill import sink

    sink.write_end_marker(folder / "j.rank0.jsonl", run_id="j", rank=0, attempt=1_700_000_000_000, last_step=5)
    real = builtins.open

    def refuse(file, *args, **kwargs):
        if Path(str(file)).name == "zz.jsonl":
            raise PermissionError(13, "Permission denied", str(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(io, "open", refuse)
    assert evidence_report._main([str(folder), "--run", "j", "--rank", "0", "-o", str(out / "rank0")]) == 0
    report = json.loads((out / "rank0.report.json").read_text())
    assert report["snapshot"]["run_closed_at_snapshot"] is None
    assert [x for x in report["source_limitations"] if x["reason"] == "not_read"] == [
        {"section": "scope", "field": "rank_files", "reason": "not_read",
         "detail": "its file zz.jsonl could not be read just now (PermissionError: Permission denied), so the run its"
                   " records hold is not known and none of them is in this report"}]
    assert "Run closed cleanly at snapshot:** Not known" in (out / "rank0.report.md").read_text(encoding="utf-8")
    from tensorquill import compare

    assert evidence_report._main([str(folder), "--run", "j", "-o", str(out / "run")]) == 0
    whole = json.loads((out / "run.report.json").read_text())
    for value in (report, whole):
        assert value["snapshot"]["run_closed_at_snapshot"] is None
        assert value["progress"]["freshness"]["current"] is not True
        assert value["progress"]["freshness"]["unjudged_steps"] is None
        state = value["progress"]["run_state"]
        assert state["state"] == "unknown"
        assert {"state": "unknown", "code": "not_read",
                "detail": "A records file could not be read and its run is not known, so this run's records may be"
                          " incomplete."} in state["reasons"]
    assert compare.open_run("j", folder)["evidence"]["run_state"] == state
    assert compare.open_run(folder / "j.rank0.jsonl")["evidence"]["run_state"]["state"] == "healthy"


@pytest.mark.parametrize("further", ["j.rank0.4242.jsonl", "j.rank1.jsonl", "a.rank1.4242.jsonl"],
                         ids=["second-process", "other-rank-name", "other-run-pid"])
@pytest.mark.parametrize("case", ["newest", "older", "empty"])
def test_a_rank_written_by_another_writer_is_held_out_by_every_reader(tmp_path, monkeypatch, capsys, further, case):
    """A further file of the rank whose name names a rank (a second process's `j.rank0.4242.jsonl`, or a file named
    for another rank that holds rank 0's records, or none beside a stop notice that names rank 0) is another writer:
    the report of the folder holds rank 0 out as `rank_collision` and names no stop, and the readers of rank 0 alone
    refuse it (status 2, nothing written) with the reason that report gives for the rank. For a second process's
    file and for a file named for another rank, the other readers hold the rank out too, name no stop and never
    say the run closed, and compare refuses the run."""
    from tensorquill import evidence_watch, mcp_protocol
    from tensorquill.mcp_source import Source

    folder, out = tmp_path / "out", tmp_path / "reports"
    folder.mkdir()
    out.mkdir()
    _rank_in_several_files(folder, further, case)
    assert evidence_report._main([str(folder), "--run", "j", "-o", str(out / "folder")]) == 0
    report = json.loads((out / "folder.report.json").read_text())
    assert report["progress"]["capture_stopped"] == [] and "rank_collision" in json.dumps(report["scope"])
    refusal = next(state["reason"] for state in report["scope"]["rank_states"] if state["rank"] == 0)
    assert f"(j.rank0.jsonl, {further})" in refusal
    for args in ([str(folder), "--rank", "0", "-o", str(out / "rank0.json")],
                 [str(folder), "-o", str(out / "plain.json")]):
        with pytest.raises(SystemExit) as stopped:
            _command(monkeypatch, capsys, *args)
        assert stopped.value.code == 2
        said = capsys.readouterr().err
        assert refusal in said and "To read one process's records, give its file alone" in said, said
    assert not (out / "rank0.json").exists() and not (out / "plain.json").exists()
    with pytest.raises(SystemExit) as stopped:
        evidence_report._main([str(folder), "--run", "j", "--rank", "0", "-o", str(out / "r0")])
    assert stopped.value.code == 2 and refusal in capsys.readouterr().err
    assert not list(out.glob("r0*"))
    _command(monkeypatch, capsys, str(folder), "--rank", "all", "-o", str(out / "all.json"))
    every = json.loads((out / "all.json").read_text())
    assert [(e["rank"], e["detection"]["state"]) for e in every["ranks"]] == [(0, "rank_collision")]
    for name, args in (("folder", [str(folder), "--run", "j", "--overwrite"]), ("saved", [str(out / "all.json")])):
        assert evidence_report._main([*args, "-o", str(out / name)]) == 0
        report = json.loads((out / f"{name}.report.json").read_text())
        assert report["progress"]["capture_stopped"] == [] and report["snapshot"]["run_closed_at_snapshot"] is not True
        assert "rank_collision" in json.dumps(report["scope"]), name
        assert "Run closed cleanly at snapshot:** Yes" not in (out / f"{name}.report.md").read_text(encoding="utf-8")
    evidence_watch.watch_all_ranks(folder, out / "watch.json", interval=0, polls=1)
    watched = json.loads((out / "watch.json").read_text())
    reply = mcp_protocol.call_tool(Source(folder), 1, {"name": "get_all_ranks_status", "arguments": {}})
    status = json.loads(reply["result"]["content"][0]["text"])
    for view in (every, watched):
        assert not view.get("capture_stopped") and view["run_state"]["state"] == "unknown"
    assert not (status["ranks"].get("capture_stopped") or {}).get("stops") and status["run_state"]["state"] == "unknown"
    assert [item["state"] for item in status["reports"]] == ["rank_collision"]
    assert refusal in status["reports"][0]["reason"] and refusal in watched["ranks"][0]["detection"]["reason"]
    with pytest.raises(SystemExit) as stopped:
        _command(monkeypatch, capsys, "compare", "j", "k", "--source", str(folder))
    assert stopped.value.code


def test_a_further_file_that_cannot_be_read_ends_the_evidence_command_without_a_traceback(tmp_path, monkeypatch,
                                                                                          capsys):
    """A rank's own file closed and a further file written last that cannot be read (its mode taken away): the
    evidence command for one rank of the folder ends with status 2 and the sentence the other readers give for a
    file that could not be read just now, never a traceback."""
    import os

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("a run as root reads a file whatever its mode")
    from tensorquill import compare

    folder = tmp_path / "out"
    folder.mkdir()
    _rank_in_several_files(folder, "zz.jsonl", "older")
    unread = folder / "zz.jsonl"
    os.chmod(unread, 0)
    try:
        with pytest.raises(SystemExit) as stopped:
            _command(monkeypatch, capsys, str(folder), "--rank", "0", "-o", str(tmp_path / "rank0.json"))
        said = capsys.readouterr().err
    finally:
        os.chmod(unread, 0o600)
    assert stopped.value.code == 2 and "Traceback" not in said
    assert compare.not_read_just_now("zz.jsonl", PermissionError(13, "Permission denied", str(unread))) in said, said


@pytest.mark.parametrize("raw", ["\u202e", "\x1b", "\x07"], ids=["right-to-left-override", "escape", "bell"])
def test_the_refusal_of_a_file_that_cannot_be_read_prints_no_raw_character_of_its_name(tmp_path, monkeypatch, capsys,
                                                                                       raw):
    """The sentence the evidence command ends with for a records file that cannot be read names the file through
    the sanitizer: a right-to-left override, which a run ID may hold, and an ESC or a BEL in a file named by hand
    never reach the terminal, whether the file is given alone, by its folder or by its folder and its rank."""
    import os

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("a run as root reads a file whatever its mode")
    from tensorquill import sink

    folder = tmp_path / "out"
    folder.mkdir()
    run = f"a{raw}b"
    unread = folder / f"{run}.rank0.jsonl"
    writer = sink.JsonlSink(unread)
    writer.write([{"schema_version": 1, "run_id": run, "rank": 0, "attempt": 1, "step": s, "ts": 1.7e9 + s,
                   "microbatches": 1, "grad_norm": 1.0, "step_skipped": False} for s in range(3)])
    writer.close()
    os.chmod(unread, 0)
    try:
        for arguments in ([str(unread)], [str(folder)], [str(folder), "--rank", "0"]):
            with pytest.raises(SystemExit) as stopped:
                _command(monkeypatch, capsys, *arguments)
            printed = capsys.readouterr()
            assert stopped.value.code == 2 and "Traceback" not in printed.err, (arguments, printed.err)
            assert "could not be read just now" in printed.err, (arguments, printed.err)
            assert raw not in printed.err and raw not in printed.out, (arguments, printed.err)
    finally:
        os.chmod(unread, 0o600)


def test_the_line_that_names_the_run_and_its_files_holds_no_control_byte(tmp_path, monkeypatch, capsys):
    """The evidence command's line that names the run it reads and every file of the rank goes through the
    sanitizer: a run ID and a file name holding ESC, BEL, CR and LF are printed without those bytes."""
    from tensorquill import sink

    folder = tmp_path / "out"
    folder.mkdir()
    run = "r\x1b[31m\x07\r\nx"
    rows = [{"schema_version": 1, "run_id": run, "rank": 0, "attempt": a, "step": s, "ts": 1.7e9 + s, "microbatches": 1,
             "grad_norm": 1.0, "step_skipped": False} for a, steps in ((1, range(3)), (2, range(3, 5))) for s in steps]
    for name, part in (("a.jsonl", rows[:3]), ("b\x1b[2J\x07\r\n.jsonl", rows[3:])):
        writer = sink.JsonlSink(folder / name)
        writer.write(part)
        writer.close()
    printed = _command(monkeypatch, capsys, str(folder), "--rank", "0", "-o", str(tmp_path / "rank0.json"))
    line = next(text for text in printed.split("\n") if text.startswith("reading run "))
    assert not any(byte in line for byte in ("\x1b", "\x07", "\r")), repr(line)
    assert "b.jsonl" not in line and ".jsonl" in line


def test_an_unreadable_unnamed_file_never_supplies_a_run_or_rank_and_the_watch_recovers(tmp_path, monkeypatch):
    import io

    from tensorquill import compare, evidence_watch, mcp_protocol
    from tensorquill.mcp_source import Source

    folder = tmp_path / "records"
    folder.mkdir()
    _rank_in_several_files(folder, "zz.jsonl", "older")
    unread = folder / "zz.jsonl"
    real = io.open

    def refuse(file, *args, **kwargs):
        if Path(str(file)) == unread:
            raise PermissionError(13, "Permission denied", str(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", refuse)
    view = ev.all_ranks_evidence(folder)
    assert view["run_id"] == "j" and view["read_from"]["other_runs_here"] == ["k"]
    assert view["run_state"]["state"] == "unknown" and not view["ranks_by_state"].get("not_read")
    assert any(reason["code"] == "not_read" for reason in view["run_state"]["reasons"])
    answer = mcp_protocol.call_tool(Source(folder), 1, {"name": "get_all_ranks_status", "arguments": {}})
    status = json.loads(answer["result"]["content"][0]["text"])
    assert status["run_state"]["state"] == "unknown"
    seen = []
    monkeypatch.setattr(evidence_watch.time, "sleep", lambda _: monkeypatch.setattr(io, "open", real))
    ev.watch(folder, tmp_path / "watch.json", rank="all", interval=0, polls=3,
             on_update=lambda value, _: seen.append((value["run_id"], value["run_state"]["state"])))
    assert seen == [("j", "unknown"), ("j", "healthy")]
    assert compare.open_run("k", folder)["evidence"]["run_state"]["state"] == "healthy"


def test_colliding_rank_files_leave_an_unrelated_rank_and_run_readable(tmp_path):
    from tensorquill import compare, sink

    _rank_in_several_files(tmp_path, "j.rank1.jsonl", "older")
    wrong = tmp_path / "j.rank1.jsonl"
    wrong.with_suffix(".jsonl.gz").write_bytes(sink.gzip_member(wrong.read_bytes()))
    wrong.unlink()
    peer = tmp_path / "j.rank2.jsonl"
    peer.write_text(json.dumps({"schema_version": 1, "run_id": "j", "rank": 2, "step": 4, "attempt": 1}) + "\n")
    view = ev.all_ranks_evidence(tmp_path)
    assert view["ranks_by_state"] == {"rank_collision": [0], "current": [2]}
    assert "j.rank1.jsonl.gz" in view["ranks"][0]["detection"]["reason"]
    assert not view.get("capture_stopped")
    with pytest.raises(ValueError, match="rank 0's records are in two files"):
        compare.open_run("j", tmp_path, rank=0)
    assert compare.open_run("j", tmp_path, rank=2)["evidence"]["rank"] == 2
    assert compare.open_run("k", tmp_path)["evidence"]["run_state"]["state"] == "healthy"


def test_only_unreadable_bare_files_offer_no_run_or_rank(tmp_path, monkeypatch, capsys):
    from test_selected_run_report import _refuse_reading

    path = tmp_path / "whatever.jsonl"
    path.touch()
    _refuse_reading(monkeypatch, path.name)
    out = tmp_path / "view.json"
    with pytest.raises(SystemExit) as stopped:
        _command(monkeypatch, capsys, str(tmp_path), "--rank", "all", "-o", str(out))
    assert stopped.value.code == 2 and not out.exists()
    assert "holds no records file that can be read" in capsys.readouterr().err


def test_an_unreadable_file_named_for_another_run_does_not_hide_the_selected_runs_end(tmp_path, monkeypatch):
    from test_selected_run_report import _refuse_reading

    folder = tmp_path / "records"
    folder.mkdir()
    _rank_in_several_files(folder, "again.jsonl", "older")
    _refuse_reading(monkeypatch, "k.rank0.jsonl")
    for name, rank in (("run", []), ("rank", ["--rank", "0"])):
        assert evidence_report._main([str(folder), "--run", "j", *rank, "-o", str(tmp_path / name)]) == 0
        report = json.loads((tmp_path / f"{name}.report.json").read_text())
        assert report["progress"]["run_state"]["state"] == "healthy"
        assert report["progress"]["freshness"]["current"] is True
        assert not [x for x in report["source_limitations"] if x["reason"] == "not_read"]


def test_a_watch_sees_permissions_lost_and_restored_without_changed_records(tmp_path, monkeypatch):
    from tensorquill import evidence_watch

    folder = tmp_path / "records"
    folder.mkdir()
    _rank_in_several_files(folder, "zz.jsonl", "older")
    further = folder / "zz.jsonl"
    real = Path.open

    def guarded(path, *args, **kwargs):
        if path == further and not path.stat().st_mode & 0o400:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    changes = iter([0, 0o600])
    monkeypatch.setattr(Path, "open", guarded)
    monkeypatch.setattr(evidence_watch.time, "sleep", lambda _: further.chmod(next(changes)))
    seen = []
    try:
        ev.watch(folder, tmp_path / "watch.json", rank="all", interval=0, polls=3,
                 on_update=lambda view, _: seen.append(view["run_state"]["state"]))
    finally:
        further.chmod(0o600)
    assert seen == ["healthy", "unknown", "healthy"]


def test_an_unreadable_unnamed_file_cannot_clear_a_known_failure(tmp_path, monkeypatch):
    from test_selected_run_report import _refuse_reading
    from tensorquill import compare

    rank = tmp_path / "r.rank2.jsonl"
    rank.write_text(json.dumps({"schema_version": 1, "run_id": "r", "rank": 2, "step": 5, "attempt": 1,
                                "grad_norm": "nan"}) + "\n")
    (tmp_path / "again.jsonl").touch()
    _refuse_reading(monkeypatch, "again.jsonl")
    for view in (ev.all_ranks_evidence(tmp_path), compare.open_run("r", tmp_path)["evidence"]):
        assert view["run_state"]["state"] == "unhealthy"
        assert {i["code"] for i in view["run_state"]["reasons"]} >= {"incidents", "not_read"}


def test_an_absent_requested_rank_cannot_fall_back_to_a_colliding_rank(tmp_path):
    from tensorquill import compare

    _rank_in_several_files(tmp_path, "j.rank1.jsonl", "older")
    with pytest.raises(ValueError, match="rank 0's records are in two files"):
        compare.open_run("j", tmp_path, rank=1)


@pytest.mark.parametrize("alias", ["a", "s"])
def test_a_misnamed_colliding_writer_is_never_selected_as_its_own_run(tmp_path, alias, monkeypatch, capsys):
    from tensorquill import compare, list_runs
    from test_selected_run_report import _plant, _row, _write, FIRST

    _plant(tmp_path, "r", [0, 1], world=2)
    _plant(tmp_path, "other", [0], world=1, attempt=FIRST + 1)
    _write(tmp_path / f"{alias}.rank0.jsonl", [_row("r", 1, n, FIRST + 2) for n in range(3, 6)])
    view = ev.all_ranks_evidence(tmp_path)
    assert view["run_id"] == "r" and view["ranks_by_state"] == {"current": [0], "rank_collision": [1]}
    assert view["read_from"]["other_runs_here"] == ["other"]
    assert compare.open_run("r", tmp_path, rank=0)["evidence"]["rank"] == 0
    with pytest.raises(ValueError, match="rank 1's records are in two files"):
        compare.open_run("r", tmp_path)
    with pytest.raises(ValueError):
        compare.open_run(alias, tmp_path)
    rows = {row["run_id"]: row for row in list_runs(tmp_path)}
    assert set(rows) == {"r", "other"} and rows["r"]["evidence"]["state"] == "several_writers"
    assert "rank 1's records are in two files" in rows["r"]["evidence"]["detail"]
    out = tmp_path / "one.json"
    _command(monkeypatch, capsys, str(tmp_path), "--rank", "0", "-o", str(out))
    assert json.loads(out.read_text())["run_id"] == "r"
    with pytest.raises(SystemExit) as stopped:
        _command(monkeypatch, capsys, str(tmp_path), "--rank", "1", "-o", str(tmp_path / "other.json"))
    assert stopped.value.code == 2 and "rank 1's records are in two files" in capsys.readouterr().err


def test_a_bare_unreadable_name_is_not_a_run_in_a_folder_comparison_listing_or_rank_choice(tmp_path, monkeypatch,
                                                                                           capsys):
    from tensorquill import compare, list_runs
    from test_selected_run_report import _plant, _refuse_reading, _row, _write, FIRST

    _plant(tmp_path, "j", [0], world=1)
    _write(tmp_path / "zz.jsonl", [_row("j", 0, 4, FIRST + 1)])
    _refuse_reading(monkeypatch, "zz.jsonl")
    opened = compare.open_run(tmp_path)
    assert opened["run_id"] == "j" and opened["evidence"]["run_state"]["state"] == "unknown"
    row, = list_runs(tmp_path)
    assert row["run_id"] == "j" and row["run_state"] == "unknown" and row["ranks"] == [0]
    with pytest.raises(SystemExit) as stopped:
        _command(monkeypatch, capsys, str(tmp_path), "-o", str(tmp_path / "one.json"))
    said = capsys.readouterr()
    assert stopped.value.code == 2 and "zz.jsonl" in said.err and "reading run" not in said.out


def test_a_named_comparison_reads_only_a_bounded_identity_once_from_unrelated_files(tmp_path, monkeypatch):
    _named_comparison_reads(tmp_path, monkeypatch, compressed=False)


def test_a_named_comparison_stops_after_the_first_identity_in_concatenated_gzip(tmp_path, monkeypatch):
    _named_comparison_reads(tmp_path, monkeypatch, compressed=True)


def _named_comparison_reads(tmp_path, monkeypatch, compressed):
    import gzip

    from tensorquill import compare_runs
    from test_selected_run_report import _plant, _row

    for run_id in ("x", "y"):
        _plant(tmp_path, run_id, [0], world=1)
    big = tmp_path / "unrelated.rank0.jsonl"
    line = (json.dumps(_row("unrelated", 0, 1)) + "\n").encode()
    if compressed:
        big = big.with_suffix(".jsonl.gz")
        big.write_bytes(gzip.compress(line, mtime=0) * 1000)
    else:
        big.write_bytes(line * ((4 << 20) // len(line)))
    original = Path.open
    reads = []

    def measured(path, *args, **kwargs):
        file = original(path, *args, **kwargs)
        if path == big:
            for method in ("read", "readline"):
                reader = getattr(file, method)

                def counted(*given, read=reader, **options):
                    found = read(*given, **options)
                    reads.append(len(found))
                    return found
                setattr(file, method, counted)
        return file

    monkeypatch.setattr(Path, "open", measured)
    result = compare_runs("x", "y", source=tmp_path)
    assert [run["run_id"] for run in result["runs"]] == ["x", "y"]
    assert sum(reads) < min(1 << 20, big.stat().st_size) and len(reads) <= 1, (sum(reads), len(reads))


@pytest.mark.parametrize("prefix", [b'{"run_id":"fake",\n', b'\n', b'{"run_id":"fake","rank":0}\n'],
                         ids=["torn", "blank", "missing-step"])
def test_a_torn_first_line_cannot_hide_a_colliding_writer(tmp_path, prefix):
    from tensorquill import compare

    _rank_in_several_files(tmp_path, "j.rank1.jsonl", "older")
    alias = tmp_path / "j.rank1.jsonl"
    alias.write_bytes(prefix + alias.read_bytes())
    assert ev.all_ranks_evidence(tmp_path)["ranks_by_state"] == {"rank_collision": [0]}
    with pytest.raises(ValueError, match="rank 0's records are in two files"):
        compare.open_run("j", tmp_path)


def test_a_colliding_alias_does_not_take_a_real_runs_other_files(tmp_path):
    from tensorquill import compare, list_runs
    from test_selected_run_report import _plant, _row, _write, FIRST

    _plant(tmp_path, "a", [1], world=2)
    _plant(tmp_path, "r", [0, 1], world=2)
    _write(tmp_path / "a.rank0.jsonl", [_row("r", 1, 9, FIRST + 1)])
    listed = {row["run_id"]: row for row in list_runs(tmp_path)}
    assert set(listed) == {"a", "r"}
    assert compare.open_run("a", tmp_path, rank=1)["evidence"]["run_id"] == "a"
    only = compare.open_run("a", tmp_path, rank=0)
    assert (only["evidence"]["run_id"], only["evidence"]["rank"]) == ("a", 1)


def test_the_unowned_file_refusal_keeps_no_private_path_or_raw_control(tmp_path, monkeypatch, capsys):
    from test_selected_run_report import _plant, _refuse_reading

    _plant(tmp_path, "r", [0], world=1)
    name = "again\x07.jsonl"
    (tmp_path / name).touch()
    _refuse_reading(monkeypatch, name, "denied by /Users/someone/secret")
    with pytest.raises(SystemExit) as stopped:
        _command(monkeypatch, capsys, str(tmp_path), "-o", str(tmp_path / "out.json"))
    said = capsys.readouterr().err
    assert stopped.value.code == 2 and "again\\x07.jsonl" in said and "could not be read" in said
    assert "/Users/someone" not in said and "\x07" not in said and "denied by" not in said
    import os
    from tensorquill import compare

    assert f"(PermissionError: {os.strerror(13)})" in said
    for error in (PermissionError(13, "untrusted wording", name), OSError("untrusted wording")):
        refusal = compare.not_read_just_now(name, error)
        assert "untrusted wording" not in refusal and "\x07" not in refusal


@pytest.mark.parametrize("later, expected", [(1, "a"), (3, "r")])
def test_the_newest_run_is_chosen_after_its_files_are_identified(tmp_path, monkeypatch, capsys, later, expected):
    from test_selected_run_report import _plant, _row, _write, FIRST

    _plant(tmp_path, "a", [1], world=2, attempt=FIRST + 2)
    _plant(tmp_path, "r", [0, 1], world=2)
    _write(tmp_path / "a.rank0.jsonl", [_row("r", 1, 9, FIRST + later)])
    view = ev.all_ranks_evidence(tmp_path)
    assert view["run_id"] == expected
    assert view["read_from"]["other_runs_here"] == (["r"] if expected == "a" else ["a"])
    out = tmp_path / "one.json"
    _command(monkeypatch, capsys, str(tmp_path), "-o", str(out))
    assert json.loads(out.read_text())["run_id"] == expected


def test_an_unreadable_bare_file_cannot_supply_a_misnamed_files_run(tmp_path, monkeypatch):
    from tensorquill import compare, list_runs
    from test_selected_run_report import _refuse_reading, _row, _write

    (tmp_path / "x.jsonl").touch()
    _write(tmp_path / "x.rank0.jsonl", [_row("y", 0, 1)])
    _refuse_reading(monkeypatch, "x.jsonl")
    row, = list_runs(tmp_path)
    assert (row["run_id"], row["ranks"], row["run_state"]) == ("y", [0], "unknown")
    assert ev.all_ranks_evidence(tmp_path)["run_id"] == "y"
    assert compare.open_run("y", tmp_path)["run_id"] == "y"
    with pytest.raises(ValueError):
        compare.open_run("x", tmp_path)


@pytest.mark.parametrize("other", ["j.rank1.jsonl.gz", "j.rank1.4242.jsonl"])
def test_empty_gzip_members_and_pid_suffixes_cannot_hide_a_colliding_rank(tmp_path, other):
    from tensorquill import compare, sink
    from test_selected_run_report import _row, _write

    _write(tmp_path / "j.rank0.jsonl", [_row("j", 0, 0)])
    data = (json.dumps(_row("j", 0, 1)) + "\n").encode()
    (tmp_path / other).write_bytes(sink.gzip_member(b"\n") + sink.gzip_member(data) if other.endswith(".gz") else data)
    view = ev.all_ranks_evidence(tmp_path)
    assert view["ranks_by_state"] == {"rank_collision": [0]}
    assert other in view["ranks"][0]["detection"]["reason"]
    with pytest.raises(ValueError, match="rank 0's records are in two files"):
        compare.open_run("j", tmp_path, rank=0)


def test_a_string_path_outside_an_unreadable_folder_is_still_an_explicit_file(tmp_path, monkeypatch):
    from tensorquill import compare
    from test_selected_run_report import _refuse_reading, _row, _write

    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "unknown.jsonl").touch()
    _refuse_reading(monkeypatch, "unknown.jsonl")
    outside = _write(tmp_path / "j.rank0.jsonl", [_row("j", 0, 1)])
    for path in (outside, str(outside)):
        opened = compare.open_run(path, source=folder)
        assert opened["run_id"] == "j" and opened["evidence"]["run_state"]["state"] == "healthy"
    with pytest.raises(ValueError):
        compare.open_run(str(outside), source=folder, paths=False)


def test_an_unassigned_file_prevents_the_listing_from_claiming_a_clean_end(tmp_path, monkeypatch, capsys):
    from tensorquill import list_runs, sink
    from test_selected_run_report import _refuse_reading

    _rank_in_several_files(tmp_path, "zz.jsonl", "older")
    (tmp_path / "j.rank0.stop.json").unlink()
    sink.write_end_marker(tmp_path / "j.rank0.jsonl", run_id="j", rank=0, attempt=1_700_000_000_000, last_step=5)
    _refuse_reading(monkeypatch, "zz.jsonl")
    row = next(row for row in list_runs(tmp_path) if row["run_id"] == "j")
    assert row["run_state"] == "unknown" and (row.get("end") or {}).get("state") != "closed"
    table = _command(monkeypatch, capsys, "runs", str(tmp_path))
    assert "closed" not in next(line for line in table.splitlines() if "j" in line.split())


@pytest.mark.parametrize("failed", ["stopped", "raised"])
def test_an_unassigned_file_does_not_clear_a_known_failed_ending(tmp_path, monkeypatch, failed):
    from tensorquill import list_runs, sink
    from test_selected_run_report import _refuse_reading

    _rank_in_several_files(tmp_path, "zz.jsonl", "older")
    if failed == "raised":
        (tmp_path / "j.rank0.stop.json").unlink()
        sink.write_end_marker(tmp_path / "j.rank0.jsonl", run_id="j", rank=0, attempt=1_700_000_000_000,
                              last_step=5, exception=ValueError("failed"))
    _refuse_reading(monkeypatch, "zz.jsonl")
    row = next(row for row in list_runs(tmp_path) if row["run_id"] == "j")
    assert row["end"]["capture_stopped_ranks" if failed == "stopped" else "raised_ranks"] == [0]


def test_an_unrelated_collision_does_not_hide_another_runs_foreign_rank(tmp_path):
    from test_ranks_on_separate_nodes import _dated, _entry, _folder, two_ranks
    from test_selected_run_report import _row, _write

    records = _dated(two_ranks(steps=range(3)))
    _folder(tmp_path, {0: records[0]}, run="r")
    _write(tmp_path / "r.rank1.jsonl", [{**row, "run_id": "s"} for row in records[1]])
    for rank in (0, 1):
        _write(tmp_path / f"j.rank{rank}.jsonl", [_row("j", 0, 1, 1)])
    view = ev.all_ranks_evidence(tmp_path)
    assert view["run_id"] == "r" and view["judged_ranks"] == [0] and view["unknown_ranks"] == [1]
    assert _entry(view, 1)["detection"]["state"] == "other_run_id"
    assert {n["why"] for n in view["whole_norms"]["not_checked"] if n["ranks"] == [1]} == {"other_run_id"}


def test_an_unreadable_bare_name_cannot_displace_a_store_run(tmp_path, monkeypatch):
    from tensorquill import compare, list_runs
    from test_runs_compare import hand_store
    from test_selected_run_report import _refuse_reading

    hand_store(tmp_path, {"x": (None, [])})
    (tmp_path / "x.jsonl").touch()
    _refuse_reading(monkeypatch, "x.jsonl")
    row, = list_runs(tmp_path)
    assert (row["run_id"], row["source"], row["ranks"]) == ("x", "store", [0])
    assert compare.open_run("x", tmp_path, read_parts=False)["run_id"] == "x"


def test_colliding_local_files_and_a_store_copy_still_give_one_run(tmp_path):
    from tensorquill import compare, list_runs
    from test_runs_compare import hand_store
    from test_selected_run_report import _row, _write

    hand_store(tmp_path, {"x": (None, [])})
    for name in ("a", "b"):
        _write(tmp_path / f"{name}.rank0.jsonl", [_row("x", 0, 1)])
    row, = list_runs(tmp_path)
    assert (row["run_id"], row["source"], row["evidence"]["state"]) == ("x", "local", "several_writers")
    assert row["also_in_store"] == str(tmp_path / "runs" / "x")
    with pytest.raises(ValueError, match="rank 0's records are in two files"):
        compare.open_run(tmp_path)


def test_a_cut_member_before_a_complete_member_does_not_hide_a_writer(tmp_path):
    import gzip

    from tensorquill import compare, sink
    from test_selected_run_report import _row, _write

    _write(tmp_path / "j.rank0.jsonl", [_row("j", 0, 0)])
    first = sink.gzip_member((json.dumps(_row("j", 1, 0)) + "\n").encode())
    last = sink.gzip_member((json.dumps(_row("j", 0, 1)) + "\n").encode())
    blank = gzip.compress(b" " * 5000 + b"\n", compresslevel=0, mtime=0)
    (tmp_path / "j.rank1.jsonl.gz").write_bytes(blank + first[:-3] + last)
    with pytest.raises(ValueError, match="rank 0's records are in two files"):
        compare.open_run("j", tmp_path)


@pytest.mark.parametrize("names", ["abxy", "xyab", "abxyz", "yzxba"])
def test_the_file_named_for_a_collision_can_belong_to_another_run(tmp_path, monkeypatch, capsys, names):
    from tensorquill import compare, list_runs
    from test_selected_run_report import _row, _write, FIRST

    left, right, run, *others = names
    for name in (left, right):
        _write(tmp_path / f"{name}.rank0.jsonl", [_row(run, 0, 0)])
    named = run
    for rank, owner in enumerate(others, 1):
        _write(tmp_path / f"{named}.rank{rank - 1}.jsonl", [_row(owner, rank, 1, FIRST + rank)])
        named = owner

    reason = f"rank 0's records are in two files ({left}.rank0.jsonl, {right}.rank0.jsonl)"
    with pytest.raises(ValueError) as refused:
        compare.open_run(run, tmp_path)
    assert reason in str(refused.value)
    rows = {row["run_id"]: row for row in list_runs(tmp_path)}
    assert set(rows) == {run, *others}
    assert reason in rows[run]["evidence"]["detail"]
    for rank, owner in enumerate(others, 1):
        assert (rows[owner]["ranks"], rows[owner]["rank_count"]) == ([rank], 1)
        evidence = compare.open_run(owner, tmp_path, rank=rank)["evidence"]
        assert (evidence["run_id"], evidence["rank"]) == (owner, rank)
    view = ev.all_ranks_evidence(tmp_path)
    assert view["run_id"] == others[-1] and view["judged_ranks"] == [len(others)]
    one = tmp_path / "one.json"
    _command(monkeypatch, capsys, str(tmp_path), "-o", str(one))
    assert json.loads(one.read_text())["run_id"] == others[-1]


def test_a_collision_on_one_rank_keeps_an_independent_foreign_rank_unknown(tmp_path, monkeypatch):
    from test_selected_run_report import _refuse_reading, _row, _write

    _write(tmp_path / "x.rank0.jsonl", [_row("x", 0, 0)])
    _write(tmp_path / "x.rank1.jsonl", [_row("s", 1, 0)])
    for name in ("a", "b"):
        _write(tmp_path / f"{name}.rank2.jsonl", [_row("x", 2, 0)])
    view = ev.all_ranks_evidence(tmp_path)
    assert view["run_id"] == "x" and view["judged_ranks"] == [0]
    assert view["ranks_by_state"] == {"current": [0], "other_run_id": [1], "rank_collision": [2]}
    (tmp_path / "s.jsonl").touch()
    _refuse_reading(monkeypatch, "s.jsonl")
    assert ev.all_ranks_evidence(tmp_path)["ranks_by_state"] == view["ranks_by_state"]


def test_a_file_holding_the_run_named_by_a_colliding_writer_is_still_its_own_run(tmp_path):
    from tensorquill import compare, list_runs
    from test_selected_run_report import _row, _write, FIRST

    for name in ("a", "b"):
        _write(tmp_path / f"{name}.rank0.jsonl", [_row("x", 0, 0)])
    _write(tmp_path / "z.rank3.jsonl", [_row("a", 0, 3, FIRST + 1)])
    assert {row["run_id"] for row in list_runs(tmp_path)} == {"a", "x"}
    assert compare.open_run("a", tmp_path)["evidence"]["run_id"] == "a"
    assert ev.all_ranks_evidence(tmp_path)["run_id"] == "a"
    _write(tmp_path / "again.jsonl", [_row("a", 0, 4, FIRST + 1)])
    row = next(row for row in list_runs(tmp_path) if row["run_id"] == "a")
    assert row["ranks"] == [0] and row["last_step"] == 4


@pytest.mark.parametrize("pid, foreign, newest", [(111, 222, "y"), (222, 111, "x")])
def test_two_writers_of_a_rank_do_not_own_another_runs_pid_file(tmp_path, monkeypatch, capsys, pid, foreign, newest):
    from tensorquill import compare, evidence_watch, list_runs
    from test_selected_run_report import _row, _write, FIRST

    files = ["x.rank0.jsonl", f"x.rank0.{pid}.jsonl"]
    for name in files:
        _write(tmp_path / name, [_row("x", 0, 0, FIRST + (newest == "x"))])
    writers = [{"rank": 0, "files": files}]
    assert list_runs(tmp_path)[0]["evidence"]["writers"] == writers
    other = f"x.rank0.{foreign}.jsonl"
    _write(tmp_path / other, [_row("y", 1, 0, FIRST + (newest == "y"))])

    rows = {row["run_id"]: row for row in list_runs(tmp_path)}
    assert rows["x"]["evidence"]["writers"] == writers
    assert set(rows) == {"x", "y"} and rows["y"]["ranks"] == [1]
    with pytest.raises(ValueError) as refused:
        compare.open_run("x", tmp_path)
    assert all(name in str(refused.value) for name in files) and other not in str(refused.value)
    evidence = compare.open_run("y", tmp_path)["evidence"]
    assert (evidence["run_id"], evidence["rank"]) == ("y", 1) and not evidence.get("writers")

    out = tmp_path / "watch.json"
    evidence_watch.watch_all_ranks(tmp_path, out, interval=0, polls=1)
    expected = {"current": [1]} if newest == "y" else {"rank_collision": [0]}
    for view in (ev.all_ranks_evidence(tmp_path), json.loads(out.read_text())):
        assert view["run_id"] == newest and view["ranks_by_state"] == expected
        assert other not in view["ranks"][0]["detection"].get("reason", "")
    status = mcp_server.get_all_ranks_status(mcp_server.Source(tmp_path), {})
    assert [entry["state"] for entry in status["reports"]] == list(expected)
    if newest == "y":
        one = tmp_path / "one.json"
        _command(monkeypatch, capsys, str(tmp_path), "-o", str(one))
        selected = json.loads(one.read_text())
        assert (selected["run_id"], selected["rank"]) == ("y", 1) and not selected.get("writers")


@pytest.mark.parametrize("stopped", [False, True])
def test_reading_the_reassigned_pid_file_keeps_its_end_without_the_other_runs_writers(
        tmp_path, monkeypatch, capsys, stopped):
    from tensorquill import compare, evidence_watch, sink
    from test_selected_run_report import _row, _write, FIRST

    for name in ("x.rank0.jsonl", "x.rank0.111.jsonl"):
        _write(tmp_path / name, [_row("x", 0, 0)])
    path = _write(tmp_path / "x.rank0.222.jsonl", [_row("y", 1, 1, FIRST + 1)])
    if stopped:
        assert sink.write_stop_notice(path, run_id="y", rank=1, attempt=FIRST + 1, reason="queue_full", step=1)
    else:
        sink.write_end_marker(path, run_id="y", rank=1, attempt=FIRST + 1, last_step=1)
    direct = ev.build_evidence(path)
    assert len(direct["writers"]["files"]) == 3
    assert direct["run_end"]["state"] == ("capture_stopped" if stopped else "closed")

    watch = evidence_watch.watch
    monkeypatch.setattr(evidence_watch, "watch", lambda *a, **kw: watch(*a, **kw, polls=1))
    for name, extra in (("once", []), ("watch", ["--watch"])):
        out = tmp_path / f"{name}.json"
        _command(monkeypatch, capsys, str(tmp_path), "--rank", "1", *extra, "-o", str(out))
        actual = json.loads(out.read_text())
        assert (actual["run_id"], actual["rank"]) == ("y", 1)
        assert actual["run_end"] == direct["run_end"] and not actual.get("writers")
    compared = compare.open_run("y", tmp_path, rank=1)["evidence"]
    assert compared["run_end"] == direct["run_end"] and not compared.get("writers")
    assert evidence_report._main([str(tmp_path), "--run", "y", "--rank", "1", "-o", str(tmp_path / "rank")]) == 0
    report = json.loads((tmp_path / "rank.report.json").read_text())
    assert "several_writers" not in json.dumps(report["progress"]["run_state"])
    assert bool(report["progress"]["capture_stopped"]) == stopped


def test_a_pid_file_replaced_after_selection_keeps_the_new_writers_warning(tmp_path, monkeypatch, capsys):
    from test_selected_run_report import _row, _write, FIRST

    for name in ("x.rank0.jsonl", "x.rank0.111.jsonl"):
        _write(tmp_path / name, [_row("x", 0, 0)])
    path = _write(tmp_path / "x.rank0.222.jsonl", [_row("y", 1, 1, FIRST + 1)])
    read = ev.read_end_marker

    def replace_before_reading(file):
        if file == path:
            path.write_text(json.dumps(_row("x", 0, 1, FIRST + 2)) + "\n")
        return read(file)

    monkeypatch.setattr(ev, "read_end_marker", replace_before_reading)
    out = tmp_path / "one.json"
    _command(monkeypatch, capsys, str(tmp_path), "-o", str(out))
    changed = json.loads(out.read_text())
    assert (changed["run_id"], changed["rank"]) == ("x", 0)
    assert changed["run_state"]["state"] == "unknown" and len(changed["writers"]["files"]) == 3
