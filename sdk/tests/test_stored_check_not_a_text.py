"""A `not_checked` entry whose `check` is not a text, in a stored report or at the top level of a saved evidence file,
read through every reader that reads one: none raises, and the entry is read as one that names no check.

A judge writes every `not_checked` entry with a `check` that is a text. A damaged or hand-altered `incidents.json` or
evidence file may hold one whose `check` is a list, an object, a number or null. Every reader of a stored report or of a saved file's top-level entries reads such an entry as
one whose `check` is null, as it already read one whose `check` is null: it is kept, so the rank and the run read
`degraded` over it and never as fully checked, and no value of its `check` is printed. A sound entry beside it is
listed and counted as without it. Before Dec 27, 2026 a list or an object made the readers of the store raise
(`TypeError: unhashable type`), and the report of a saved evidence file with one at its top level raised too.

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
from tensorquill.evidence_status import read_server_report

PRIVATE = "/home/someone/private/run-c"
WORD = "zqplantedcheckword"
FOREIGN = (PRIVATE, WORD)
SOUND = {"check": "nvml", "reason": "the device's counters could not be read"}
CHECKS = {"a list": [PRIVATE, WORD], "an object": {"path": PRIVATE, "word": WORD}, "null": None, "a number": 7}


def _odd(shape: str) -> dict:
    return {"check": CHECKS[shape], "reason": "an entry of a hand-altered report"}


def _read(shape: str) -> dict:
    return {**_odd(shape), "check": None}


def _report(run: str, rank: int, not_checked: list) -> dict:
    return {"schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": rank, "attempt": 1,
            "last_step": 9, "steps": 10, "incidents": [], "checked": list(ev.SERVER_KINDS),
            "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 10), []),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN},
            **({"not_checked": not_checked} if not_checked else {})}


def _run(store: Path, run: str, not_checked: dict[int, list]) -> Path:
    """A finished run of two ranks whose reports hold `not_checked` by rank, each current through step 9."""
    folder = store / "runs" / run
    for rank in (0, 1):
        attempt = folder / f"rank={rank}" / "attempt=1"
        attempt.mkdir(parents=True)
        (attempt / "part-00000000-00000009.parquet").write_bytes(b"")
        (attempt.parent / "incidents.json").write_text(json.dumps(_report(run, rank, not_checked.get(rank, []))))
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [], "pauses": {},
        "recommended_silent_seconds": None, "incidents": [],
        "ranks": [{"rank": rank, "attempt": 1, "last_step": 9, "phase": "train", "state": "active", "severity": None,
                   "stream": "open"} for rank in (0, 1)]}))
    return folder


def _command(monkeypatch, capsys, *args: str) -> str:
    monkeypatch.setattr(sys, "argv", ["tensorquill", *map(str, args)])
    capsys.readouterr()
    ev.main()
    return capsys.readouterr().out


def _mcp(source: Path, tool: str, arguments: dict) -> dict:
    return mcp_server.call_tool(mcp_server.Source(source), 1, {"name": tool, "arguments": arguments})["result"]


def _without_foreign_values(said: list) -> None:
    text = json.dumps(said, default=str)
    assert not [value for value in FOREIGN if value in text], [value for value in FOREIGN if value in text]


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside a sound entry"])
@pytest.mark.parametrize("shape", CHECKS)
def test_every_reader_of_a_store_reads_a_check_that_is_not_a_text_as_none(tmp_path, monkeypatch, capsys, shape,
                                                                         beside):
    """Rank 1's report holds the entry, alone or after a sound one; rank 0's holds none."""
    store = tmp_path / "store"
    run = _run(store, "altered", {1: [SOUND, _odd(shape)] if beside else [_odd(shape)]})
    other = _run(store, "other", {})
    want = [SOUND, _read(shape)] if beside else [_read(shape)]
    said: list = []

    look = read_server_report(run / "rank=1")
    assert look["state"] == "current" and look["report"]["not_checked"] == want

    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, run, "--rank", "all", "-o", out)
    view = json.loads(out.read_text())
    said += [text, view]
    assert [e.get("not_checked") for e in view["ranks"]] == [None, want]
    assert view["run_state"]["state"] == "degraded"
    assert "Run state: degraded" in text
    assert (f"Not checked on rank 1 (nvml): {SOUND['reason']}" in text.splitlines()) is beside, text

    report = evidence_report._summary(view, generated_at_utc="2026-12-27T06:00:00Z")
    said.append(report)
    assert report["progress"]["run_state"]["state"] == "degraded"
    assert ({"check": "nvml", "source": "not_checked", "reason": SOUND["reason"], "detail": None}
            in report["coverage"]["degraded_required_checks"]) is beside
    assert evidence_report._main([str(out), "-o", str(tmp_path / "saved")]) == 0
    assert evidence_report._main([str(run), "-o", str(tmp_path / "folder")]) == 0
    said += [(tmp_path / f"{name}.report.md").read_text(encoding="utf-8") for name in ("saved", "folder")]

    lines: list[str] = []
    ev.watch(run, tmp_path / "watched.json", interval=0.0, polls=1, rank="all",
             on_update=lambda evidence, path: lines.append(ev.incident_summary(evidence) + "\n" + ev.run_state_line(evidence)))
    said.append(lines)
    assert "Run state: degraded" in lines[-1]
    rank_alone: list[dict] = []
    ev.watch(run / "rank=1", tmp_path / "rank1.json", interval=0.0, polls=1,
             on_update=lambda evidence, path: rank_alone.append(evidence))
    said.append(rank_alone)
    assert rank_alone[-1]["not_checked"] == want and rank_alone[-1]["run_state"]["state"] == "degraded"

    listed = _command(monkeypatch, capsys, "runs", store)
    rows = json.loads(_command(monkeypatch, capsys, "runs", store, "--json"))
    said += [listed, rows]
    assert {r["run_id"]: r["run_state"] for r in rows} == {"altered": "degraded", "other": "healthy"}

    for extra in ((), ("--rank", "1")):
        result = tmp_path / f"compare{len(extra)}.json"
        said.append(_command(monkeypatch, capsys, "compare", run, other, *extra, "-o", result))
        a = next(r for r in json.loads(result.read_text())["runs"] if r["label"] == "A")
        assert a["run_state"] == "degraded", a

    row = next(r for r in mcp_server.list_runs(mcp_server.Source(run), {})["runs"] if r["run_id"] == "altered")
    assert row["run_state"] == "degraded"
    for arguments in ({"runs": ["altered", "other"]}, {"runs": ["altered", "other"], "rank": 1}):
        reply = _mcp(run, "compare_runs", arguments)
        said.append(reply)
        assert json.loads(reply["content"][0]["text"])["runs"][0]["run_state"] == "degraded"
    for tool in ("get_all_ranks_status", "list_incidents"):
        reply = _mcp(run, tool, {})
        said.append(reply)
        answer = json.loads(reply["content"][0]["text"])
        assert answer["run_state"]["state"] == "degraded"
        assert ({**SOUND, "ranks": "1"} in answer["not_checked"]) is beside, answer
    summary = _mcp(run, "get_run_summary", {})
    said.append(summary)
    assert json.loads(summary["content"][0]["text"])["progress"]["run_state"]["state"] == "degraded"
    _without_foreign_values(said)


@pytest.mark.parametrize("shape", CHECKS)
def test_every_reader_of_a_saved_evidence_file_reads_a_top_level_check_that_is_not_a_text_as_none(
        tmp_path, monkeypatch, capsys, shape):
    """The all-ranks evidence of a run whose rank 1 holds a sound entry, saved with the entry at its top level beside
    a sound one, and read again by the report and the MCP tools."""
    run = _run(tmp_path / "store", "altered", {1: [SOUND]})
    out = tmp_path / "all.json"
    _command(monkeypatch, capsys, run, "--rank", "all", "-o", out)
    view = json.loads(out.read_text())
    view["not_checked"] = [*view.get("not_checked", ()), {"check": "status", "reason": "planted"}, _odd(shape)]
    out.write_text(json.dumps(view))
    said: list = []

    report = evidence_report._summary(json.loads(out.read_text()), generated_at_utc="2026-12-27T06:00:00Z")
    said.append(report)
    degraded = report["coverage"]["degraded_required_checks"]
    assert {"check": "status", "source": "not_checked", "reason": "planted", "detail": None} in degraded
    assert {"check": "nvml", "source": "not_checked", "reason": SOUND["reason"], "detail": None} in degraded
    assert {"check": None, "source": "not_checked", "reason": _odd(shape)["reason"], "detail": None} in degraded
    assert evidence_report._main([str(out), "-o", str(tmp_path / "saved")]) == 0
    said.append((tmp_path / "saved.report.md").read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "saved.report.json").read_text())["progress"]["run_state"]["state"] == "degraded"

    for tool in ("get_all_ranks_status", "list_incidents", "get_run_summary"):
        reply = _mcp(out, tool, {})
        said.append(reply)
        assert not reply.get("isError"), reply
        answer = json.loads(reply["content"][0]["text"])
        if tool != "get_run_summary":
            assert _read(shape) in answer["not_checked"], answer
    _without_foreign_values(said)


@pytest.mark.parametrize("shape", CHECKS)
def test_the_runs_listing_reads_a_check_that_is_not_a_text_in_an_evidence_file_beside_records_as_none(tmp_path,
                                                                                                      shape):
    """A local run of two ranks whose rank 1 evidence file, beside its records, holds the entry beside a sound one."""
    for rank in (0, 1):
        capture = tmp_path / f"two.rank{rank}.jsonl"
        capture.write_text("".join(json.dumps({"schema_version": 1, "run_id": "two", "rank": rank, "step": step,
                                                "ts": 1_000.0 + step, "grad_norm": 1.0, "grad_norms": {"w": 1.0},
                                                "lr": [0.1], "layers": {}}) + "\n" for step in range(120)))
        evidence = ev.build_evidence(capture)
        if rank == 1:
            evidence["not_checked"] = [*(evidence.get("not_checked") or []), SOUND, _odd(shape)]
        ev.write_evidence(evidence, capture.with_suffix(".evidence.json"))
    from tensorquill import runs as _runs

    rows = {row["run_id"]: row for row in _runs.list_runs(tmp_path)}
    assert rows["two"]["run_state"] == "degraded", rows["two"]
    _without_foreign_values([rows, _runs.listing_text(list(rows.values()), tmp_path, None)])


@pytest.mark.parametrize("shape", CHECKS)
def test_the_report_of_a_saved_file_reads_a_kind_s_check_that_is_not_a_text_as_the_kind_s_own(tmp_path, monkeypatch,
                                                                                               capsys, shape):
    """The all-ranks evidence of a sound run, saved with one kind marked unavailable by a `check` that is not a text:
    the report and `get_run_summary` list the kind once, under its own name, and neither raises."""
    run = _run(tmp_path / "store", "altered", {})
    out = tmp_path / "all.json"
    _command(monkeypatch, capsys, run, "--rank", "all", "-o", out)
    view = json.loads(out.read_text())
    view["kind_checks"]["moe_imbalance"] = {"value": "unavailable", "check": CHECKS[shape], "reason": "planted"}
    out.write_text(json.dumps(view))

    report = evidence_report._summary(json.loads(out.read_text()), generated_at_utc="2026-12-27T06:00:00Z")
    listed = [item for item in report["coverage"]["degraded_required_checks"] if item["check"] == "moe_imbalance"]
    assert listed == [{"check": "moe_imbalance", "source": "kind_checks", "reason": "planted", "detail": None}]
    assert evidence_report._main([str(out), "-o", str(tmp_path / "saved")]) == 0
    reply = _mcp(out, "get_run_summary", {})
    assert not reply.get("isError"), reply
    _without_foreign_values([report, (tmp_path / "saved.report.md").read_text(encoding="utf-8"), reply])
