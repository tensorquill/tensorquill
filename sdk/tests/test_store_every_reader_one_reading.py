"""Every reader of a run in a server's store says of each rank, and of the run, what `tensorquill report` of that
store says: on a store whose ranks are current, on one whose current ranks' reports were judged under different
thresholds, and on one whose rank's `attempts.json` cannot be read. A rank whose judgment is not current is named
with its state and reason, none of its incidents is the run's, and no kind it would have checked reads checked and
absent."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tensorquill import compare as cmp
from tensorquill import evidence as ev
from tensorquill import evidence_report_store as store_report
from tensorquill import mcp_server, runs

from test_stored_judgment_report import make_case

CLOCK = "2026-12-25T00:00:00Z"
CASES = ("current", "thresholds_changed", "unreadable_order")


@pytest.fixture
def no_pyarrow(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)


def said_by_report(folder: Path) -> dict:
    """Each rank's state, whether it is current and why, and the run's incidents, as the report gives them."""
    document = store_report._store_document(folder, generated_at_utc=CLOCK)[0]
    return {"ranks": {r["rank"]: r["report_state"] for r in document["progress"]["ranks"]},
            "not_current": sorted(r["rank"] for r in document["progress"]["ranks"] if not r["current"]),
            "incidents": sorted(f"{i['kind']}@{i.get('step')}" for i in document["incidents"])}


def said_by_view(view: dict) -> dict:
    return {"ranks": {e["rank"]: e["detection"]["state"] for e in view["ranks"]},
            "not_current": sorted(view.get("unknown_ranks") or ()),
            "incidents": sorted(f"{g['kind']}@{g.get('step')}" for g in view.get("incident_groups") or ())}


def cli_all_ranks(folder: Path, out: Path, monkeypatch) -> dict:
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(folder), "--rank", "all", "-o", str(out)])
    ev.main()
    return json.loads(out.read_text(encoding="utf-8"))


def call(source, tool, **arguments):
    reply = mcp_server.call_tool(source, 1, {"name": tool, "arguments": arguments})["result"]
    text = reply["content"][0]["text"]
    return reply["isError"], (text if reply["isError"] else json.loads(text))


def stores(tmp_path: Path, case: str) -> tuple[Path, Path]:
    """The case's run and a current run beside it in the same store."""
    return make_case(tmp_path, case), make_case(tmp_path, "current") if case != "current" else None


@pytest.mark.parametrize("case", CASES)
def test_the_all_ranks_view_the_command_and_the_watch_say_what_the_report_says(tmp_path, monkeypatch, no_pyarrow,
                                                                                 case):
    folder, _ = stores(tmp_path, case)
    wanted = said_by_report(folder)
    watched = tmp_path / "watch.json"
    ev.watch(folder, watched, rank="all", polls=1)
    views = {"all_ranks_evidence": ev.all_ranks_evidence(folder),
             "--rank all": cli_all_ranks(folder, tmp_path / "cli.json", monkeypatch),
             "watch": json.loads(watched.read_text(encoding="utf-8"))}
    wrong = {}
    for name, view in views.items():
        reasons = {e["rank"]: e["detection"].get("reason") for e in view["ranks"]}
        if said_by_view(view) != wanted or wanted["not_current"] and (
                view["run_state"]["state"] != "unknown" or not all(reasons[n] for n in wanted["not_current"])):
            wrong[name] = (said_by_view(view), view["run_state"]["state"])
    assert not wrong, wanted


@pytest.mark.parametrize("case", CASES)
def test_the_rows_of_runs_and_of_list_runs_say_what_the_report_says(tmp_path, no_pyarrow, case):
    folder, _ = stores(tmp_path, case)
    wanted = said_by_report(folder)
    [row] = [r for r in runs.list_runs(folder.parent.parent) if r.get("run_id") == folder.name]
    _, listed = call(mcp_server.Source(folder), "list_runs")
    [mcp_row] = [r for r in listed["runs"] if r.get("run_id") == folder.name]
    wrong = {}
    for name, shown in (("runs", row), ("list_runs", mcp_row)):
        if shown["evidence"]["unknown_ranks"] != len(wanted["not_current"]) or shown["evidence"]["state"] != (
                "ranks_unknown" if wanted["not_current"] else "current") or wanted["not_current"] and (
                shown.get("run_state") not in (None, "unknown") or shown.get("incidents")
                or shown.get("first_incident") is not None):
            wrong[name] = {k: shown.get(k) for k in ("evidence", "run_state", "incidents", "first_incident")}
    assert not wrong, wanted


@pytest.mark.parametrize("case", ["thresholds_changed", "unreadable_order"])
def test_compare_never_says_a_rank_not_current_checked_a_kind_and_found_none(tmp_path, no_pyarrow, case):
    folder, other = stores(tmp_path, case)
    wanted = said_by_report(folder)
    names = [f"rank {n} {wanted['ranks'][n]}" for n in wanted["not_current"]]
    out = tmp_path / "compare.json"
    answers = {}
    try:
        answers["compare_runs"] = cmp.compare_runs(folder, other)
    except Exception as error:  # noqa: BLE001
        answers["compare_runs"] = str(error)
    try:
        cmp.main([str(folder), str(other), "-o", str(out)])
        answers["compare"] = json.loads(out.read_text(encoding="utf-8"))
    except SystemExit as stop:
        answers["compare"] = f"exit {stop.code}"
    error, given = call(mcp_server.Source(folder), "compare_runs", runs=[folder.name, other.name])
    answers["MCP compare_runs"] = given
    wrong = {}
    for name, answer in answers.items():
        if isinstance(answer, str):
            if not all(f"rank {n}" in answer and wanted["ranks"][n] in answer for n in wanted["not_current"]):
                wrong[name] = answer
            continue
        why = {int(n): said for n, said in (answer["runs"][0]["read_from"].get("unknown_why") or {}).items()}
        if not all(str(why.get(n)).startswith(wanted["ranks"][n] + ": ") for n in wanted["not_current"]):
            wrong[f"{name} unknown_why"] = why
        entries = answer["incidents"]["entries"]
        checked = [e["kind"] for e in entries if (e.get("absent_from") or {}).get("A") == "checked"]
        found = [e["kind"] for e in entries if "A" in e.get("in", ())
                 and f"{e['kind']}@{e['first_step']['A']}" not in wanted["incidents"]]
        if checked or found:
            wrong[name] = {"checked and absent": checked, "found where the report has none": found}
    assert not wrong, names


@pytest.mark.parametrize("reader", ["compare_runs", "compare", "MCP compare_runs"])
def test_compare_of_one_rank_of_ranks_that_disagree_never_says_it_checked_a_kind(tmp_path, no_pyarrow, reader):
    folder, other = stores(tmp_path, "thresholds_changed")
    wanted = said_by_report(folder)
    reason = {r["rank"]: r["report_reason"] for r in store_report._store_document(
        folder, generated_at_utc=CLOCK)[0]["progress"]["ranks"]}[0]
    if reader == "compare_runs":
        answer = cmp.compare_runs(folder, other, rank=0)
    elif reader == "compare":
        out = tmp_path / "compare.json"
        cmp.main([str(folder), str(other), "--rank", "0", "-o", str(out)])
        answer = json.loads(out.read_text(encoding="utf-8"))
    else:
        error, answer = call(mcp_server.Source(folder), "compare_runs", runs=[folder.name, other.name], rank=0)
        assert error and f"rank 0 has no current report from its server: it is other_thresholds ({reason})" in answer
        return
    assert wanted["ranks"][0] == "other_thresholds"
    why = {int(n): said for n, said in (answer["runs"][0]["read_from"].get("unknown_why") or {}).items()}
    assert why[0].startswith(f"other_thresholds: {reason}")
    entries = answer["incidents"]["entries"]
    assert entries and all((e.get("absent_from") or {}).get("A") == "not_said" for e in entries if "A" not in e["in"])
    assert not [e for e in entries if "A" in e["in"]]


@pytest.mark.parametrize("case", CASES)
def test_the_mcp_tools_say_what_the_report_says(tmp_path, no_pyarrow, case):
    folder, _ = stores(tmp_path, case)
    wanted = said_by_report(folder)
    source = mcp_server.Source(folder)
    _, listed = call(source, "list_incidents")
    _, status = call(source, "get_all_ranks_status")
    assert sorted(r["rank"] for r in listed["freshness"]["ranks"] if not r["current"]) == wanted["not_current"]
    assert {p["rank"]: p["report"] for p in status["per_rank"]} == wanted["ranks"]


@pytest.mark.parametrize("case", ["current", "thresholds_changed"])
def test_watch_notices_damage_and_repair_of_attempt_order_alone(tmp_path, monkeypatch, no_pyarrow, case):
    from tensorquill import evidence_watch

    folder, _ = stores(tmp_path, case)
    path = folder / "rank=0" / "attempts.json"
    intact = path.read_bytes()
    changes = iter([b"{", b"{", intact, intact])
    monkeypatch.setattr(evidence_watch.time, "sleep", lambda _: path.write_bytes(next(changes)))
    seen = []
    out = tmp_path / "watch.json"
    ev.watch(folder, out, rank="all", interval=0, polls=5,
             on_update=lambda view, _: seen.append((said_by_view(view), view["run_state"]["state"])))
    if case == "current":
        assert [view["ranks"][0] for view, _ in seen] == ["current", "earlier_attempt", "current"]
        assert seen[1][0]["incidents"] == [] and seen[1][1] == "unknown"
        assert seen[0] == seen[-1] and seen[0][0]["incidents"]
    else:
        assert [view["ranks"] for view, _ in seen] == [{0: "other_thresholds", 1: "other_thresholds"}]
    assert said_by_view(json.loads(out.read_text())) == said_by_report(folder)
