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


@pytest.mark.parametrize("reader", ["get_all_ranks_status", "list_incidents", "list_runs", "compare", "compare_rank"])
@pytest.mark.parametrize("first", [True, False], ids=["lost", "recovered"])
def test_a_status_replaced_during_the_read_never_splits_stops_from_ingest_counts(
        tmp_path, monkeypatch, no_pyarrow, reader, first):
    folder = make_case(tmp_path, "current")
    path = folder / "watchdog.json"
    status = json.loads(path.read_text())
    status["ranks"][0].update(dropped_rows=2, refused_batches=3, rows_not_newer=4, late_steps_confirmed=1,
                              capture_stopped={"reason": "sink_error", "step": 12480})
    good = json.dumps(status)
    read = Path.read_text
    snapshots = iter([good if first else "{"])

    def replaced(file, *args, **kwargs):
        if file == path:
            return next(snapshots, "{" if first else good)
        return read(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", replaced)
    source = mcp_server.Source(folder)
    for available in (first, not first):
        if reader == "list_runs":
            answer, = runs.list_runs(source=tmp_path / "store")
            stopped = answer["evidence"].get("capture_stopped")
        elif reader.startswith("compare"):
            answer = cmp.open_run(folder.name, source=tmp_path / "store", read_parts=False,
                                  rank=0 if reader == "compare_rank" else None)
            stopped = answer["read_from"].get("capture_stopped")
        else:
            error, result = call(source, reader, rank=0)
            assert not error, result
            answer = result["rank"]
            stopped = result["ranks"].get("capture_stopped")
            if reader == "get_all_ranks_status":
                assert bool(answer.get("capture_stopped")) is available
        assert bool(stopped) is available
        counts = (answer.get("dropped_rows", {}).get("rows"), answer.get("refused_batches", {}).get("batches"),
                  answer.get("rows_not_newer", {}).get("rows"), answer.get("rows_not_newer", {}).get("late_steps_confirmed"))
        assert counts == ((2, 3, 4, 1) if available else (None,) * 4)


@pytest.mark.parametrize("when", ["first", "watching", "waiting"])
def test_a_selected_rank_cannot_confirm_current_evidence_from_an_unreadable_order(tmp_path, monkeypatch, no_pyarrow, when):
    from tensorquill import evidence_watch

    folder = make_case(tmp_path, "current")
    path = folder / "rank=0" / "attempts.json"
    original = path.read_bytes()
    seen = []

    def change(_):
        if len(seen) == 1:
            if when == "waiting":
                attempt = seen[0]["detection"]["report_attempt"]
                (path.parent / f"attempt={attempt}" / "part-12500-12500.parquet").write_bytes(b"")
            path.write_bytes(b"{")
        elif len(seen) == 2:
            path.write_bytes(original)

    if when == "first":
        path.write_bytes(b"{")
    else:
        monkeypatch.setattr(evidence_watch.time, "sleep", change)
    out = tmp_path / "watch.json"
    ev.watch(folder, out, rank=0, interval=0, polls=1 if when == "first" else 4, report_grace=3600,
             on_update=lambda result, _: seen.append(result))
    if when != "first":
        assert [s["detection"]["state"] for s in seen] == [
            "current", "earlier_attempt", "behind" if when == "waiting" else "current"]
        assert seen[0]["incidents"] == seen[-1]["incidents"] and seen[-1]["incidents"]
        if when == "waiting":
            assert seen[-1]["freshness"]["why"] == "records_newer"
    withheld = seen[0 if when == "first" else 1]
    assert withheld["detection"]["state"] == "earlier_attempt"
    assert withheld["run_state"]["state"] == "unknown" and withheld["incidents"] == []
    assert not withheld.get("kind_checks")
    assert withheld["freshness"] == {"why": "earlier_attempt", "current": False, "judged_to_step": 12480,
                                     "records_to_step": 12500 if when == "waiting" else 12480}


def test_mcp_keeps_the_observed_unstarted_rank_before_its_folder_exists(tmp_path, monkeypatch, no_pyarrow):
    from test_stored_judgment_report import run_folder

    folder = run_folder(tmp_path, "starting", [{"rank": 0, "state": "unstarted", "last_step": None}])
    path = folder / "watchdog.json"
    status = iter([path.read_text()])
    read = Path.read_text

    def replaced(file, *args, **kwargs):
        return next(status, "{") if file == path else read(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", replaced)
    source = mcp_server.Source(folder)
    error, result = call(source, "get_all_ranks_status", rank=0)
    assert not error, result
    assert result["rank"]["rank"] == 0 and result["ranks"]["unknown"]["count"] == 1
    assert result["freshness"]["current"] is False
    error, _ = call(source, "get_all_ranks_status", rank=0)
    assert error


@pytest.mark.parametrize("tool", ["list_incidents", "get_incident"])
def test_incident_tools_refuse_a_records_folder_before_reading_its_files(tmp_path, tool):
    (tmp_path / "trial.rank0.jsonl").write_text('{"schema_version":1,"rank":-1,"run_id":"trial","step":0}\n')
    error, reason = call(mcp_server.Source(tmp_path), tool, **({"id": "non_finite@0"} if tool == "get_incident" else {}))
    assert error and "holds no rank=<n> folder and no watchdog.json" in reason


def test_a_missing_stall_uses_the_status_that_showed_it_missing(tmp_path, monkeypatch, no_pyarrow):
    from test_stored_judgment_report import run_folder

    folder = run_folder(tmp_path, "starting", [{"rank": 0, "state": "unstarted", "last_step": None}])
    path = folder / "watchdog.json"
    status = iter([path.read_text()])
    read = Path.read_text

    def replaced(file, *args, **kwargs):
        return next(status, "{") if file == path else read(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", replaced)
    error, answer = call(mcp_server.Source(folder), "get_incident", id="starting/run/job_stalled@5")
    assert not error, answer
    assert answer["identified"] is False and answer["current_stall"] is None
    assert answer["source"]["run_id"] == "starting"


@pytest.mark.parametrize("first", [True, False])
def test_the_empty_step_incidents_and_their_coverage_come_from_the_same_report(tmp_path, monkeypatch, first):
    from test_stored_judgment_report import _write_parts, finished, rank_folder, rows, run_folder, stored_report
    from tensorquill import mcp_context

    folder = run_folder(tmp_path, "trial", [finished(0, 2, 5)])
    records = rows("trial", 0, 2, 5, 5)
    rank = rank_folder(folder, 0, [(2, 5, 5)], order=(2,))
    _write_parts(rank, [(2, records)])
    path = rank / "incidents.json"
    report = json.dumps(stored_report(records, attempt=2, last_step=5, training_parts=1))
    path.write_text(report if first else "{")
    source = mcp_server.Source(folder)
    read = source.open

    def change(*args, **kwargs):
        result = read(*args, **kwargs)
        path.write_text("{" if first else report)
        return result

    monkeypatch.setattr(source, "open", change)
    for judged in (first, not first):
        answer = mcp_context.get_step_context(source, {"step": 5})
        assert answer["incidents_at_step"] == []
        assert bool(answer.get("incidents_note")) is not judged


@pytest.mark.parametrize("rank", [0, None])
def test_the_first_incident_page_cannot_link_a_matching_step_to_a_different_attempt(tmp_path, monkeypatch, rank):
    from test_stored_judgment_report import finished, rank_folder, rows, run_folder, stored_report
    from tensorquill import mcp_summary

    folder = run_folder(tmp_path, "trial", [finished(0, 9, 5)])

    def publish(attempt, order):
        records = rows("trial", 0, attempt, 5, 5, nan_at=5)
        report = stored_report(records, attempt=attempt, last_step=5, training_parts=len(order))
        rank_folder(folder, 0, [(attempt, 5, 5)], report, order=order)
        path = folder / "watchdog.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "ranks": [finished(0, attempt, 5)]}))

    publish(9, [9])
    source = mcp_server.Source(folder)
    sealed = mcp_summary._sealed
    arguments = {} if rank is None else {"rank": rank}

    def change(*args, **kwargs):
        report = sealed(*args, **kwargs)
        publish(2, [9, 2])
        return report

    monkeypatch.setattr(mcp_summary, "_sealed", change)
    with pytest.raises(mcp_server.ToolError, match="changed"):
        mcp_summary.get_run_summary(source, arguments)
    monkeypatch.setattr(mcp_summary, "_sealed", sealed)
    current = mcp_summary.get_run_summary(source, arguments)
    assert current["incidents_sequence"]["matches_list_incidents"]
    assert current["incidents"][0]["attempt"] == 2


@pytest.mark.parametrize("attempt", [None, 9])
def test_step_context_rejects_a_restart_between_row_selection_and_incident_lookup(tmp_path, monkeypatch, attempt):
    from test_stored_judgment_report import _write_parts, finished, rank_folder, rows, run_folder, stored_report
    from tensorquill import mcp_context

    folder = run_folder(tmp_path, "trial", [finished(0, 9, 5)])

    def publish(number, order):
        records = rows("trial", 0, number, 5, 5, nan_at=5 if number == 9 else None)
        report = stored_report(records, attempt=number, last_step=5, training_parts=len(order))
        rank = rank_folder(folder, 0, [(number, 5, 5)], report, order=order)
        _write_parts(rank, [(number, records)])
        path = folder / "watchdog.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "ranks": [finished(0, number, 5)]}))

    publish(9, [9])
    source = mcp_server.Source(folder)
    read = source.rank_records
    args = {"step": 5, **({"attempt": attempt} if attempt is not None else {})}
    assert mcp_context.get_step_context(source, args)["incidents_at_step"][0]["kind"] == "non_finite"

    def change(*args, **kwargs):
        records = read(*args, **kwargs)
        publish(2, [9, 2])
        return records

    monkeypatch.setattr(source, "rank_records", change)
    with pytest.raises(mcp_server.ToolError, match="changed"):
        mcp_context.get_step_context(source, args)
    monkeypatch.setattr(source, "rank_records", read)
    location = mcp_context.get_step_context(source, args)["location"]
    assert location["attempt"] == (attempt or 2) and bool(location.get("rolled_back")) == bool(attempt)


@pytest.mark.parametrize("case, state, why", [("thresholds_changed", "other_thresholds", "thresholds_changed"),
                                              ("earlier_attempt_by_status", "earlier_attempt", "earlier_attempt")])
def test_selected_rank_watch_honors_shared_report_eligibility(tmp_path, no_pyarrow, case, state, why):
    folder = make_case(tmp_path, case)
    path = tmp_path / "out.json"
    for source in (folder, folder / "rank=0"):
        ev.watch(source, path, rank=0, polls=1)
        result = json.loads(path.read_text())
        assert result["detection"]["state"] == state
        assert result["freshness"]["why"] == why
        assert result["run_state"]["state"] == "unknown"
        assert not result.get("kind_checks") and not result["incidents"]


@pytest.mark.parametrize("case, state", [("missing_report", "missing"), ("thresholds_changed", "other_thresholds")])
def test_an_unreadable_order_does_not_hide_why_the_report_was_not_used(tmp_path, case, state):
    folder = make_case(tmp_path, case)
    (folder / "rank=0/attempts.json").write_text("{")
    for rank in (0, None):
        result = cmp.open_run(folder.name, source=tmp_path / "store", rank=rank)
        why = result["read_from"]["unknown_why"][0]
        assert why.startswith(state + ":") and "attempts.json" in why
        assert result["records"]["not_read"][0] == why


@pytest.mark.parametrize("reader", ["cli", "report", "build"])
def test_recomputation_refuses_a_damaged_order_and_honors_its_repair(tmp_path, monkeypatch, capsys, reader):
    from test_stored_judgment_report import _write_parts, finished, rank_folder, rows, run_folder, stored_report

    folder = run_folder(tmp_path, "trial", [finished(0, 2, 5)])
    one = rows("trial", 0, 9, 5, 5)
    two = rows("trial", 0, 2, 5, 5, nan_at=5)
    report = stored_report(one + two, attempt=2, last_step=5, training_parts=2)
    rank = rank_folder(folder, 0, [(9, 5, 5), (2, 5, 5)], report, order=(9, 2))
    _write_parts(rank, [(9, one), (2, two)])
    order = rank / "attempts.json"
    valid = order.read_bytes()
    order.write_text("{")
    out = tmp_path / "out.json"

    def read():
        if reader == "cli":
            monkeypatch.setattr(sys, "argv", ["tensorquill", str(folder), "--rank", "0", "-o", str(out)])
            ev.main()
            return json.loads(out.read_text())
        if reader == "report":
            return store_report._store_document(folder, generated_at_utc=CLOCK, recompute=True)[0]
        return ev.build_evidence(folder, rank=0)

    if reader == "cli":
        with pytest.raises(SystemExit) as error:
            read()
        assert error.value.code == 2 and "attempts.json" in capsys.readouterr().err and not out.exists()
    else:
        with pytest.raises(ValueError, match="attempts.json"):
            read()
    explicit = ev.build_evidence(folder, rank=0, attempt_order={("trial", 0): [9, 2]})
    assert "non_finite" in {i["kind"] for i in explicit["incidents"]}
    order.write_bytes(valid)
    assert "non_finite" in {i["kind"] for i in read()["incidents"]}


@pytest.mark.parametrize("selection", ["alias", "cwd", "empty_peer", "scalar_peer"])
def test_one_rank_uses_its_own_chronology_and_status_through_every_selector(tmp_path, monkeypatch, selection):
    from test_stored_judgment_report import _write_parts, finished, rank_folder, rows, run_folder, stored_report

    run = run_folder(tmp_path, "trial", [finished(1, 2, 5)], world_size=2)
    one = rows("trial", 1, 9, 5, 5)
    two = rows("trial", 1, 2, 5, 5, nan_at=5)
    report = stored_report(one + two, attempt=2, last_step=5, training_parts=2)
    rank = rank_folder(run, 1, [(9, 5, 5), (2, 5, 5)], report, order=(9, 2))
    _write_parts(rank, [(9, one), (2, two)])
    if selection == "alias":
        source = tmp_path / "pointer"
        source.symlink_to(rank, target_is_directory=True)
    elif selection == "cwd":
        monkeypatch.chdir(rank)
        source = Path(".")
    else:
        source = run
        peer = run / "rank=0/attempt=7"
        peer.mkdir(parents=True)
        if selection == "scalar_peer":
            (peer / "scalars-0-0.parquet").write_bytes(b"closed")
    output = tmp_path / "result.json"
    path = rank / "attempts.json"
    order = path.read_bytes()
    for damaged in (False, True, False):
        path.write_bytes(b"{" if damaged else order)
        ev.watch(source, output, polls=1, server_reports=False)
        result = json.loads(output.read_text())
        if damaged:
            assert result["run_state"]["state"] == "unknown" and not result.get("kind_checks")
            with pytest.raises(ValueError, match="attempts.json"):
                ev.build_evidence(source)
        else:
            monkeypatch.setattr(sys, "argv", ["tensorquill", str(source), "-o", str(output)])
            ev.main()
            command = json.loads(output.read_text())
            if selection in ("alias", "cwd"):
                report = store_report._store_document(source, generated_at_utc=CLOCK, recompute=True)[0]
                assert report["scope"]["rank"] == 1 and "non_finite" in {i["kind"] for i in report["incidents"]}
            for evidence in (result, command, ev.build_evidence(source)):
                assert evidence["rank"] == 1 and "non_finite" in {i["kind"] for i in evidence["incidents"]}


@pytest.mark.parametrize("reader", ["direct", "watch", "compare"])
def test_a_new_part_cannot_be_judged_using_a_pre_restart_order(tmp_path, monkeypatch, reader):
    from test_stored_judgment_report import _write_parts, finished, rank_folder, rows, run_folder

    run = run_folder(tmp_path, "trial", [finished(0, 9, 5)])
    one = rows("trial", 0, 9, 5, 5)
    two = rows("trial", 0, 2, 5, 5, nan_at=5)
    rank = rank_folder(run, 0, [(9, 5, 5)], order=(9,))
    _write_parts(rank, [(9, one)])
    path = rank / "attempts.json"
    read = Path.read_text
    published = []

    def publish(file, *args, **kwargs):
        contents = read(file, *args, **kwargs)
        if file == path and not published:
            published.append(2)
            rank_folder(run, 0, [], order=(9, 2))
            _write_parts(rank, [(2, two)])
        return contents

    def kinds():
        if reader == "watch":
            out = tmp_path / "watched.json"
            ev.watch(run, out, rank=0, polls=1, server_reports=False)
            result = json.loads(out.read_bytes())
        elif reader == "compare":
            result = cmp.open_run("trial", source=tmp_path / "store", rank=0)["evidence"]
        else:
            result = ev.build_evidence(run, rank=0)
        return {i["kind"] for i in result["incidents"]}

    before = kinds()
    monkeypatch.setattr(Path, "read_text", publish)
    during = kinds()
    assert published == [2]
    after = kinds()
    assert "non_finite" in after and during in (before, after)


@pytest.mark.parametrize("recompute", [False, True])
def test_a_relative_selection_keeps_the_report_of_its_store(tmp_path, monkeypatch, recompute):
    from test_stored_judgment_report import A2, _write_parts, rows

    run = make_case(tmp_path, "judged_behind")
    rank = run / "rank=0"
    _write_parts(rank, [(A2, rows(run.name, 0, A2, 12000, 12480, nan_at=12480))])
    alias = tmp_path / "shortcut"
    alias.symlink_to(rank, target_is_directory=True)
    for base, source, selected in (
        (run, Path("rank=0"), 0), (run.parent, Path(run.name) / "rank=0", 0),
        (run, Path("."), None), (run.parent, Path(run.name), None),
        (rank, Path(".."), None), (tmp_path, Path("shortcut"), 0),
    ):
        monkeypatch.chdir(base)
        report, _ = store_report._store_document(source, generated_at_utc=CLOCK, recompute=recompute)
        assert report["scope"].get("rank") == selected
        assert report["progress"]["ranks"][0]["current"] is recompute
        if recompute:
            assert ("non_finite", 12480) in {(i["kind"], i["step"]) for i in report["incidents"]}


@pytest.mark.parametrize("name", ["starve_window", "update_window"])
def test_a_reader_only_adopts_a_window_the_detector_can_hold(tmp_path, name):
    from test_stored_judgment_report import A2, _write_parts, rows

    run = make_case(tmp_path, "judged_behind")
    rank = run / "rank=0"
    _write_parts(rank, [(A2, rows(run.name, 0, A2, 12000, 12480, nan_at=12480))])
    file = rank / "incidents.json"
    original = json.loads(file.read_bytes())
    result = tmp_path / "watched.json"
    for window in (sys.maxsize + 1, 10**390, sys.maxsize, 10):
        original["thresholds"][name] = window
        file.write_text(json.dumps(original))
        valid = window <= sys.maxsize
        expected = window if valid else ev.THRESHOLD_DEFAULTS[name]
        assert ev.applied_thresholds(original)[name] == expected
        assert (name in ev.thresholds_assumed(original)) is not valid
        if not valid:
            with pytest.raises(ValueError, match=name):
                ev.build_evidence(run, rank=0, **{name: window})
        ev.watch(run, result, rank=0, polls=1, interval=0)
        watched = json.loads(result.read_bytes())
        compared = cmp.open_run(run, rank=0)["evidence"]
        assert watched["detection"]["thresholds"][name] == expected
        for view in (watched, compared):
            assert "non_finite" in {i["kind"] for i in view["incidents"]}


@pytest.mark.parametrize("case", ["thresholds_changed", "unreadable_order"])
@pytest.mark.parametrize("reports", [True, False])
@pytest.mark.parametrize("explicit", [True, False])
def test_a_watch_must_see_the_selected_rank_among_its_peers(tmp_path, monkeypatch, case, reports, explicit):
    import os
    from tensorquill import evidence_watch
    from test_stored_judgment_report import A1, A2, _write_parts, rows

    run = make_case(tmp_path, case)
    folder = run / "rank=0"
    _write_parts(folder, [(A2, rows(run.name, 0, A2, 12000, 12480, nan_at=12460))])
    if case == "unreadable_order":
        _write_parts(folder, [(A1, rows(run.name, 0, A1, 12000, 12480))])
    source, rank = (run, 0) if explicit else (folder, None)
    out = tmp_path / "watch.json"
    scan = os.scandir
    unavailable = False
    refused = []

    def read(path):
        if unavailable and path == run:
            refused.append(path)
            raise OSError("no listing")
        return scan(path)

    def state():
        view = json.loads(out.read_bytes())
        return view.get("detection", {}).get("state"), [i["kind"] for i in view["incidents"]], bool(view.get("kind_checks"))

    monkeypatch.setattr(os, "scandir", read)
    views = []

    def poll(_):
        nonlocal unavailable
        views.append(state())
        unavailable = not unavailable

    monkeypatch.setattr(evidence_watch.time, "sleep", poll)
    ev.watch(source, out, rank=rank, interval=0, polls=3, server_reports=reports)
    assert refused and state() == views[0]
    assert views[1] == ("unreadable", [], False)
    unavailable = True
    out.unlink()
    ev.watch(source, out, rank=rank, interval=0, polls=1, server_reports=reports)
    assert state() == views[1]


@pytest.mark.parametrize("linked", ["plain", "run", "rank"])
def test_parent_traversal_reads_the_store_reached_through_a_link(tmp_path, monkeypatch, linked):
    from test_stored_judgment_report import A2, _write_parts, rows, stored_report

    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        run = make_case(root, "judged_behind")
        folder = run / "rank=0"
        records = rows(run.name, 0, A2, 12000, 12480, nan_at=12460 if root == second else None)
        _write_parts(folder, [(A2, records)])
        report = stored_report(records, attempt=A2, last_step=12480, training_parts=1)
        (folder / "incidents.json").write_text(json.dumps(report))
    if linked != "plain":
        path = run if linked == "run" else folder
        moved = tmp_path / "relocated"
        path.rename(moved)
        path.symlink_to(moved, target_is_directory=True)
    (second / "checkpoints").mkdir()
    (first / "link").symlink_to(second / "checkpoints", target_is_directory=True)
    monkeypatch.chdir(first)

    def bad(view):
        return any(i["kind"] == "non_finite" and i["step"] == 12460 for i in view["incidents"])

    relative = Path("store/runs") / run.name
    for source, expected in ((relative, False), (run, True), (Path("link/..") / relative, True)):
        for picked in (source, source / "rank=0"):
            for recompute in (False, True):
                report, _ = store_report._store_document(picked, generated_at_utc=CLOCK, recompute=recompute)
                assert bad(report) is expected
            reader = mcp_server.Source(picked)
            assert reader.runs_folder().samefile(source.parent)
            error, summary = call(reader, "get_run_summary", rank=0)
            assert not error and bad(summary) is expected
            assert bad(ev.build_evidence(picked, rank=0)) is expected


@pytest.mark.parametrize("denied", [PermissionError, OSError])
def test_failed_implicit_discovery_is_not_an_empty_run(tmp_path, monkeypatch, capsys, denied):
    import os
    from tensorquill import evidence_watch

    run = make_case(tmp_path, "current")
    out = tmp_path / "watch.json"
    scan = os.scandir
    failures = 0

    def read(path):
        nonlocal failures
        if path == run and failures:
            failures -= 1
            raise denied("cannot list ranks")
        return scan(path)

    monkeypatch.setattr(os, "scandir", read)
    failures = 20
    with pytest.raises(ValueError):
        ev.build_evidence(run)
    with pytest.raises(ValueError):
        ev.watch(run, out, polls=1, interval=0)
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(run), "-o", str(out)])
    with pytest.raises(SystemExit) as end:
        ev.main()
    assert end.value.code == 2 and capsys.readouterr().err and not out.exists()
    failures = 1
    states = []

    def poll(_):
        nonlocal failures
        states.append(json.loads(out.read_bytes()))
        failures = 20 if len(states) == 1 else 0

    monkeypatch.setattr(evidence_watch.time, "sleep", poll)
    ev.watch(run, out, polls=3, interval=0)
    assert states[0]["detection"]["state"] == "current" and states[0]["incidents"]
    assert states[1]["detection"]["state"] == "unreadable" and not states[1]["incidents"]
    assert json.loads(out.read_bytes())["incidents"] == states[0]["incidents"]


def test_the_listed_run_and_its_peer_directory_follow_the_same_parent(tmp_path):
    run, other = stores(tmp_path, "thresholds_changed")
    (tmp_path / "selected").symlink_to(run / "rank=0", target_is_directory=True)
    source = tmp_path / "selected/.."
    [listed] = runs.list_runs(source)
    assert listed["run_id"] == run.name
    error, peers = call(mcp_server.Source(source), "list_runs")
    assert not error and {r["run_id"] for r in peers["runs"]} == {run.name, other.name}


def test_an_inaccessible_prefix_cannot_be_discarded_to_read_another_store(tmp_path, monkeypatch):
    import errno
    import os

    run = make_case(tmp_path, "current")
    (tmp_path / "blocked").mkdir()
    source = tmp_path / "blocked/.." / run.relative_to(tmp_path)
    stat = os.stat
    denied = set()

    # Falling back to the runs folder still requires entering the blocked directory.
    inaccessible = {str(source), str(source.parent)}

    def deny(path, *args, **kwargs):
        if not isinstance(path, int) and (name := os.fsdecode(path)) in inaccessible:
            denied.add(name)
            raise PermissionError(errno.EACCES, "no access")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", deny)
    with pytest.raises(ValueError):
        store_report._store_document(source, generated_at_utc=CLOCK)
    assert str(source) in denied

    denied.clear()
    with pytest.raises(mcp_server.ToolError):
        mcp_server.Source(source).locate()
    assert str(source) in denied

    denied.clear()
    with pytest.raises(mcp_server.ToolError):
        mcp_server.Source(source).runs_folder()
    assert str(source) in denied


@pytest.mark.parametrize("mode", ["report", "all", "mcp", "watch", "listing"])
def test_discovery_needs_a_complete_listing_before_it_can_say_nothing_was_stored(
        tmp_path, monkeypatch, capsys, mode):
    import os
    from contextlib import contextmanager

    run = make_case(tmp_path, "current")
    scan = os.scandir
    interrupted = []

    def entries(original):
        yield from original
        if interrupted:
            raise OSError("not all ranks were listed")

    @contextmanager
    def partial(path):
        with scan(path) as found:
            yield entries(found) if path == run else found

    def read():
        if mode == "report":
            report, _ = store_report._store_document(run, generated_at_utc=CLOCK)
            return report["progress"]["ranks"][0]["report_state"]
        if mode == "listing":
            return runs.list_runs(run)[0]["evidence"]["state"]
        if mode == "all":
            view = ev.all_ranks_evidence(run)
        elif mode == "mcp":
            failed, view = call(mcp_server.Source(run), "get_all_ranks_status")
            if interrupted:
                assert failed and not capsys.readouterr().err
                return "refused"
            assert not failed and view["freshness"]["current"]
            return "current"
        else:
            target = tmp_path / "watch.json"
            ev.watch(run, target, rank="all", polls=1, interval=0)
            view = json.loads(target.read_bytes())
        return view["ranks"][0]["detection"]["state"]

    monkeypatch.setattr(os, "scandir", lambda path: partial(path) if path == run else scan(path))
    assert read() == "current"
    interrupted.append(True)
    if mode in ("report", "all"):
        with pytest.raises(ValueError):
            read()
    else:
        assert read() == ("refused" if mode == "mcp" else "unreadable")
    interrupted.clear()
    assert read() == "current"


@pytest.mark.parametrize("case", ["thresholds_changed", "current"])
def test_an_all_rank_view_names_the_observed_run_even_with_no_eligible_report(tmp_path, monkeypatch, case):
    run = make_case(tmp_path, case)
    link = tmp_path / "selected"
    link.symlink_to(run / "rank=0", target_is_directory=True)
    for source in (Path("."), link / ".."):
        monkeypatch.chdir(run if source == Path(".") else tmp_path)
        assert ev.all_ranks_evidence(source)["run_id"] == run.name
        expected = Path(f"{run.name}.all-ranks.evidence.json")
        custom = tmp_path / "reading.json" if source == Path(".") else None
        out = ev.watch(source, custom, rank="all", polls=1, interval=0)
        assert out == (custom or expected) and json.loads(out.read_bytes())["run_id"] == run.name
        out.unlink()
        option = ["-o", str(custom)] if custom else []
        monkeypatch.setattr(sys, "argv", ["tensorquill", str(source), "--rank", "all", *option])
        ev.main()
        assert json.loads((custom or expected).read_bytes())["run_id"] == run.name


@pytest.mark.parametrize("reader", ["listing", "watch"])
def test_one_interrupted_listing_does_not_move_a_store_to_a_local_writer(tmp_path, monkeypatch, reader):
    import os

    run = make_case(tmp_path, "current")
    (run / "watchdog.json").unlink()
    (run / "run.json").unlink()
    (run / "other.rank0.jsonl").write_text(json.dumps({
        "schema_version": 1, "run_id": "other", "rank": 0, "attempt": 1, "step": 2, "grad_norm": 1.0,
    }) + "\n")
    scan = os.scandir
    failed = []

    def interrupted(folder):
        if folder == run and not failed:
            failed.append(folder)
            raise PermissionError("try again")
        return scan(folder)

    def read():
        if reader == "listing":
            [item] = runs.list_runs(run)
            return item["run_id"], item["evidence"]["state"]
        output = tmp_path / "all.json"
        output.unlink(missing_ok=True)
        ev.watch(run, output, rank="all", polls=1, interval=0)
        assert output.exists()
        view = json.loads(output.read_bytes())
        return view["run_id"], view["ranks"][0]["detection"]["state"]

    assert read() == (run.name, "current")
    monkeypatch.setattr(os, "scandir", interrupted)
    assert read() == (run.name, "current")
    assert failed


def test_a_relocated_rank_is_never_selected_as_an_unrelated_local_run(tmp_path):
    run = make_case(tmp_path, "current")
    selected, moved = run / "rank=0", tmp_path / "parts"
    selected.rename(moved)
    selected.symlink_to(moved, target_is_directory=True)
    (moved / "other.rank0.jsonl").write_text(json.dumps({
        "schema_version": 1, "run_id": "other", "rank": 0, "attempt": 1, "step": 1, "grad_norm": 1.0,
    }) + "\n")
    with pytest.raises(ValueError):
        ev.all_ranks_evidence(selected)
    with pytest.raises(ValueError):
        ev.watch(selected, tmp_path / "view.json", rank="all", polls=1, interval=0)
    assert ev.all_ranks_evidence(run)["run_id"] == run.name


@pytest.mark.parametrize("denied", ["markers", "listing"])
def test_an_inaccessible_peer_does_not_hide_the_readable_run(tmp_path, monkeypatch, capsys, denied):
    import os
    from contextlib import contextmanager

    peer, run = stores(tmp_path, "unreadable_order")
    root = run.parent.parent
    marker, scan = Path.is_file, os.scandir
    if denied == "listing":
        (peer / "run.json").unlink()
        (peer / "watchdog.json").unlink()

    def probe(path):
        if path.parent == peer:
            raise PermissionError("access denied")
        return marker(path)

    def cut(entries):
        yield from entries
        raise OSError("listing interrupted")

    @contextmanager
    def partial(path):
        with scan(path) as entries:
            yield cut(entries)

    with monkeypatch.context() as blocked:
        if denied == "markers":
            blocked.setattr(Path, "is_file", probe)
        else:
            blocked.setattr(os, "scandir", lambda path: partial(path) if path == peer else scan(path))
        for discover in (runs.discover_runs, runs.list_runs):
            assert [entry["run_id"] for entry in discover(root)] == [run.name]
            with pytest.raises(ValueError):
                discover(peer)
        runs.main_runs([str(root), "--json"])
        assert [item["run_id"] for item in json.loads(capsys.readouterr().out)] == [run.name]
        with pytest.raises(SystemExit) as stop:
            runs.main_runs([str(peer)])
        assert stop.value.code == 2
        error, result = call(mcp_server.Source(run), "list_runs")
        assert not error and [item["run_id"] for item in result["runs"]] == [run.name]
    assert {entry["run_id"] for entry in runs.list_runs(root)} == {peer.name, run.name}


@pytest.mark.parametrize("reader", ["listing", "watch"])
@pytest.mark.parametrize("schedule", ["retry", "contradiction", "interrupted", "metadata"])
def test_partial_folder_ownership_never_promotes_a_foreign_writer(tmp_path, monkeypatch, reader, schedule):
    import os
    from contextlib import contextmanager

    run = make_case(tmp_path, "current")
    (run / "watchdog.json").unlink()
    (run / "run.json").unlink()
    (run / "other.rank0.jsonl").write_text(json.dumps({
        "schema_version": 1, "run_id": "other", "rank": 0, "attempt": 1, "step": 2, "grad_norm": 1.0,
    }) + "\n")
    scan = os.scandir
    attempts = []

    class Unavailable:
        name = "rank=0"
        path = str(run / name)

        def is_symlink(self):
            return False

        def is_dir(self):
            raise PermissionError("rank unavailable")

        is_file = is_dir

    def entries(rows):
        attempts.append(True)
        if schedule == "retry":
            if len(attempts) <= 2:
                raise PermissionError("temporarily busy")
            yield from rows
        elif schedule == "metadata":
            yield next(entry for entry in rows if entry.name == "other.rank0.jsonl")
            yield Unavailable()
        elif len(attempts) == 1:
            yield next(entry for entry in rows if entry.name == "rank=0")
            raise OSError("lost parent")
        else:
            yield next(entry for entry in rows if entry.name == "other.rank0.jsonl")
            if schedule == "interrupted":
                raise PermissionError("partial writer")

    @contextmanager
    def partial():
        with scan(run) as rows:
            yield entries(rows)

    def read():
        if reader == "listing":
            [item] = runs.list_runs(run)
            return item["run_id"]
        output = tmp_path / "all.json"
        ev.watch(run, output, rank="all", polls=1, interval=0)
        return json.loads(output.read_bytes())["run_id"]

    with monkeypatch.context() as busy:
        busy.setattr(os, "scandir", lambda path: partial() if path == run else scan(path))
        if schedule == "retry":
            assert read() == run.name
        else:
            with pytest.raises(ValueError):
                read()
        assert attempts
    assert read() == run.name
