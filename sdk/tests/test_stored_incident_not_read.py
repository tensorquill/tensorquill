"""An incident of a stored report that cannot be read, read through every reader of a store: one entry, the same
everywhere.

A judge writes every incident as an object whose `kind` is a text. A damaged or hand-altered `incidents.json` may hold
one that is not an object, or whose `kind` is missing, null, not a text or the empty text. Every reader of a store
reads a rank's report through `read_server_report`, which takes such incidents out and lists them once under
`not_checked` as `incidents_not_read`, counted and named by their shape in words of ours: no reader counts one as an
incident, prints any value of one, or reads the run healthy over one. Before Dec 26, 2026 one with no kind, or with a
kind that is a list or an object, was left out of the all-ranks view without a word (the run read healthy) while a
reader of that rank alone counted it as an incident; one whose kind was null, a number or empty was listed as an
incident of that kind, its values printed; one that is not an object was left out by every reader without a word.

The readers: the run's command line (`--rank all`, its text and its evidence file), the sealed report of that file,
the watcher of the run and of the rank, `runs` (text and `--json`), `compare` (the run and its rank 1) and the MCP
tools `list_runs`, `compare_runs` (the run and its rank 1), `get_all_ranks_status`, `list_incidents`, `get_incident`
and `get_run_summary`. The reports and the
status are written by hand and no part is read, so none needs `pyarrow` or the server binary.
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

PRIVATE = "/home/someone/private/run-d"
PLANTED = "api_key=planted-value-123"
WORD = "zqplantedword"
FOREIGN = (PRIVATE, "planted-value-123", WORD)
NAN = {"kind": "non_finite", "step": 5, "layers": ["a"], "grads": []}
CHECK = "incidents_not_read"

SHAPES = {
    "no kind": ({"step": 6, "layers": [PRIVATE], "note": f"{PLANTED} {WORD}"}, "no kind"),
    "a null kind": ({"kind": None, "step": 6, "note": f"{PRIVATE} {PLANTED} {WORD}"}, "no kind"),
    "a number kind": ({"kind": 7, "step": 6, "note": f"{PRIVATE} {PLANTED} {WORD}"}, "a kind that is not a text"),
    "a true kind": ({"kind": True, "step": 6, "note": f"{PRIVATE} {WORD}"}, "a kind that is not a text"),
    "a list kind": ({"kind": [PRIVATE, PLANTED, WORD], "step": 6}, "a kind that is not a text"),
    "an object kind": ({"kind": {"path": PRIVATE, "key": PLANTED, "word": WORD}, "step": 6},
                       "a kind that is not a text"),
    "an empty kind": ({"kind": "", "step": 6, "note": f"{PRIVATE} {PLANTED} {WORD}"}, "an empty kind"),
    "a text": (f"{PRIVATE} {PLANTED} {WORD}", "not an object"),
    "a number": (12, "not an object"),
    "a list": ([PRIVATE, PLANTED, WORD], "not an object"),
}


def one(rank: int, words: str) -> str:
    return (f"an incident of rank {rank}'s stored report (attempt 1) could not be read ({words}), so it is not listed"
            " and what it reports is not checked")


def entry(rank: int, reason: str) -> dict:
    return {"check": CHECK, "rank": rank, "attempt": 1, "reason": reason}


def _report(run: str, rank: int, incidents: list) -> dict:
    return {"schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": rank, "attempt": 1,
            "last_step": 9, "steps": 10, "incidents": incidents, "checked": list(ev.SERVER_KINDS),
            "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 10), []),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN}}


def _run(store: Path, run: str, incidents: dict[int, list]) -> Path:
    """A finished run of two ranks whose reports hold `incidents` by rank, each current through step 9."""
    folder = store / "runs" / run
    for rank in (0, 1):
        attempt = folder / f"rank={rank}" / "attempt=1"
        attempt.mkdir(parents=True)
        (attempt / "part-00000000-00000009.parquet").write_bytes(b"")
        (attempt.parent / "incidents.json").write_text(json.dumps(_report(run, rank, incidents.get(rank, []))))
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": run, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [], "pauses": {},
        "recommended_silent_seconds": None, "incidents": [],
        "ranks": [{"rank": rank, "attempt": 1, "last_step": 9, "phase": "train", "state": "active", "severity": None,
                   "stream": "open"} for rank in (0, 1)]}))
    return folder


def _command(monkeypatch, capsys, *args: str) -> str:
    """`python -m tensorquill ...` in this process: what it printed."""
    monkeypatch.setattr(sys, "argv", ["tensorquill", *map(str, args)])
    capsys.readouterr()
    ev.main()
    return capsys.readouterr().out


def _without_foreign_values(said: list) -> None:
    text = json.dumps(said, default=str)
    assert not [value for value in FOREIGN if value in text], [value for value in FOREIGN if value in text]


def _mcp(run: Path, tool: str, arguments: dict) -> dict:
    return mcp_server.call_tool(mcp_server.Source(run), 1, {"name": tool, "arguments": arguments})["result"]


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside a NaN"])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_reader_lists_an_unreadable_stored_incident_as_not_checked(tmp_path, monkeypatch, capsys, shape, beside):
    """Rank 1's report holds the unreadable incident, alone or after a NaN at step 5; rank 0's holds nothing."""
    incident, words = SHAPES[shape]
    store = tmp_path / "store"
    run = _run(store, "damaged", {1: [NAN, incident] if beside else [incident]})
    other = _run(store, "other", {})
    want = entry(1, one(1, words))
    state = "unhealthy" if beside else "degraded"
    count = 1 if beside else 0
    said: list = []

    # The rank's report as every reader reads it, the judge's first look among them.
    look = read_server_report(run / "rank=1")
    assert look["state"] == "current" and look["report"]["not_checked"] == [want]
    assert [i["kind"] for i in look["report"]["incidents"]] == (["non_finite"] if beside else [])

    # The run's command line: the all-ranks view, its text and its evidence file.
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, run, "--rank", "all", "-o", out)
    view = json.loads(out.read_text())
    said += [text, view]
    assert [e.get("not_checked") for e in view["ranks"]] == [None, [want]]
    assert view["run_state"]["state"] == state
    assert {"state": "degraded", "code": "not_checked", "checks": [CHECK], "detail": f"not checked: {CHECK}"} \
        in view["run_state"]["reasons"]
    assert [(g["kind"], g["step"], g["ranks"]) for g in view["incident_groups"]] == ([("non_finite", 5, [1])] if beside else [])
    assert f"Not checked on rank 1 ({CHECK}): {want['reason']}" in text.splitlines(), text
    assert f"Run state: {state}" in text

    # The sealed report of that evidence file, which get_run_summary projects.
    report = evidence_report._summary(view, generated_at_utc="2026-12-26T13:00:00Z")
    said.append(report)
    assert {"check": CHECK, "source": "not_checked", "reason": want["reason"], "detail": None} \
        in report["coverage"]["degraded_required_checks"]
    assert report["progress"]["run_state"]["state"] == state

    # The watcher of the run and of rank 1 alone.
    lines: list[str] = []
    ev.watch(run, tmp_path / "watched.json", interval=0.0, polls=1, rank="all",
             on_update=lambda evidence, path: lines.append(ev.incident_summary(evidence) + "\n" + ev.run_state_line(evidence)))
    said.append(lines)
    assert f"Not checked on rank 1 ({CHECK}): {want['reason']}" in lines[-1].splitlines()
    assert f"Run state: {state}" in lines[-1] and (f"not checked: {CHECK}" in lines[-1]) is not beside
    rank_alone: list[dict] = []
    ev.watch(run / "rank=1", tmp_path / "rank1.json", interval=0.0, polls=1,
             on_update=lambda evidence, path: rank_alone.append(evidence))
    said.append(rank_alone)
    assert rank_alone[-1]["not_checked"] == [want] and rank_alone[-1]["run_state"]["state"] == state
    assert [i["kind"] for i in rank_alone[-1]["incidents"]] == (["non_finite"] if beside else [])

    # `runs`, text and JSON.
    listed = _command(monkeypatch, capsys, "runs", store)
    rows = json.loads(_command(monkeypatch, capsys, "runs", store, "--json"))
    said += [listed, rows]
    assert state in next(line for line in listed.splitlines() if line.strip().startswith("damaged")).split()
    assert {r["run_id"]: r["run_state"] for r in rows} == {"damaged": state, "other": "healthy"}

    # `compare`, the run and its rank 1.
    for extra in ((), ("--rank", "1")):
        result = tmp_path / f"compare{len(extra)}.json"
        said.append(_command(monkeypatch, capsys, "compare", run, other, *extra, "-o", result))
        mine = json.loads(result.read_text())
        said.append(mine)
        a = next(r for r in mine["runs"] if r["label"] == "A")
        assert (a["run_state"], a["incidents"]) == (state, count), a

    # The MCP tools.
    row = next(r for r in mcp_server.list_runs(mcp_server.Source(run), {})["runs"] if r["run_id"] == "damaged")
    assert row["run_state"] == state
    for arguments in ({"runs": ["damaged", "other"]}, {"runs": ["damaged", "other"], "rank": 1}):
        reply = _mcp(run, "compare_runs", arguments)
        said.append(reply)
        a = json.loads(reply["content"][0]["text"])["runs"][0]
        assert (a["label"], a["run_state"], a["incidents"]) == ("A", state, count), a
    for tool in ("get_all_ranks_status", "list_incidents"):
        reply = _mcp(run, tool, {})
        said.append(reply)
        answer = json.loads(reply["content"][0]["text"])
        assert answer["run_state"]["state"] == state and {**want, "ranks": "1"} in answer["not_checked"], answer
    assert json.loads(_mcp(run, "list_incidents", {})["content"][0]["text"])["incident_count"] == count
    summary = _mcp(run, "get_run_summary", {})
    said.append(summary)
    answer = json.loads(summary["content"][0]["text"])
    assert answer["progress"]["run_state"]["state"] == state
    assert want["reason"] in json.dumps(answer["coverage"]["degraded_required_checks"])
    reply = _mcp(run, "get_incident", {"id": "non_finite@5"})
    said.append(reply)
    assert reply["isError"] is not beside
    assert ("The incidents here are: none." in reply["content"][0]["text"]) is not beside
    _without_foreign_values(said)


def test_the_readable_incidents_beside_unreadable_ones_read_exactly_as_without_them(tmp_path):
    """The all-ranks view of a store whose reports also hold unreadable incidents equals that of the same store
    without them, but for rank 1's entry and the run state's reason that names it."""
    readable = {0: [NAN], 1: [dict(NAN), {**NAN, "step": 7, "layers": ["b"]}]}
    views, status = {}, None
    for name, extra in (("without", []), ("with", [incident for incident, _ in SHAPES.values()])):
        run = _run(tmp_path / name, "r", {0: readable[0], 1: [*readable[1], *extra]})
        status = status or (run / "watchdog.json").read_text()
        (run / "watchdog.json").write_text(status)
        view = {k: v for k, v in ev.all_ranks_evidence(run).items() if k not in ("written_at_ms", "run_folder")}
        views[name] = json.loads(json.dumps(view).replace(str(tmp_path / name), "<store>"))
    with_them = views["with"]
    (gap,) = with_them["ranks"][1].pop("not_checked")
    assert gap == entry(1, "10 incidents of rank 1's stored report (attempt 1) could not be read (2 with no kind, 4 with"
                           " a kind that is not a text, 1 with an empty kind, 3 not an object), so they are not listed"
                           " and what they report is not checked")
    reason = {"state": "degraded", "code": "not_checked", "checks": [CHECK], "detail": f"not checked: {CHECK}"}
    with_them["run_state"]["reasons"].remove(reason)
    assert with_them == views["without"]
    assert [(g["kind"], g["step"], g["ranks"]) for g in with_them["incident_groups"]] == [
        ("non_finite", 5, [0, 1]), ("non_finite", 7, [1])]


def test_each_rank_lists_its_own_unreadable_incidents(tmp_path, monkeypatch, capsys):
    """Two ranks, each with its own: one entry a rank, each naming its rank, in every reader that lists them."""
    run = _run(tmp_path / "store", "r", {0: [SHAPES["a text"][0]], 1: [SHAPES["no kind"][0], SHAPES["a list kind"][0]]})
    wants = [entry(0, one(0, "not an object")),
             entry(1, "2 incidents of rank 1's stored report (attempt 1) could not be read (1 with no kind, 1 with a"
                      " kind that is not a text), so they are not listed and what they report is not checked")]
    out = tmp_path / "all.json"
    text = _command(monkeypatch, capsys, run, "--rank", "all", "-o", out)
    view = json.loads(out.read_text())
    assert [e["not_checked"] for e in view["ranks"]] == [[wants[0]], [wants[1]]]
    assert view["run_state"]["state"] == "degraded" and view["incident_groups"] == []
    for rank, want in enumerate(wants):
        assert f"Not checked on rank {rank} ({CHECK}): {want['reason']}" in text.splitlines(), text
    answer = json.loads(_mcp(run, "list_incidents", {})["content"][0]["text"])
    assert [item for item in answer["not_checked"] if item["check"] == CHECK] == [
        {**wants[0], "ranks": "0"}, {**wants[1], "ranks": "1"}]
    report = evidence_report._summary(view, generated_at_utc="2026-12-26T13:00:00Z")
    assert [item["reason"] for item in report["coverage"]["degraded_required_checks"]] == [w["reason"] for w in wants]
    _without_foreign_values([text, view, answer, report])


def test_an_incidents_list_that_is_no_list_is_still_refused_and_a_later_kind_is_still_listed(tmp_path):
    """Two shapes read otherwise, as before: a report whose `incidents` is no list is not a report this version can
    read (the rank is unknown), and an incident whose kind is a text this version does not know is a later judge's,
    listed as an incident."""
    run = _run(tmp_path / "store", "r", {1: [{"kind": "a_later_kind", "step": 6, "sentence": "said by a later judge"}]})
    report = json.loads((run / "rank=0" / "incidents.json").read_text())
    report["incidents"] = {"kind": PRIVATE}
    (run / "rank=0" / "incidents.json").write_text(json.dumps(report))
    look = read_server_report(run / "rank=0")
    assert (look["state"], look["reason"]) == ("unusable", "incidents.json is not a report this version can read")
    later = read_server_report(run / "rank=1")
    assert "not_checked" not in later["report"] and [i["kind"] for i in later["report"]["incidents"]] == ["a_later_kind"]
    view = ev.all_ranks_evidence(run)
    assert view["unknown_ranks"] == [0] and [g["kind"] for g in view["incident_groups"]] == ["a_later_kind"]
    assert CHECK not in json.dumps(view)


def test_the_sealed_report_lists_a_ranks_other_entry_once_after_its_incidents_not_read_entry(tmp_path):
    """Rank 1's report holds an unreadable incident and a `columns_not_read` entry of its own: the sealed report lists
    the `incidents_not_read` entry where it listed it before, then the rank's other check once, which the run state
    counts too."""
    run = _run(tmp_path / "store", "r", {1: [SHAPES["no kind"][0]]})
    path = run / "rank=1" / "incidents.json"
    report = json.loads(path.read_text())
    report["not_checked"] = [{"check": "columns_not_read", "kinds": ["grad_spike"], "reason": "a column could not be read"}]
    path.write_text(json.dumps(report))
    summary = evidence_report._summary(ev.all_ranks_evidence(run), generated_at_utc="2026-12-26T13:00:00Z")
    bucket = summary["coverage"]["degraded_required_checks"]
    assert [(item["check"], item["source"]) for item in bucket] == [(CHECK, "not_checked"),
                                                                    ("columns_not_read", "not_checked")]
    assert bucket[1]["reason"] == "a column could not be read" and all(
        set(item) == {"check", "source", "reason", "detail"} for item in bucket)
    assert "columns_not_read" in {check for reason in summary["progress"]["run_state"]["reasons"]
                                  for check in reason.get("checks") or ()}
    answer = json.loads(_mcp(run, "get_run_summary", {})["content"][0]["text"])
    assert answer["coverage"]["degraded_required_checks"] == bucket


def test_the_shapes_are_counted_in_a_fixed_order_whatever_the_report_holds_first(tmp_path):
    """An incident that is not an object, then an empty kind, then one with no kind: the reason names the shapes in its
    fixed order, not in the report's."""
    run = _run(tmp_path / "store", "r", {1: [SHAPES["a number"][0], SHAPES["an empty kind"][0], SHAPES["no kind"][0]]})
    (entry,) = ev.all_ranks_evidence(run)["ranks"][1]["not_checked"]
    assert entry["reason"] == ("3 incidents of rank 1's stored report (attempt 1) could not be read (1 with no kind, 1 with"
                               " an empty kind, 1 not an object), so they are not listed and what they report is not checked")


def test_a_saved_rank_retains_both_the_status_and_its_own_unreadable_incidents(tmp_path):
    run = _run(tmp_path / "store", "r", {1: [SHAPES["no kind"][0]]})
    path = run / "watchdog.json"
    status = json.loads(path.read_text())
    status["incidents"] = [SHAPES["a text"][0]]
    path.write_text(json.dumps(status))
    saved = tmp_path / "watched.json"
    ev.watch(run / "rank=1", saved, interval=0.0, polls=1)
    evidence = json.loads(saved.read_text())
    reasons = [one(1, "no kind"), "an incident of the run's progress status (watchdog.json) could not be read"
               " (not an object), so it is not listed and what it reports is not checked"]
    assert [e["reason"] for e in evidence["not_checked"] if e["check"] == CHECK] == reasons
    report = evidence_report._summary(evidence, generated_at_utc="2026-12-26T13:00:00Z")
    bucket = report["coverage"]["degraded_required_checks"]
    assert [e["reason"] for e in bucket if e["check"] == CHECK] == reasons
    assert json.loads(_mcp(saved, "get_run_summary", {})["content"][0]["text"])["coverage"] == report["coverage"]
    evidence["not_checked"].extend([*evidence["not_checked"], {"check": CHECK, "reason": []}])
    repeated = evidence_report._summary(evidence, generated_at_utc="2026-12-26T13:00:00Z")
    assert [e["reason"] for e in repeated["coverage"]["degraded_required_checks"] if e["check"] == CHECK] == [
        *reasons, []]
    _without_foreign_values([report, repeated])


def test_an_unnamed_rank_check_counts_once_in_the_degraded_report(tmp_path):
    run = _run(tmp_path / "store", "r", {})
    for rank, check in enumerate((None, [WORD])):
        path = run / f"rank={rank}" / "incidents.json"
        own = json.loads(path.read_text())
        own["not_checked"] = [{"check": check, "reason": "unavailable"}]
        path.write_text(json.dumps(own))
    view = ev.all_ranks_evidence(run)
    expected = [{"check": None, "reason": "unavailable", "source": "not_checked", "detail": None}]
    assert view["run_state"]["state"] == "degraded"
    also = {"not_checked_by_rank": [{"rank": 1, "not_checked": [{"check": [WORD], "reason": "unavailable"}]}]}
    for evidence in (view, {**view, **also, "ranks": []}, {**view, **also}):
        report = evidence_report._summary(evidence, generated_at_utc="2026-12-26T13:00:00Z")
        assert report["coverage"]["degraded_required_checks"] == expected
        assert "Degraded or unavailable required checks:** `1`" in evidence_report._markdown(report)
        assert "Recover the check None" not in json.dumps(report)
        assert WORD not in json.dumps(report)
    answer = json.loads(_mcp(run, "get_run_summary", {})["content"][0]["text"])
    assert answer["coverage"]["degraded_required_checks"] == expected


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside a NaN"])
def test_combining_saved_rank_evidence_counts_unreadable_incidents_once_per_rank(beside):
    from tensorquill.evidence_all_ranks import combine_rank_evidence

    ranks = {0: _report("r", 0, [SHAPES["no kind"][0]]),
             1: _report("r", 1, [SHAPES["a list kind"][0], SHAPES["a text"][0], *([NAN] if beside else [])])}
    original = json.dumps(ranks)
    view = combine_rank_evidence(ranks)
    assert json.dumps(ranks) == original
    assert [g["kind"] for g in view["incident_groups"]] == (["non_finite"] if beside else [])
    assert view["run_state"]["state"] == ("unhealthy" if beside else "degraded")
    reasons = ["an incident of rank 0's saved evidence could not be read (no kind), so it is not listed and what"
               " it reports is not checked",
               "2 incidents of rank 1's saved evidence could not be read (1 with a kind that is not a text, 1 not an"
               " object), so they are not listed and what they report is not checked"]
    assert view["not_checked_by_rank"] == [
        {"rank": n, "not_checked": [{"check": CHECK, "rank": n, "reason": reason}]} for n, reason in enumerate(reasons)]
    _without_foreign_values(view)


@pytest.mark.parametrize("shape", ["no kind", "a list kind"])
def test_the_run_listing_keeps_a_gap_in_a_saved_ranks_incidents(tmp_path, shape):
    import tensorquill

    for rank in (0, 1):
        path = tmp_path / f"r.rank{rank}.jsonl"
        path.write_text(json.dumps({"schema_version": 1, "run_id": "r", "rank": rank, "step": 9}) + "\n")
        evidence = {**_report("r", rank, [SHAPES[shape][0]] if rank else []),
                    "run_state": {"state": "healthy", "reasons": []}}
        path.with_suffix(".evidence.json").write_text(json.dumps(evidence))
    row, = tensorquill.list_runs(tmp_path)
    assert row["run_state"] == "degraded"
    _without_foreign_values(row)


@pytest.mark.parametrize("shape", ["no kind", "a list kind", "a text"])
@pytest.mark.parametrize("beside", [False, True])
def test_a_single_saved_ranks_damaged_entry_is_never_counted_or_named(tmp_path, shape, beside):
    import tensorquill

    path = tmp_path / "r.rank0.jsonl"
    path.write_text(json.dumps({"schema_version": 1, "run_id": "r", "rank": 0, "step": 9}) + "\n")
    incident = SHAPES[shape][0]
    evidence = {**_report("r", 0, [incident, *([NAN] if beside else [])]), "run_state": {"state": "healthy", "reasons": []}}
    path.with_suffix(".evidence.json").write_text(json.dumps(evidence))
    row, = tensorquill.list_runs(tmp_path)
    _without_foreign_values(row)
    assert row["run_state"] == ("unhealthy" if beside else "degraded")
    assert sum(row["incidents"].values()) == int(beside)
    assert (row["first_incident"] or {}).get("kind") == ("non_finite" if beside else None)


def test_a_shared_records_files_saved_report_never_lists_an_invalid_kind(tmp_path):
    import tensorquill

    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps({"schema_version": 1, "run_id": "r", "rank": n, "step": 9}) + "\n"
                            for n in (0, 1)))
    evidence = {**_report("r", 0, [SHAPES["a list kind"][0], NAN]), "run_state": {"state": "unhealthy", "reasons": []}}
    path.with_suffix(".evidence.json").write_text(json.dumps(evidence))
    row, = tensorquill.list_runs(tmp_path)
    _without_foreign_values(row)
    assert row["run_state"] == "unhealthy" and row["first_incident"]["kind"] == "non_finite"
    assert sum(row["incidents"].values()) == 1
