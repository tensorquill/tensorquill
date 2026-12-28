"""An incident of the run's progress status that cannot be read, read through every reader of the all-ranks view: one
run-level entry, the same everywhere.

A server writes every run-level incident of `watchdog.json` as an object whose `kind` is a text. A damaged or
hand-altered status may hold one that is not an object, or whose `kind` is missing, null, not a text or the empty text.
Both builders of the all-ranks view take the status's incidents through `_status_incidents`, which leaves such an entry
out and lists it once under the view's own `not_checked` as `incidents_not_read`, counted and named by its shape in the
words a rank's stored report uses (`test_stored_incident_not_read.py`), with no rank: no reader counts one as an
incident, prints any value of one, or reads the run healthy over one. Before Dec 26, 2026 one that is not an object
ended the view with a `TypeError` or a `ValueError`, one with no kind was listed as an incident of kind None, and one
whose kind was a list was listed with that list as its kind.

A rank's evidence built from its stored report and the status (`_report_evidence`: `compare --rank N`, the watcher
of one rank's folder, the row `runs` gives a run of one rank, and `compare` of a run some of whose ranks are not
current) takes the status's incidents through the same function: the rank's evidence holds the same entry and reads
degraded, and `compare`'s combined evidence lists it once, for the run, and under no rank. Before Dec 26, 2026 those
readers ended with the same error, and listed an entry with no kind as an incident of kind None.

The store is written by hand, or by a real server (two ranks of ten steps each, the judge's reports put through its
intake, the server stopped), whose `watchdog.json` is then altered. The readers: the run's command line (`--rank
all`, its text and its evidence file), the sealed report (`tensorquill report`, its JSON and its Markdown), the
watcher of the run, the MCP tools `get_all_ranks_status`, `list_incidents` and `get_run_summary`, and the readers of
one rank's evidence above.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import compare, evidence_report, mcp_server
from tensorquill.evidence_all_ranks import combine_rank_evidence

import _store_server as server_of

PRIVATE = "/home/someone/private/run-d"
PLANTED = "api_key=planted-value-123"
WORD = "zqplantedword"
FOREIGN = (PRIVATE, "planted-value-123", WORD)
CHECK = "incidents_not_read"
READABLE = {"kind": "rank_silent", "step": 7, "ranks": [{"rank": 1, "state": "silent", "last_step": 7, "attempt": 1}],
            "other_ranks": [{"rank": 0, "state": "active", "last_step": 9, "attempt": 1}], "missing_ranks": [],
            "newest_step": 9, "severity": "warning", "assessment": "suspected_hang", "world_size": 2}
NAN = {"kind": "non_finite", "step": 5, "layers": ["a"], "grads": []}

SHAPES = {
    "no kind": {"step": 6, "layers": [PRIVATE], "note": f"{PLANTED} {WORD}"},
    "a kind that is not a text": {"kind": [PRIVATE, PLANTED, WORD], "step": 6, "note": f"{PRIVATE} {WORD}"},
    "an empty kind": {"kind": "", "step": 6, "note": f"{PRIVATE} {PLANTED} {WORD}"},
    "not an object": f"{PRIVATE} {PLANTED} {WORD}",
}

needs_pyarrow = pytest.mark.skipif(importlib.util.find_spec("pyarrow") is None, reason="pyarrow is not installed")


def one(words: str) -> str:
    return (f"an incident of the run's progress status (watchdog.json) could not be read ({words}), so it is not listed"
            " and what it reports is not checked")


def _report(run: str, rank: int, incidents: list) -> dict:
    return {"schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": rank, "attempt": 1,
            "last_step": 9, "steps": 10, "incidents": incidents, "checked": list(ev.SERVER_KINDS),
            "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 10), []),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN}}


def _by_hand(store: Path, name: str = "r") -> Path:
    """A finished run of two ranks, each report current through step 9, written by hand."""
    folder = store / "runs" / name
    for rank in (0, 1):
        attempt = folder / f"rank={rank}" / "attempt=1"
        attempt.mkdir(parents=True)
        (attempt / "part-00000000-00000009.parquet").write_bytes(b"")
        (attempt.parent / "incidents.json").write_text(json.dumps(_report(name, rank, [])))
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": name, "summary": "active", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "world_size": 2, "missing_ranks": [], "pauses": {},
        "recommended_silent_seconds": None, "incidents": [],
        "ranks": [{"rank": rank, "attempt": 1, "last_step": 9, "phase": "train", "state": "active", "severity": None,
                   "stream": "open"} for rank in (0, 1)]}))
    return folder


@pytest.fixture(scope="module")
def served(tmp_path_factory) -> Path:
    """A run a real server wrote: two ranks of ten steps each and the judge's reports put through its intake."""

    base = tmp_path_factory.mktemp("served")
    store = base / "store"
    with server_of.Server(store, base / "state", judge=True) as server:
        for rank in (0, 1):
            server_of.put(server.endpoint, "r", rank, list(range(10)))
        assert server_of.until(lambda: all(server_of.stored(store, "r", rank) == list(range(10)) for rank in (0, 1)))
        for rank in (0, 1):
            judged = {**server_of.report("r", rank, 1, 9), **_report("r", rank, [])}
            assert server_of.judge_put(server, "r", rank, judged) == 204
        folder = store / "runs" / "r"
        assert server_of.until(lambda: all((folder / f"rank={rank}" / "incidents.json").exists() for rank in (0, 1)))
    assert ev.all_ranks_evidence(folder)["run_state"]["state"] == "healthy"
    return folder


@pytest.fixture(params=["by hand", pytest.param("by a real server", marks=[server_of.needs_server, needs_pyarrow])])
def run(request, tmp_path) -> Path:
    if request.param == "by hand":
        return _by_hand(tmp_path / "store")
    shutil.copytree(request.getfixturevalue("served").parent.parent, tmp_path / "store")
    return tmp_path / "store" / "runs" / "r"


def _status(run: Path, incidents: list) -> None:
    status = json.loads((run / "watchdog.json").read_text())
    status["incidents"] = incidents
    (run / "watchdog.json").write_text(json.dumps(status))


def _command(monkeypatch, capsys, *args) -> str:
    monkeypatch.setattr(sys, "argv", ["tensorquill", *map(str, args)])
    capsys.readouterr()
    ev.main()
    return capsys.readouterr().out


def _mcp(run: Path, tool: str) -> dict:
    reply = mcp_server.call_tool(mcp_server.Source(run), 1, {"name": tool, "arguments": {}})["result"]
    assert reply.get("isError") is not True, reply
    return json.loads(reply["content"][0]["text"])


def _readers(tmp_path: Path, monkeypatch, capsys, run: Path) -> dict:
    """What every reader of the all-ranks view says of `run`."""
    said: dict = {}
    out = tmp_path / "all.json"
    said["text"] = _command(monkeypatch, capsys, run, "--rank", "all", "-o", out)
    said["view"] = json.loads(out.read_text())
    (tmp_path / "sealed").mkdir()
    assert evidence_report._main([str(run), "-o", str(tmp_path / "sealed") + "/"]) == 0
    said["report"] = json.loads(next((tmp_path / "sealed").glob("*.report.json")).read_text())
    said["markdown"] = next((tmp_path / "sealed").glob("*.report.md")).read_text()
    watched: list = []
    ev.watch(run, tmp_path / "watched.json", interval=0.0, polls=1, rank="all",
             on_update=lambda evidence, path: watched.append((evidence, ev.incident_summary(evidence))))
    said["watched"], said["watched_text"] = watched[-1]
    for tool in ("get_all_ranks_status", "list_incidents", "get_run_summary"):
        said[tool] = _mcp(run, tool)
    return said


def _same_entry_everywhere(said: dict, want: dict) -> None:
    """Every reader gives `want`, once, as its own form of a run-level `not_checked` entry."""
    line = f"Not checked ({CHECK}): {want['reason']}"
    assert [item for item in said["view"]["not_checked"] if item["check"] == CHECK] == [want]
    assert said["text"].splitlines().count(line) == 1, said["text"]
    assert [item for item in said["watched"]["not_checked"] if item["check"] == CHECK] == [want]
    assert said["watched_text"].splitlines().count(line) == 1
    sealed = {"check": CHECK, "source": "not_checked", "reason": want["reason"], "detail": None}
    for report in (said["report"], said["get_run_summary"]):
        assert report["coverage"]["degraded_required_checks"].count(sealed) == 1, report["coverage"]
    assert said["markdown"].splitlines().count(
        f"  - {evidence_report._md(CHECK)}: {evidence_report._md(want['reason'])}") == 1
    for tool in ("get_all_ranks_status", "list_incidents"):
        assert [item for item in said[tool]["not_checked"] if "ranks" not in item] == [want], said[tool]
    reason = {"state": "degraded", "code": "not_checked", "checks": [CHECK], "detail": f"not checked: {CHECK}"}
    for view in (said["view"], said["watched"], said["get_all_ranks_status"]):
        assert reason in view["run_state"]["reasons"]


def _without_foreign_values(said) -> None:
    text = json.dumps(said, default=str)
    assert not [value for value in FOREIGN if value in text], [value for value in FOREIGN if value in text]


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside a readable one"])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_reader_lists_an_unreadable_status_incident_as_not_checked(tmp_path, monkeypatch, capsys, run, shape,
                                                                          beside):
    """The status holds the unreadable incident, alone or after a readable `rank_silent` (an observation, which leaves
    the run healthy): the view does not end, the run-level entry names its shape, the run reads degraded, the readable
    one is listed as without it, and no value of the entry is said."""
    if beside:
        _status(run, [READABLE])
        without = {k: v for k, v in ev.all_ranks_evidence(run).items() if k not in ("written_at_ms",)}
    _status(run, [READABLE, SHAPES[shape]] if beside else [SHAPES[shape]])
    said = _readers(tmp_path, monkeypatch, capsys, run)
    _same_entry_everywhere(said, {"check": CHECK, "reason": one(shape)})
    view = said["view"]
    assert [i["kind"] for i in view["run_incidents"]] == (["rank_silent"] if beside else [])
    if beside:
        assert view["run_incidents"] == without["run_incidents"] and without["run_state"]["state"] == "healthy"
    assert view["run_state"]["state"] == "degraded" and "Run state: degraded" in said["text"]
    _without_foreign_values(said)


def test_several_unreadable_status_incidents_are_one_entry_counted_in_a_fixed_order_by_every_reader(
        tmp_path, monkeypatch, capsys, run):
    """The status holds a number, an empty kind, a list kind, a null kind and a text, then a readable incident, and
    rank 1's report an unreadable incident of its own: the run's entry counts the five in the fixed order of the
    shapes, not the file's, beside the rank's entry, each once in every reader."""
    report = json.loads((run / "rank=1" / "incidents.json").read_text())
    (run / "rank=1" / "incidents.json").write_text(json.dumps({**report, "incidents": [NAN, {"step": 6}]}))
    _status(run, [12, SHAPES["an empty kind"], SHAPES["a kind that is not a text"], {"kind": None, "note": PRIVATE},
                  SHAPES["not an object"], READABLE])
    said = _readers(tmp_path, monkeypatch, capsys, run)
    want = {"check": CHECK, "reason": "5 incidents of the run's progress status (watchdog.json) could not be read (1 with"
                                      " no kind, 1 with a kind that is not a text, 1 with an empty kind, 2 not an"
                                      " object), so they are not listed and what they report is not checked"}
    _same_entry_everywhere(said, want)
    rank = ("an incident of rank 1's stored report (attempt 1) could not be read (no kind), so it is not listed and"
            " what it reports is not checked")
    assert [item["reason"] for item in said["report"]["coverage"]["degraded_required_checks"]
            if item["check"] == CHECK] == [want["reason"], rank]
    assert [i["kind"] for i in said["view"]["run_incidents"]] == ["rank_silent"]
    assert [(g["kind"], g["step"], g["ranks"]) for g in said["view"]["incident_groups"]] == [("non_finite", 5, [1])]
    _without_foreign_values(said)


def test_the_ranks_put_together_take_the_status_s_incidents_alike(run):
    """`combine_rank_evidence`, which a judge and `report --recompute` build the view with, given the same status:
    the readable incident listed, the unreadable ones in one run-level entry, and the run degraded for it."""
    _status(run, [READABLE, 12, {"step": 3, "note": PRIVATE}])
    status = json.loads((run / "watchdog.json").read_text())
    ranks = {n: {"incidents": [], "last_step": 9, "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 10), [])}
             for n in (0, 1)}
    combined = combine_rank_evidence(ranks, status=status, status_expected=True)
    want = {"check": CHECK, "reason": "2 incidents of the run's progress status (watchdog.json) could not be read (1"
                                      " with no kind, 1 not an object), so they are not listed and what they report"
                                      " is not checked"}
    assert combined["not_checked"] == [want]
    assert [i["kind"] for i in combined["run_incidents"]] == ["rank_silent"]
    assert {"state": "degraded", "code": "not_checked", "checks": [CHECK], "detail": f"not checked: {CHECK}"} \
        in combined["run_state"]["reasons"]
    _without_foreign_values(combined)


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside a readable one"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_rank_s_evidence_from_its_report_lists_an_unreadable_status_incident_as_not_checked(
        tmp_path, monkeypatch, capsys, run, shape, beside):
    """The watcher of rank 1's folder and `compare --rank 1`, which build the rank's evidence from its report and the
    status: neither ends, the entry is not an incident, the rank reads degraded with the one entry, and the readable
    incident beside it is listed for the rank as without it."""
    other = _by_hand(run.parent.parent, "o")
    if beside:
        _status(run, [READABLE])
        without: list = []
        ev.watch(run / "rank=1", tmp_path / "without.json", interval=0.0, polls=1,
                 on_update=lambda evidence, path: without.append(evidence))
    _status(run, [READABLE, SHAPES[shape]] if beside else [SHAPES[shape]])
    want = {"check": CHECK, "reason": one(shape)}
    watched: list = []
    ev.watch(run / "rank=1", tmp_path / "rank1.json", interval=0.0, polls=1,
             on_update=lambda evidence, path: watched.append((evidence, ev.incident_summary(evidence))))
    evidence, text = watched[-1]
    assert [item for item in evidence["not_checked"] if item["check"] == CHECK] == [want]
    assert evidence["run_state"]["state"] == "degraded"
    assert f"Not checked ({CHECK}): {want['reason']}" in text.splitlines(), text
    assert [i["kind"] for i in evidence["incidents"]] == (["rank_silent"] if beside else [])
    if beside:
        assert evidence["incidents"] == without[-1]["incidents"] and without[-1]["run_state"]["state"] == "healthy"
    said = _command(monkeypatch, capsys, "compare", run, other, "--rank", "1", "-o", tmp_path / "compared.json")
    a = json.loads((tmp_path / "compared.json").read_text())["runs"][0]
    assert (a["label"], a["run_state"], a["incidents"]) == ("A", "degraded", 1 if beside else 0), a
    _without_foreign_values([evidence, text, said, a])


def test_compare_of_a_run_whose_ranks_are_not_all_current_lists_the_status_s_entry_once(tmp_path, monkeypatch, capsys,
                                                                                        run):
    """Rank 0's report stops before its stored steps, so `compare` builds rank 1's evidence from its report and the
    status and puts the ranks together with that status: the status's entry is listed once, for the run, and under no
    rank, and nothing ends."""
    other = _by_hand(run.parent.parent, "o")
    report = json.loads((run / "rank=0" / "incidents.json").read_text())
    (run / "rank=0" / "incidents.json").write_text(json.dumps({**report, "last_step": 5, "steps": 6}))
    _status(run, [READABLE, 12, SHAPES["no kind"]])
    want = {"check": CHECK, "reason": "2 incidents of the run's progress status (watchdog.json) could not be read (1"
                                      " with no kind, 1 not an object), so they are not listed and what they report"
                                      " is not checked"}
    combined = compare.open_run(str(run))["evidence"]
    assert [item for item in combined["not_checked"] if item["check"] == CHECK] == [want]
    assert [item for row in combined.get("not_checked_by_rank") or () for item in row["not_checked"]
            if item["check"] == CHECK] == []
    assert [i["kind"] for i in combined["run_incidents"]] == ["rank_silent"]
    said = _command(monkeypatch, capsys, "compare", run, other, "-o", tmp_path / "compared.json")
    _without_foreign_values([combined, said, (tmp_path / "compared.json").read_text()])


@pytest.mark.parametrize("shape", SHAPES)
def test_runs_lists_a_run_of_one_rank_over_an_unreadable_status_incident(monkeypatch, capsys, run, shape):
    """A run of rank 0 alone, whose row `runs` makes from the view and from the rank's evidence: no end, degraded."""
    shutil.rmtree(run / "rank=1")
    status = json.loads((run / "watchdog.json").read_text())
    status.update(world_size=1, ranks=[entry for entry in status["ranks"] if entry["rank"] == 0], incidents=[SHAPES[shape]])
    (run / "watchdog.json").write_text(json.dumps(status))
    rows = json.loads(_command(monkeypatch, capsys, "runs", run.parent.parent, "--json"))
    assert [(row["run_id"], row["run_state"]) for row in rows] == [("r", "degraded")]
    _without_foreign_values(rows)


def test_compare_keeps_a_rank_s_own_unreadable_incident_under_its_rank_beside_the_status_s_entry(tmp_path, run):
    """Rank 0's report stops before its stored steps and rank 1's report holds an unreadable incident of its own:
    `compare`'s combined evidence lists the status's entry once for the run and rank 1's own entry, with its rank and
    attempt, under rank 1 alone."""
    report = json.loads((run / "rank=0" / "incidents.json").read_text())
    (run / "rank=0" / "incidents.json").write_text(json.dumps({**report, "last_step": 5, "steps": 6}))
    report = json.loads((run / "rank=1" / "incidents.json").read_text())
    (run / "rank=1" / "incidents.json").write_text(json.dumps({**report, "incidents": [{"step": 6}]}))
    _status(run, [12])
    combined = compare.open_run(str(run))["evidence"]
    assert [item for item in combined["not_checked"] if item["check"] == CHECK] == [
        {"check": CHECK, "reason": one("not an object")}]
    assert [(row["rank"], item) for row in combined.get("not_checked_by_rank") or () for item in row["not_checked"]
            if item["check"] == CHECK] == [(1, {
                "check": CHECK, "rank": 1, "attempt": 1,
                "reason": "an incident of rank 1's stored report (attempt 1) could not be read (no kind), so it is not"
                          " listed and what it reports is not checked"})]


@needs_pyarrow
def test_one_rank_from_parts_keeps_status_incidents_and_counts_damaged_entries(tmp_path, monkeypatch, capsys):
    from test_part_column_of_another_type import write_part

    run = _by_hand(tmp_path / "store")
    write_part(run / "rank=0" / "attempt=1", range(10))
    _status(run, [READABLE, SHAPES["no kind"]])
    out = tmp_path / "rank.json"
    _command(monkeypatch, capsys, run / "rank=0", "-o", out)
    evidence = json.loads(out.read_text())
    assert [(i["kind"], i["step"]) for i in evidence["incidents"]] == [("rank_silent", 7)]
    assert [i for i in evidence["not_checked"] if i["check"] == CHECK] == [{"check": CHECK, "reason": one("no kind")}]
    assert evidence["run_state"]["state"] == "degraded"
    _without_foreign_values(evidence)


@pytest.mark.parametrize("listed, attempts", [([], [2]), ([1], [1, 2]), ([2, 2], [2, 2]), ([None], [None])],
                         ids=["fields-only", "earlier-attempt", "two-listed", "attempt-unknown"])
def test_one_rank_does_not_double_count_a_silent_rank_from_status_fields_and_list(listed, attempts):
    silent = {"rank": 1, "state": "silent", "last_step": 7, "attempt": 2, "severity": "warning"}
    status = {"schema_version": 1, "summary": "degraded", "world_size": 2, "missing_ranks": [],
              "ranks": [{"rank": 0, "state": "active", "attempt": 1, "last_step": 9}, silent],
              "incidents": [{**READABLE, "ranks": [{**silent, "attempt": value}]} for value in listed]}
    evidence = ev.build_evidence([{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": 9}],
                                 watchdog=status)
    assert [i["ranks"][0].get("attempt") for i in evidence["incidents"] if i["kind"] == "rank_silent"] == attempts


def test_an_undated_status_incident_gets_no_step_context():
    status = {"schema_version": 1, "ranks": [], "incidents": [{"kind": "a_later_kind"}]}
    evidence = ev.build_evidence([{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": 9,
                                   "scalars": {"loss": 2.0}}], watchdog=status)
    incident, = evidence["incidents"]
    assert incident["kind"] == "a_later_kind" and "step" not in incident and "scalars" not in incident


def test_two_missing_rank_lists_at_the_same_step_are_not_one_status_incident():
    status = {"schema_version": 1, "summary": "degraded", "world_size": 3, "missing_ranks": [1],
              "ranks": [{"rank": 0, "state": "active", "attempt": 1, "last_step": 9}],
              "incidents": [{**READABLE, "step": 9, "ranks": [], "missing_ranks": [2]}]}
    evidence = ev.build_evidence([{"schema_version": 1, "run_id": "r", "rank": 0, "attempt": 1, "step": 9}],
                                 watchdog=status)
    assert [i["missing_ranks"] for i in evidence["incidents"] if i["kind"] == "rank_silent"] == [[2], [1]]


@needs_pyarrow
def test_one_rank_prints_an_undated_status_incident_without_a_scalar_step(tmp_path, monkeypatch, capsys):
    from test_part_column_of_another_type import write_part

    run = _by_hand(tmp_path / "store")
    write_part(run / "rank=0" / "attempt=1", range(10))
    _status(run, [{"kind": "a_later_kind", "scalars": {"loss": {"value": 2.0}}}])
    out = tmp_path / "rank.json"
    text = _command(monkeypatch, capsys, run / "rank=0", "-o", out)
    assert "a_later_kind" in text and "Logged at step" not in text
    incident, = json.loads(out.read_text())["incidents"]
    assert incident["kind"] == "a_later_kind" and "step" not in incident
