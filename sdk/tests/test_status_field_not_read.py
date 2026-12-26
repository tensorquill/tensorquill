"""A field of the run's progress status (`watchdog.json`) that is not of the type the server writes: not read, named,
and listed once as not checked by every reader.

The server writes each field of `watchdog.json` at one type (`server/src/watchdog/status.rs` `run_status`, with
`refresh_seconds` and `run_state` from `server/src/ingest/statuses.rs` and the judge's keys from
`server/src/ingest/judge_intake.rs`). A status damaged by hand or by a disk can hold another, and before Dec 26, 2026
the readers then ended with a `TypeError` or worse: a rank entry whose `rank` is a list or an object, a `run_state`
whose `reasons` is a number, a stopped rank whose `last_step` is not a number, a `duplicate_batches` with a `kind` of
its own (also listed as an incident of that kind, which read the run unhealthy), and `pauses` or
`recommended_silent_seconds` of another type. A field that could not be used was also passed over without a word: a
finished run read healthy over an `incidents`, a `duplicate_batches`, a rank entry, a `rank`, a `missing_ranks`, a
`missing_ranks_omitted` or a `world_size` it could not read.

`read_watchdog`, the one function every reader takes a status from, now keeps each field only at the type the server
writes, and names what it dropped (`not_read`) from a fixed vocabulary that never holds a value of the file. Every
reader lists one run-level `not_checked` entry with check `status` for them, the run reads degraded, and
`job_stalled` and `rank_silent` (and `duplicate_batches` in the all-ranks view) read unavailable when a field they are
judged from is named. The texts the server copies from a sender (a rank's `phase`, its capture stop's `reason`, its
`liveness_reason`, the texts of its `ended`, and the phase names of `pauses`) go through the shared cleaner
(`manifest.sanitize_text`) there, once.

The store is written by hand, or by a real server, whose `watchdog.json` is then altered.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

from tensorquill import evidence as ev
from tensorquill import compare, evidence_report, evidence_status, mcp_server
from tensorquill.evidence_all_ranks import combine_rank_evidence
from tensorquill.evidence_liveness import detect_watchdog_incidents

import _store_server as server_of

PRIVATE = "/home/someone/private/run-e"
PLANTED = "api_key=d705-planted-value"
WORD = "zqfieldword"
FOREIGN = (PRIVATE, "d705-planted-value", WORD)
CHECK = "status"
LIVENESS = ("job_stalled", "rank_silent")
TEXT = f"{PRIVATE} {PLANTED} {WORD}"
VALUES = {"text": TEXT, "list": [PRIVATE, PLANTED, WORD], "object": {"kind": [PRIVATE], "note": f"{PLANTED} {WORD}"},
          "bool": True, "null": None, "number": 12, "negative": -5, "fraction": 2.5}
RECORDS = [{"schema_version": 1, "run_id": "r", "rank": 1, "attempt": 1, "step": step, "ts": float(step), "loss": 1.0,
            "grad_norm": 1.0} for step in range(10)]
PAUSE = {"count": 1, "total_seconds": 200.0, "max_seconds": 200.0, "last_seconds": 200.0}

needs_pyarrow = pytest.mark.skipif(importlib.util.find_spec("pyarrow") is None, reason="pyarrow is not installed")


def reason(names) -> str:
    if len(names) == 1:
        return (f"a field of the run's progress status (watchdog.json) is not of the type the server writes ({names[0]}),"
                " so it is not read and what it reports is not checked")
    return (f"{len(names)} fields of the run's progress status (watchdog.json) are not of the type the server writes"
            f" ({', '.join(names)}), so they are not read and what they report is not checked")


def _report(run: str, rank: int) -> dict:
    return {"schema_version": 1, "source": "tensorquill-server", "run_id": run, "rank": rank, "attempt": 1,
            "last_step": 9, "steps": 10, "incidents": [], "checked": list(ev.SERVER_KINDS),
            "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 10), []),
            "thresholds": {"spike_sustain": ev.SPIKE_SUSTAIN}}


def _by_hand(store: Path, name: str = "r") -> Path:
    """A finished run of two ranks, each report current through step 9, its status in the server's shape."""
    folder = store / "runs" / name
    for rank in (0, 1):
        attempt = folder / f"rank={rank}" / "attempt=1"
        attempt.mkdir(parents=True)
        (attempt / "part-00000000-00000009.parquet").write_bytes(b"")
        (attempt.parent / "incidents.json").write_text(json.dumps(_report(name, rank)))
    (folder / "watchdog.json").write_text(json.dumps({
        "schema_version": 1, "run_id": name, "summary": "finished", "server_running": True, "refresh_seconds": 30.0,
        "written_at_ms": int(time.time() * 1000), "silent_floor_seconds": 120.0, "silent_factor": 10.0,
        "critical_seconds": 900.0, "start_seconds": 1800.0, "world_size": 2, "missing_ranks": [], "pauses": {},
        "recommended_silent_seconds": None, "incidents": [], "abandoned": False, "restart": [], "ranks_compared": [0, 1],
        "run_state": {"state": "healthy", "reasons": []},
        "ranks": [{"rank": rank, "attempt": 1, "last_step": 9, "phase": "train", "phase_seconds": 1.0,
                   "heartbeat_age_seconds": None, "seconds_since_progress": 1.0, "work": None, "state": "finished",
                   "severity": None, "stream": "finished"} for rank in (0, 1)]}))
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
            assert server_of.judge_put(server, "r", rank, {**server_of.report("r", rank, 1, 9), **_report("r", rank)}) == 204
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


def _edit(run: Path, change) -> dict:
    status = json.loads((run / "watchdog.json").read_text())
    change(status)
    (run / "watchdog.json").write_text(json.dumps(status))
    return status


def _lost(status: dict) -> None:
    """Rank 1 lost at step 7 in a degraded status with no `incidents` list, which every reader then makes itself."""
    status.update(summary="degraded")
    status.pop("incidents", None)
    entry = next(e for e in status["ranks"] if e["rank"] == 1)
    entry.update(state="lost", severity="warning", stream="dropped", last_step=7)


def _set(*path):
    """A change that puts a value at `path` of the status (a rank's entry by its place in `ranks`)."""
    def change(value):
        def apply(status):
            here = status
            for key in path[:-1]:
                here = here[key]
            here[path[-1]] = copy.deepcopy(value)
        return apply
    return change


def _then(first, change):
    return lambda value: (lambda status: (first(status), change(value)(status)))


def _paused(status: dict) -> None:
    status.update(pauses={"train": dict(PAUSE)}, recommended_silent_seconds=400.0)


def _duplicates(incidents: bool):
    def change(value):
        def apply(status):
            status["duplicate_batches"] = {"kind": copy.deepcopy(value), "step": 3, "ranks": [0, 1], "note": TEXT}
            if not incidents:
                status.pop("incidents", None)
        return apply
    return change


# field id: (change of a value, the values tried, the names, the kinds unavailable)
FIELDS = {
    "ranks[].rank": (_set("ranks", 1, "rank"), ("list", "object", "text", "null", "bool", "negative", "fraction"),
                     ("ranks[].rank",), LIVENESS),
    "ranks[]": (_set("ranks", 1), ("text", "number", "list", "null"), ("ranks[]",), LIVENESS),
    "run_state.reasons": (_set("run_state", "reasons"), ("number", "bool", "text", "object"), ("run_state.reasons",), ()),
    "ranks[].last_step": (_then(_lost, _set("ranks", 1, "last_step")), ("text", "list", "object", "bool"),
                          ("ranks[].last_step",), LIVENESS),
    "duplicate_batches.kind": (_duplicates(True), ("list", "object", "text", "number", "null", "bool"),
                               ("duplicate_batches",), ("duplicate_batches",)),
    "duplicate_batches.kind, no incidents list": (_duplicates(False), ("list", "object", "text", "number"),
                                                  ("duplicate_batches",), ("duplicate_batches",)),
    "pauses": (_then(_paused, _set("pauses")), ("text", "list", "number"), ("pauses",), ()),
    "pauses.<phase>": (_then(_paused, _set("pauses", "train", "max_seconds")), ("text", "null", "list"), ("pauses",), ()),
    "recommended_silent_seconds": (_then(_paused, _set("recommended_silent_seconds")), ("text", "list", "object", "bool"),
                                   ("recommended_silent_seconds",), ()),
    "incidents": (_set("incidents"), ("text", "object", "number"), ("incidents",), LIVENESS),
    "duplicate_batches": (_set("duplicate_batches"), ("text", "list", "number", "bool"), ("duplicate_batches",),
                          ("duplicate_batches",)),
    "missing_ranks": (_set("missing_ranks"), ("text", "number", "object", "null"), ("missing_ranks",), LIVENESS),
    "missing_ranks_omitted": (_set("missing_ranks_omitted"), ("text", "list", "bool", "fraction"),
                              ("missing_ranks_omitted",), LIVENESS),
    "world_size": (_set("world_size"), ("text", "list", "bool", "object"), ("world_size",), LIVENESS),
}
CASES = [pytest.param(field, value, id=f"{field}={value}") for field, (_, values, _, _) in FIELDS.items() for value in values]
FIRST = [pytest.param(field, values[0], id=f"{field}={values[0]}") for field, (_, values, _, _) in FIELDS.items()]


def _command(monkeypatch, capsys, *args) -> str:
    monkeypatch.setattr(sys, "argv", ["tensorquill", *map(str, args)])
    capsys.readouterr()
    ev.main()
    return capsys.readouterr().out


def _mcp(run: Path, tool: str) -> dict:
    reply = mcp_server.call_tool(mcp_server.Source(run), 1, {"name": tool, "arguments": {}})["result"]
    assert reply.get("isError") is not True, reply
    return json.loads(reply["content"][0]["text"])


def _watch(run: Path, out: Path, **how) -> tuple:
    watched: list = []
    ev.watch(run, out, interval=0.0, polls=1,
             on_update=lambda evidence, path: watched.append((evidence, ev.incident_summary(evidence))), **how)
    return watched[-1]


def _readers(tmp_path: Path, monkeypatch, capsys, run: Path) -> dict:
    """What every reader says of `run`: the run's view and a rank's folder (their text and evidence files), the sealed
    report (JSON and Markdown), the watcher of the run and of rank 1, `runs` and `runs --json`, `compare` whole and
    `--rank 1`, and the MCP tools."""
    other = _by_hand(run.parent.parent, "o")
    said: dict = {}
    said["text"] = _command(monkeypatch, capsys, run, "--rank", "all", "-o", tmp_path / "all.json")
    said["view"] = json.loads((tmp_path / "all.json").read_text())
    said["rank"] = ev.build_evidence(RECORDS, watchdog=run / "watchdog.json")
    said["rank_text"] = ev.incident_summary(said["rank"])
    if any(part.stat().st_size for part in run.glob("rank=1/attempt=*/part-*.parquet")):
        said["rank_cli_text"] = _command(monkeypatch, capsys, run / "rank=1", "-o", tmp_path / "rank1.json")
        said["rank_cli"] = json.loads((tmp_path / "rank1.json").read_text())
    (tmp_path / "sealed").mkdir()
    assert evidence_report._main([str(run), "-o", str(tmp_path / "sealed") + "/"]) == 0
    said["report"] = json.loads(next((tmp_path / "sealed").glob("*.report.json")).read_text())
    said["markdown"] = next((tmp_path / "sealed").glob("*.report.md")).read_text()
    said["watched"], said["watched_text"] = _watch(run, tmp_path / "watched.json", rank="all")
    said["watched_rank"], said["watched_rank_text"] = _watch(run / "rank=1", tmp_path / "watched1.json")
    said["runs"] = _command(monkeypatch, capsys, "runs", run.parent.parent)
    said["runs_json"] = json.loads(_command(monkeypatch, capsys, "runs", run.parent.parent, "--json"))
    said["compare_text"] = _command(monkeypatch, capsys, "compare", run, other, "-o", tmp_path / "compared.json")
    said["compare"] = json.loads((tmp_path / "compared.json").read_text())
    said["compare_rank_text"] = _command(monkeypatch, capsys, "compare", run, other, "--rank", "1", "-o",
                                         tmp_path / "compared1.json")
    said["compare_rank"] = json.loads((tmp_path / "compared1.json").read_text())
    for tool in ("get_all_ranks_status", "list_incidents", "get_run_summary"):
        said[tool] = _mcp(run, tool)
    return said


def _listed_once(said: dict, names, unavailable) -> None:
    """Every reader gives the one entry for `names`, the run reads degraded (or unknown, where a rank's entry was not
    read, its rank then one the status does not show, and over the status of a lost rank, whose summary `degraded`
    reads unknown undamaged too), the kinds `unavailable` are unavailable with that entry
    (`duplicate_batches` in the all-ranks view, which alone judges it), and no incident of theirs is listed."""
    want = {"check": CHECK, "reason": reason(names)}
    line = f"Not checked ({CHECK}): {want['reason']}"
    states = ("degraded", "unknown") if {"ranks[]", "ranks[].rank", "ranks[].last_step"} & set(names) else ("degraded",)
    degraded = {"state": "degraded", "code": "not_checked", "checks": [CHECK], "detail": f"not checked: {CHECK}"}
    for whole, view, text in ((True, said["view"], said["text"]), (True, said["watched"], said["watched_text"]),
                              (False, said["rank"], said["rank_text"]),
                              (False, said["watched_rank"], said["watched_rank_text"]),
                              *([(False, said["rank_cli"], said["rank_cli_text"])] if "rank_cli" in said else [])):
        assert [item for item in view["not_checked"] if item["check"] == CHECK] == [want], view["not_checked"]
        assert text.splitlines().count(line) == 1, text
        assert view["run_state"]["state"] in states and degraded in view["run_state"]["reasons"], view["run_state"]
        for kind in (k for k in unavailable if whole or k in LIVENESS):
            assert {k: view["kind_checks"][kind].get(k) for k in ("value", "check", "reason")} == {
                "value": "unavailable", **want}, (kind, view["kind_checks"][kind])
    for view in (said["view"], said["watched"]):
        assert [i for i in view["run_incidents"] if i["kind"] in unavailable] == []
        assert [g for g in view["incident_groups"] if g["kind"] in unavailable] == []
    for view in (said["rank"], said["watched_rank"], *([said["rank_cli"]] if "rank_cli" in said else [])):
        assert [i for i in view["incidents"] if i["kind"] in unavailable] == []
    sealed = {"check": CHECK, "source": "not_checked", "reason": want["reason"], "detail": None}
    for report in (said["report"], said["get_run_summary"]):
        assert report["coverage"]["degraded_required_checks"].count(sealed) == 1, report["coverage"]
    assert said["markdown"].splitlines().count(
        f"  - {evidence_report._md(CHECK)}: {evidence_report._md(want['reason'])}") == 1
    for tool in ("get_all_ranks_status", "list_incidents"):
        assert [item for item in said[tool]["not_checked"] if item.get("check") == CHECK] == [want], said[tool]
    assert [row["run_state"] for row in said["runs_json"] if row["run_id"] == "r"][0] in states
    for compared in (said["compare"], said["compare_rank"]):
        assert compared["runs"][0]["run_state"] in states, compared["runs"][0]


def _without_foreign_values(said) -> None:
    text = json.dumps(said, default=str)
    assert not [value for value in FOREIGN if value in text], [value for value in FOREIGN if value in text]


@pytest.mark.parametrize(("field", "value"), CASES)
def test_a_field_of_another_type_is_listed_once_as_not_checked_by_every_reader(tmp_path, monkeypatch, capsys, field,
                                                                                value):
    """A status written by hand, its field of another type: no reader ends, each lists the one entry naming the field,
    the run reads degraded, the kinds judged from the field read unavailable and raise nothing, and no value of the
    field is said anywhere (a foreign `kind` of `duplicate_batches` among them)."""
    run = _by_hand(tmp_path / "store")
    change, _, names, unavailable = FIELDS[field]
    _edit(run, change(VALUES[value]))
    said = _readers(tmp_path, monkeypatch, capsys, run)
    _listed_once(said, names, unavailable)
    _without_foreign_values(said)


@server_of.needs_server
@needs_pyarrow
@pytest.mark.parametrize(("field", "value"), FIRST)
def test_a_field_of_another_type_in_a_real_server_s_status_is_listed_once_by_every_reader(
        tmp_path, monkeypatch, capsys, served, field, value):
    """The same on the status a real server wrote, one value for each field."""
    shutil.copytree(served.parent.parent, tmp_path / "store")
    run = tmp_path / "store" / "runs" / "r"
    change, _, names, unavailable = FIELDS[field]
    _edit(run, change(VALUES[value]))
    said = _readers(tmp_path, monkeypatch, capsys, run)
    _listed_once(said, names, unavailable)
    _without_foreign_values(said)


def test_a_foreign_kind_of_duplicate_batches_never_takes_the_incident_s_kind():
    """The incident made of the status's `duplicate_batches` is of that kind whatever the object holds."""
    found = detect_watchdog_incidents({"duplicate_batches": {"kind": "job_stalled", "step": 3, "ranks": [0, 1]}})
    assert [i["kind"] for i in found] == ["duplicate_batches"]


def _sender_texts(status: dict) -> None:
    entry = next(e for e in status["ranks"] if e["rank"] == 1)
    entry.update(phase=PRIVATE, capture_stopped={"reason": PLANTED, "seconds": 3.0, "step": 5}, liveness="not_checked",
                 liveness_reason=f"{PRIVATE} is not a clock", ended={"state": "closed", "outcome": PLANTED,
                                                                     "exception": PRIVATE, "last_step": 9})
    status.update(pauses={PRIVATE: dict(PAUSE), "train": dict(PAUSE)}, recommended_silent_seconds=400.0)


def _with_server_incidents(status: dict) -> None:
    """Rank 1 lost, and the status's `incidents` as the server makes them, whose stall incident copies each rank's entry
    as given (`progress_incidents` in server/src/watchdog/run_state.rs; `detect_watchdog_incidents` is its mirror)."""
    _lost(status)
    status["incidents"] = detect_watchdog_incidents(status)


@pytest.mark.parametrize("lost", [None, _lost, _with_server_incidents],
                         ids=["finished", "rank 1 lost", "rank 1 lost in the server's incidents"])
def test_the_texts_a_sender_gave_reach_no_reader_as_given(tmp_path, monkeypatch, capsys, run, lost):
    """Rank 1's phase, capture stop reason, liveness reason and the texts of its end, and a pause's phase name, hold a
    private path or a credential: of the right type, nothing is named, and no reader says either as planted, also
    from the copy of rank 1's entry a stall incident of the status holds."""
    status = _edit(run, lambda status: (_sender_texts(status), lost(status) if lost else None))
    if lost is _with_server_incidents:
        assert PRIVATE in json.dumps(status["incidents"]) and "d705-planted-value" in json.dumps(status["incidents"])
    assert evidence_status.read_watchdog(run / "watchdog.json").not_read == ()
    said = _readers(tmp_path, monkeypatch, capsys, run)
    assert [item for item in said["view"].get("not_checked", ()) if item["check"] == CHECK] == []
    text = json.dumps(said, default=str)
    assert [value for value in (PRIVATE, "d705-planted-value") if value in text] == []
    read = evidence_status.read_watchdog(status)
    entry = next(e for e in read["ranks"] if e["rank"] == 1)
    assert (entry["phase"], entry["capture_stopped"]["reason"], entry["liveness_reason"], entry["ended"]["outcome"],
            entry["ended"]["exception"]) == ("<redacted:private_path>", "<redacted:credential>",
                                             "<redacted:private_path>", "<redacted:credential>",
                                             "<redacted:private_path>")
    assert sorted(read["pauses"]) == ["<redacted:private_path>", "train"]


@pytest.mark.parametrize(("field", "value", "names"), [
    ("incidents", "text", ("incidents",)), ("duplicate_batches", "text", ("duplicate_batches",)),
    ("ranks[]", "text", ("ranks[]",)), ("ranks[].rank", "text", ("ranks[].rank",)),
    ("missing_ranks", "text", ("missing_ranks",)), ("missing_ranks_omitted", "text", ("missing_ranks_omitted",)),
    ("world_size", "text", ("world_size",))])
def test_a_finished_run_over_a_field_it_cannot_read_is_degraded_not_healthy(tmp_path, field, value, names):
    """The run read healthy over each of these before; undamaged it still does."""
    run = _by_hand(tmp_path / "store")
    assert ev.all_ranks_evidence(run)["run_state"]["state"] == "healthy"
    _edit(run, FIELDS[field][0](VALUES[value]))
    view = ev.all_ranks_evidence(run)
    assert view["run_state"]["state"] == "degraded"
    assert [item for item in view["not_checked"] if item["check"] == CHECK] == [{"check": CHECK, "reason": reason(names)}]


def test_several_names_are_one_entry_in_the_server_s_key_order_each_once(tmp_path):
    """Damaged fields of the top level, of two ranks and within `run_state` and `pauses`: one entry, the names in the
    order the server's file holds its keys, each once however many ranks hold it."""
    run = _by_hand(tmp_path / "store")

    def change(status):
        status.update(world_size="2", pauses={"train": {**PAUSE, "count": "1"}}, recommended_silent_seconds=400.0,
                      incidents={}, summary=3, missing_ranks=None, duplicate_batches={"kind": "other"})
        status["run_state"]["reasons"] = 1
        for entry in status["ranks"]:
            entry.update(phase=7, last_step="9", stream=None)
        status["ranks"].append("not an entry")
    status = _edit(run, change)
    read = evidence_status.read_watchdog(status)
    names = ("duplicate_batches", "incidents", "missing_ranks", "pauses", "ranks[]", "ranks[].last_step",
             "ranks[].phase", "ranks[].stream", "run_state.reasons", "summary", "world_size")
    assert read.not_read == names
    assert evidence_status._status_not_read(read) == [{"check": CHECK, "reason": reason(names)}]
    assert reason(names).startswith("11 fields of the run's progress status (watchdog.json) are not of the type")
    assert len(read["ranks"]) == 2 and all("last_step" not in e and "phase" not in e for e in read["ranks"])
    for key in ("world_size", "incidents", "summary", "missing_ranks", "duplicate_batches"):
        assert key not in read
    assert read["run_state"] == {"state": "healthy"} and read["pauses"] == {}
    view = ev.all_ranks_evidence(run)
    assert [item for item in view["not_checked"] if item["check"] == CHECK] == [{"check": CHECK, "reason": reason(names)}]
    _without_foreign_values(view)


def test_an_absent_field_is_never_named_and_a_key_not_known_stays(tmp_path):
    """A status that leaves out every field it may leave out, and holds keys this reader does not know, at the top and
    in a rank's entry: nothing is named, the unknown keys are kept as they are, and the run reads healthy."""
    run = _by_hand(tmp_path / "store")

    def change(status):
        for key in ("summary", "written_at_ms", "pauses", "recommended_silent_seconds", "world_size", "missing_ranks",
                    "incidents", "run_state", "refresh_seconds", "server_running", "silent_floor_seconds",
                    "critical_seconds", "restart", "ranks_compared", "abandoned"):
            status.pop(key)
        status.update(later_key={"a": [1, "b"]}, another=PRIVATE)
        for entry in status["ranks"]:
            for key in ("last_step", "phase", "severity", "attempt", "work", "phase_seconds"):
                entry.pop(key)
            entry["later"] = [1]
    status = _edit(run, change)
    read = evidence_status.read_watchdog(status)
    assert read.not_read == () and evidence_status._status_not_read(read) == []
    assert read["later_key"] == {"a": [1, "b"]} and read["another"] == PRIVATE
    assert [entry["later"] for entry in read["ranks"]] == [[1], [1]]
    assert evidence_status.read_watchdog(run / "watchdog.json").not_read == ()


def test_a_number_where_the_server_writes_a_float_may_be_whole_and_a_boolean_is_no_number(tmp_path):
    run = _by_hand(tmp_path / "store")
    status = _edit(run, lambda status: status.update(refresh_seconds=30, critical_seconds=True))
    assert evidence_status.read_watchdog(status).not_read == ("critical_seconds",)
    assert evidence_status.read_watchdog(status)["refresh_seconds"] == 30


def test_the_combined_view_lists_the_entry_once_under_no_rank_beside_an_incident_not_read(tmp_path, monkeypatch,
                                                                                         capsys):
    """Rank 0's report stops before its stored steps, so `compare` builds rank 1's evidence from its report and the
    status and puts the ranks together: the status's entry is listed once, for the run, beside the entry for its
    unreadable incident, and neither is under a rank; `combine_rank_evidence` given the status does the same."""
    run = _by_hand(tmp_path / "store")
    other = _by_hand(tmp_path / "store", "o")
    report = json.loads((run / "rank=0" / "incidents.json").read_text())
    (run / "rank=0" / "incidents.json").write_text(json.dumps({**report, "last_step": 5, "steps": 6}))
    status = _edit(run, lambda status: (status.update(incidents=[12], world_size=[2]),
                                        status["ranks"][1].update(rank={"kind": PRIVATE})))
    names = ("ranks[].rank", "world_size")
    unread = {"check": "incidents_not_read", "reason": (
        "an incident of the run's progress status (watchdog.json) could not be read (not an object), so it is not listed"
        " and what it reports is not checked")}
    want = [unread, {"check": CHECK, "reason": reason(names)}]
    combined = compare.open_run(str(run))["evidence"]
    assert [item for item in combined["not_checked"] if item["check"] in (CHECK, "incidents_not_read")] == want
    assert [item for row in combined.get("not_checked_by_rank") or () for item in row["not_checked"]
            if item["check"] in (CHECK, "incidents_not_read")] == []
    said = _command(monkeypatch, capsys, "compare", run, other, "-o", tmp_path / "compared.json")
    _without_foreign_values([combined, said, (tmp_path / "compared.json").read_text()])
    ranks = {n: {"incidents": [], "last_step": 9, "kind_checks": ev.kind_checks(dict.fromkeys(ev.INPUT_NEEDS, 10), [])}
             for n in (0, 1)}
    put = combine_rank_evidence(ranks, status=evidence_status.read_watchdog(status), status_expected=True)
    assert put["not_checked"] == want and put["run_state"]["state"] == "degraded"
    assert {put["kind_checks"][kind]["value"] for kind in LIVENESS} == {"unavailable"}


# The primary path: every status a real server writes, and every status the tests' fixtures hold, reads whole.

def _statuses_in(value):
    """Every status in a fixture's JSON: an object whose `ranks` are rank entries (each with a `state`) beside a
    `summary`, `missing_ranks` or `world_size`, at any depth (a case file holds them inside its cases)."""
    if isinstance(value, dict):
        ranks = value.get("ranks")
        if (isinstance(ranks, list) and ranks and all(isinstance(r, dict) and "state" in r for r in ranks)
                and {"summary", "missing_ranks", "world_size"} & set(value)):
            yield value
        for inner in value.values():
            yield from _statuses_in(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _statuses_in(inner)


def test_every_status_the_fixtures_and_golden_inputs_hold_is_read_whole():
    """The statuses written by hand in the server's shape that the shared cases and golden inputs hold: none is named."""
    here = Path(__file__).parent
    named, seen = {}, 0
    for path in sorted(here.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for status in _statuses_in(data):
            seen += 1
            read = evidence_status.read_watchdog({"schema_version": 1, **status})
            if read.not_read:
                named.setdefault(str(path.relative_to(here)), []).append(read.not_read)
    assert seen >= 10 and named == {}, (seen, named)


def _healthy_readers(tmp_path: Path, monkeypatch, capsys, run: Path) -> dict:
    """The run's view, rank 1's folder, the watcher of the run and the MCP summary, without their clocks."""
    out = {}
    _command(monkeypatch, capsys, run, "--rank", "all", "-o", tmp_path / "a.json")
    out["view"] = json.loads((tmp_path / "a.json").read_text())
    _command(monkeypatch, capsys, run / "rank=1", "-o", tmp_path / "b.json")
    out["rank"] = json.loads((tmp_path / "b.json").read_text())
    out["runs"] = json.loads(_command(monkeypatch, capsys, "runs", run.parent.parent, "--json"))
    out["summary"] = _mcp(run, "get_run_summary")
    return out


@server_of.needs_server
@needs_pyarrow
def test_a_real_server_s_status_reads_whole_in_every_state_it_reached(tmp_path, served):
    """Statuses a real server wrote: while it ran (active, the judge's keys present) and when it stopped (finished);
    over a records folder, a run whose manifest names four ranks of which two sent (degraded, missing ranks), a rank
    whose capture stopped, a rank in a pause, and a rank gone silent (stalled, lost). Nothing is named in any."""
    from _store_server import Server, beat, end_marker, lines, status, until

    seen = [json.loads((served / "watchdog.json").read_text())]
    folder, store = tmp_path / "rec", tmp_path / "store"
    folder.mkdir()
    (folder / "m.run.json").write_text(json.dumps({"manifest_version": 1, "run_id": "m", "project": "p",
                                                    "world_size": 4}))
    for rank in (0, 1):
        path = folder / f"m.rank{rank}.jsonl"
        path.write_text(lines("m", range(20), rank=rank))
        end_marker(folder, "m", path.stat().st_size, rank=rank)
    path = folder / "c.rank0.jsonl"
    path.write_text(lines("c", range(10)))
    path.with_name("c.rank0.stop.json").write_text(json.dumps({
        "marker": "tensorquill_capture_stopped", "version": 1, "run_id": "c", "rank": 0, "attempt": 1,
        "records_bytes": path.stat().st_size, "reason": "sink_error", "step": 9}))
    (folder / "s.rank0.jsonl").write_text(lines("s", range(10)))
    beat(folder, "s")
    (folder / "p.rank0.jsonl").write_text(lines("p", range(10)))
    beat(folder, "p")
    with Server(store, tmp_path / "state", "--silent-seconds", "3", records=folder):
        assert until(lambda: status(store, "s")["summary"] == "active")
        seen.append(status(store, "s"))
        aside = folder / "p.rank0.beat.json.tmp"
        aside.write_text(json.dumps({"marker": "tensorquill_beat", "version": 1, "run_id": "p", "rank": 0,
                                     "attempt": 1, "phase": "checkpoint", "work": 2, "beat": 2, "interval_seconds": 15}))
        aside.replace(folder / "p.rank0.beat.json")
        time.sleep(1.5)
        beat(folder, "p", n=3)
        until(lambda: status(store, "p")["pauses"], 10)
        seen.append(status(store, "p"))
        assert until(lambda: status(store, "m")["missing_ranks"], 20)
        assert until(lambda: status(store, "c")["ranks"][0]["state"] == "capture_stopped", 20)
        assert until(lambda: status(store, "s")["summary"] == "stalled", 30)
        seen += [status(store, name) for name in ("m", "c", "s")]
    seen += [status(store, name) for name in ("m", "c", "s", "p")]
    summaries = {found["summary"] for found in seen}
    assert {"active", "degraded", "stalled", "capture_stopped", "finished", "server_stopped"} & summaries >= {
        "active", "degraded", "stalled"}, summaries
    assert all("ranks_compared" in found and "run_state" in found for found in seen)
    assert all(list(found) == sorted(found) and all(list(e) == sorted(e) for e in found["ranks"]) for found in seen), \
        "the server writes its keys in order, which `not_read` follows"
    assert any(entry.get("capture_stopped") for found in seen for entry in found["ranks"])
    assert any(found["pauses"] and found["recommended_silent_seconds"] for found in seen)
    named = [(found["run_id"], found["summary"], evidence_status.read_watchdog(found).not_read) for found in seen]
    assert [entry for entry in named if entry[2]] == [], named
    for found in seen:
        assert dict(evidence_status.read_watchdog(found)) == found


@server_of.needs_server
@needs_pyarrow
def test_every_reader_of_a_real_server_s_run_says_what_it_said_before(tmp_path, monkeypatch, capsys, served):
    """The run a real server wrote reads the same through the readers with the status as read and with the file's own
    document handed on unread: the reader takes nothing out of a status the server wrote."""
    shutil.copytree(served.parent.parent, tmp_path / "store")
    run = tmp_path / "store" / "runs" / "r"
    status = json.loads((run / "watchdog.json").read_text())
    assert evidence_status.read_watchdog(run / "watchdog.json").not_read == ()
    assert dict(evidence_status.read_watchdog(status)) == status
    said = _healthy_readers(tmp_path, monkeypatch, capsys, run)
    assert said["view"]["run_state"]["state"] == "healthy"
    assert [item for item in said["view"].get("not_checked", ()) if item["check"] == CHECK] == []
    assert [row["run_state"] for row in said["runs"]] == ["healthy"]


def test_a_status_read_by_a_single_look_whose_time_is_off_keeps_the_names(tmp_path):
    """A reader that looks once at a status whose time disagrees with its clock (`read_status_once`, which hands the
    status on with its `clock`) keeps the names of what was not read, so the entry is still listed."""
    run = _by_hand(tmp_path / "store")
    _edit(run, lambda status: status.update(summary="active", world_size="2",
                                            written_at_ms=int(time.time() * 1000) - 600_000))
    looked = evidence_status.read_status_once(run / "watchdog.json")
    assert looked.clock is not None
    assert looked.not_read == ("world_size",)
    assert evidence_status._status_not_read(looked) == [{"check": CHECK, "reason": reason(("world_size",))}]
