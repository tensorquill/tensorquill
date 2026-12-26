"""No text of the run's progress status (`watchdog.json`) reaches a reader as the file holds it.

`read_watchdog`, the one function every reader takes a status from, puts every text of the status it keeps, a key of
an object too, through the shared cleaner (`manifest.sanitize_text`), once: the texts the server copies from a sender,
the server's own words (`summary`, a rank's `state`, `stream`, `severity`, `stopped_as`, an incident's `kind`), which
the cleaner keeps as they are, and the texts under a key no reader knows. Before Dec 26, 2026 the server's words were
handed on as given, so in a status altered by hand a private path or a credential in one of them reached the evidence
(`watchdog.summary`, the `status_summary` reason, `ranks[].stream`), and an entry of the status's `incidents` whose
`kind` held one was listed under that kind by every reader. A rank's `stack` and a stall incident's `stuck_at` are kept
as given: the stack grouping reads their file names.

The walk plants a private path and a credential-shaped word in one text of the status at a time, in a status a real
server wrote and in one written by hand, and runs every reader. The places are a fixed list (`PLACES`), and
`test_the_places_are_every_text_of_the_status` holds that it is every text those statuses hold.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from tensorquill import evidence_status
from tensorquill.evidence_liveness import detect_watchdog_incidents, group_stopped_stacks

import _store_server as server_of
from test_status_field_not_read import (  # noqa: F401  `run` and `served` are fixtures
    FOREIGN, PAUSE, PRIVATE, TEXT, _by_hand, _edit, _readers, _report, needs_pyarrow, run, served)

UNKNOWN = "zq_later"
REAL_KIND = "loss_spike"
KEYED = ("pauses", "dropped_row_keys", "refused_batch_keys")
SERVER_SOURCE = Path(__file__).resolve().parents[2] / "server" / "src"

# Every text of a status, by its place: `[]` for each entry of a list, `<key>` for each key of an object keyed by the
# file's own texts (`KEYED`).
PLACES = (
    "incidents[].assessment", "incidents[].capture_stopped.reason", "incidents[].class", "incidents[].kind",
    "incidents[].other_ranks[].state", "incidents[].ranks[].capture_stopped.reason",
    "incidents[].ranks[].dropped_row_keys.<key>", "incidents[].ranks[].liveness", "incidents[].ranks[].liveness_reason",
    "incidents[].ranks[].phase", "incidents[].ranks[].refused_batch_keys.<key>", "incidents[].ranks[].severity",
    "incidents[].ranks[].state", "incidents[].ranks[].stopped_as", "incidents[].ranks[].stream",
    "incidents[].ranks[].zq_later", "incidents[].severity", "pauses.<key>", "ranks[].capture_stopped.reason",
    "ranks[].dropped_row_keys.<key>", "ranks[].ended.exception", "ranks[].ended.outcome", "ranks[].ended.reason",
    "ranks[].ended.seen", "ranks[].ended.state", "ranks[].liveness", "ranks[].liveness_reason", "ranks[].phase",
    "ranks[].refused_batch_keys.<key>", "ranks[].severity", "ranks[].state", "ranks[].stopped_as", "ranks[].stream",
    "ranks[].zq_later", "run_id", "run_state.reasons[].code", "run_state.reasons[].detail",
    "run_state.reasons[].kinds[]", "run_state.reasons[].state", "run_state.reasons[].summary", "run_state.state",
    "summary", "zq_later",
)


def _every_text(status: dict) -> None:
    """The status with every text the server can write in it, at an ordinary value: rank 1 reconnecting after it went
    silent, its capture stopped, its liveness not checked, its rows dropped and a batch refused; rank 0 closed by an
    exception, its end holding the texts of every end the server writes; a pause; the run's state with its reasons; a
    key no reader knows at the top and in rank 1's entry; and the incidents the server makes of it
    (`detect_watchdog_incidents`, the mirror of `progress_incidents`)."""
    status.update(summary="degraded", pauses={"checkpoint": dict(PAUSE)}, recommended_silent_seconds=400.0,
                  **{UNKNOWN: "a later text"})
    status["run_state"] = {"state": "unhealthy", "reasons": [
        {"state": "unhealthy", "code": "incidents", "kinds": ["rank_silent"], "detail": "1 incident listed: rank_silent"},
        {"state": "unknown", "code": "status_summary", "summary": "degraded",
         "detail": "the server's status says \"degraded\""}]}
    zero = next(e for e in status["ranks"] if e["rank"] == 0)
    zero.update(state="finished", stream="finished", ended={
        "state": "closed", "outcome": "raised", "exception": "RuntimeError", "last_step": 9, "reason": "sink_error",
        "seen": "clean_close_without_end"})
    one = next(e for e in status["ranks"] if e["rank"] == 1)
    one.pop("ended", None)
    one.update(state="reconnecting", severity="warning", stopped_as="silent", stream="dropped", phase="train",
               last_step=7, capture_stopped={"reason": "sink_error", "seconds": 3.0, "step": 5},
               liveness="not_checked", liveness_reason="no beat file beside the records file", dropped_rows=2,
               dropped_row_keys={"step": 2}, refused_batches=1, refused_batch_keys={"step": 1},
               **{UNKNOWN: "a later text"})
    status["incidents"] = detect_watchdog_incidents(status)


def _text_places(value, at: tuple = ()):
    """The place of each text in `value`, in the notation of `PLACES`."""
    if isinstance(value, str):
        yield ".".join(at)
    elif isinstance(value, dict):
        keyed = bool(at) and at[-1] in KEYED
        for key, inner in value.items():
            if keyed:
                yield ".".join((*at, "<key>"))
            yield from _text_places(inner, (*at, "<key>" if keyed else key))
    elif isinstance(value, list):
        for inner in value:
            yield from _text_places(inner, (*at[:-1], f"{at[-1]}[]") if at else ("[]",))


def _plant(value, place: list[str]):
    """`value` with the planted text at every spot of `place`."""
    if not place:
        return TEXT
    head, rest = place[0], place[1:]
    if head == "<key>":
        return {TEXT: value[next(iter(value))]} if not rest else {
            key: _plant(inner, rest) for key, inner in value.items()}
    if head.endswith("[]"):
        name = head[:-2]
        found = value[name] if name else value
        planted = [_plant(inner, rest) if _holds(inner, rest) else inner for inner in found]
        return {**value, name: planted} if name else planted
    return {**value, head: _plant(value[head], rest)}


def _holds(value, place: list[str]) -> bool:
    """Whether `value` holds `place` (an entry of a list holds it when it has its key)."""
    if not place:
        return isinstance(value, str)
    head = place[0]
    if head == "<key>":
        return isinstance(value, dict) and bool(value) and (not place[1:] or any(_holds(v, place[1:]) for v in value.values()))
    name = head[:-2] if head.endswith("[]") else head
    if not isinstance(value, dict) or name not in value:
        return False
    if head.endswith("[]"):
        return isinstance(value[name], list) and any(_holds(inner, place[1:]) for inner in value[name])
    return _holds(value[name], place[1:])


def _planted_at(*places: str):
    """A change that gives the status every text (`_every_text`) and plants the text at each of `places`."""
    def change(status: dict) -> None:
        _every_text(status)
        for place in places:
            assert _holds(status, place.split(".")), place
            planted = _plant(status, place.split("."))
            status.clear()
            status.update(planted)
    return change


def _found_planted(said) -> list[str]:
    text = json.dumps(said, default=str)
    return [value for value in FOREIGN if value in text]


@pytest.mark.parametrize("place", PLACES)
def test_a_text_planted_in_any_place_of_the_status_reaches_no_reader(tmp_path, monkeypatch, capsys, run,  # noqa: F811
                                                                       place):
    """A private path and a credential-shaped word in one text of the status: no reader says either."""
    status = _edit(run, _planted_at(place))
    assert PRIVATE in json.dumps(status)
    said = _readers(tmp_path, monkeypatch, capsys, run)
    assert _found_planted(said) == [], place


def _statuses_found(tmp_path) -> list[dict]:
    """The statuses the walk is planted in: a real server's in every state its run reached (written while it ran and
    after it stopped) and the one written by hand, each as given and with every text (`_every_text`)."""
    found = []
    base = tmp_path / "served"
    store = base / "store"
    with server_of.Server(store, base / "state", judge=True) as server:
        for rank in (0, 1):
            server_of.put(server.endpoint, "r", rank, list(range(10)))
        assert server_of.until(lambda: all(server_of.stored(store, "r", rank) == list(range(10)) for rank in (0, 1)))
        assert server_of.until(lambda: len(server_of.status(store, "r")["ranks"]) == 2)
        found.append(server_of.status(store, "r"))
        for rank in (0, 1):
            report = {**server_of.report("r", rank, 1, 9), **_report("r", rank)}
            assert server_of.judge_put(server, "r", rank, report) == 204
        folder = store / "runs" / "r"
        assert server_of.until(lambda: all((folder / f"rank={rank}" / "incidents.json").exists() for rank in (0, 1)))
        assert server_of.until(lambda: "ranks_compared" in server_of.status(store, "r"))
        found.append(server_of.status(store, "r"))
    found.append(server_of.status(store, "r"))
    found.append(json.loads((_by_hand(tmp_path / "hand") / "watchdog.json").read_text()))
    for status in list(found):
        full = json.loads(json.dumps(status))
        _every_text(full)
        found.append(full)
    return found


@server_of.needs_server
@needs_pyarrow
def test_the_places_are_every_text_of_the_status(tmp_path):
    """The texts of a real server's statuses in every state its run reached, and of the status written by hand, each
    as given and with every text the server can write (`_every_text`), are the places of `PLACES`, each held by one of
    them: a new text of the status fails here until it is listed."""
    statuses = _statuses_found(tmp_path)
    summaries = {status["summary"] for status in statuses}
    assert {"finished", "degraded"} <= summaries, summaries
    found = {place for status in statuses for place in _text_places(status)}
    assert sorted(found) == sorted(PLACES)


def test_an_incident_of_the_status_with_a_planted_kind_is_listed_once_under_its_kind_cleaned(tmp_path, monkeypatch,
                                                                                            capsys, run):  # noqa: F811
    """An entry of the status's `incidents` whose kind holds a private path and a credential: listed once, under the
    cleaner's mark, by the run's view and the watcher, and by `list_incidents`; the planted text in no output; and the
    run's state is what it is for a hand-written entry of a real kind (`REAL_KIND`)."""
    def readers(name: str, kind: str) -> dict:
        shutil.copytree(run.parent.parent, tmp_path / name / "store")
        copy = tmp_path / name / "store" / "runs" / "r"
        _edit(copy, lambda status: status.update(incidents=[{"kind": kind, "step": 3, "severity": "warning"}]))
        return _readers(tmp_path / name, monkeypatch, capsys, copy)

    real = readers("real", REAL_KIND)
    planted = readers("planted", TEXT)
    assert _found_planted(planted) == []
    assert evidence_status.read_watchdog({"schema_version": 1, "ranks": [], "incidents": [{"kind": TEXT}]})[
        "incidents"] == [{"kind": "<redacted:private_path>"}]
    for view in (planted["view"], planted["watched"]):
        assert [i["kind"] for i in view["run_incidents"]] == ["<redacted:private_path>"]
    for tool in ("list_incidents",):
        listed = json.dumps(planted[tool])
        assert listed.count("<redacted:private_path>") >= 1
    for name in ("view", "watched"):
        assert planted[name]["run_state"]["state"] == real[name]["run_state"]["state"]
    assert [row["run_state"] for row in planted["runs_json"] if row["run_id"] == "r"] == [
        row["run_state"] for row in real["runs_json"] if row["run_id"] == "r"]


def _rust_function(path: Path, name: str) -> str:
    """The body of the Rust function `name` in `path`, to the closing brace at its own indent."""
    source = path.read_text(encoding="utf-8")
    found = re.search(rf"^( *)(?:pub(?:\([a-z]+\))? )?fn {name}\(.*?^\1\}}$", source, re.M | re.S)
    assert found, name
    return found.group(0)


def _server_words() -> set[str]:
    """Every word the server writes in `summary`, a rank's `state`, `stream`, `severity` and `stopped_as`, the state of
    a rank's `ended`, and an incident's `kind`, `severity` and `assessment`: the texts in the functions that write them
    (`run_status`, `RankState::as_str`, `RankEnd::to_json`, `progress_incidents`)."""
    words: set[str] = set()
    for path, name in ((SERVER_SOURCE / "watchdog" / "status.rs", "run_status"),
                       (SERVER_SOURCE / "watchdog" / "progress.rs", "as_str"),
                       (SERVER_SOURCE / "watchdog" / "progress.rs", "to_json"),
                       (SERVER_SOURCE / "watchdog" / "run_state.rs", "progress_incidents")):
        words |= set(re.findall(r'"([a-z_]+)"', _rust_function(path, name)))
    return words


def test_the_server_s_words_read_as_the_server_wrote_them():
    """Every word the server can write in these fields is the same after `read_watchdog`, in each field."""
    words = sorted(_server_words())
    assert {"finished", "server_stopped", "stalled", "capture_stopped", "lost", "reconnecting", "unresponsive",
            "dropped", "open", "critical", "warning", "closed", "job_stalled", "rank_silent", "suspected_hang",
            "lost_connection", "ranks_never_connected"} <= set(words), words
    for word in words:
        status = {"schema_version": 1, "summary": word, "incidents": [{"kind": word, "severity": word,
                                                                       "assessment": word}],
                  "ranks": [{"rank": 0, "state": word, "stream": word, "severity": word, "stopped_as": word,
                             "ended": {"state": word}}]}
        read = evidence_status.read_watchdog(status)
        assert read.not_read == () and dict(read) == status, word


def test_a_status_read_written_back_and_read_again_reads_the_same(tmp_path):
    """Twice is once: every place planted at once, read, written back and read again."""
    status = json.loads((_by_hand(tmp_path / "store") / "watchdog.json").read_text())
    _planted_at(*PLACES)(status)
    first = evidence_status.read_watchdog(status)
    assert PRIVATE in json.dumps(status) and _found_planted(dict(first)) == []
    again = evidence_status.read_watchdog(json.loads(json.dumps(first)))
    assert dict(again) == dict(first) and again.not_read == first.not_read == ()


def test_a_rank_s_stack_and_a_stall_s_stuck_at_are_kept_as_given():
    """The frames of where a stopped rank's main thread was are read by their file names (the stack grouping compares
    the name after `site-packages`, else the base name, and tells a library's frame by its path), so they are kept as
    the server wrote them, also where a frame's file is under a private folder."""
    frames = [{"function": "wait", "file": "/opt/conda/lib/python3.11/site-packages/torch/distributed/c10d.py",
               "line": 10},
              {"function": "step", "file": f"{PRIVATE}/train.py", "line": 7}]
    stack = {"threads": [{"main": True, "frames": frames}], "unchanged_seconds": 30.0}
    status = {"schema_version": 1, "summary": "stalled", "world_size": 2, "missing_ranks": [],
              "ranks": [{"rank": rank, "state": "silent", "severity": "warning", "last_step": 9, "stack": stack}
                        for rank in (0, 1)]}
    status["incidents"] = detect_watchdog_incidents(status)
    assert status["incidents"][0]["stuck_at"][0]["caller"]["file"] == f"{PRIVATE}/train.py"
    read = evidence_status.read_watchdog(status)
    assert [entry["stack"] for entry in read["ranks"]] == [stack, stack]
    assert read["incidents"][0]["stuck_at"] == status["incidents"][0]["stuck_at"]
    assert group_stopped_stacks(read) == group_stopped_stacks(status)


JUDGE_PLANTS = {
    "replica.whole_norms": {"replica": {"steps": [], "replica_drift": [], "tolerance": 0.1, "whole_norms": {
        "groups": [{"ranks": [0, 1], "step": 3, "note": TEXT}],
        "not_checked": [{"ranks": [1], "step": 2, "reason": TEXT}]}}},
    "replica.not_made": {"replica": {"not_made": TEXT}},
    "replica.columns_not_read": {"replica": {"steps": [], "replica_drift": [], "tolerance": 0.1, "columns_not_read": {
        "1": {"extra_json": {"records": 1, "first_step": 1, "last_step": 1, "why": TEXT}}}}},
    "duplicate_batches": {"duplicate_batches": {"step": 3, "severity": "warning", "ranks": [0, 1], "detail": TEXT,
                                                PRIVATE: TEXT}},
}


@pytest.mark.parametrize("plant", JUDGE_PLANTS)
def test_a_text_planted_in_the_judge_s_objects_reaches_no_reader(tmp_path, monkeypatch, capsys, run,  # noqa: F811
                                                                 plant):
    """The judge's objects of the status (`replica`, `duplicate_batches`) hold a private path and a credential-shaped
    word in their texts and keys: no reader says either."""
    _edit(run, lambda status: status.update(JUDGE_PLANTS[plant]))
    assert _found_planted(_readers(tmp_path, monkeypatch, capsys, run)) == []


SETTINGS_PLANTS = {"name": {PRIVATE: {"value": True}}, "value": {"torch.backends.cudnn.benchmark": {"value": TEXT}}}


@pytest.mark.parametrize("plant", SETTINGS_PLANTS)
def test_a_text_planted_in_the_judge_s_settings_reaches_no_reader(tmp_path, monkeypatch, capsys, run,  # noqa: F811
                                                                   plant):
    """A setting's name or value in the judge's table of settings (`replica`'s `settings`) holds a private path and a
    credential-shaped word: its reader reads the table as the status holds it, and no reader says either (the
    evidence files and what the watcher hands on hold the table cleaned)."""
    entry = {"launch": "l", "group": [0, 1], "step": 3, "same": True, "values": SETTINGS_PLANTS[plant],
             "bitwise_expected": False}
    _edit(run, lambda status: status.update(replica={"v": 1, "steps": [], "replica_drift": [], "tolerance": 0.1,
                                                     "settings": [entry]}))
    assert evidence_status.read_watchdog(run / "watchdog.json")["replica"]["settings"] == [entry]
    assert _found_planted(_readers(tmp_path, monkeypatch, capsys, run)) == []


@pytest.mark.parametrize("plant", SETTINGS_PLANTS)
def test_a_text_planted_in_the_settings_of_a_replica_incident_reaches_no_reader(tmp_path, monkeypatch, capsys,
                                                                                run, plant):  # noqa: F811
    """The judge's replica incident at a complete step copies that step's entry of the table of settings into the
    view's incident (`numerical_settings`): a private path and a credential-shaped word in a setting's name or value
    there reach no reader."""
    entry = {"launch": "l", "group": [0, 1], "step": 3, "same": True, "values": SETTINGS_PLANTS[plant],
             "bitwise_expected": False}
    replica = {"v": 1, "tolerance": 0.1, "settings": [entry],
               "steps": [{"step": 3, "launch": "l", "group": [0, 1], "coverage": "complete", "settings": 0}],
               "replica_drift": [{"source": "replica", "step": 3, "launch": "l", "group": [0, 1],
                                  "parameters": ["w"]}]}
    _edit(run, lambda status: status.update(replica=replica))
    view = evidence_status.read_watchdog(run / "watchdog.json")
    assert view["replica"]["settings"] == [entry]
    said = _readers(tmp_path, monkeypatch, capsys, run)
    copied = [i for i in said["view"]["run_incidents"] if i.get("kind") == "replica_drift"]
    assert [sorted(i["numerical_settings"]) for i in copied] == [["same", "values"]]
    assert _found_planted(said) == []
