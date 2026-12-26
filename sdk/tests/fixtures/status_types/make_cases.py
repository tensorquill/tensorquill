"""Writes `cases.json`: what the readers keep of a run's progress status (`watchdog.json`) and what they name as not
read, read by `sdk/tests/test_status_types_cases.py` and by the page's `server/tests/page/status-read.test.mjs`, so
that the page's table of types and the Python reader's cannot drift apart.

Each case is a status given, the status kept and the names. Both are computed here from the Python reader itself:
the status kept is what `evidence_status.read_watchdog` returns (null where it returns None), its `incidents` without
the entries the readers do not list (`evidence_status._not_read_shape`: not an object, or a kind missing, null, not a
text or empty), and the names are its `not_read`, with `incidents` added when such an entry was left out, sorted. The
cases: every field of the vocabulary with a value of each type tried (a text, whole numbers, a fraction, null, a
list, an object, a boolean), the parts of a field the server writes as an object or a list, a rank entry of each type,
the `incidents` entries the readers do not list, an absent field, keys the reader does not know, several names at
once, and statuses written undamaged: three from the shared cases of other rules and three a real server wrote while
its run was active, with a rank silent, and at its stop (`server_statuses.json`, written by tensorquill-server on Dec
26, 2026). Every text is an ordinary word, which the readers' cleaner of a sender's texts leaves as it is.

    python make_cases.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from tensorquill import evidence_status as status_reader

HERE = Path(__file__).parent
VALUES: dict[str, Any] = {"text": "ordinary words", "number": 12, "negative": -5, "fraction": 2.5, "null": None,
                          "list": ["a", "b"], "object": {"note": "word"}, "bool": True}
PAUSE = {"count": 1, "total_seconds": 200.0, "max_seconds": 200.0, "last_seconds": 200.0}
STOP = {"reason": "sink_error", "seconds": 3.0, "step": 5}


def base() -> dict[str, Any]:
    """The status a field is tried in. Its rank entries hold no `state`, so that the readers' test of every status the
    fixtures hold (`test_status_field_not_read.py`), which takes a status by its rank states, does not take these."""
    return {"schema_version": 1, "run_id": "r", "summary": "finished", "ranks": [{"rank": 0}, {"rank": 1}]}


def full() -> dict[str, Any]:
    """A finished run of two ranks in the server's shape."""
    return {"schema_version": 1, "run_id": "r", "summary": "finished", "server_running": True, "refresh_seconds": 30.0,
            "written_at_ms": 1798300000000, "silent_floor_seconds": 120.0, "silent_factor": 10.0,
            "critical_seconds": 900.0, "start_seconds": 1800.0, "world_size": 2, "missing_ranks": [], "pauses": {},
            "recommended_silent_seconds": None, "incidents": [], "abandoned": False, "restart": [],
            "ranks_compared": [0, 1], "run_state": {"state": "healthy", "reasons": []},
            "ranks": [{"rank": rank, "attempt": 1, "last_step": 9, "phase": "train", "phase_seconds": 1.0,
                       "heartbeat_age_seconds": None, "seconds_since_progress": 1.0, "work": None, "state": "finished",
                       "severity": None, "stream": "finished"} for rank in (0, 1)]}


def placed(where: str, value: Any) -> dict[str, Any]:
    """`base()` with `value` at `where`: a top-level key, `ranks[]` (the second entry), `ranks[].<key>` (a key of the
    second entry), or one of the parts named below."""
    status = base()
    value = copy.deepcopy(value)
    second = status["ranks"][1]
    parts = {
        "run_state.reasons": lambda: status.update(run_state={"state": "healthy", "reasons": value}),
        "pauses.<phase>": lambda: status.update(pauses={"train": value}),
        "pauses.<phase>.max_seconds": lambda: status.update(pauses={"train": {**PAUSE, "max_seconds": value}}),
        "duplicate_batches.kind": lambda: status.update(duplicate_batches={"kind": value, "step": 3, "ranks": [0, 1]}),
        "missing_ranks[]": lambda: status.update(missing_ranks=[0, value]),
        "ranks_compared[]": lambda: status.update(ranks_compared=[0, value]),
        "ranks[].capture_stopped.reason": lambda: second.update(capture_stopped={**STOP, "reason": value}),
        "ranks[].capture_stopped.seconds": lambda: second.update(capture_stopped={**STOP, "seconds": value}),
        "ranks[].capture_stopped.step": lambda: second.update(capture_stopped={**STOP, "step": value}),
        "ranks[].dropped_row_keys.<key>": lambda: second.update(dropped_row_keys={"step": value}),
        "ranks[].refused_batch_keys.<key>": lambda: second.update(refused_batch_keys={"step": value}),
    }
    if where in parts:
        parts[where]()
    elif where == "ranks[]":
        status["ranks"][1] = value
    elif where.startswith("ranks[]."):
        second[where[len("ranks[]."):]] = value
    else:
        status[where] = value
    return status


FIELDS = [*status_reader._STATUS_FIELDS, "pauses", "run_state.reasons", "ranks[]", "ranks[].rank",
          *(f"ranks[].{key}" for key in status_reader._RANK_FIELDS)]
PARTS = ["pauses.<phase>", "pauses.<phase>.max_seconds", "duplicate_batches.kind", "missing_ranks[]",
         "ranks_compared[]", "ranks[].capture_stopped.reason", "ranks[].capture_stopped.seconds",
         "ranks[].capture_stopped.step", "ranks[].dropped_row_keys.<key>", "ranks[].refused_batch_keys.<key>"]
INCIDENTS = {
    "an entry that is a number": [12], "an entry that is null": [None], "an entry that is a text": ["word"],
    "an entry that is a list": [["a", "b"]], "an entry with no kind": [{"class": "observation", "step": 3}],
    "an entry whose kind is null": [{"kind": None, "step": 3}],
    "an entry whose kind is a list": [{"kind": ["word"], "class": "observation", "step": 3}],
    "an entry whose kind is an object": [{"kind": {"note": "word"}, "step": 3}],
    "an entry whose kind is a number": [{"kind": 7, "step": 3}],
    "an entry whose kind is empty": [{"kind": "", "step": 3}],
    "an entry not read beside one that is": [{"kind": "job_stalled", "class": "observation", "step": 4},
                                             {"kind": ["word"], "step": 3}, 12],
    "an entry of a kind the server writes": [{"kind": "rank_silent", "class": "observation", "severity": "warning",
                                              "step": 9, "ranks": [], "missing_ranks": [1], "world_size": 2}],
}


def several(status: dict[str, Any]) -> dict[str, Any]:
    status.update(world_size="2", pauses={"train": {**PAUSE, "count": "1"}}, recommended_silent_seconds=400.0,
                  incidents={}, summary=3, missing_ranks=None, duplicate_batches={"kind": "other"})
    status["run_state"]["reasons"] = 1
    for entry in status["ranks"]:
        entry.update(phase=7, last_step="9", stream=None)
    status["ranks"].append("not an entry")
    return status


def absent(status: dict[str, Any]) -> dict[str, Any]:
    for key in ("summary", "written_at_ms", "pauses", "recommended_silent_seconds", "world_size", "missing_ranks",
                "incidents", "run_state", "refresh_seconds", "server_running", "silent_floor_seconds",
                "critical_seconds", "restart", "ranks_compared", "abandoned"):
        status.pop(key)
    for entry in status["ranks"]:
        for key in ("last_step", "phase", "severity", "attempt", "work", "phase_seconds"):
            entry.pop(key)
    return status


def unknown_keys(status: dict[str, Any]) -> dict[str, Any]:
    status.update(later_key={"a": [1, "b"]}, another="word")
    for entry in status["ranks"]:
        entry["later"] = [1]
    return status


def _statuses_in(value: Any):
    """Every status in a case file: an object whose `ranks` are rank entries (each with a `state`) beside a `summary`,
    `missing_ranks` or `world_size`, at any depth."""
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


def written() -> dict[str, dict[str, Any]]:
    """The undamaged statuses: three of the shared cases of other rules, each with the schema version the server
    writes, and the three a real server wrote."""
    unknown = list(_statuses_in(json.loads((HERE.parent / "ranks_unknown" / "cases.json").read_text("utf-8"))))
    stopped = list(_statuses_in(json.loads((HERE.parent / "wave_ah" / "cases.json").read_text("utf-8"))))
    found = {"a finished run of the shared cases of ranks not judged": unknown[0],
             "an active run of the shared cases of stopped ranks": stopped[0],
             "a stalled run of the shared cases of stopped ranks": next(s for s in stopped if s["summary"] == "stalled")}
    served = json.loads((HERE / "server_statuses.json").read_text("utf-8"))
    return {**{name: {"schema_version": 1, **status} for name, status in found.items()},
            **{f"a real server's status, {each['written']}": each["status"] for each in served}}


def kept(given: Any) -> tuple[Any, list[str]]:
    """The status the readers keep of `given`, and the names of what they did not read."""
    read = status_reader.read_watchdog(copy.deepcopy(given))
    if read is None:
        return None, []
    names = list(read.not_read)
    status = json.loads(json.dumps(dict(read)))
    if isinstance(status.get("incidents"), list):
        listed = [entry for entry in status["incidents"] if status_reader._not_read_shape(entry) is None]
        if len(listed) < len(status["incidents"]):
            names.append("incidents")
        status["incidents"] = listed
    return status, sorted(set(names))


def document() -> dict[str, Any]:
    given: dict[str, Any] = {}
    for where in [*FIELDS, *PARTS]:
        for name, value in VALUES.items():
            given[f"{where}={name}"] = placed(where, value)
    for name, entries in INCIDENTS.items():
        given[f"incidents: {name}"] = {**base(), "incidents": entries}
    given["ranks a text, which no reader reads as a status"] = {**base(), "ranks": "ordinary words"}
    given["another schema version, which no reader reads as a status"] = {**base(), "schema_version": 2}
    given["several names at once, each once"] = several(full())
    given["every field the server may leave out, left out"] = absent(full())
    given["keys the reader does not know"] = unknown_keys(full())
    given["a finished run in the server's shape"] = full()
    given.update(written())
    cases = []
    for name, status in given.items():
        status_kept, names = kept(status)
        cases.append({"case": name, "given": status, "kept": status_kept, "names": names})
    return {"about": "A status given, the status the readers keep of it and the names of what they did not read for"
                     " its type; written by make_cases.py from the Python reader.", "cases": cases}


def text() -> str:
    return json.dumps(document(), indent=1) + "\n"


if __name__ == "__main__":
    HERE.joinpath("cases.json").write_text(text(), encoding="utf-8")
