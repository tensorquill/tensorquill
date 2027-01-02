"""The server's own files and what they make of a run: its progress status (`watchdog.json`,
`read_watchdog`, read by a single look with its clock in `read_status_once`), a rank's report
(`incidents.json`, `read_server_report`, `_report_evidence`), the run state (`run_state`, `RUN_STATES`), a
capture that stopped (`capture_stopped_in`, `capture_stopped_words`), freshness (`freshness_block`,
`_StatusAgeTracker`), and rows the server dropped or that were not newer, in words.

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_kinds`, `evidence_records`, `evidence_trends`, `evidence_liveness`, `evidence_thresholds`,
`evidence_checks`. It must not import `evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import contextvars
import copy
import hashlib
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import manifest as _manifest
from .jsontext import loads as _json_loads
from .identity import MAX_EXPECTED_RANKS
from .runs_not_stored import rows_not_newer_note
from . import evidence_common as _ev_common
from . import evidence_kinds as _ev_kinds
from . import evidence_records as _ev_records
from . import evidence_trends as _ev_trends
from . import evidence_liveness as _ev_liveness
from . import evidence_thresholds as _ev_thresholds
from . import evidence_checks as _ev_checks


def _mark_unjudged_loss(document: dict[str, Any]) -> None:
    """A saved evidence file can predate the verdict while already carrying a backward sum."""
    loss = document.get("training_loss")
    if not isinstance(loss, dict) or "first_non_finite" in loss:
        return
    why = "the report predates the training loss verdict"
    state = document.get("run_state")
    if not isinstance(state, dict) or state.get("state") != "unhealthy":
        reasons = state.get("reasons") if isinstance(state, dict) else None
        document["run_state"] = {"state": "unknown", "reasons": [
            *(reasons if isinstance(reasons, list) else []),
            {"code": "report_not_current", "state": "unknown", "detail": why}]}
    checks = document.get("kind_checks")
    if isinstance(checks, dict) and isinstance(checks.get("non_finite"), dict):
        checks["non_finite"].update(value="unavailable", reason=why)


def _watchdog_beside(source: Any) -> Path | None:
    if not isinstance(source, (str, Path)) or not Path(source).is_dir():
        return None
    directory = _ev_records._store_directory(Path(source))
    status = directory / "watchdog.json"
    if _ev_records.rank_number(directory.name) is not None and not status.is_file():
        return directory.parent / status.name
    return status


def read_watchdog(source: str | Path | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The server's progress status (`watchdog.json`), or None when there is none to read.

    A missing, half-written or unrecognised file is None, never an error: the status is
    rewritten every few seconds, and a reader may meet it mid-replace.

    Each field the server writes is kept only at the type it writes (`_STATUS_FIELDS`, `_RANK_FIELDS`; a whole number
    where it writes a float, never a boolean for a number), and the status returned names what was left out as
    `not_read`, in the server's key order, each name once, from a fixed vocabulary that holds no value of the file: a
    top-level key by its name, `ranks[]` for a rank entry that is not an object or whose `rank` is not a whole number of
    at least 0 (`ranks[].rank`), `ranks[].<key>` for a field of an entry (the entry stays), `run_state.reasons`,
    `duplicate_batches` for one whose own `kind` is another, and `pauses` for an entry without its four numbers. No
    server writes another type; only a status damaged by hand or by a disk holds one. An absent field is not named, and
    a key this reader does not know is kept. Every text of the status kept, a key of an object too, goes through the
    shared cleaner (`manifest.sanitize_text`) here, once: the texts the server copies from a sender (a rank's `phase`,
    its `capture_stopped` reason, its `liveness_reason`, the texts of its `ended`, the phase names of `pauses`), the
    server's own words (`summary`, a rank's `state`, `stream`, `severity`, `stopped_as`, an incident's `kind`), which
    the cleaner keeps as they are, and the texts under a key this reader does not know. A rank's `stack`, a stall
    incident's `stuck_at` and the judge's table of settings (`replica`'s `settings`) are kept as given
    (`_texts_cleaned` says why).
    """
    if source is None:
        return None
    if isinstance(source, _LookedStatus):
        document: Any = source
    elif isinstance(source, Mapping):
        document = dict(source)
    else:
        try:
            document = _json_loads(Path(source).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    if (not isinstance(document, dict) or document.get("schema_version") != 1
            or not isinstance(document.get("ranks"), (list, tuple))):
        return None
    return document if isinstance(document, _LookedStatus) else _read_fields(document)


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _from_zero(value: Any) -> bool:
    return _whole(value) and value >= 0


def _or_null(test: Any) -> Any:
    return lambda value: value is None or test(value)


def _text(value: Any) -> bool:
    return isinstance(value, str)


def _flag(value: Any) -> bool:
    return isinstance(value, bool)


def _object(value: Any) -> bool:
    return isinstance(value, Mapping)


def _list(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _counts(value: Any) -> bool:
    return isinstance(value, Mapping) and all(_whole(count) for count in value.values())


def _stop(value: Any) -> bool:
    return (isinstance(value, Mapping) and _text(value.get("reason", "")) and _number(value.get("seconds", 0))
            and _or_null(_from_zero)(value.get("step")))


_PAUSE_NUMBERS = ("count", "total_seconds", "max_seconds", "last_seconds")
# The type of each field of a status as the server writes it: server/src/watchdog/status.rs `run_status`,
# server/src/ingest/statuses.rs (`refresh_seconds`, `run_state`), server/src/ingest/judge_intake.rs (the judge's keys).
_STATUS_FIELDS: dict[str, Any] = {
    "abandoned": _flag, "critical_seconds": _number, "cross_rank_unread": _object,
    "duplicate_batches": lambda value: _object(value) and value.get("kind", "duplicate_batches") == "duplicate_batches",
    "incidents": _list, "missing_ranks": lambda value: _list(value) and all(_from_zero(rank) for rank in value),
    "missing_ranks_omitted": _from_zero, "ranks_compared": lambda value: _list(value) and all(map(_from_zero, value)),
    "recommended_silent_seconds": _or_null(_number), "refresh_seconds": _number, "replica": _object, "restart": _list,
    "run_id": _text, "run_state": _object, "server_running": _flag, "silent_factor": _number,
    "silent_floor_seconds": _number, "start_seconds": _number, "pause_seconds": _number,
    "summary": _text, "world_size": _or_null(_whole),
    "written_at_ms": _number,
}
_RANK_FIELDS: dict[str, Any] = {
    "attempt": _whole, "attempt_without_steps": _flag, "capture_stopped": _stop, "dropped_row_keys": _counts,
    "dropped_rows": _whole, "ended": _object, "heartbeat_age_seconds": _or_null(_number), "last_step": _or_null(_whole),
    "late_steps_confirmed": _whole, "lines_left_out": _whole, "lines_skipped": _whole, "liveness": _text,
    "liveness_reason": _text, "phase": _text, "phase_seconds": _number, "refused_batch_keys": _counts,
    "refused_batches": _whole, "rows_not_newer": _whole, "scalars_not_newer": _whole, "seconds_since_progress": _number,
    "severity": _or_null(_text), "stack": _object, "state": _text, "stopped_as": _text, "stream": _text,
    "silence_threshold_seconds": _number, "critical_after_seconds": _number,
    "superseded_rows": _whole, "work": _or_null(_whole),
}


def _read_fields(document: dict[str, Any]) -> "_LookedStatus":
    """`document` as `read_watchdog` returns it: each field at the server's type, its texts cleaned, and
    `not_read` naming what was left out. The caller's document and its values are not changed."""
    named: set[str] = set()
    status = _LookedStatus(document)
    for key, test in _STATUS_FIELDS.items():
        if key in status and not test(status[key]):
            del status[key]
            named.add(key)
    state = status.get("run_state")
    if isinstance(state, Mapping) and "reasons" in state and not isinstance(state["reasons"], list):
        status["run_state"] = {key: value for key, value in state.items() if key != "reasons"}
        named.add("run_state.reasons")
    if "pauses" in status:
        pauses = status["pauses"]
        kept: dict[str, Any] = {}
        for phase, stats in (pauses.items() if isinstance(pauses, Mapping) else ()):
            if isinstance(stats, Mapping) and all(_number(stats.get(key)) for key in _PAUSE_NUMBERS):
                kept[str(phase)] = stats
            else:
                named.add("pauses")
        if not isinstance(pauses, Mapping):
            del status["pauses"]
            named.add("pauses")
        else:
            status["pauses"] = kept
    entries = []
    for entry in status["ranks"]:
        if not isinstance(entry, Mapping):
            named.add("ranks[]")
            continue
        if "rank" in entry and not _from_zero(entry["rank"]):
            named.add("ranks[].rank")
            continue
        kept = {}
        for key, value in entry.items():
            test = _RANK_FIELDS.get(key)
            if test is not None and not test(value):
                named.add(f"ranks[].{key}")
                continue
            kept[key] = value
        entries.append(kept)
    status["ranks"] = entries
    cleaned = _texts_cleaned(status, given={"ranks": ("stack",), "incidents": ("stuck_at",)})
    status.clear()
    status.update(cleaned)
    status.not_read = tuple(sorted(named))
    return status


def _texts_cleaned(status: Mapping[str, Any], given: Mapping[str, tuple[str, ...]]) -> dict[str, Any]:
    """`status` with every text in it, a key of an object too, through the shared cleaner (`manifest.sanitize_text`),
    once, each different text cleaned once however often it stands; where two keys of one object read the same once
    cleaned, the first is kept. Numbers, booleans and null are as given, and so are the keys `given` names, for each
    object of the list under a top-level key: a rank's `stack` and a stall incident's `stuck_at`, the frames of where a
    stopped rank's main thread was, whose file names the stack grouping reads (the name after `site-packages`, else
    the base name, and a library's file told by its path). The judge's table of settings (`replica`'s `settings`) is
    kept as given too: its reader leaves out a setting whose name or value holds a credential or a private path, which
    the cleaner would shorten into one it compares. The server writes its own fixed words in the other places, which
    the cleaner keeps as they are, so a status a server wrote reads as written."""
    texts: dict[str, str] = {}

    def text(raw: str) -> str:
        clean = texts.get(raw)
        if clean is None:
            clean = texts[raw] = _manifest.sanitize_text(raw)
        return clean

    def walk(value: Any, kept: tuple[str, ...] = (), within: Mapping[str, tuple[str, ...]] | None = None) -> Any:
        if isinstance(value, str):
            return text(value)
        if isinstance(value, Mapping):
            out: dict[Any, Any] = {}
            for key, inner in value.items():
                if within is not None and key in within and isinstance(inner, list):
                    inner = [walk(item, within[key]) for item in inner]
                elif within is not None and key == "replica" and isinstance(inner, Mapping):
                    inner = walk(inner, ("settings",))
                elif key not in kept:
                    inner = walk(inner)
                out.setdefault(text(key) if isinstance(key, str) else key, inner)
            return out
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, tuple):
            return tuple(walk(item) for item in value)
        return value

    return walk(status, within=given)


REPORT_GRACE_SECONDS = 30.0
STATUS_STALE_FACTOR = 2.0


MISSING_NO_JUDGE = ("the server holds no incidents.json for this rank: no judge has reported on it (python -m"
                    " tensorquill serve runs the judge beside the server)")
MISSING_JUDGE_PENDING = ("the server holds no incidents.json for this rank yet; when its status was written{written}"
                         " a judge was attached and had not reported on it")
MISSING_SERVER_STOPPED = ("the server holds no incidents.json for this rank; when its status was written{written} the"
                          " server had stopped")
_JUDGE_PENDING_WORDS = "which has not yet reported"
_STATUS_UNREAD = object()


_EARLIEST_MS = 946_684_800_000.0
_AHEAD_MS = 86_400_000.0


def status_time_ms(value: Any) -> float | None:
    """`value` as milliseconds since the epoch when it is a time a status could have been written at, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        stamp = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(stamp) or stamp < _EARLIEST_MS or stamp > time.time() * 1000.0 + _AHEAD_MS:
        return None
    return stamp


def status_age_seconds(value: Any) -> float | None:
    """Seconds since `value` (`status_time_ms`), never below 0, or None when it is no time."""
    stamp = status_time_ms(value)
    return None if stamp is None else max(0.0, time.time() - stamp / 1000.0)


def _written(status: Mapping[str, Any]) -> str:
    """When a status was written, by its own clock (`written_at_ms`), as the sentences put it: " (N s ago)", or
    nothing when it gives no time (`status_time_ms`)."""
    clock = _status_clock(status)
    ahead = clock.get("reader_ahead_seconds") if clock is not None else None
    if clock is not None and clock.get("found") == "rewritten" and clock.get("how", "offset") != "offset":
        return " (written again while this reader watched it)"
    if clock is not None and clock.get("found") == "rewritten" and isinstance(ahead, (int, float)):
        return (f" (written again while this reader watched it; this reader's clock is about {abs(ahead):.0f} s"
                f" {'ahead of' if ahead >= 0 else 'behind'} the server's)")
    if isinstance(ahead, (int, float)) and ahead < 0:
        return f" ({-ahead:.0f} s ahead of this reader's clock)"
    age = status_age_seconds(status.get("written_at_ms"))
    return "" if age is None else f" ({age:.0f} s ago)"


def _missing_reason(folder: Path, status: Any = _STATUS_UNREAD) -> str:
    """The reason of a `missing` report of the rank folder `folder`, from the run's status (`status`, or the
    `watchdog.json` beside the folder, read only here when it is not given and a rank has parts and no report):
    `MISSING_SERVER_STOPPED` for a status that says its server had stopped, `MISSING_JUDGE_PENDING` for one whose
    judge had not reported on the rank, each with how long ago the status was written, and `MISSING_NO_JUDGE` for
    any other (no status, a server on its own, an older one with `--no-detect`). The limit: a status cannot say
    whether its server or its judge still runs, so neither sentence does."""
    if status is _STATUS_UNREAD:
        status = read_watchdog(folder.parent / "watchdog.json")
    if not isinstance(status, Mapping):
        return MISSING_NO_JUDGE
    if status.get("summary") == "server_stopped" or status.get("server_running") is False:
        return MISSING_SERVER_STOPPED.format(written=_written(status))
    state = status.get("run_state")
    reasons = state.get("reasons") if isinstance(state, Mapping) else None
    number = _ev_records.rank_number(folder.name)
    for reason in reasons if isinstance(reasons, list) else ():
        if not isinstance(reason, Mapping) or reason.get("code") != "ranks_unknown":
            continue
        ranks = reason.get("ranks")
        named = not isinstance(ranks, list) or number in ranks or len(ranks) >= LISTED_RANKS
        if named and _JUDGE_PENDING_WORDS in str(reason.get("detail") or ""):
            return MISSING_JUDGE_PENDING.format(written=_written(status))
    return MISSING_NO_JUDGE


def _later_kind(incident: Any) -> bool:
    """Whether a stored incident is of a kind this version does not hold (`INCIDENT_CLASSES`), as only a later judge's
    report holds one: the reader keeps its `sentence` and `attempt`, which no detector here can make again."""
    kind = incident.get("kind") if isinstance(incident, dict) else None
    return isinstance(kind, str) and kind not in _ev_kinds.INCIDENT_CLASSES


_INCIDENTS_NOT_READ_CHECK = "incidents_not_read"
_NOT_READ_SHAPES = {"no kind": "with no kind", "a kind that is not a text": "with a kind that is not a text",
                    "an empty kind": "with an empty kind", "not an object": "not an object"}


def _not_read_shape(incident: Any) -> str | None:
    """How an incident of a stored report cannot be read, in the words of `_NOT_READ_SHAPES`, or None when it can: it
    is not an object, or its `kind` is missing, null, not a text or the empty text. No judge writes such an incident;
    only a damaged or hand-altered report holds one."""
    if not isinstance(incident, dict):
        return "not an object"
    kind = incident.get("kind")
    if kind is None:
        return "no kind"
    if not isinstance(kind, str):
        return "a kind that is not a text"
    return None if kind else "an empty kind"


def _read_checks(document: dict[str, Any]) -> None:
    """Read each `not_checked` entry of a stored report or a saved evidence file whose `check` is neither a text nor
    null, which no judge writes (a damaged or hand-altered file), as one whose `check` is null: it names no check, and
    it still makes the run read degraded."""
    if isinstance(document.get("not_checked"), list):
        document["not_checked"] = [
            {**i, "check": None} if isinstance(i, dict) and not isinstance(i.get("check"), str | None) else i
            for i in document["not_checked"]]


_STATUS_WHERE = "the run's progress status (watchdog.json)"


def _incidents_not_read(shapes: list[str], where: str, **of: Any) -> dict[str, Any]:
    """The `not_checked` entry for the incidents of one place that could not be read, `where` naming the place in words
    (a rank's stored report, or the run's progress status, `_STATUS_WHERE`) and `of` the keys that name it in the entry
    (a rank's `rank` and `attempt`; none for the run's): how many and of which shape (`_not_read_shape`), never a value
    of theirs, which is foreign data of unknown shape."""
    if len(shapes) == 1:
        reason = (f"an incident of {where} could not be read ({shapes[0]}), so it is not listed and what it reports is"
                  " not checked")
    else:
        said = ", ".join(f"{shapes.count(shape)} {words}" for shape, words in _NOT_READ_SHAPES.items() if shape in shapes)
        reason = (f"{len(shapes)} incidents of {where} could not be read ({said}), so they are not listed and what they"
                  " report is not checked")
    return {"check": _INCIDENTS_NOT_READ_CHECK, **of, "reason": reason}


def _status_incidents(status: Mapping[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The run's own incidents of the server's progress status, each a copy, and the `not_checked` entries for them:
    its `incidents` list where it has one, else those `detect_watchdog_incidents` makes of it (none without a status).
    An entry of that list that cannot be read (`_not_read_shape`), which no server writes (a damaged or hand-altered
    `watchdog.json`), is not listed, and one `incidents_not_read` entry with no rank counts such entries, as
    `read_server_report` does for a rank's stored report. A rank's evidence built from its report (`_report_evidence`)
    holds that entry too, so the rank reads degraded; `combine_rank_evidence`, given the status, lists it once, for the
    run, and under no rank."""
    found = status.get("incidents") if status is not None else None
    unread = _ev_checks._status_kinds_not_read(status)
    if not isinstance(found, list):
        return ([i for i in _ev_liveness.detect_watchdog_incidents(status) if i.get("kind") not in unread],
                _status_not_read(status))
    not_read = [shape for i in found if (shape := _not_read_shape(i)) is not None]
    return ([dict(i) for i in found if _not_read_shape(i) is None and i.get("kind") not in unread],
            [*([_incidents_not_read(not_read, _STATUS_WHERE)] if not_read else []), *_status_not_read(status)])


def _status_not_read(status: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The run-level `not_checked` entry (check `status`, no rank, no attempt) for the fields of the status that
    `read_watchdog` did not read for their type (its `not_read`), or none. Every reader lists it where it lists the
    status's `incidents_not_read` entry (`_status_incidents`), and the rank's evidence built from its records too, so
    the run reads degraded; `job_stalled` and `rank_silent` read unavailable with it when a field they are judged from is
    named, and `duplicate_batches` in the all-ranks view when its object is (`evidence_checks._status_kinds_not_read`),
    and no incident of such a kind is made of what is left."""
    entry = _ev_checks._status_not_read_entry(getattr(status, "not_read", ()) if status is not None else ())
    return [entry] if entry is not None else []


_CHANGED_PARTS = "The stored training parts have changed since this report was judged."


def _report_with_setup_order(folder: Path, **options):
    """Keep the physical selection and any rank-zero setup disagreement private to the reading."""
    parts = {}
    look = read_server_report(folder, _setup_parts=parts, **options)
    return {**look, **parts} if parts else look


def read_server_report(
    folder: str | Path,
    *,
    overload_threshold: float | None = None,
    drift_tolerance: float | None = None,
    starve_window: int | None = None,
    starve_ratio: float | None = None,
    update_window: int | None = None,
    below_precision: str | None = None,
    status: Any = _STATUS_UNREAD,
    _setup_parts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read a rank's `incidents.json` from a server's store and say whether it can be used.

    The thresholds are the server's (`tensorquill-server --thresholds`), and the report lists
    the ones it applied (`applied_thresholds`). A reader takes those: a threshold left at None
    here is not compared. Only one given here that differs from what the server applied makes
    the report `other_thresholds`.

    `folder` is `runs/<run_id>/rank=<rank>`. The report has no clock in it; what makes it
    current is that its `attempt` and `last_step` match the newest part and its `training_parts` matches
    the count across all attempts. Reports before revision 9 can lack the count. No part is opened.
    An empty `incidents` list means "no incidents" only in a report that is current. An incident that cannot be read
    (`_not_read_shape`: not an object, or its `kind` missing, null, not a text or empty), which no judge writes (a
    damaged or hand-altered report), is taken out of the report's `incidents`, and the report's `not_checked` gets one
    `incidents_not_read` entry that counts such incidents, so every reader lists them as not checked and none counts one.
    A `not_checked` entry whose `check` is neither a text nor null is read as one whose `check` is null (`_read_checks`).

    Returns `{"state", "reason", "stored", "report", "stored_order", "revision", "found_by"}`: `found_by` is
    `[kind, step, attempt]` of each incident of the report that has a whole step and attempt, read before the
    `attempt` a judge adds is taken out of the report (for the MCP server's cursor, and for the guidance and the report's
    line a reader makes of an incident: `evidence_common._with_judged_attempts`; an incident of a kind this version
    does not hold keeps its `attempt` and `sentence`), `stored` is `(attempt, last step)`
    of the newest part or None, `report` the parsed file or None, `stored_order` the rank's attempts oldest first as
    its `attempts.json` holds them (`stored_attempt_order`; None for a store with no such file, where nothing says
    which of two attempts is the later: `_not_current_by_status`), `revision` the SHA-256 of the file's
    text as read (None when no text was read or it is not complete JSON), which is how a watcher tells one report from another,
    any byte of it changed (Dec 11, 2026: before, a report whose thresholds or incidents changed at
    the same attempt, last step, steps and rebuilds read as the one already written), and `state` one of

    - `current`: the report covers every stored step, and no threshold given here differs
      from the one the server applied.
    - `nothing_stored`: no parts and no report yet.
    - `missing`: parts, but no report (no judge runs beside the server, `python -m tensorquill
      serve`, or the moment between the first part and its report). Its reason is read from the run's status:
      `status`, the one a caller looking at many ranks read once, or else the `watchdog.json` beside the folder,
      read only then (`_missing_reason`).
    - `behind`: the report stops before the newest stored part or cannot account for all the training parts. Normal for a moment after
      each part; lasting, it means no judge runs or its judging failed, or the judge stopped
      between a part and its report.
    - `unreadable`: the file could not be read or parsed this time.
    - `unusable`: not a report for this rank, from a server with fewer kinds, ahead of the
      store, or beside parts whose names say nothing about their steps.
    - `other_thresholds`: a threshold given here differs from the one the server applied.

    A threshold the detectors refuse (`check_thresholds`: a negative or non-finite number, a
    window below 1 or not whole, a bool) raises `ValueError` before anything is read,
    as `build_evidence` does (L15, Nov 20, 2026: it read as `other_thresholds`, or as `current`
    for a bool equal to the server's value).
    """
    _ev_thresholds.check_thresholds(overload_threshold=overload_threshold, drift_tolerance=drift_tolerance,
                     starve_window=starve_window, starve_ratio=starve_ratio,
                     update_window=update_window, below_precision=below_precision)
    folder = _ev_records._store_directory(Path(folder))
    # The store only adds training parts. Read the report first so the listing includes every part it judged.
    try:
        text = (folder / "incidents.json").read_text(encoding="utf-8")
        report = _json_loads(text)
    except (OSError, ValueError) as error:
        report = error
    order, attempt_order, unreadable = _ev_records._read_attempt_order(folder)
    through = None
    if isinstance(report, dict) and type(report.get("attempt")) is int and type(report.get("last_step")) is int:
        through = (report["attempt"], report["last_step"])
    scalar_counts = []
    stored, _, unknown, count, total = _ev_records._training_parts(
        folder, order, through, scalar_counts=scalar_counts, setup_parts=_setup_parts if _ev_records.rank_number(folder.name) == 0 else None)

    if _setup_parts is not None:
        _setup_parts["order_unreadable"] = unreadable
        _setup_parts["scalar_count"] = scalar_counts[0] if scalar_counts else None
        if unknown:
            _setup_parts["unknown_parts"] = True
        _setup_parts["selection"] = _ev_records._Selection(folder, (order, attempt_order, unreadable), total)
    revision: str | None = None
    found: list[list[Any]] = []

    def result(state: str, reason: str, report: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"state": state, "reason": reason, "stored": stored, "report": report, "attempt_order": attempt_order,
                "stored_order": order, "revision": revision, "found_by": found}

    if isinstance(report, FileNotFoundError):
        if stored is None and not unknown:
            return result("nothing_stored", "nothing is stored for this rank yet")
        return result("missing", _missing_reason(folder, status))
    if isinstance(report, OSError):
        return result("unreadable", f"incidents.json cannot be read ({report})")
    if isinstance(report, UnicodeDecodeError):
        return result("unreadable", "incidents.json is not UTF-8 text")
    if isinstance(report, ValueError):
        return result("unreadable", "incidents.json is not complete JSON")
    revision = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if (
        not isinstance(report, dict) or report.get("schema_version") != 1 or report.get("source") != "tensorquill-server"
        or not isinstance(report.get("incidents"), list) or _ev_records._whole_attempt(report.get("attempt")) is None
        or not isinstance(report.get("checked") or [], list) or not isinstance(report.get("thresholds") or {}, dict)
    ):
        return result("unusable", "incidents.json is not a report this version can read")
    not_read = [shape for i in report["incidents"] if (shape := _not_read_shape(i)) is not None]
    guided = any(isinstance(i, dict) and i.get("kind") == "non_finite" and "guidance" in i
                 for i in report["incidents"])
    report["incidents"] = [
        _ev_common._checked_batch_incident({k: v for k, v in i.items() if k not in ("proven", "guidance")
                                            and (k != "sentence" or _later_kind(i))}, report.get("rank"))
        for i in report["incidents"] if _not_read_shape(i) is None
    ]
    _read_checks(report)
    from . import evidence_diagnostics as _ev_diagnostics

    for name in _ev_diagnostics.FAMILIES:
        if name in report and not _ev_diagnostics.checked_block(name, report[name], report.get("rank")):
            del report[name]
            existing = report.get("not_checked")
            report["not_checked"] = [*(existing if isinstance(existing, list) else ()),
                                     {"check": name, "reason": "unreadable"}]
    report = _checked_retention(report, scalar_counts[0] if scalar_counts else None)
    _check_gradient_boundary(report, folder, _setup_parts, guided)
    if not_read:
        listed = report.get("not_checked")
        rank, attempt = _ev_records.rank_number(folder.name), _ev_records._whole_attempt(report["attempt"])
        report["not_checked"] = [*(listed if isinstance(listed, list) else ()), _incidents_not_read(
            not_read, f"rank {rank}'s stored report (attempt {attempt})", rank=rank, attempt=attempt)]
    found = [[i["kind"], i["step"], i["attempt"]] for i in report["incidents"] if isinstance(i, dict)
             and isinstance(i.get("kind"), str) and type(i.get("step")) is int and type(i.get("attempt")) is int]
    report["incidents"] = [i if _later_kind(i) else _ev_common._without_added_attempt(i) for i in report["incidents"]]
    if f"rank={report.get('rank')}" != folder.name or str(report.get("run_id")) != folder.parent.name:
        return result("unusable", f"incidents.json is for run {report.get('run_id')!r} rank {report.get('rank')!r}, not this folder")
    if isinstance(loss := report.get("training_loss"), Mapping) and "first_non_finite" not in loss:
        return result("unusable", "the report predates the training loss verdict", report)
    absent = [kind for kind in _ev_kinds.SERVER_KINDS if kind not in (report.get("checked") or ())]
    if absent:
        return result("unusable", f"the server's report does not cover {', '.join(absent)} (an older server wrote it)", report)
    if unknown or stored is None:
        return result("unusable", "the stored parts are not named by attempt and step, so the report cannot be dated", report)
    applied = report.get("thresholds") or {}
    if applied.get("spike_sustain") != _ev_common.SPIKE_SUSTAIN:
        return result("unusable", "the server's report was made without the per-parameter gradient and stalled-weight"
                      " rules (an older server wrote it)", report)
    asked = _ev_thresholds._given_thresholds({
        "overload_threshold": overload_threshold, "drift_tolerance": drift_tolerance,
        "starve_window": starve_window, "starve_ratio": starve_ratio,
        "update_window": update_window, "below_precision": below_precision,
    })
    applied = {**applied, "below_precision": _ev_thresholds._read_thresholds(report)[0]["below_precision"]}
    differing = [name for name, value in asked.items() if not _ev_thresholds._same_threshold(value, applied.get(name))]
    last_step = _ev_records._whole_attempt(report.get("last_step"))
    reported = (report["attempt"], last_step if last_step is not None else -(2**63))
    where = f"step {last_step} of attempt {report['attempt']}"
    marked = "training_parts" in report or report.get("judge_revision") in (9, 10)
    changed = count is None or (marked and (not count or type(report.get("training_parts")) is not int
                                           or report["training_parts"] != count))
    if differing and _setup_parts is not None:
        _setup_parts["matches_training"] = not changed and reported == stored
    if differing:
        what = ", ".join(f"{name} {applied.get(name)!r} where {asked[name]!r} was asked for" for name in differing)
        return result("other_thresholds", f"the server applied {what}", report)
    if (_ev_records._attempt_place(order, reported[0]), reported[1]) <= (_ev_records._attempt_place(order, stored[0]), stored[1]):
        if changed:
            return result("behind", _CHANGED_PARTS, report)
        if reported == stored:
            return result("current", f"the server's report is current through {where}", report)
        return result("behind", f"the server's report stops at {where} and the store holds step {stored[1]} of"
                      f" attempt {stored[0]}", report)
    return result("unusable", f"the server's report reaches {where}, past the stored step {stored[1]} of"
                  f" attempt {stored[0]}", report)


def _layout_stamp(path):
    from .sink import _file_version

    try:
        return _file_version(path.stat())
    except OSError:
        return None


def _layout_digest(manifest):
    """Track only the sanitized declaration that can affect the guidance."""
    from . import evidence_gradient_boundary as _boundary

    config = (manifest or {}).get("config")
    if isinstance(config, dict) and _boundary._LAYOUT in config:
        return _manifest._fingerprint(config[_boundary._LAYOUT])
    return None


def _gradient_manifest(folder):
    manifest = _manifest.find_manifest(folder, folder.parent.name)
    if manifest and manifest.get("run_id") == folder.parent.name:
        return manifest, _layout_digest(manifest)
    return None, None


def _gradient_evidence_digest(mark, block, incident):
    """Bind the observation to the saved layout, ordered names and batch. This checks consistency only."""
    return _manifest._fingerprint([mark, block, incident["gradients"], incident["batch"]])


def _check_gradient_boundary(report, folder, parts, guided):
    """A changed declaration can invalidate guidance without changing a training verdict."""
    from . import evidence_gradient_boundary as _boundary

    mark = report.pop("gradient_layout_digest", None)
    receipt = report.pop("gradient_evidence_digest", None)
    hits = [i for i in report["incidents"] if i.get("kind") == "non_finite"]
    if len(hits) != 1:
        report.pop("gradient_boundary", None)
        return
    stamp = _layout_stamp(folder.parent / _manifest.STORE_MANIFEST)
    manifest, current = _gradient_manifest(folder)
    supplied = "gradient_boundary" in report
    block = _boundary.rank_block(report)
    if (not current or current != mark or block is None or not _boundary.authorized(block, manifest, hits[0])
            or (block["value"]["status"] == "observed"
                and receipt != _gradient_evidence_digest(mark, block, hits[0]))):
        report.pop("gradient_boundary", None)
    if parts is not None:
        parts["layout_stamp"] = stamp
        # A size-limited report can omit the proof and even the receipt. Keep such a
        # report until the input changes instead of rebuilding it on every restart.
        parts["layout_changed"] = ((current != mark and (guided or mark is not None))
                                   or (supplied and "gradient_boundary" not in report))


def _cached_report(folder, previous, look):
    report = _checked_retention(previous["report"], look.get("scalar_count"))
    if ("gradient_boundary" in report
            and _layout_stamp(folder.parent / _manifest.STORE_MANIFEST) != previous.get("layout_stamp")):
        return {k: v for k, v in report.items() if k != "gradient_boundary"}
    return report


def _checked_retention(report, scalar_count):
    """A late score can dispute a comparison even during grace for forward training progress."""
    if "retention" not in report or (type(report.get("scalar_parts")) is int and report["scalar_parts"] == scalar_count):
        return report
    result = dict(report, retention={"observations": [], "omissions": ["incomplete_history"]}, evaluation_gap=True)
    result.pop("scalar_parts", None)
    return result


def _changed_parts(look: Mapping[str, Any]) -> bool:
    """A late part can invalidate a judgment even within the normal wait for forward progress."""
    return look.get("state") == "behind" and look.get("reason") == _CHANGED_PARTS


def _cached_parts_changed(folder: Path, look: Mapping[str, Any], previous: Mapping[str, Any] | None) -> bool:
    """The report held during grace may itself predate the one now behind."""
    if _changed_parts(look) or look.get("unknown_parts") or look["selection"].training is None:
        return True
    if not previous or look["state"] not in ("behind", "missing", "unreadable"):
        return False
    count = previous.get("training_parts")
    report = look.get("report") or {}
    if count is None or count == report.get("training_parts"):
        return False
    at = previous["attempt"], previous["last_step"]
    if at == (report.get("attempt"), report.get("last_step")):
        return True
    return _ev_records._training_parts(folder, look.get("stored_order"), at)[3] != count


def _detection(look: Mapping[str, Any], source: str, rank: int | None) -> dict[str, Any]:
    """Where an evidence file's incidents came from, for its `detection` key."""
    report, stored = look.get("report") or {}, look.get("stored")
    return {
        "source": source,
        "state": look["state"],
        "reason": look["reason"],
        "rank": report.get("rank", rank),
        **({"stored_attempt": stored[0], "stored_last_step": stored[1]} if stored else {}),
        **({f"report_{key}": report[key] for key in ("attempt", "last_step", "steps", "rebuilds") if key in report}),
        **({"report_training_parts": count} if type(count := report.get("training_parts")) is int and count > 0 else {}),
        **({"report_judge_revision": revision}
           if type(revision := report.get("judge_revision")) is int and 0 < revision < 2**63 else {}),
        **({"attempt_order": look["attempt_order"]} if look.get("attempt_order") else {}),
    }


_JUDGE_REVISION = 9
_WHOLE_VERSION = 1


def _comparison_settings(tolerance: float) -> dict[str, Any]:
    """The settings that the judge stamps on each cross-rank comparison."""
    from .data_checks import DUPLICATE_WINDOW

    return {"drift_tolerance": tolerance, "duplicate_window": DUPLICATE_WINDOW, "columns_not_read": 8,
            "numerical_settings": 2, "activation_compare": 1, "loss_weighting": 1, "batch_plan": 1,
            "whole_norms": _WHOLE_VERSION, "judge_revision": _JUDGE_REVISION}


def _comparison_covers_rank(replica: Mapping[str, Any], rank: str, mark: list[Any], count: Any,
                            report: Mapping[str, Any]) -> bool:
    """Whether this report and the stored comparison describe the same rank generation."""
    made = replica.get("made_with")
    if count is None and "training_parts" not in replica:
        return not isinstance(made, Mapping) or made.get("judge_revision") not in (9, 10)
    tolerance = (report.get("thresholds") or {}).get("drift_tolerance")
    revision = report.get("report_judge_revision" if report.get("source") == "server" else "judge_revision")
    if (type(replica.get("v")) is not int or replica["v"] != 1
            or type(revision) is not int or revision not in (_JUDGE_REVISION, _JUDGE_REVISION + 1)
            or "drift_tolerance" in (report.get("thresholds_assumed") or ())
            or type(tolerance) not in (int, float)
            or not _ev_thresholds._same_threshold(tolerance, replica.get("tolerance"))):
        return False
    expected = _comparison_settings(tolerance)
    if not isinstance(made, Mapping) or made.keys() != expected.keys():
        return False
    if not _ev_thresholds._same_threshold(tolerance, made["drift_tolerance"]):
        return False
    if any(type(made[k]) is not int or made[k] != v for k, v in expected.items() if k != "drift_tolerance"):
        return False
    counts, covers = replica.get("training_parts"), replica.get("covers")
    return (type(count) is int and count > 0 and isinstance(counts, Mapping)
            and type(counts.get(rank)) is int and counts[rank] == count
            and isinstance(covers, Mapping) and covers.get(rank) == mark
            and all(type(n) is int for n in (*covers[rank], *mark)))


def _without_comparison(status: Mapping[str, Any]) -> dict[str, Any]:
    """Exclude stale cross-rank findings, preserving clock, liveness and unread status fields."""
    kept = copy.copy(status) if isinstance(status, dict) else dict(status)
    kept.pop("replica")
    kept.pop("duplicate_batches", None)
    kept["ranks_compared"] = []
    if isinstance(kept.get("incidents"), list):
        kept["incidents"] = [i for i in kept["incidents"] if not isinstance(i, Mapping) or i.get("kind") != "duplicate_batches"]
    return kept


def _stale_rank_comparison(status: Mapping[str, Any] | None, detection: Mapping[str, Any],
                           report: Mapping[str, Any] | None = None) -> bool:
    replica = (status or {}).get("replica")
    if not isinstance(replica, Mapping) or not detection:
        return False
    if detection.get("source") == "python":
        made = replica.get("made_with")
        return ("training_parts" in replica or detection.get("report_training_parts") is not None
                or (isinstance(made, Mapping) and made.get("judge_revision") in (9, 10)))
    return not _comparison_covers_rank(
        replica, str(detection.get("rank")), [detection.get("report_attempt"), detection.get("report_last_step")],
        detection.get("report_training_parts"), report or detection)


def _comparison_pending(state: dict[str, Any], status: Mapping[str, Any]) -> None:
    """An empty single-rank object has no comparison to withhold."""
    replica = status["replica"]
    covers = replica.get("covers")
    if (isinstance(covers, Mapping) and len(covers) == 1 and not status.get("duplicate_batches")
            and not any(replica.get(k) for k in ("steps", "replica_drift", "probe", "batch_plan", "loss_weighting"))):
        return
    if state["state"] == "healthy" and not any(r["code"] == "report_not_current" for r in state["reasons"]):
        state["state"] = "unknown"
        state["reasons"].append(_reason("unknown", "report_not_current", "The stored rank comparison is not current."))


def _report_evidence(
    folder: Path,
    look: Mapping[str, Any],
    status: Mapping[str, Any] | None,
    *,
    traincheck: str | Path | None = None,
    flight_recorder: str | Path | None = None,
    flight_recorder_prefix: str | None = None,
) -> dict[str, Any]:
    """Evidence built from a current server report and the server's status, with no part read
    (one is, the newest, when a stuck collective has to be dated against the last step).

    The incidents are in the order `build_evidence` gives them. It has no `samples`,
    `weight_trends` or router sizes: those are per-step data, which stays in the parts. The
    probe's `head_trends` are the report's, which a server made them for from every stored
    probe (L15, Nov 20, 2026); a report from an older server has none, and neither does this.
    """
    report = look["report"]
    record_incidents = [dict(incident) for incident in report["incidents"] if isinstance(incident, Mapping)]
    incidents = [i for i in record_incidents if i.get("kind") != "replica_drift"]
    detection = _detection(look, "server", None)
    current = _without_comparison(status) if _stale_rank_comparison(status, detection, report) else status
    stream_incidents, unread = _status_incidents(current)
    incidents.extend(stream_incidents)
    not_checked = [
        *(dict(item) for item in report.get("not_checked") or ()
          if isinstance(item, dict) and item.get("check") not in ("flight_recorder", "traincheck")),
        *unread,
    ]

    def newest_ts() -> float | None:
        _, part, _ = _ev_records._newest_part(folder)
        return _ev_records._newest_stamp(_ev_records._read_part(part) if part else ())

    last_step = _ev_records._whole_attempt(report.get("last_step")) or 0
    traincheck_summary, recorder_summary = _ev_liveness._check_other_sources(
        incidents, stream_incidents, not_checked, last_step=last_step, newest_ts=newest_ts,
        traincheck=traincheck, flight_recorder=flight_recorder, flight_recorder_prefix=flight_recorder_prefix,
    )
    incidents.extend(i for i in record_incidents if i.get("kind") == "replica_drift")
    _ev_kinds.with_classes(incidents)
    applied, assumed = _ev_thresholds._read_thresholds(report)
    own_rank = report.get("rank") if _ev_records._whole_attempt(report.get("rank")) is not None else _ev_records._own_rank(folder)
    evidence = {
        "schema_version": 1,
        "run_id": report.get("run_id"),
        "rank": own_rank,
        "run": _manifest.run_block(report.get("run_id"), _manifest.find_manifest(folder, report.get("run_id"))),
        "overload_threshold": applied["overload_threshold"],
        "starve_window": applied["starve_window"],
        "starve_ratio": applied["starve_ratio"],
        "incidents": incidents,
        "samples": [],
        "detection": {**detection, "moe_flagged": report.get("moe_flagged"),
                      "thresholds": applied, **({"thresholds_assumed": assumed} if assumed else {})},
        **({"not_checked": not_checked} if not_checked else {}),
        **({"skipped_updates": dict(found)} if isinstance(found := report.get("skipped_updates"), Mapping) else {}),
        **({"microbatches": dict(counted)} if isinstance(counted := report.get("microbatches"), Mapping) else {}),
        **({"checkpoint_tensors": dict(served)} if isinstance(served := report.get("checkpoint_tensors"), Mapping) else {}),
        **({"resume_position": dict(position)} if isinstance(position := report.get("resume_position"), Mapping) else {}),
        **({"loss_weighting": dict(note)} if isinstance(note := report.get("loss_weighting"), Mapping) else {}),
        **({"batch_plan": dict(planned)} if isinstance(planned := report.get("batch_plan"), Mapping) else {}),
        **({"training_loss": dict(loss)} if isinstance(loss := report.get("training_loss"), Mapping) else {}),
        **({"resume_config": dict(config)} if isinstance(config := report.get("resume_config"), Mapping) else {}),
        **({"head_trends": dict(heads)} if isinstance(heads := report.get("head_trends"), Mapping) and heads else {}),
        **({"moe_source": dict(source)} if isinstance(source := report.get("moe_source"), Mapping) and source else {}),
        **{name: dict(block) for name in ("gradient_boundary", "passes", "expert_parameters", "retention", "training_diagnostics", "integrity", "numerical_health")
           if isinstance(block := report.get(name), Mapping) and block},
        **({"slices": dict(sliced)} if isinstance(sliced := report.get("slices"), Mapping) and sliced else {}),
        **{name: dict(block) for name in _ev_trends.MEASUREMENT_BLOCKS if isinstance(block := report.get(name), Mapping) and block},
        **({"flight_recorder": recorder_summary} if recorder_summary else {}),
        **({"traincheck": traincheck_summary} if traincheck_summary else {}),
        **({"watchdog": {**{k: status[k] for k in (
            "summary", "written_at_ms", "world_size", "pauses", "recommended_silent_seconds",
            "silent_floor_seconds", "critical_seconds",
        ) if k in status}, **_rank_dropped_rows_said(status, own_rank), **_clock_said(status)}} if status else {}),
    }
    rank_checks = report.get("kind_checks")
    if isinstance(rank_checks, Mapping) and all(
        isinstance(rank_checks.get(kind), Mapping) and rank_checks[kind].get("value") in _ev_kinds.KIND_CHECK_VALUES
        for kind in _ev_kinds.SERVER_KINDS
    ):
        others = _ev_checks.other_kind_checks(
            status=status, status_expected=True, not_checked=not_checked,
            flight_recorder=flight_recorder is not None, traincheck=traincheck is not None,
        )
        evidence["kind_checks"] = _ev_checks.checked_where_reported({
            kind: dict({**rank_checks, **others}[kind]) for kind in _ev_kinds.INCIDENT_CLASSES
        }, incidents)
    evidence["run_state"] = _per_rank_run_state(evidence, status, _status_age(status), steps_judged=bool(report.get("steps")),
                                                attempt=_ev_records._whole_attempt(report.get("attempt")),
                                                order=look.get("stored_order"))
    if current is not status:
        _comparison_pending(evidence["run_state"], status)
    return evidence


RUN_STATES = ("healthy", "degraded", "unknown", "unhealthy")
_STATUS_HEALTHY = ("active", "finished")
RANK_STATES = ("active", "starting", "paused", "silent", "unresponsive", "reconnecting", "lost", "finished",
               "capture_stopped")
LISTED_RANKS = 1_000


def _reason(state: str, code: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"state": state, "code": code, **extra, "detail": detail}


def newest_attempt(records: Iterable[Mapping[str, Any]]) -> int | None:
    """The newest attempt among `records` (a record that names none is attempt 0), or None for
    none: the one that first appears last (contract 1), not the highest number."""
    places = dict.fromkeys(_ev_records._whole_attempt(r.get("attempt", 0)) or 0 for r in records)
    return next(reversed(places), None)


def capture_stopped_in(status: Mapping[str, Any] | None, ranks: Iterable[int] | None = None,
                       run_ends: Mapping[int, Any] | None = None) -> dict[int, dict[str, Any]]:
    """The one decision on a rank whose capture stopped while training went on (contract 3), which every reader takes
    (Dec 4, 2026): each rank (of `ranks`, or every rank the status lists, each a whole number) whose entry in the
    server's status holds a `capture_stopped` that is not null, with the stop as the entry gives it: `reason`, and
    `step` where the status says it (null: before any step). Such a rank is judged on the steps it stored, and its
    incidents are listed and count as any rank's; from the stop on it is unknown: in the run state's `ranks_unknown`
    (as the server's `run_state` counts it, server/src/watchdog.rs), and in the all-ranks view's `unknown_ranks`,
    never among `judged_ranks` or `clean_ranks`, never called current, and named in `capture_stopped_ranks` with its
    stop under `capture_stopped`. The view's builders, the run listing, `compare` and the MCP tools read it so.

    `run_ends` are the ranks' local records files' ends (`run_end`, `sink.read_end_marker`): one whose stop notice
    beside the file reads `capture_stopped` is the same fact for a run kept as local files, with the notice's reason
    and step. A rank the status names keeps the status's stop."""
    wanted = None if ranks is None else set(ranks)
    found: dict[int, dict[str, Any]] = {}
    for rank, end in (run_ends or {}).items():
        if (isinstance(end, Mapping) and end.get("state") == "capture_stopped" and isinstance(rank, int)
                and not isinstance(rank, bool) and (wanted is None or rank in wanted)):
            found[rank] = {"reason": _stop_reason(end.get("reason")), **({"step": end["step"]} if "step" in end else {}),
                           **{key: end[key] for key in ("step_not_read", "last_stored_step") if key in end}}
    for entry in (status or {}).get("ranks") or ():
        if not isinstance(entry, Mapping) or entry.get("capture_stopped") is None:
            continue
        rank = entry.get("rank")
        if isinstance(rank, int) and not isinstance(rank, bool) and (wanted is None or rank in wanted):
            said = entry["capture_stopped"]
            stop = {"reason": _stop_reason(said.get("reason") if isinstance(said, Mapping) else None)}
            if isinstance(said, Mapping) and "step" in said:
                stop["step"] = said["step"]
            found[rank] = stop
    return dict(sorted(found.items()))


def _stop_reason(reason: Any) -> str:
    """A stop's reason as every reader prints and returns it: text of at most `sink.STOP_REASON_CHARS` characters (the
    writer's and the server's cap), "unknown" for none, empty or not text."""
    from .sink import STOP_REASON_CHARS

    return reason[:STOP_REASON_CHARS] if isinstance(reason, str) and reason else "unknown"


def _kinds_judged(checks: Any) -> dict[str, Any]:
    """Of one rank's own `kind_checks` (`stated_kind_checks`): how many kinds it checked of how many, for
    `judged_to_stop`; empty when its report or evidence does not say."""
    if not isinstance(checks, Mapping):
        return {}
    own = [checks.get(kind) for kind in _ev_kinds.KIND_INPUTS]
    return {"kinds_checked": sum(1 for check in own if isinstance(check, Mapping) and check.get("value") == "checked"),
            "kinds": len(_ev_kinds.KIND_INPUTS)}


def judged_to_stop_words(judged: Mapping[Any, Any] | None) -> str | None:
    """What was judged of the ranks judged up to their capture's stop (a view's `judged_to_stop`: each rank's
    `through_step` and `incidents` on the steps it stored), or None for none: "rank 1's stored steps through step 7 were
    judged, 4 of the 36 kinds read from step records checked: no incident", from the rank's own `kind_checks` of those
    kinds (`kinds_checked`, `kinds`), as its report and its evidence both give them; with none
    checked, "nothing could be checked", never "no incident" (Dec 4, 2026; before, a stopped rank with no incident read
    only as one nothing is said of)."""
    if not judged:
        return None

    def parts(found: Any) -> tuple[str, str]:
        """Through which step, and what was found: with the rank's own kinds checked, "N of the 36 kinds read from step
        records checked: no incident" (0 checked: "nothing could be checked"); without them, the incidents found, if any, and that what was
        checked is not stated, never "no incident"."""
        found = found if isinstance(found, Mapping) else {}
        step, count = found.get("through_step"), found.get("incidents")
        checked, kinds = found.get("kinds_checked"), found.get("kinds")
        through = f"through step {step}" if isinstance(step, int) and not isinstance(step, bool) else ""
        incidents = (f"{count} incident{'s' if count != 1 else ''}" if isinstance(count, int) and not isinstance(count, bool)
                     and count else "no incident" if count == 0 else "")
        if isinstance(checked, int) and isinstance(kinds, int):
            if checked == 0 and not count:
                return through, "nothing could be checked"
            return through, (f"{checked} of the {kinds} kinds read from step records checked"
                             + (f": {incidents}" if incidents else ""))
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return through, f"{incidents} found, what was checked not stated"
        return through, "what was checked not stated"

    ranks = sorted(judged, key=lambda r: int(r))
    if len(ranks) == 1:
        through, what = parts(judged[ranks[0]])
        if what == "nothing could be checked":
            return f"rank {ranks[0]}'s stored steps{' ' + through if through else ''}: nothing could be checked"
        return f"rank {ranks[0]}'s stored steps{' ' + through if through else ''} were judged" + (f", {what}" if what else "")
    listed = []
    for rank in ranks:
        through, what = parts(judged[rank])
        listed.append(f"{rank} ({', '.join(part for part in (through, what) if part) or 'judged'})")
    return "the stored steps of ranks " + "; ".join(listed) + " were judged"

def _stop_said(stop: Any) -> str:
    """One stop in words: its reason (`_stop_reason`) and its step (`capture_stopped_step_words`), or, for a stop notice
    whose step is not one, that its step is not readable from the notice and the file's last stored step."""
    stop = stop if isinstance(stop, Mapping) else {}
    reason = _stop_reason(stop.get("reason"))
    if stop.get("step_not_read"):
        last = stop.get("last_stored_step")
        return (f"{reason}, its step not readable from the stop notice"
                + (f"; the file's last stored step is {last}" if isinstance(last, int) and not isinstance(last, bool) else ""))
    words = _ev_liveness.capture_stopped_step_words(stop)
    return f"{reason}, {words}" if words else reason


def _ended_stop(rank: Any, end: Any) -> dict[str, Any] | None:
    """A local file's stop as `run_state`'s `stopped_here` takes it (`capture_stopped_in` of its `run_end`), or None."""
    return capture_stopped_in(None, None, {rank: end}).get(rank) if isinstance(rank, int) else None


def _capture_stopped_ranks(status: Mapping[str, Any]) -> list[int]:
    """The ranks `capture_stopped_in` names, in order."""
    return list(capture_stopped_in(status))


def capture_stopped_words(stopped: Mapping[Any, Mapping[str, Any]]) -> str | None:
    """The one sentence every reader prints for the ranks whose capture stopped (`capture_stopped_in`, or a view's
    `capture_stopped`, keyed by rank or its text), or None for none: "rank 1's capture stopped while training went on
    (sink_error, after committing step 7): nothing is judged there since". It says the stop alone: a rank's incidents
    on the steps it stored are listed where they are counted."""
    if not stopped:
        return None
    ranks = sorted(stopped, key=lambda r: int(r))
    one = len(ranks) == 1
    said = _stop_said

    who = (f"rank {ranks[0]}'s capture stopped while training went on ({said(stopped[ranks[0]])})" if one else
           "the capture of ranks " + ", ".join(f"{r} ({said(stopped[r])})" for r in ranks) + " stopped while training went on")
    return f"{who}: nothing is judged there since"


def _previous_job_ranks(status: Mapping[str, Any]) -> Iterable[int]:
    """Ranks retained for liveness whose reports belong to the previous job."""
    restart = status.get("restart")
    if isinstance(restart, list):
        for entry in restart:
            if isinstance(entry, Mapping) and entry.get("previous_job") is True and type(entry.get("rank")) is int:
                yield entry["rank"]


def _not_current_by_status(status: Mapping[str, Any], judged: Mapping[int, int | None],
                           orders: Mapping[int, Sequence[int] | None] | None = None) -> dict[int, str]:
    """The judged ranks that the server's status says were judged by an earlier attempt, with why:
    the status marks the rank `attempt_without_steps` (the job was started again and the new
    attempt has stored nothing), or names another attempt than the one judged. The rule of
    `run_state` in server/src/watchdog.rs (lane U6), applied here (L6, Nov 19, 2026). A status
    entry that names no attempt (a server from before attempts) and an attempt not known here
    (None) are not compared.

    `orders` is each rank's attempts oldest first as its store holds them (`attempts.json`, the
    `stored_order` of `read_server_report`). A status that shows an attempt the store placed before
    the one judged is the older of the two files, written before the job was started again, and
    its rank is not named: the report is the newer attempt's, not an earlier one's (Dec 23, 2026;
    until then "attempt 203 was judged, and the server's status shows attempt 102" left such a
    rank, and its incidents, out of the view of all ranks until the next status). Only the stored
    order says which is the later, never the numbers: with no order for the rank (none given, or
    a store with no `attempts.json`), or one that does not list both attempts, the rank is named
    as before. `run_state` calls this with no order, so there a rank whose status and report name
    different attempts stays unknown either way: a status from before the judged attempt says
    nothing of it, and the run is not healthy by it. The order `run_state` is given changes its
    words alone.

    Nor is an entry written before the rank's first batch: attempt 0 with `last_step` null and no
    `attempt_without_steps`. The server gives a rank whose stream is open and that has stored
    nothing attempt 0, its word for "none yet" as well as the attempt of rows that name none, and
    the file is rewritten only every `--watchdog-seconds` (10 by default), so that entry can stand
    for seconds beside a report on steps the rank has stored since. Read as "attempt 0", it left
    the first rank to send out of the all-ranks view (CI, Nov 20, 2026). The server's own rule
    compares in memory, where the two are never out of step.

    Nor, for the same reason, is an entry marked `attempt_without_steps` for the very attempt that
    was judged (lane AD1, Nov 21, 2026). The server marks a new attempt so from its first heartbeat
    until its first batch is stored; a report of that attempt, current with the store, was made
    from batches it stored since, so the entry is a file written before them, whichever of the two
    files was written last. Read as "started again", it left the rank unjudged for up to
    `--watchdog-seconds`. A mark for another attempt than the one judged, or beside a judgment
    whose attempt is not known, is read as before: an earlier attempt's."""
    found: dict[int, str] = {}
    for entry in status.get("ranks") or ():
        if not isinstance(entry, Mapping):
            continue
        rank = entry.get("rank")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank not in judged:
            continue
        shown, was = _ev_records._whole_attempt(entry.get("attempt")), judged[rank]
        if entry.get("attempt_without_steps") is True and shown is not None and shown == was:
            continue
        order = (orders or {}).get(rank) or ()
        if shown in order and was in order and order.index(shown) < order.index(was):
            continue
        if entry.get("attempt_without_steps") is True:
            found[rank] = (f"started again{f' as attempt {shown}' if shown is not None else ''}, which has stored no"
                           " step yet: what was judged is an earlier attempt's")
        elif shown == 0 and "last_step" in entry and entry["last_step"] is None:
            continue
        elif shown is not None and was is not None and shown != was:
            found[rank] = f"attempt {was} was judged, and the server's status shows attempt {shown}"
    return found


def run_state(
    *,
    incidents: Iterable[Mapping[str, Any]],
    steps_judged: bool,
    status: Mapping[str, Any] | None,
    status_age: float | None = None,
    not_checked: Iterable[Mapping[str, Any]] = (),
    detection: Mapping[str, Any] | None = None,
    unknown_ranks: Mapping[int, str] | None = None,
    judged_ranks: Iterable[int] = (),
    status_expected: bool = True,
    judged_attempts: Mapping[int, int | None] | None = None,
    report_awaited: bool = False,
    stopped_here: Mapping[Any, Mapping[str, Any]] | None = None,
    judged_to_stop: Mapping[Any, Any] | None = None,
    stored_orders: Mapping[int, Sequence[int] | None] | None = None,
) -> dict[str, Any]:
    """The run's state from what the evidence holds: `{"state", "reasons"}`.

    `stored_orders`: each judged rank's attempts oldest first as its store holds them (`_not_current_by_status`). It
    changes the words of `ranks_unknown` and nothing else: a rank that is unknown only because the status shows an
    attempt stored before the one judged is said as one "with a report newer than the server's status", whose report's
    findings are listed, after the ranks "without a current report", each group with its own count (Dec 23, 2026; until
    then such a rank read "nothing is said about incidents on them" beside its listed incidents). The state, the code
    and `ranks` are the same with or without it.

    `judged_to_stop`: the all-ranks view's ranks judged up to their capture's stop, each `{"through_step", "incidents"}`:
    the `ranks_unknown` reason says what was judged of them (`judged_to_stop_words`, Dec 4, 2026).

    `stopped_here`: ranks whose local records file has a stop notice beside it (`sink.read_end_marker`
    reads `capture_stopped`, `WAVE_AS_CONTRACT.md` sections 5.1 and 11), each `{"reason", "step"}`. They
    read as the status's `capture_stopped` ranks do (below), so a file-only run whose capture stopped
    is not read as one that is merely not known to have finished; a rank the status also names keeps
    the status's entry.

    `report_awaited`: the watcher is inside its wait for the server's next report
    (`report_grace`), so a `detection` that is not current lists `report_not_current` with the
    state `healthy`, which decides nothing, and the last current result stands (lane AD1). Outside
    the wait it is `unknown`, as before.

    `status` is the server's whole `watchdog.json` (None when there is none) and `status_age`
    how long ago it was last written when that is too long (`_status_age`). A missing status
    is the reason `no_status` (degraded) only when one is expected (`status_expected`): for a
    local file that no server was watching, the stall kinds are not configured and the
    missing status is no reason at all. `detection` is the
    evidence's `detection` (where the incidents came from), `unknown_ranks` the ranks whose
    reports are not current with why and `judged_ranks` those that are (the all-ranks view).
    A rank the status expects (`missing_ranks`, or below `world_size`) that is neither listed in
    it nor judged is unknown too: the status calls a rank missing only after its silence floor,
    and until then a run of one connected rank out of four would otherwise read healthy.
    `judged_attempts` is the attempt each judged rank's incidents come from (None when not
    known): a rank the status marks `attempt_without_steps`, or shows at another attempt, is
    unknown too, as the server judges it (`_not_current_by_status`, with no stored order: a status
    older than the judged attempt leaves the rank unknown as one newer than it does). Its incidents
    stay listed: they were found in what it stored.
    An incident's class is looked up from its kind (`incident_class`): observations go to the
    `observations` reason, whose state is `healthy`, and every other incident, a kind this
    version does not know among them, to `incidents`. Codes are stable: `incidents`;
    `no_steps`, `report_not_current`, `ranks_unknown`, `status_old`, `server_stopped`,
    `status_summary`, `capture_stopped`, `rank_state_unknown`; `no_status`, `liveness_not_checked`,
    `not_checked`, `clocks_disagree`, `status_rewritten`; `observations`. `status_old`, `clocks_disagree` and
    `status_rewritten` carry `clock` when the status was read by a single look (`read_status_once`); `clocks_disagree` is
    `healthy` (listed) or `degraded`, `status_rewritten` (late, or its time went back) `healthy`. `ranks_unknown` lists the lowest `LISTED_RANKS` (1,000) of its ranks and counts
    the others in `ranks_omitted`, written only when some are left out; its `detail` gives the whole
    count, as the server's (lane AS-1).
    The count is in two parts when some have a report newer than the status (`stored_orders`).

    `liveness_not_checked` (WAVE_AS_CONTRACT.md 5.4, Q10 (a)): ranks of a records folder whose
    liveness the server cannot judge (`_liveness_not_checked`) leave `rank_silent` and
    `job_stalled` unchecked, so the run is degraded. The reason has the server's keys and words:
    `ranks` (the first `LISTED_RANKS`, `ranks_omitted` for the others), `kinds`, and a `detail`
    with the count and each distinct reason. It comes after the status's reasons and before
    `not_checked`, where the server puts it.

    `capture_stopped` (contract 3, Nov 19, 2026): a rank whose attempt stopped capture while
    training went on is not judged, whatever state it reads (`capture_stopped`, or
    `unresponsive`, `reconnecting` or `lost` beside the kept stop): unknown, with its ranks and
    each one's reason. A rank the status gives a `capture_stopped` is also counted in `ranks_unknown`, as
    the server counts it (Dec 4, 2026); a stop notice beside a local file alone (`stopped_here`) is not. `rank_state_unknown`: a rank state this version does not know (a newer
    server's) is unknown too, never healthy.
    """
    reasons: list[dict[str, Any]] = []
    listed = list(incidents)
    observed = [i for i in listed if _ev_kinds.incident_class(i.get("kind")) == "observation"]
    incidents = [i for i in listed if _ev_kinds.incident_class(i.get("kind")) != "observation"]
    if incidents:
        kinds = list(dict.fromkeys(str(i.get("kind")) for i in incidents))
        reasons.append(_reason("unhealthy", "incidents", f"{len(incidents)} incident{'s' if len(incidents) != 1 else ''}"
                               f" listed: {', '.join(kinds)}", kinds=kinds))
    if not steps_judged:
        reasons.append(_reason("unknown", "no_steps", "no step has been judged yet"))
    if detection is not None and detection.get("source") == "server" and detection.get("state") != "current":
        if report_awaited:
            reasons.append(_reason("healthy", "report_not_current",
                                   f"the incidents are from the server's last current report, while its next one is"
                                   f" awaited: {detection.get('reason')}"))
        elif not steps_judged or detection.get("state") in (EARLIER_ATTEMPT, "other_thresholds"):
            reasons.append(_reason("unknown", "report_not_current", f"no current report: {detection.get('reason')}"))
        else:
            reasons.append(_reason("unknown", "report_not_current",
                                   f"the incidents are from the server's last current report: {detection.get('reason')}"))
    unknown = dict(unknown_ranks or {})
    newer: set[int] = set()
    if status is not None:
        judged = set(judged_ranks)
        listed = {r.get("rank") for r in status.get("ranks") or () if isinstance(r, Mapping)}
        world_size = status.get("world_size")
        expected = set(_ev_liveness._missing_listed(status))
        if isinstance(world_size, int) and not isinstance(world_size, bool) and 0 < world_size <= MAX_EXPECTED_RANKS:
            expected |= set(range(world_size)) - listed
        expected |= set(_ev_liveness._missing_counted(status))
        for rank in sorted(expected - judged):
            unknown.setdefault(rank, "the server's status expects it and it has not connected")
        # A retained rank's incidents still count, but its report cannot clear the new job.
        for rank in _previous_job_ranks(status):
            if rank in listed:
                unknown.setdefault(rank, "the rank has not returned for this job")
        placed = _not_current_by_status(status, judged_attempts or {}, stored_orders) if stored_orders else None
        for rank, why in _not_current_by_status(status, judged_attempts or {}).items():
            if rank not in unknown:
                unknown[rank] = why
                if placed is not None and rank not in placed:
                    newer.add(rank)
        for rank in _capture_stopped_ranks(status):
            unknown.setdefault(rank, CAPTURE_STOPPED_WHY)
            newer.discard(rank)
    if unknown:
        ranks = sorted(unknown)
        others, said = [n for n in ranks if n not in newer], []
        if others:
            judged_said = judged_to_stop_words({n: found for n, found in (judged_to_stop or {}).items() if int(n) in unknown})
            tail = ("nothing is said about incidents on them" if not judged_said
                    else f"{judged_said}; nothing is said of them after their stop"
                    if all(str(n) in {str(k) for k in (judged_to_stop or {})} for n in others)
                    else f"nothing is said about incidents on them, but {judged_said}")
            said.append(f"{len(others)} rank{'s' if len(others) != 1 else ''} without a current report"
                        f" ({_ev_common._rank_ranges(others, 8)}): {tail}")
        if newer:
            said.append(f"{len(newer)} rank{'s' if len(newer) != 1 else ''} with a report newer than the server's status"
                        f" ({_ev_common._rank_ranges(sorted(newer), 8)}): what {'the' if len(newer) == 1 else 'each'} report"
                        " found is listed, and the status says nothing of the attempt it judged")
        reasons.append(_reason("unknown", "ranks_unknown", "; ".join(said), ranks=ranks[:LISTED_RANKS],
                               **({"ranks_omitted": len(ranks) - LISTED_RANKS} if len(ranks) > LISTED_RANKS else {})))
    entries = [r for r in (status.get("ranks") or () if status is not None else ()) if isinstance(r, Mapping)]
    stopped = {r.get("rank"): r["capture_stopped"] for r in entries if r.get("capture_stopped") is not None}
    for rank, stop in (stopped_here or {}).items():
        stopped.setdefault(rank, stop)
    if stopped:
        ranks = sorted(stopped, key=str)
        why = {rank: _stop_reason(stop.get("reason") if isinstance(stop, Mapping) else None) for rank, stop in stopped.items()}
        at = {rank: stop["step"] for rank, stop in stopped.items() if isinstance(stop, Mapping) and "step" in stop}
        said = {rank: _stop_said(stopped[rank]) for rank in ranks}
        reasons.append(_reason(
            "unknown", "capture_stopped",
            f"capture stopped on {len(ranks)} rank{'s' if len(ranks) != 1 else ''} while training went on"
            f" ({', '.join(f'rank {rank}: {said[rank]}' for rank in ranks)}): nothing is judged there since",
            ranks=ranks, reasons={str(rank): why[rank] for rank in ranks},
            **({"steps": {str(rank): at[rank] for rank in ranks if rank in at}} if at else {})))
    strange = {r.get("rank"): r.get("state") for r in entries if r.get("state") not in RANK_STATES}
    if strange:
        ranks = sorted(strange, key=str)
        words = list(dict.fromkeys(str(strange[rank]) for rank in ranks))
        reasons.append(_reason(
            "unknown", "rank_state_unknown",
            f"the server's status gives a rank state this reader does not know ({', '.join(map(repr, words))},"
            f" {len(ranks)} rank{'s' if len(ranks) != 1 else ''}): a newer server's, so nothing is said about them",
            ranks=ranks, states=words))
    if status is None:
        if status_expected:
            reasons.append(_reason("degraded", "no_status", _ev_checks._NO_STATUS))
    else:
        summary = status.get("summary")
        if summary == "server_stopped":
            reasons.append(_reason("unknown", "server_stopped", "the server has stopped: no new steps are stored and"
                                   " nothing watches the run for stalls"))
        elif status_age is not None:
            clock = _status_clock(status)
            reasons.append(_reason("unknown", "status_old", f"{_status_old_words(status_age, clock)}: nothing is watching"
                                   " the run for stalls", **({"clock": dict(clock)} if clock else {})))
        if (disagree := _clock_reason(_status_clock(status))) is not None:
            reasons.append(disagree)
        if summary not in (*_STATUS_HEALTHY, "server_stopped"):
            reasons.append(_reason("unknown", "status_summary", f"the server's status says {summary!r}",
                                   summary=summary))
    unjudged, why = _ev_checks._liveness_not_checked(status)
    if unjudged:
        reasons.append(_reason(
            "degraded", "liveness_not_checked",
            f"{' and '.join(_ev_checks.LIVENESS_KINDS)} not checked on {len(unjudged)} rank{'s' if len(unjudged) != 1 else ''}:"
            f" {'; '.join(why)}",
            ranks=unjudged[:LISTED_RANKS], kinds=list(_ev_checks.LIVENESS_KINDS),
            **({"ranks_omitted": len(unjudged) - LISTED_RANKS} if len(unjudged) > LISTED_RANKS else {})))
    checks = [item for item in not_checked if isinstance(item, Mapping)]
    if checks:
        names = list(dict.fromkeys(str(item.get("check")) for item in checks))
        reasons.append(_reason("degraded", "not_checked", f"not checked: {', '.join(names)}", checks=names))
    if observed:
        kinds = list(dict.fromkeys(str(i.get("kind")) for i in observed))
        reasons.append(_reason("healthy", "observations", f"{len(observed)} observation{'s' if len(observed) != 1 else ''}"
                               f" listed, not counted as failures: {', '.join(kinds)}", kinds=kinds))
    state = max((r["state"] for r in reasons), key=RUN_STATES.index, default="healthy")
    return {"state": state, "reasons": reasons}


def run_state_line(evidence: Mapping[str, Any], own: tuple[str, ...] = ()) -> str | None:
    """`Run state: <state>` with the reasons that decide it, for the CLI; None without one. Its strings of the run
    pass the text cleaner first, as the summary's do (`_ev_common._sanitized_copy`), with `own` the paths the
    command was called with."""
    found = evidence.get("run_state")
    if not isinstance(found, Mapping):
        return None
    found = _ev_common._sanitized_copy(found, own)[0]
    state = found.get("state")
    deciding = [r["detail"] for r in found.get("reasons") or () if r.get("state") == state]
    deciding += [r["detail"] for r in found.get("reasons") or ()
                 if r.get("code") in ("clocks_disagree", "status_rewritten", "capture_stopped") and r.get("state") != state]
    fresh = freshness_text(evidence.get("freshness"))
    line = f"Run state: {state}" + (f" ({'; '.join(deciding)})" if deciding else "") + (f"; {fresh}" if fresh else "")
    return _ev_common.one_line(line)


FRESHNESS_WHY = ("records_newer", "thresholds_changed", "nothing_judged", "earlier_attempt")


def freshness_block(judged_to_step: Any, records_to_step: Any, why: str) -> dict[str, Any]:
    """The `freshness` block (docs/adr/sdk-evidence/freshness-block.md): a whole step or None for each of the
    two steps."""
    whole = lambda step: step if isinstance(step, int) and not isinstance(step, bool) else None  # noqa: E731
    return {"current": False, "judged_to_step": whole(judged_to_step), "records_to_step": whole(records_to_step),
            "why": why}


def _rank_gap(entry: Mapping[str, Any]) -> int | None:
    """A positive gap within one attempt. Older watchers put the new stored step only in the block
    while holding a report, but a replacement under other thresholds has both places in detection."""
    detection = entry.get("detection") or {}
    block = entry.get("freshness")
    if not isinstance(detection, Mapping) or _changed_parts(detection) or detection.get("state") in (
            "unusable", "unreadable", "missing", "earlier_attempt"):
        return None
    if (type(detection.get("report_attempt")) is not int or type(detection.get("stored_attempt")) is not int
            or detection["report_attempt"] != detection["stored_attempt"]):
        return None
    judged, stored = detection.get("report_last_step"), detection.get("stored_last_step")
    if isinstance(block, Mapping):
        if block.get("why") not in ("records_newer", "thresholds_changed"):
            return None
        if block.get("why") == "records_newer" or judged is None or stored is None:
            judged, stored = block.get("judged_to_step"), block.get("records_to_step")
    return stored - judged if type(judged) is int and type(stored) is int and stored > judged else None


def freshness_text(block: Any) -> str | None:
    """`as of step {judged_to_step}; records reach step {records_to_step}` for a `freshness` block,
    qualifying a partial judgment or an earlier attempt. None without a block."""
    if not isinstance(block, Mapping) or block.get("current") is not False:
        return None
    judged, stored = block.get("judged_to_step"), block.get("records_to_step")
    first = f"as of step {judged}" if isinstance(judged, int) else "nothing judged yet"
    if block.get("why") in ("records_newer", "earlier_attempt") and judged is None:
        first = "only some ranks have a judgment"
    elif block.get("why") == "earlier_attempt":
        first = f"stored judgment through step {judged} (earlier_attempt)"
    second = f"records reach step {stored}" if isinstance(stored, int) else "records reach no step"
    text = f"{first}; {second}"
    return text + (" (thresholds changed or differ)" if block.get("why") == "thresholds_changed" else "")


def _per_rank_run_state(evidence: Mapping[str, Any], status: Mapping[str, Any] | None,
                        status_age: float | None, steps_judged: bool, attempt: int | None = None,
                        report_awaited: bool = False, order: Sequence[int] | None = None) -> dict[str, Any]:
    """`run_state` of one rank's evidence. `attempt` is the attempt its incidents were judged
    from: the report's, or the newest of the records the detectors read here. `order` is the rank's
    attempts oldest first as its store holds them (a look's `stored_order`), for `run_state`'s words."""
    checks = evidence.get("kind_checks")
    stall = checks.get("job_stalled") if isinstance(checks, Mapping) else None
    ended = evidence.get("run_end")
    stop = _ended_stop(evidence.get("rank", 0), ended)
    stopped_here = {evidence.get("rank", 0): stop} if stop is not None else None
    return run_state(
        incidents=evidence.get("incidents", ()), steps_judged=steps_judged, status=status, status_age=status_age,
        not_checked=evidence.get("not_checked", ()), detection=evidence.get("detection"),
        status_expected=not (isinstance(stall, Mapping) and stall.get("value") == "not_configured"),
        judged_attempts={rank: attempt} if isinstance(rank := evidence.get("rank"), int) and steps_judged else None,
        report_awaited=report_awaited, stopped_here=stopped_here,
        stored_orders={rank: order} if isinstance(rank, int) and order else None,
    )


def _refresh_seconds(value: Any) -> float | None:
    """A status's `refresh_seconds` as a finite float (a bool as 0 or 1, as it was read before Dec 1, 2026), or None
    for anything else, an integer too large for a float among them."""
    if not isinstance(value, (int, float)):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) else None


def _status_age(status: Mapping[str, Any] | None) -> float | None:
    """Seconds since a status that claims a running server was written, when that is too
    long ago for the server to be still writing it; None otherwise. A status with no
    `refresh_seconds` is from a server that wrote only on a change, and its age says nothing."""
    clock = _status_clock(status)
    if clock is not None and clock.get("found") == "rewritten":
        return None
    age = status_age_seconds((status or {}).get("written_at_ms"))
    if clock is not None and clock.get("found") == "not_rewritten":
        return max(age or 0.0, float(clock["watched_seconds"]))
    refresh = _refresh_seconds((status or {}).get("refresh_seconds"))
    if not status or status.get("server_running") is not True or age is None:
        return None
    if status.get("summary") == "finished" or refresh is None or refresh <= 0:
        return None
    return age if age > STATUS_STALE_FACTOR * refresh else None


class _StatusAgeTracker:
    """Track `watchdog.json` staleness across polls without trusting cross-host wall clocks alone.

    On poll 1, when clocks agree, this matches `_status_age`. Once `written_at_ms` advances
    during watching, or fails to advance for `STATUS_STALE_FACTOR * refresh_seconds` of local
    monotonic time, staleness comes from `time.monotonic()` directly.

    Whether the status changed is told by `written_at_ms` as it is, compared for equality and never used in
    arithmetic (a NaN counts as equal to itself), so a status whose time is no time (`status_time_ms`: Infinity,
    1e300, an integer too large for a float, a day ahead, before 2000) that stops changing is still old after twice
    its refresh period by this tracker's own timer; only the wall clock's age on the first polls needs a time
    (`_status_age`). Before Dec 1, 2026 such a status was never flagged."""

    _NAN = object()

    def __init__(self) -> None:
        self._written: Any = None
        self._seen_at: float | None = None
        self._observed_live = False

    def _reset(self) -> None:
        self._written = None
        self._seen_at = None
        self._observed_live = False

    def check(self, status: Mapping[str, Any] | None) -> float | None:
        if not status:
            return None
        written, refresh = status.get("written_at_ms"), status.get("refresh_seconds")
        if (
            status.get("server_running") is not True
            or status.get("summary") == "finished"
            or not isinstance(written, (int, float))
            or not isinstance(refresh, (int, float))
            or refresh <= 0
        ):
            self._reset()
            return None
        try:
            stale_after = STATUS_STALE_FACTOR * float(refresh)
        except OverflowError:
            self._reset()
            return None
        key = self._NAN if isinstance(written, float) and written != written else written
        now = time.monotonic()
        if self._seen_at is None:
            self._written = key
            self._seen_at = now
            self._observed_live = False
        elif key != self._written:
            self._written = key
            self._seen_at = now
            self._observed_live = True
        mono_age = now - self._seen_at
        if self._observed_live:
            return mono_age if mono_age > stale_after else None
        if mono_age > stale_after:
            return mono_age
        return _status_age(status)


STATUS_RECHECK_SECONDS = 5.0
STATUS_RECHECK_POLL_SECONDS = 0.1
STATUS_RECHECK_BUDGET_SECONDS = 15.0


def _recheck_seconds(refresh: float) -> float:
    """How long a status must go unchanged to be called old without the clock: a server rewrites it at the first of
    its looks (a third of the refresh period apart) once `refresh` has passed, so within 1.5 times `refresh`, with
    0.25 s for the write."""
    return 1.5 * refresh + 0.25


def _status_clock_off(status: Mapping[str, Any] | None, now: float | None = None) -> float | None:
    """How many seconds this reader's clock reads past a status's `written_at_ms` (negative when it was written ahead
    of this clock), when the status claims a running server that has not finished and stopped, has a refresh period,
    and is off by more than `STATUS_STALE_FACTOR` times it either way; None otherwise."""
    if not status or status.get("server_running") is not True or status.get("summary") in ("finished", "server_stopped"):
        return None
    refresh = _refresh_seconds(status.get("refresh_seconds"))
    stamp = status_time_ms(status.get("written_at_ms"))
    if refresh is None or refresh <= 0 or stamp is None:
        return None
    off = (time.time() if now is None else now) - stamp / 1000.0
    return off if abs(off) > STATUS_STALE_FACTOR * refresh else None


class _LookedStatus(dict):
    """A status as `read_watchdog` returns it, with `not_read`, the names of the fields it did not read for their type,
    and, read by a single look, `clock`: None, or what was found of a time that disagreed with this reader's clock
    (`_status_clock`). A plain dict to everything else; `read_watchdog` hands it on as it is."""

    clock: dict[str, Any] | None = None
    not_read: tuple[str, ...] = ()


def _status_clock(status: Any) -> dict[str, Any] | None:
    """The `clock` of a status read by a single look, or None (a plain status, or one whose time agreed):
    `found` is `rewritten` (written again while watched: the server is writing it and the clocks disagree),
    `not_rewritten` (not written again within `_recheck_seconds`: old) or `not_rechecked` (not watched, `why`
    says why); `reader_ahead_seconds` this reader's clock less the status's time (negative: behind it), for the
    status read last; `refresh_seconds`; and `watched_seconds`, how long the same time was seen unchanged or until it
    changed."""
    clock = getattr(status, "clock", None)
    return clock if isinstance(clock, dict) else None


class _StatusLooks:
    """What this process has seen of each status file it read by a single look: the time it held, when that time was
    first and last seen (`time.monotonic`), and, when it was seen to change, the last look before the change, after
    which it was written. A second look in the same command, or a long-lived reader's next call (the MCP server), then
    needs no new wait. At most `LIMIT` files are kept, the oldest dropped."""

    LIMIT = 4096
    _NAN = object()

    def __init__(self) -> None:
        self._seen: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    @classmethod
    def key(cls, status: Mapping[str, Any]) -> Any:
        written = status.get("written_at_ms")
        return cls._NAN if isinstance(written, float) and written != written else written

    def note(self, path: str, status: Mapping[str, Any], at: float, window: float) -> dict[str, Any]:
        """Note that `path` held `status` at `at`; a change seen no more than `window` seconds after the last look is
        a write between the two. Returns a copy of the file's entry."""
        key = self.key(status)
        with self._lock:
            entry = self._seen.get(path)
            if entry is None or entry["key"] != key:
                after = entry["last"] if entry is not None and at - entry["last"] <= window else None
                entry = {"key": key, "first": at, "last": at, "after": after,
                         "before": entry["key"] if entry is not None else None}
                self._seen.pop(path, None)
                if len(self._seen) >= self.LIMIT:
                    self._seen.pop(next(iter(self._seen)))
            entry["last"] = max(entry["last"], at)
            self._seen[path] = entry
            return dict(entry)

    def clear(self) -> None:
        with self._lock:
            self._seen.clear()


_STATUS_LOOKS = _StatusLooks()
_STATUS_WAIT_LEFT: contextvars.ContextVar[list[float] | None] = contextvars.ContextVar("status_wait_left", default=None)


class status_wait_budget:
    """`with status_wait_budget(seconds):` bounds the waits of every single look at a status inside it, together."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._token: Any = None

    def __enter__(self) -> "status_wait_budget":
        self._token = _STATUS_WAIT_LEFT.set([float(self.seconds)])
        return self

    def __exit__(self, *_: Any) -> None:
        _STATUS_WAIT_LEFT.reset(self._token)


def _file_mark(path: Path) -> Any:
    try:
        found = os.stat(path)
    except OSError:
        return None
    return (found.st_ino, found.st_size, found.st_mtime_ns)


def read_status_once(path: str | Path | None) -> dict[str, Any] | None:
    """The status at `path` (`read_watchdog`) for a reader that looks once, with what was found of a time that
    disagrees with this reader's clock (`_status_clock`): see docs/adr/sdk-evidence/status-age-and-clocks.md. Waits
    only for a status that looks off by this clock, at most `STATUS_RECHECK_SECONDS` (less inside `status_wait_budget`),
    and returns the newest status read. Never raises: a file that cannot be read is None, as `read_watchdog` says."""
    if path is None:
        return None
    try:
        status = read_watchdog(path)
        return None if status is None else _looked(Path(path), status)
    except Exception:  # noqa: BLE001 - a reader must not fail for this: the status as read, with no clock
        return read_watchdog(path)


def _looked(path: Path, status: dict[str, Any]) -> dict[str, Any]:
    refresh = _refresh_seconds(status.get("refresh_seconds"))
    window = STATUS_STALE_FACTOR * refresh if refresh is not None and refresh > 0 else 0.0
    name = str(path.absolute())
    entry = _STATUS_LOOKS.note(name, status, time.monotonic(), window)
    off = _status_clock_off(status)
    if off is None or refresh is None:
        return status
    bound = _recheck_seconds(refresh)
    now = time.monotonic()

    def found(what: str, latest: dict[str, Any], ahead: float | None, watched: float, why: str | None = None) -> dict:
        looked = _LookedStatus(latest)
        looked.not_read = getattr(latest, "not_read", ())
        looked.clock = {"found": what, "reader_ahead_seconds": None if ahead is None else round(ahead, 1),
                        "refresh_seconds": refresh, "watched_seconds": round(watched, 1), **({"why": why} if why else {})}
        return looked

    def rewritten(latest: dict[str, Any], before: Any, watched: float) -> dict[str, Any]:
        """A status seen to change, said by what is true of its time: `how` is `offset` (written near now by a clock
        off this reader's by about `reader_ahead_seconds`), `late` (written again within the refresh period of
        this reader's now, at least 1 s: it was late, and the clocks agree as far as this look can tell),
        `time_went_back` (its new time is before the one it replaced: no offset is said) or `no_time`."""
        stamp = status_time_ms(latest.get("written_at_ms"))
        earlier = None if before is _StatusLooks._NAN else status_time_ms(before)
        if stamp is None:
            how, ahead = "no_time", None
        elif earlier is not None and stamp < earlier:
            how, ahead = "time_went_back", None
        else:
            ahead = time.time() - stamp / 1000.0
            how = "late" if abs(ahead) < max(refresh, 1.0) else "offset"
        looked = found("rewritten", latest, ahead, watched)
        looked.clock["how"] = how  # type: ignore[index]
        if how == "time_went_back":
            looked.clock["written_at_ms_before"] = before  # type: ignore[index]
        return looked

    if entry["after"] is not None and now - entry["after"] <= window:
        return rewritten(status, entry["before"], now - entry["after"])
    if now - entry["first"] >= bound:
        return found("not_rewritten", status, off, now - entry["first"])
    left = _STATUS_WAIT_LEFT.get()
    if bound > STATUS_RECHECK_SECONDS:
        return found("not_rechecked", status, off, now - entry["first"],
                     f"its refresh period of {refresh:g} s needs {bound:g} s, longer than a single look waits"
                     f" ({STATUS_RECHECK_SECONDS:g} s)")
    if left is not None and left[0] < entry["first"] + bound - now:
        return found("not_rechecked", status, off, now - entry["first"],
                     f"the {STATUS_RECHECK_BUDGET_SECONDS:g} s this listing may wait were spent on other runs")
    started, mark = now, _file_mark(path)
    try:
        while (now := time.monotonic()) < entry["first"] + bound:
            time.sleep(max(0.0, min(STATUS_RECHECK_POLL_SECONDS, entry["first"] + bound - now)))
            if (again := _file_mark(path)) == mark:
                _STATUS_LOOKS.note(name, status, time.monotonic(), window)
                continue
            mark = again
            latest = read_watchdog(path)
            if latest is None or _StatusLooks.key(latest) == entry["key"]:
                continue
            seen = time.monotonic()
            _STATUS_LOOKS.note(name, latest, seen, window)
            if latest.get("server_running") is not True or latest.get("summary") in ("finished", "server_stopped"):
                return latest
            return rewritten(latest, entry["key"], seen - started)
        _STATUS_LOOKS.note(name, status, time.monotonic(), window)
        return found("not_rewritten", status, off, time.monotonic() - entry["first"])
    finally:
        if left is not None:
            left[0] = max(0.0, left[0] - (time.monotonic() - started))


def _clock_said(status: Any) -> dict[str, Any]:
    """`{"status_clock": ...}` for an evidence's `watchdog` block when the status was read by a single look whose time
    disagreed with this reader's clock (`_status_clock`), else nothing, so the block is as it was."""
    clock = _status_clock(status)
    return {"status_clock": dict(clock)} if clock is not None else {}


def _status_old_words(age: float, clock: Mapping[str, Any] | None) -> str:
    """How a status too old to be its server's is said (`status_old`, the summary's line), before ": nothing is
    watching the run for stalls"."""
    if clock is None:
        return f"the server's status was last written {age:.0f} s ago"
    ahead, refresh = clock.get("reader_ahead_seconds"), clock.get("refresh_seconds")
    when = (f"was written {-ahead:.0f} s ahead of this reader's clock, so the two clocks disagree,"
            if isinstance(ahead, (int, float)) and ahead < 0 else f"was last written {age:.0f} s ago by this reader's clock")
    if clock.get("found") == "not_rewritten":
        return (f"the server's status {when} and was not written again in the {clock.get('watched_seconds'):g} s this"
                f" reader watched it, though a running server rewrites it every {refresh:g} s")
    return (f"the server's status {when} (by that clock alone: it was not watched for a new write, as"
            f" {clock.get('why')}, so a reader whose clock is ahead of the server's reads the same)")


def _clock_reason(clock: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The `clocks_disagree` or `status_rewritten` reason of a status read by a single look: `status_rewritten`
    (listed) when it was written again with no offset of the clocks to say (late, its time gone back, no time);
    `clocks_disagree` listed (`healthy`) when it was written again near now by a clock off this reader's, `degraded` when it was written ahead of this reader's clock and not watched (whether its server
    still runs cannot be told from its time); None otherwise (an old status says it in `status_old`)."""
    if clock is None:
        return None
    ahead = clock.get("reader_ahead_seconds")
    if clock.get("found") == "rewritten" and clock.get("how", "offset") != "offset":
        watched, refresh = clock.get("watched_seconds"), clock.get("refresh_seconds")
        said = {
            "late": f"the server's status was late (older than twice its refresh period of {refresh:g} s) and was"
                    f" written again {watched:g} s into this look: its server is writing it again",
            "time_went_back": f"the server's status changed {watched:g} s into this look, but the time it gives went"
                              f" back (written_at_ms {clock.get('written_at_ms_before')} before): something is writing it,"
                              " and its time says nothing of how this reader's clock and the server's compare",
            "no_time": f"the server's status changed {watched:g} s into this look and gives no time: something is"
                       " writing it",
        }.get(str(clock.get("how")))
        return None if said is None else _reason("healthy", "status_rewritten", said, clock=dict(clock))
    if clock.get("found") == "rewritten":
        if not isinstance(ahead, (int, float)):
            return None
        return _reason("healthy", "clocks_disagree", f"the server's status was written again {clock['watched_seconds']:g} s"
                       f" into this look, so its server is writing it: this reader's clock is about {abs(ahead):.0f} s"
                       f" {'ahead of' if ahead >= 0 else 'behind'} the server's", clock=dict(clock))
    if clock.get("found") == "not_rechecked" and isinstance(ahead, (int, float)) and ahead < 0:
        return _reason("degraded", "clocks_disagree", f"the server's status was written {-ahead:.0f} s ahead of this"
                       " reader's clock: the clocks disagree by at least that, so whether its server still runs cannot"
                       f" be told from its time, and it was not watched for a new write, as {clock.get('why')}",
                       clock=dict(clock))
    return None


def _same_place(reported: tuple[Any, Any], stored: Any) -> bool:
    """Whether a report's `(attempt, last_step)` names the stored part's: each a whole number (`_whole_attempt`) and
    equal. A bool or a float is never a step or an attempt here, where `==` took `True` and `1.0` for 1 (lane H1)."""
    places = (*reported, *tuple(stored))
    return len(places) == 4 and all(_ev_records._whole_attempt(value) is not None for value in places) and tuple(reported) == tuple(stored)


def _report_freshness(look: Mapping[str, Any], judged: bool) -> dict[str, Any] | None:
    """The `freshness` block of evidence built from `look`'s report (CLI-10, lane AD1), or None when
    the report covers the newest stored step: `records_newer` beside a report kept while the next
    one is awaited in the same attempt, `earlier_attempt` across attempts, `nothing_judged`
    when it judged no step and steps are stored. Read from the
    report and the newest part's name (`look["stored"]`): no part is opened."""
    report, stored = look.get("report") or {}, look.get("stored")
    if not judged:
        return freshness_block(None, stored[1], "nothing_judged") if stored else None
    if look.get("state") == "current" or not stored:
        return None
    if look.get("state") == "other_thresholds":
        return freshness_block(report.get("last_step"), stored[1], "thresholds_changed")
    if look.get("state") == EARLIER_ATTEMPT:
        return freshness_block(report.get("last_step"), stored[1], EARLIER_ATTEMPT)
    if _same_place((report.get("attempt"), report.get("last_step")), stored):
        return None
    why = EARLIER_ATTEMPT if report.get("attempt") != stored[0] else "records_newer"
    return freshness_block(report.get("last_step"), stored[1], why)


def _rows_not_newer(entries: Iterable[Any]) -> dict[str, Any] | None:
    """`{"rows", "late_steps_confirmed"?, "ranks"}` over the rank entries of a status: each rank's
    `rows_not_newer` and `late_steps_confirmed` as written, where each is a count above zero, and
    the ranks with `rows_not_newer`. None when no rank has `rows_not_newer`: a status without the
    key reads as before. A `late_steps_confirmed` without `rows_not_newer` on its rank is not
    read, since every confirmed late step is among those rows."""
    rows = late = 0
    ranks: list[int] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        rank, count = entry.get("rank"), entry.get("rows_not_newer")
        if not (type(rank) is int and rank >= 0) or not _ev_thresholds._count(count):
            continue
        ranks.append(rank)
        rows += count
        confirmed = entry.get("late_steps_confirmed")
        late += confirmed if _ev_thresholds._count(confirmed) else 0
    if not ranks:
        return None
    return {"rows": rows, **({"late_steps_confirmed": late} if late else {}), "ranks": sorted(ranks)}


REPEATS_NOT_SEEN = (
    "A step written twice within one attempt is among such rows: the server stored its first row only, so"
    " repeated_steps, judged from the stored rows, does not see the repeat, and it is not told apart from a row sent"
    " again (a sender's replay after a lost acknowledgement or a restart)."
)


def _rows_not_newer_said(found: Mapping[str, Any], *, ranges: bool) -> dict[str, Any]:
    """The `rows_not_newer` block of a `watchdog` block (WAVE_AE_CONTRACT.md, section 6): the
    counts as the status wrote them, the ranks as ranges in the all-ranks view, and the note.

    And `repeated_steps_note` (`REPEATS_NOT_SEEN`, Dec 2, 2026): `repeated_steps` still reads
    `checked`, since a replay from a sender whose acknowledgement was lost makes such rows on a
    healthy run as often as a repeat does, and most of the server's own cases of them are replays;
    an `unavailable` kind would read such a run `degraded`."""
    return {"rows": found["rows"],
            **({"late_steps_confirmed": found["late_steps_confirmed"]} if "late_steps_confirmed" in found else {}),
            **({"rank_ranges": _ev_common._rank_ranges(found["ranks"], 8)} if ranges else {}),
            "includes_replays": True,
            "note": rows_not_newer_note(found["rows"], found.get("late_steps_confirmed", 0)),
            "repeated_steps_note": REPEATS_NOT_SEEN}


_COUNTS_NOT_STORED = {
    "lines_skipped": ("lines", "lines of a records file that the server skipped, as they are not JSON objects or are of another run"),
    "lines_left_out": ("lines", "lines of a records file that the server left out, as their rank, attempt or step cannot be stored, they"
                                " name another rank than their file, they are longer than 64 MiB, or ingest refused their content"),
    "scalars_not_newer": ("records", "scalar-only records whose seq was not above one that the server had already kept for their attempt;"
                                     " a record sent again is counted again, so this is not a number of records lost"),
}


def _counts_not_stored_said(entries: Any, *, ranges: bool) -> dict[str, Any]:
    """`{"lines_skipped": ..., "lines_left_out": ..., "scalars_not_newer": ...}` for a `watchdog` block: the lines of a records
    folder and the scalar-only records that the server read and did not store, from the counts of those names in the rank
    entries of a status, each with its note and, in the all-ranks view, its ranks as ranges. A count that is not above zero,
    or that no rank has, is left out."""
    said: dict[str, Any] = {}
    for key, (unit, note) in _COUNTS_NOT_STORED.items():
        held = {entry["rank"]: entry[key] for entry in entries if isinstance(entry, Mapping)
                and type(entry.get("rank")) is int and entry["rank"] >= 0 and _ev_thresholds._count(entry.get(key))
                } if isinstance(entries, list) else {}
        if held:
            said[key] = {unit: sum(held.values()),
                         **({"rank_ranges": _ev_common._rank_ranges(sorted(held), 8)} if ranges else {}), "note": note}
    return said


def _closed_by_exception_said(entries: Any, *, ranges: bool) -> dict[str, Any]:
    """`{"closed_by_exception": {"sessions", "exceptions", "rank_ranges"?}}` for a `watchdog` block: the ranks whose session
    the status says an exception closed (`ended`, outcome `raised`), with the exceptions' names, "unknown" for one that gives
    none; nothing when there is none. Such a rank reads `finished` all the same."""
    raised = {}
    for entry in entries if isinstance(entries, list) else ():
        end = entry.get("ended") if isinstance(entry, Mapping) else None
        if isinstance(end, Mapping) and end.get("state") == "closed" and end.get("outcome") == "raised" and type(entry.get("rank")) is int:
            raised[entry["rank"]] = str(end.get("exception") or "unknown")
    if not raised:
        return {}
    return {"closed_by_exception": {"sessions": len(raised), "exceptions": sorted(set(raised.values())),
                                    **({"rank_ranges": _ev_common._rank_ranges(sorted(raised), 8)} if ranges else {})}}


def _dropped_rows_said(status: Mapping[str, Any] | None) -> dict[str, Any]:
    """`{"dropped_rows": ...}` for the all-ranks view's `watchdog` block, or nothing when no rank
    dropped a row, so such a run's block is as before (L22). The rows the server dropped because
    a key of theirs was null (`runs.dropped_rows`, which reads each rank's `dropped_rows` and
    `dropped_row_keys` in the status): the total, by null key, and the ranks that dropped any,
    as ranges (the first 8 and a count of the rest), so the block stays small however many ranks
    there are; the MCP answers give each rank's count. An upper bound: a
    batch sent again after a lost acknowledgement is counted again.

    And `{"refused_batches": ...}` beside it, or nothing when no rank had a batch refused: the
    batches the server refused whole for a key column that was missing or of another type
    (`runs.refused_batches`, lane AB5), with the same ranges. Its own key, never added to the
    rows, and not an upper bound: the server counts a batch sent again once (wave AB's seam).

    And `{"rows_not_newer": ...}` beside them, or nothing when no rank has the key (L30,
    WAVE_AE_CONTRACT.md, section 6): the rows the server did not store because their step was not
    above one it had kept for their attempt, with `late_steps_confirmed` where the status has it,
    the ranks as ranges, and the page's sentence (`rows_not_newer_note`). Never added to the rows
    dropped.

    And `lines_skipped` and `lines_left_out` for the lines of a records folder and `scalars_not_newer` for the scalar-only
    records whose `seq` was not newer (`_counts_not_stored_said`), and `closed_by_exception` for the sessions an exception
    closed (`_closed_by_exception_said`)."""
    from .runs_not_stored import dropped_rows, refused_batches

    said: dict[str, Any] = {}
    found = dropped_rows(status)
    if found is not None:
        said["dropped_rows"] = {"rows": found["rows"], **({"by_key": found["by_key"]} if found.get("by_key") else {}),
                                "rank_ranges": _ev_common._rank_ranges((item["rank"] for item in found["ranks"]), 8),
                                "upper_bound": True, "note": found["note"]}
    refused = refused_batches(status)
    if refused is not None:
        said["refused_batches"] = {"batches": refused["batches"], **({"by_key": refused["by_key"]} if refused.get("by_key") else {}),
                                   "rank_ranges": _ev_common._rank_ranges((item["rank"] for item in refused["ranks"]), 8),
                                   "note": refused["note"]}
    entries = status.get("ranks") if isinstance(status, Mapping) else None
    not_newer = _rows_not_newer(entries) if isinstance(entries, list) else None
    if not_newer is not None:
        said["rows_not_newer"] = _rows_not_newer_said(not_newer, ranges=True)
    return {**said, **_counts_not_stored_said(entries, ranges=True), **_closed_by_exception_said(entries, ranges=True)}


def _rank_dropped_rows_said(status: Mapping[str, Any] | None, rank: Any) -> dict[str, Any]:
    """`{"dropped_rows": ...}` for one rank's evidence built from a server report: the rows the
    server dropped from this rank for a null key, from its entry in the status (`runs.dropped_rows`
    over that entry alone), or nothing when it dropped none, so the block is as before. An upper
    bound, as in the all-ranks view (`_dropped_rows_said`). And `{"refused_batches": ...}` beside
    it for the batches the server refused whole from this rank, on the same terms as there, and
    `{"rows_not_newer": ...}` for this rank's rows not stored because their step was not newer
    (WAVE_AE_CONTRACT.md, section 6), and its lines of a records folder and scalar-only records not stored
    (`_counts_not_stored_said`) and its session closed by an exception (`_closed_by_exception_said`), without ranges."""
    from .runs_not_stored import dropped_rows, refused_batches

    entries = status.get("ranks") if isinstance(status, Mapping) else None
    if not isinstance(rank, int) or not isinstance(entries, list):
        return {}
    own = {"ranks": [e for e in entries if isinstance(e, Mapping) and e.get("rank") == rank]}
    said: dict[str, Any] = {}
    found = dropped_rows(own)
    if found is not None:
        said["dropped_rows"] = {"rows": found["rows"], **({"by_key": found["by_key"]} if found.get("by_key") else {}),
                                "upper_bound": True, "note": found["note"]}
    refused = refused_batches(own)
    if refused is not None:
        said["refused_batches"] = {"batches": refused["batches"], **({"by_key": refused["by_key"]} if refused.get("by_key") else {}),
                                   "note": refused["note"]}
    not_newer = _rows_not_newer(own["ranks"])
    if not_newer is not None:
        said["rows_not_newer"] = _rows_not_newer_said(not_newer, ranges=False)
    return {**said, **_counts_not_stored_said(own["ranks"], ranges=False), **_closed_by_exception_said(own["ranks"], ranges=False)}


EARLIER_ATTEMPT = "earlier_attempt"
CAPTURE_STOPPED_LOOK = "capture_stopped"
CAPTURE_STOPPED_WHY = ("its capture stopped while training went on: its incidents on the steps it stored are listed, and nothing"
                       " is judged there since")
