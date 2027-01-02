"""The watchers: `watch`, which writes a rank's (or every rank's) evidence again whenever its sources change,
and `watch_all_ranks`, with what tells a change (`_status_stamp`, `_other_sources_stamp`) and the detectors'
states kept between looks (`_Incremental`, `_INCREMENTAL_WATCH`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. Of the evidence modules it imports `evidence_common`,
`evidence_records`, `evidence_liveness`, `evidence_thresholds`, `evidence_checks`, `evidence_status`,
`evidence_rank`, `evidence_all_ranks`. It must not import `evidence`, nor a module after it in the order
`evidence.py`'s docstring gives.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping

from .identity import MalformedRecordError
from . import sink as _sink
from . import manifest as _manifest
from .sink import END_SUFFIX, STOP_SUFFIX, _FileObservation, _file_version, _rank_marker, is_records_path, read_end_marker
from . import evidence_common as _ev_common
from . import evidence_records as _ev_records
from . import evidence_liveness as _ev_liveness
from . import evidence_thresholds as _ev_thresholds
from . import evidence_checks as _ev_checks
from . import evidence_status as _ev_status
from . import evidence_rank as _ev_rank
from . import evidence_batch as _ev_batch
from . import evidence_all_ranks as _ev_all_ranks


def _status_stamp(status: Mapping[str, Any] | None, status_age: float | None) -> Any:
    """What of the status is news to a watcher. A status `read_watchdog` passed whose summary is absent, or whose ranks
    hold an entry that is not an object, is stamped from what it holds; it is never raised on."""
    ranks = [r for r in status.get("ranks") or () if isinstance(r, Mapping)] if status else []
    return status and (
        status.get("summary"),
        tuple(_ev_liveness._missing_listed(status)) + _omitted_stamp(status),
        json.dumps(status.get("pauses", {}), sort_keys=True),
        status.get("recommended_silent_seconds"),
        tuple(
            (r.get("rank"), r.get("state"), r.get("last_step"), r.get("severity"), r.get("phase"),
             r.get("attempt"), r.get("attempt_without_steps"))
            for r in ranks
        ),
        status_age is not None,
        tuple((r.get("rank"), _ev_liveness.stack_signature(r)) for r in ranks if r.get("stack")),
        tuple(json.dumps(status.get(name), default=str) for name in _STATUS_SHOWN),
        _not_stored_stamp(status),
    )


_STATUS_SHOWN = ("world_size", "silent_floor_seconds", "critical_seconds")

_RANK_SAID = ("dropped_rows", "dropped_row_keys", "refused_batches", "refused_batch_keys", "rows_not_newer",
              "late_steps_confirmed", "lines_skipped", "lines_left_out", "scalars_not_newer")


def _not_stored_stamp(status: Mapping[str, Any] | None) -> tuple[Any, ...]:
    """What each rank's entry in a status says of rows the server did not store (dropped for a null
    key, batches refused, rows not newer), of a session an exception closed and of a capture stop, for
    the watchers' stamps: these reach the evidence (`watchdog.dropped_rows` and the like,
    `closed_by_exception`, `capture_stopped`) and are news at once, also inside the wait for a lagging
    report. An ordinary end says nothing there and is none. A stop is stamped by its reason and step
    as every reader takes them (`capture_stopped_in`), not by the entry itself, whose `seconds` grows
    at every write of the status. Nothing for a status whose ranks say none of them, so a heartbeat,
    which moves only the status's clocks, stays quiet."""
    entries = status.get("ranks") if isinstance(status, Mapping) else None
    said: list[Any] = []
    for entry in entries if isinstance(entries, list) else ():
        if isinstance(entry, Mapping) and any(name in entry for name in _RANK_SAID):
            said.append((json.dumps(entry.get("rank"), default=str),
                         json.dumps({name: entry[name] for name in _RANK_SAID if name in entry}, sort_keys=True,
                                    default=str)))
    if raised := _ev_status._closed_by_exception_said(entries, ranges=True):
        said.append(("closed_by_exception", json.dumps(raised, sort_keys=True)))
    if stopped := _ev_status.capture_stopped_in(status):
        said.append(("capture_stopped", json.dumps(stopped, sort_keys=True, default=str)))
    return tuple(said)


def _omitted_stamp(status: Mapping[str, Any] | None) -> tuple[Any, ...]:
    """Missing ranks beyond the list and participants still counted only in the previous job."""
    omitted = _ev_liveness._missing_omitted(status)
    stamp = (("omitted", omitted),) if omitted else ()
    previous = tuple(_ev_status._previous_job_ranks(status)) if status else ()
    return stamp + (("previous_job", previous),) if previous else stamp


def _grace_alert_key(status: Mapping[str, Any] | None, status_age: float | None, other_stamp: Any) -> Any:
    """Status/external-source changes that should surface immediately during `--report-grace`:
    stalls, silent/missing ranks, stopped/stale server status, TrainCheck/FR updates, and a rank's
    rows not stored or capture stop (`_not_stored_stamp`), while ignoring routine `last_step` bumps
    on a healthy status."""
    incidents = (
        status["incidents"]
        if status and isinstance(status.get("incidents"), list)
        else (_ev_liveness.detect_watchdog_incidents(status) if status else [])
    )
    summary = status.get("summary") if status and status.get("summary") in ("stalled", "degraded", "server_stopped") else None
    return (
        summary,
        tuple(_ev_liveness._missing_listed(status)) + _omitted_stamp(status) if status else (),
        json.dumps(incidents, sort_keys=True),
        status_age is not None,
        other_stamp,
        _not_stored_stamp(status),
    )


def _stat_key(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _layout_version(source, owner):
    if isinstance(source, Mapping):
        manifest = _ev_records._records_manifest(source, owner)
        return _ev_status._layout_digest(manifest), (manifest or {}).get("run_id")
    return tuple(_ev_status._layout_stamp(path) for path in _manifest.manifest_candidates(source, owner))


def _other_sources_stamp(
    *,
    traincheck: str | Path | None,
    flight_recorder: str | Path | None,
    flight_recorder_prefix: str | None,
) -> tuple[Any, Any]:
    """Lightweight stat signature for TrainCheck and Flight Recorder inputs."""
    tc_key: Any = None
    if traincheck is not None:
        path = Path(traincheck)
        if path.is_dir():
            files = sorted([*path.glob("violations_summary.json"), *path.glob("*/violations_summary.json")])
            tc_key = ("dir", tuple((str(f), _stat_key(f)) for f in files))
        elif path.is_file():
            tc_key = ("file", _stat_key(path))
        else:
            tc_key = ("missing",)
    fr_key: Any = None
    if flight_recorder is not None:
        directory = Path(flight_recorder)
        if directory.is_dir():
            try:
                files = sorted(
                    p for p in directory.rglob("*")
                    if p.is_file() and (flight_recorder_prefix is None or flight_recorder_prefix in p.name)
                )
                fr_key = ("dir", tuple((str(p.relative_to(directory)), _stat_key(p)) for p in files))
            except OSError:
                fr_key = ("error",)
        else:
            fr_key = ("missing",)
    return (tc_key, fr_key)


_INCREMENTAL_WATCH = True

_HANDED = threading.local()


def _found_by_now() -> dict[int, Any] | None:
    """While `watch` calls its `on_update` on this thread with evidence made from a server's stored reports, `{rank:
    read_server_report's found_by}` of the reports it was made from, for the guidance a caller prints of it
    (`evidence_common._with_judged_attempts`); None at any other time, and for evidence judged here from records."""
    return getattr(_HANDED, "found_by", None)


def _default_rank_now() -> int | None:
    """The rank chosen by default for this callback's completed multi-rank look, if any."""
    return getattr(_HANDED, "default_rank", None)


def _hand_on(on_update: Any, evidence: dict[str, Any], written: Path, found_by: dict[int, Any] | None, *,
             default_rank: int | None = None) -> None:
    _HANDED.found_by = found_by
    _HANDED.default_rank = default_rank
    try:
        on_update(_ev_records._replica_settings_cleaned(evidence), written)
    finally:
        _HANDED.found_by = None
        _HANDED.default_rank = None


def _stored_comparisons(trigger, evidence, folders, looks):
    """Check declarations and explicit sample dates against training part names, without reading rows."""
    if getattr(trigger, "_watch_attempts", False) is not True:
        return {}
    from . import offline, offline_operations

    needed = set()
    for incident in evidence.get("run_incidents", ()):
        launch = offline_operations._launch_comparison(incident)
        if not launch and incident.get("kind") != "memory_imbalance":
            continue
        try:
            ranks = offline._targets(incident.get("group" if launch else "ranks"))
        except ValueError:
            continue
        needed.update(ranks.intersection(trigger._declared) if launch else ranks)
    spans = {}
    for n in folders.keys() & looks.keys() & needed:
        look = looks[n]
        report = look.get("report") or {}
        parts = []
        try:
            for path in _ev_records._parquet_parts(folders[n], n):
                match = _ev_records._PART_NAME.search(path.name)
                attempt = _ev_records._attempt_number(path.parent.name.partition("=")[2])
                if not match or attempt is None:
                    parts = []
                    break
                parts.append((attempt, int(match[1]), int(match[2])))
        except (OSError, ValueError):
            continue
        if not parts or len(parts) != report.get("training_parts"):
            continue
        order = look.get("stored_order")
        attempts = list(dict.fromkeys(a for a, _, _ in parts))
        if attempts != sorted(attempts, key=lambda a: _ev_records._attempt_place(order, a)):
            continue
        latest = attempts[-1]
        if latest == report.get("attempt") and max(end for a, _, end in parts if a == latest) == report.get("last_step"):
            spans[n] = tuple(parts)
    return spans


def _trigger_update(trigger, evidence, written, *, rank=None, observed=None, looks=None, judge=None, spans=None):
    """Pass the same look's private occurrence evidence only to the opted-in history owner."""
    if getattr(trigger, "_watch_attempts", False) is True:
        if looks is not None:
            observed = {n: trigger._observe_rank(look["report"], found_by=look.get("found_by"),
                                                 spans=(spans or {}).get(n, ()))
                        for n, look in looks.items() if look.get("report")}
        elif judge is not None:
            observed = {rank: trigger._observe_rank(evidence, local=judge)}
        trigger._watch_look(evidence, written, rank=rank, observed=observed)
    elif rank is None:
        trigger.look(evidence, written)
    else:
        trigger.look(evidence, written, rank=rank)


def check_interval(interval: Any) -> None:
    """Raise `ValueError` unless `interval` is a number of seconds a watcher can wait between looks: finite and not
    below 0. Said before the first look, where a negative or infinite one was raised by `time.sleep` after it, and a
    NaN one too. 0 is taken: the looks follow one another without a pause."""
    number = isinstance(interval, (int, float)) and not isinstance(interval, bool)
    if not number or not math.isfinite(interval) or interval < 0:
        raise ValueError(f"interval must be a finite number of seconds, 0 or more, not {interval!r}")


def _local_end_stamp(end):
    """A marker can move to another run or rank without changing its public end fields."""
    owner = (end.run_id, end.rank, end.empty) if isinstance(end, _sink._FileEnd) else None
    return json.dumps((owner, end), sort_keys=True)


class _FolderRank:
    """The selected rank and all its sources across watch polls."""

    def __init__(self, run_id: str, file: Path | _ev_rank._ReassignedFile, rank: int, more: tuple[Path, ...], active: set[Path]):
        self.run_id, self.file, self.rank, self.more = run_id, file, rank, more
        self.stamp = self.end = self.manifest = self.pending = None
        self.active = active

    def poll(self, tail: _ev_records._Tail):
        from . import compare as _compare
        from . import evidence_report_runs as _report_runs

        path = tail.source
        try:
            stamp = _folder_stamp(path.parent, self.stamp, skip=None if self.more else path.name)
            if stamp is None or not any(item[0] == path.name for item in stamp):
                raise OSError
            members_stamp = [s for s in stamp if is_records_path(s[0])
                             or s[0].endswith((END_SUFFIX, STOP_SUFFIX, _manifest.MANIFEST_SUFFIX))]
            peers = [s for s in members_stamp if s[0] != path.name]
            inputs = _FolderInputs(stamp)
            changed = (members_stamp if self.more else peers) != self.stamp
            manifest_changed = False
            changed = changed or inputs.reselected(self.pending, path.parent, self.run_id)
            if changed:
                selected, _, unread = inputs.select(path.parent, self.run_id)
                if unread:
                    raise ValueError(unread)
                if selected is None or self.rank not in selected["files"]:
                    raise OSError
                if why := _report_runs.collision_refused(selected, self.rank):
                    raise ValueError(why)
                members = [selected["files"][self.rank], *(selected.get("more_files") or {}).get(self.rank, ())]
                if not {path, *self.more}.issubset(members):
                    raise OSError
                if not self.more and len(members) > 1:
                    # The single-file cursor owned this path until the restart joined it.
                    primary = _FileObservation.observe(path, _file_version(path.stat()), None, decoded=True)
                    inputs.expected[path.name] = primary
                    members_stamp = sorted([*peers, (path.name, primary)])
                self.more = tuple(p for p in members if p != path)
                manifest = _ev_records._records_manifest(path, self.run_id, inputs)
                manifest_changed = manifest != self.manifest
                self.manifest = manifest
                if not self.more:
                    self.stamp = peers if inputs.current() else None
            self.pending = inputs.pending()
            if self.more and not changed:
                return False, self.end
            if not self.more:
                end = _rank_marker(read_end_marker(path), self.run_id, self.rank)
                grown = tail.poll()
                if tail.records or tail.scalars:
                    self.active.add(path)
                elif path in self.active:
                    raise OSError
                return grown or manifest_changed, end

            ends = {str(p): _rank_marker(_sink._read_end_marker(p, inputs), self.run_id, self.rank)
                    for p in (path, *self.more)}

            def load(p):
                rows, cut = _ev_records._load_counted(p, None, scalars=True, receipt=inputs)
                own = [r for r in rows if r.get("rank", 0) == self.rank]
                if own:
                    self.active.add(p)
                elif rows or p in self.active and not getattr(ends[str(p)], "empty", False):
                    raise ValueError(_compare.not_read_just_now(p.name, OSError()))
                return own, cut

            rows, cut, end, _ = _compare._rank_reading(path, self.more, self.rank, *load(path), ends[str(path)], load, ends)
            tail._restart()
            tail._append(rows)
            tail.left_out = cut
            self.stamp = members_stamp if inputs.current() else None
            self.end = end
            return True, end
        except OSError as error:
            raise ValueError(_compare.not_read_just_now(Path(error.filename or path).name, error)) from None


def _withheld(folder, look):
    """Keep the places of a judgment, never findings we cannot attribute to this occurrence."""
    from . import evidence_report_store as _ev_store

    report = {} if look["state"] in _ev_store._NOT_JUDGED else look["report"]
    positions = {k: report[k] for k in ("attempt", "last_step", "steps", "rebuilds", "training_parts",
                                        "judge_revision", "thresholds") if k in report}
    held = {"run_id": folder.parent.name, "rank": _ev_records._own_rank(folder),
            **positions, "incidents": []}
    return {**look, "found_by": [], "report": held}


def _unreadable(error):
    return {"state": "unreadable", "reason": str(error), "stored": None, "report": None}


def _selected_look(folder, folders, status, memory, look, waiting, grace, server_reports, requested_order):
    """One look supplies the selected report, its order and the comparison validated against its peers."""
    from . import evidence_report_store as _ev_store

    number = _ev_records.rank_number(folder.name)
    held = memory[number]
    if look["state"] == "current":
        held.last_current_look = look
    previous = held.last_current_look
    waiting = waiting and previous is not None and not _ev_thresholds._thresholds_moved(look, previous["report"])
    selected = look
    if waiting:
        cached = _ev_status._cached_report(folder, previous, look)
        selected = {**look, "state": "current", "report": cached, "revision": previous["revision"],
                    "found_by": previous["found_by"]}
    elif look.get("matches_training"):
        # The stored comparison uses the judge's thresholds, even when this reader requests others.
        selected = {**look, "state": "current"}
    rules = _ev_store._selected_rules(folder, folders, status, memory=memory, grace=grace, selected=selected)
    current = rules["current"][number]
    report = None
    if number in rules["unreadable"] and (look.get("stored") is not None or waiting):
        if (requested_order or {}).get((folder.parent.name, number)):
            return None, False, rules["comparison"]
        if not server_reports:
            current = {**look, "state": "unreadable", "reason": _ev_store._ORDER_UNREADABLE}
        elif look["state"] == "other_thresholds":
            current = {**look, "reason": f"{look['reason']}, and {_ev_store._ORDER_UNREADABLE}"}
        elif current["state"] in ("behind", "stale"):
            current = {**current, "state": _ev_status.EARLIER_ATTEMPT, "reason": _ev_store._ORDER_UNREADABLE}
        report = _withheld(folder, current)
        waiting = False
    elif server_reports and (look["state"] == "current" or waiting):
        if current["state"] in (_ev_status.EARLIER_ATTEMPT, "other_thresholds"):
            report, waiting = _withheld(folder, current), False
        else:
            report = {**selected, "state": look["state"]}
    return report, waiting, rules["comparison"]


def watch(
    source: str | Path,
    output: str | Path | None = None,
    *,
    interval: float = 2.0,
    rank: int | str | None = None,
    default_rank: int | None = None,
    polls: int | None = None,
    on_update: Any = None,
    server_reports: bool = True,
    report_grace: float = _ev_status.REPORT_GRACE_SECONDS,
    compact_window: int | None = None,
    trigger: Any = None,
    **build_options: Any,
) -> Path | None:
    """Keep the evidence file up to date while a run is going, until interrupted.

    `rank="all"` is the all-ranks view of a run folder: one evidence file for every
    `rank=<n>` folder in it, or for every rank of the run written to last in a folder of
    records files every rank writes to, in a shape of its own (see `watch_all_ranks`).

    `source` is a `.jsonl` file a job is writing, or a directory `tensorquill-server` is
    writing Parquet parts into. Every `interval` seconds it is looked at again and, when
    something changed, the evidence file is replaced by rename. `polls` stops after that
    many looks, for scripts and tests; `on_update(evidence, path)` is called after each
    write. Returns the evidence path, or None if nothing was ever written.

    What counts as a change (Dec 11, 2026): a report is told from another by any byte of its text
    (`read_server_report`'s `revision`), so a report whose thresholds or incidents changed at the same
    last step is written; the status by what `_status_stamp` takes of it, which includes each rank's
    rows not stored (`dropped_rows`, `refused_batches`, `rows_not_newer`) and its capture stop by reason
    and step, and leaves out its clocks, so a heartbeat writes nothing; a local file by its records and
    by the lines left out, so a line that is not JSON appended alone is counted in the file at once.

    For a rank's folder in a server's store, the incidents are taken from the report the
    server keeps there (`incidents.json`) and from its status, and no part is read, as long
    as `read_server_report` calls that report current. The evidence then has no per-step
    `samples`. When the report is missing or unusable, or has not caught up with the stored
    parts `report_grace` seconds after it was last current, the parts are read and the
    detectors run here, as they do for a `.jsonl` file, at every change (only the new records
    for the costliest detectors, as said below). While waiting for a report inside `report_grace`, status updates and
    external sources (`flight_recorder`, `traincheck`) still trigger fresh writes from the
    last current report. `default_rank`, when set alongside `rank=None`, locks onto that
    rank if a watched run directory ends up holding more than one `rank=*` folder.
    `evidence["detection"]` says which happened and why. `server_reports=False` requests
    local judgment. An unreadable attempt order defers judgment until the order is repaired
    or supplied explicitly. A legacy store with no order file still uses numeric order.

    A change of training parts at the same attempt and last step ends the wait immediately.
    Inside the wait, the last current report is shown as it is and its state is not made unknown
    for the wait, as the all-ranks watcher shows it; the steps stored since are said beside it,
    `freshness` with `why: "records_newer"` (CLI-10, lane AD1; see `freshness_block`). A report
    that lists other thresholds than the last current one ends the wait at once
    (`thresholds_changed`): that result is not carried over, and the parts are judged here.
    When the report covers the newest stored step there is no `freshness` key.

    When the detectors run here, a `RankJudge` keeps every rule's state between looks and is fed
    only the records that are new, as long as every record judged before is still judged, in its
    place, with the same options, and the judge can judge the new ones forward; otherwise every record
    is judged again (`_Incremental`; lane AD11, then lane 1 of the one-engine work). The evidence is
    the same either way. Since Dec 11, 2026 the records judged before are known by a cursor into the
    watcher's `_Tail` (the tail, its restart count and how many of its records were fed,
    `_Incremental.judge_tail`), not by comparing them, and the ranks and the newest attempt are kept by
    the tail as it reads: a look after an ordinary append copies, compares and walks none of the
    records judged before. A watcher given `attempt_order` (whose records are put in that order before
    they are judged) keeps comparing them, as `_Incremental.judge` does. Since lane 1 a late row of an attempt a later one replaced is judged again
    in full, where the base fed it to the states as a row that counted for nothing: about 0.73 s at
    the 650 records of the Granite capture (measured by the reviewer of lane 1, Nov 30, 2026). The `samples` handed to `on_update` are the ones kept for the next look: read
    them, do not change them in place.

    A `.jsonl` file cut short, replaced or rewritten under the watcher is read again from the start,
    and so is a store whose parts read have changed or are gone (`_Tail`); a rewrite in place of the
    same length is seen by the file's modification time. The limit: a rewrite in place that keeps
    the same file, at least the same length, the same first and last 4 KiB of what was read and the
    same modification time is not detected, and the watcher goes on from its offset. A file cut to empty still
    writes nothing: the last evidence file is left as it was until the file holds a record again.

    The thresholds (`overload_threshold`, `drift_tolerance`, `starve_window`,
    `starve_ratio`, `update_window`, `below_precision`) are the caller's only when given. For a server's store, one left
    out is the server's: its report is taken with what it applied, and when the detectors have
    to run here they run with those values too, so the incidents do not move with who judged
    them. One given here that differs from the server's makes its report `other_thresholds`,
    and the detectors run here with it. `evidence["detection"]["thresholds"]` lists the five
    that were applied. For a `.jsonl` file one left out is `build_evidence`'s default.

    `compact_window` writes the compact file instead of the full one (`compact.compact_evidence`,
    that many recorded steps each side of a MoE incident), as `<name>.compact.json` unless
    `output` names the file; `on_update` still gets the full evidence.
    `trigger` (a `trigger.Trigger`) fires once for each new incident: it is told of every look
    and handed each evidence written, and never raises into the watcher.

    A record whose identity is not valid (`MalformedRecordError`) at the first look is raised and nothing is
    written, as `build_evidence` refuses the file. Met by a later look, once an evidence file was written (Dec 4,
    2026): the records before it are judged, the evidence file is replaced by one whose `not_checked` holds a
    `records` entry with the refusal's words (`_unread_entry`: every kind judged from a rank's records
    `unavailable`, the run `degraded`), `on_update` and `trigger` are handed it, and the error is then raised, so the
    watcher ends as a single look does. Before, the earlier evidence file was left, reading as it did.
    """
    unknown = [name for name in build_options if name not in _ev_rank._BUILD_OPTIONS]
    if unknown:
        raise TypeError(f"watch() got an unexpected keyword argument {unknown[0]!r}")
    _ev_thresholds.check_thresholds(**{name: build_options[name] for name in _ev_thresholds.THRESHOLD_NAMES if name in build_options})
    check_interval(interval)
    if isinstance(rank, str):
        if rank != _ev_common.ALL_RANKS:
            raise ValueError(f"rank must be a rank number or {_ev_common.ALL_RANKS!r}, not {rank!r}")
        return watch_all_ranks(
            source, output, interval=interval, polls=polls, on_update=on_update,
            server_reports=server_reports, report_grace=report_grace, compact_window=compact_window,
            trigger=trigger, **build_options,
        )
    from . import evidence_report_store as _ev_store

    source = _ev_records._store_directory(Path(source))
    picked_rank = rank
    selection = build_options.get("records_file")
    expected_run = None
    if isinstance(selection, _FolderRank):
        expected_run, build_options["records_file"] = selection.run_id, selection.file
        picked_rank = selection.rank
    tail = _ev_records._Tail(source, picked_rank, expected_run)
    memo = _Incremental() if _INCREMENTAL_WATCH else None
    written: Path | None = None
    done = 0
    status_file = build_options.pop("watchdog", None)
    status_file = Path(status_file) if isinstance(status_file, (str, Path)) else _ev_status._watchdog_beside(source)
    thresholds = _ev_thresholds._given_thresholds(build_options)
    for name in _ev_thresholds.THRESHOLD_NAMES:
        build_options.pop(name, None)
    adopted: dict[str, Any] = {}
    other_sources = {
        name: build_options.get(name) for name in ("traincheck", "flight_recorder", "flight_recorder_prefix")
    }
    folder: Path | None = None
    comparison_memory: dict[int, _ev_all_ranks._RankMemory] = {}
    emitted: Any = None
    emitted_grace: Any = None
    status_clock = _ev_status._StatusAgeTracker()
    others_seen: set[int] = set()
    told_absent: list[int] | None = None
    def run_looks() -> None:
        nonlocal done, picked_rank, others_seen, emitted, emitted_grace, tail, memo, folder
        nonlocal adopted, told_absent, written
        chosen_default = None
        layout_owner = layout_version = None
        layout_source = build_options.get("run_manifest")
        if layout_source is None:
            layout_source = source
        while polls is None or done < polls:
            if done:
                time.sleep(interval)
            done += 1
            if trigger is not None:
                trigger.tick()
            status = ((_ev_status.read_status_once(status_file) if polls == 1 else _ev_status.read_watchdog(status_file))
                      if status_file is not None else None)
            status_age = status_clock.check(status)
            stamp = _status_stamp(status, status_age)
            other_stamp = _other_sources_stamp(**other_sources)

            several_ranks = False
            unavailable = None
            try:
                dirs = _ev_records._rank_dirs(source) if picked_rank is None else None
                if picked_rank is None and default_rank is not None and dirs is not None:
                    world_size = status.get("world_size") if status else None
                    if len(dirs) > 1 or (dirs and isinstance(world_size, int) and world_size > 1):
                        chosen_default = picked_rank = default_rank
                        others_seen = {n for d in dirs if (n := _ev_records.rank_number(d.name)) is not None}
                        others_seen |= tail.ranks_read
                        if tail.ranks_read - {picked_rank}:
                            emitted = None
                            emitted_grace = None
                            tail = _ev_records._Tail(source, picked_rank)
                            memo = _Incremental() if _INCREMENTAL_WATCH else None
                        else:
                            tail.rank = picked_rank
                        dirs = None
                new_folder = _ev_records._rank_folder(source, picked_rank, dirs)
            except _ev_records._SelectionChanged as error:
                if folder is None:
                    raise
                new_folder, unavailable = folder, error
            if new_folder != folder:
                comparison_memory.clear()
                if folder is not None and picked_rank is not None:
                    emitted = None
                    emitted_grace = None
                adopted = {}
            folder = new_folder

            look: dict[str, Any] | None = None
            report_look: dict[str, Any] | None = None
            refused: MalformedRecordError | None = None
            in_grace = False
            current, parts = status, None
            if folder is not None:
                try:
                    if unavailable:
                        raise unavailable
                    folders = _ev_store._selected_folders(folder)
                    for attempt in range(2):
                        held = comparison_memory.setdefault(_ev_records.rank_number(folder.name), _ev_all_ranks._RankMemory())
                        stored, waiting = _ev_all_ranks._rank_look(
                            folder, None, held, thresholds, report_grace, time.monotonic(), status)
                        report_look, in_grace, current = _selected_look(
                            folder, folders, status, comparison_memory, stored, waiting, report_grace, server_reports,
                            build_options.get("attempt_order"))
                        if report_look is not None:
                            break
                        try:
                            parts = _ev_records._parquet_parts(source, picked_rank, scalars=True, selection=stored["selection"])
                            break
                        except _ev_records._SelectionChanged:
                            comparison_memory.clear()
                            if attempt:
                                raise
                            folders = _ev_store._selected_folders(folder)
                    several_ranks = len(folders) > 1
                except _ev_records._SelectionChanged as error:
                    stored = _unreadable(error)
                    report_look = _withheld(folder, stored)
                    in_grace = False
                    if isinstance((status or {}).get("replica"), Mapping):
                        current = _ev_status._without_comparison(status)
                if server_reports:
                    look = stored
                    if look["state"] in ("current", "behind", "other_thresholds"):
                        adopted = {n: v for n, v in _ev_thresholds.applied_thresholds(look["report"]).items()
                                   if n not in thresholds}
                replica = (status or {}).get("replica")
                if isinstance(replica, Mapping):
                    stamp = (stamp, current is status, json.dumps([replica.get("covers"), replica.get("training_parts"),
                                                                   status.get("duplicate_batches")], sort_keys=True))
            grace_key = (_grace_alert_key(current, status_age, other_stamp), current is status,
                         (report_look or {}).get("state") in (_ev_status.EARLIER_ATTEMPT, "other_thresholds"))
            if report_look is not None:
                report = report_look["report"]
                grace_key += (report.get("evaluation_gap"), report.get("scalar_parts"), "gradient_boundary" in report)
                seen = (
                    "server",
                    report_look["state"],
                    report.get("attempt"),
                    report.get("last_step"),
                    report_look.get("stored"),
                    report.get("steps"),
                    report.get("rebuilds"),
                    report_look.get("revision"),
                    "gradient_boundary" in report,
                    report.get("evaluation_gap"),
                    report.get("scalar_parts"),
                    stamp,
                    other_stamp,
                )
                if seen == emitted or (in_grace and grace_key == emitted_grace):
                    continue
                evidence = _ev_status._report_evidence(folder, report_look, current, **other_sources)
                run_id = str(report.get("run_id") or source.name)
                path = Path(output) if output else Path(f"{run_id}.evidence.json")
            else:
                ended = None
                try:
                    if isinstance(selection, _FolderRank):
                        grown, ended = selection.poll(tail)
                    else:
                        ended = read_end_marker(source) if is_records_path(source) else None
                        grown = tail.poll(parts=parts)
                    if picked_rank is None and default_rank is not None:
                        ranks_seen = set(tail.ranks_read)
                        if len(ranks_seen) > 1:
                            chosen_default = picked_rank = default_rank
                            others_seen |= ranks_seen
                            tail = _ev_records._Tail(source, picked_rank, expected_run)
                            memo = _Incremental() if _INCREMENTAL_WATCH else None
                            grown = tail.poll()
                            folder = _ev_records._rank_folder(source, picked_rank) if server_reports else None
                            emitted = None
                            emitted_grace = None
                            comparison_memory.clear()
                            adopted = {}
                except MalformedRecordError as error:
                    if written is None:
                        raise
                    refused, grown = error, True
                # A Python look judges the end itself. A server report already has its own revision.
                if ended is None and status:
                    stamp = (stamp, tuple(_ev_batch.end_stamp(r["ended"]) for r in status.get("ranks") or ()
                                          if isinstance(r, Mapping) and isinstance(r.get("ended"), Mapping)))
                records_file = build_options.get("records_file", source)
                local = _ev_rank._records_file(source, records_file)
                writers, unread_writers = None, False
                if local is not None and not _ev_rank._reassigned(records_file, expected_run, picked_rank):
                    files, unread_writers = _sink._writer_files(local)
                    writers = _sink._writers_block(local, files)
                seen = ("python", look and look["state"], look and look.get("revision"), stamp, other_stamp,
                        writers, unread_writers,
                        ended and _local_end_stamp(ended), json.dumps(adopted, sort_keys=True, default=str), tail.left_out)
                if not tail.records and refused is None:
                    present = sorted(others_seen - {picked_rank})
                    if rank is None and picked_rank is not None and present and present != told_absent:
                        told_absent = present
                        warnings.warn(
                            f"rank {picked_rank} has no records here yet, and ranks {_ev_common._rank_ranges(present, 8)} do: no"
                            f" evidence is written until rank {picked_rank} has a step. Choose another with rank=N"
                            f" (--rank N), or every rank with rank='all' (--rank all)",
                            RuntimeWarning, stacklevel=2,
                        )
                    continue
                if (not grown and seen == emitted and
                        (layout_owner is None or _layout_version(layout_source, layout_owner) == layout_version)):
                    continue
                here = {**adopted, **thresholds}
                judge = (memo.judge_tail(tail, {**_ev_thresholds.THRESHOLD_DEFAULTS, **here})
                         if memo is not None and not build_options.get("attempt_order") else None)
                observed = memo
                if observed is None and getattr(trigger, "_watch_attempts", False) is True:
                    observed = _Incremental()
                manifest = (selection.manifest or {}) if isinstance(selection, _FolderRank) else source
                layout_owner = None
                if (tail.records and (not isinstance(selection, _FolderRank) or "run_manifest" in build_options)
                        and (judge is None or judge.non_finite.found is not None)):
                    layout_owner = judge.run_id if judge is not None else _ev_records.run_of(tail.records[0])
                    layout_version = _layout_version(layout_source, layout_owner)
                evidence = _ev_rank._build_evidence(
                    [*tail.records, *(r for r in tail.scalars if _ev_records._score_input(r))] if judge is None else [],
                    observed if judge is None else None, identity_checked=True,
                    judge=judge, score_gap=tail.score_gap, score_cut=bool(tail.left_out), defer_writers=True,
                    **{"run_manifest": manifest, "records_file": source, **build_options, **here,
                       **({"watchdog": current if current is not None else {}} if status_file else {})},
                    unread_from=_ev_checks._unread_entry(refused) if refused is not None else None, end=ended,
                )
                if look is not None:
                    evidence["detection"] = {**_ev_status._detection(look, "python", picked_rank),
                                             "thresholds": {**_ev_thresholds.THRESHOLD_DEFAULTS, **here}}
                if tail.left_out:
                    evidence["lines_left_out"] = tail.left_out
                path = Path(output) if output else _ev_records.default_evidence_path(source, tail.records)
            if status_age is not None and "watchdog" in evidence:
                evidence["watchdog"]["not_written_for_seconds"] = round(status_age, 1)
            if (clock := _ev_status._status_clock(status)) is not None and "watchdog" in evidence:
                evidence["watchdog"]["status_clock"] = dict(clock)
            judged = bool(report_look["report"].get("steps")) if report_look is not None else bool(tail.records)
            attempt = (_ev_records._whole_attempt(report_look["report"].get("attempt")) if report_look is not None
                       else tail.newest_attempt())
            if report_look is not None and (block := _ev_status._report_freshness(report_look, judged)) is not None:
                evidence["freshness"] = block
            evidence["run_state"] = _ev_status._per_rank_run_state(evidence, status, status_age, steps_judged=judged, attempt=attempt,
                                                        report_awaited=in_grace,
                                                        order=report_look.get("stored_order") if report_look is not None else None)
            if current is not status:
                _ev_status._comparison_pending(evidence["run_state"], status)
            if report_look is None:
                if unread_writers:
                    from . import evidence_report_runs as _report_runs

                    evidence["run_state"] = _report_runs._uncertain_state(evidence["run_state"])
                evidence = _ev_rank.with_writers(evidence, writers)
            emitted = seen
            emitted_grace = grace_key if in_grace or (report_look and report_look["state"] == "current") else None
            samples_text = None
            if report_look is None and compact_window is None and memo is not None:
                samples_text = memo.samples_text(evidence)
            written = _ev_records._write_output(evidence, path, output is not None, compact_window, samples_text)
            if on_update is not None:
                _hand_on(on_update, evidence, written, None if report_look is None else
                         {report_look["report"].get("rank"): report_look.get("found_by")},
                         default_rank=chosen_default if several_ranks else None)
            if trigger is not None:
                own = (_ev_records._own_rank(folder) if report_look is not None
                       else min(tail.ranks_read) if tail.ranks_read else picked_rank or 0)
                if report_look is None:
                    _trigger_update(trigger, evidence, written, rank=own, judge=observed.current if observed else None)
                else:
                    _trigger_update(trigger, evidence, written, rank=own, looks={own: report_look})
            if report_look is None and refused is not None:
                raise refused
    try:
        run_looks()
    except KeyboardInterrupt:
        pass
    return written


def watch_all_ranks(
    source: str | Path,
    output: str | Path | None = None,
    *,
    interval: float = 2.0,
    polls: int | None = None,
    on_update: Any = None,
    server_reports: bool = True,
    report_grace: float = _ev_status.REPORT_GRACE_SECONDS,
    compact_window: int | None = None,
    trigger: Any = None,
    **build_options: Any,
) -> Path | None:
    """Keep one evidence file for every rank of a run up to date: `watch(run_folder, rank="all")`.

    `source` is a run folder in a server's store (`runs/<run_id>`, holding `rank=<n>` folders).
    Each look reads, for every rank, its `incidents.json` and the name of its newest part, and
    the run's `watchdog.json`: nothing else, so a look of 64 ranks stays cheap, and no part is
    opened and no detector run here, in any state. The file is replaced by rename, and only
    when something changed: a rank's report (any byte of it, by its `revision`; since Dec 11, 2026, before
    which only its attempt, last step, steps and rebuilds counted), a rank's state, the ranks present, or
    the status (`_status_stamp`: not its clocks, so a heartbeat writes nothing). A rank whose report was current and is then behind,
    missing or unreadable is waited for `report_grace` seconds from that moment, as one rank's
    watcher waits, and reads as its last current report meanwhile; behind for longer, it is
    `stale`. The evidence is `{"view": "all_ranks", ...}`, not
    the per-rank evidence: see `_all_ranks_evidence` and the README for its keys.

    A rank's incidents count only while its report is current (`read_server_report`); a rank
    that is behind, stale, missing, unreadable, unusable, on other thresholds or has nothing
    stored is `unknown`, with its state and why, and is never listed among the ranks with no
    incidents. So is a rank whose report is current while the server's status shows the job
    started again on it (`earlier_attempt`: marked `attempt_without_steps`, or at another
    attempt than its report's; L6); a status that shows an attempt the rank's `attempts.json` places
    before the report's is the older of the two, and the rank stays judged. Rank folders may appear or disappear between looks. `server_reports=False`
    (`--recompute`) is refused, because it asks for the detectors to run here, a rank at a
    time and for the whole run each time; use `rank=<n>` for that. Each rank's report is taken
    with the thresholds its server applied, which the evidence lists (`thresholds`); any of the
    thresholds given here (`overload_threshold`, `drift_tolerance`, `starve_window`, `starve_ratio`,
    `update_window`, `below_precision`) must be the one a rank's server applied, or that rank is `other_thresholds`.
    `flight_recorder` and `traincheck` are read once for the run and their incidents are run-level.
    A rank inside its wait reads as its last current report, with the steps stored since on its
    entry (`freshness`, `records_newer`), and the view has a `freshness` block of its own in three
    cases: a rank inside its wait (`records_newer`), a rank judged under thresholds not in force
    (`thresholds_changed`: its server lists other thresholds than in its last current report, so it
    is not judged until current again, or the rank is `other_thresholds`), or no rank judged while
    steps are stored (`nothing_judged`) (CLI-10, lane AD1; `_all_ranks_freshness`). A rank that is
    `behind` on a first look, `stale`, `missing` or otherwise unjudged beside judged ranks gets no
    block: it is unknown by its state, so the block's absence does not mean every rank's judgment
    covers its store.
    Every rank's incidents come from its report, which the judge made (`python -m tensorquill serve`), and no
    detector runs here. Returns the evidence path, or None if nothing was written.
    """
    if _ev_all_ranks._records_run(Path(source)) is not None:
        _ev_all_ranks._records_options({**build_options, **({"recompute": True} if not server_reports else {})})
        check_interval(interval)
        return _watch_records(Path(source), output, interval=interval, polls=polls, on_update=on_update,
                              compact_window=compact_window, trigger=trigger)
    source = _ev_all_ranks._all_ranks_source(source)
    if not server_reports:
        raise ValueError(
            "rank='all' cannot recompute: that would read the parts and run the detectors for every rank, one after"
            " another, on every change (about 8 s a rank at 10,000 steps); recompute one rank with rank=<n>"
        )
    status_file = _ev_all_ranks._all_ranks_status_file(source, build_options.pop("watchdog", None))
    _ev_thresholds.check_thresholds(**{name: build_options[name] for name in _ev_thresholds.THRESHOLD_NAMES if name in build_options})
    check_interval(interval)
    thresholds = _ev_thresholds._given_thresholds(build_options)
    other_sources = {
        name: build_options.get(name) for name in ("traincheck", "flight_recorder", "flight_recorder_prefix")
    }
    from . import evidence_report_store as _ev_store

    memory: dict[int, _ev_all_ranks._RankMemory] = {}
    status_clock = _ev_status._StatusAgeTracker()
    emitted: Any = None
    written: Path | None = None
    done = 0
    def run_looks() -> None:
        nonlocal done, emitted, written
        while polls is None or done < polls:
            if done:
                time.sleep(interval)
            done += 1
            if trigger is not None:
                trigger.tick()
            status = _ev_status.read_status_once(status_file) if polls == 1 else _ev_status.read_watchdog(status_file)
            status_age = status_clock.check(status)
            stamp = (_status_stamp(status, status_age), _other_sources_stamp(**other_sources))
            if isinstance(status, Mapping) and "replica" in status:
                stamp = (*stamp, json.dumps(status["replica"], sort_keys=True, default=str))
            if dropped := _ev_status._dropped_rows_said(status):
                stamp = (*stamp, json.dumps(dropped, sort_keys=True))
            try:
                folders, looks, keys = _ev_all_ranks._look_at_ranks(source, status, memory, thresholds, report_grace)
            except _ev_records._SelectionChanged as error:
                known = set(memory) | _ev_all_ranks._status_members(status).keys()
                if not known:
                    raise
                folders = {}
                looks = {n: _unreadable(error) for n in sorted(known)}
                keys = tuple((n, _ev_common._rank_key(look)) for n, look in looks.items())
            if not looks and status is None:
                continue
            ruled = _ev_store._store_rules(folders, looks, status, memory=memory)
            looks = ruled["current"]
            seen = (keys, stamp, tuple(look["state"] for look in looks.values()))
            if seen == emitted:
                continue
            evidence = _ev_all_ranks._all_ranks_whole(source, folders, looks, status, status_age, other_sources,
                                                       ruled=ruled)
            spans = _stored_comparisons(trigger, evidence, folders, looks)
            path = Path(output) if output else Path(f"{evidence['run_id']}.all-ranks.evidence.json")
            emitted = seen
            written = _ev_records._write_output(evidence, path, output is not None, compact_window)
            if on_update is not None:
                _hand_on(on_update, evidence, written, {n: look.get("found_by") for n, look in looks.items()})
            if trigger is not None:
                _trigger_update(trigger, evidence, written, looks=looks, spans=spans)
    try:
        run_looks()
    except KeyboardInterrupt:
        pass
    return written


class _FolderInputs(_sink._FileInputs):
    """A folder listing is reusable only if it covers the members and contents actually read."""

    def __init__(self, stamp):
        super().__init__()
        self.expected = dict(stamp or ())
        self.members = set()
        self.complete = stamp is not None
        self.selection = None

    def select(self, folder, owner=None):
        from . import evidence_report_runs as _report_runs

        if self.selection is None:
            self.selection = _report_runs._local_projection(folder, owner, receipt=self)
        return self.selection

    def pending(self):
        """Only hold the last decision while a discovery read can share a tick with a rewrite."""
        for name, seen in self.expected.items():
            if is_records_path(name) and isinstance(seen, _FileObservation) and not seen.settled:
                return self.selection
        return None

    def reselected(self, pending, folder, owner=None):
        """An unchanged listing may cover a different choice, even for an excluded candidate."""
        return pending is not None and (self.select(folder, owner) != pending or not self.current())

    def unavailable(self, path):
        """A named link confirmed unresolved changes its stamp when it recovers."""
        if path.name in self.expected and self.expected[path.name] is None:
            self.members.add(path.name)

    def version(self, path):
        """Use the same observed version for ordering and membership verification."""
        seen = self.expected.get(path.name)
        version = getattr(seen, "version", seen)
        if version is None:
            self.complete = False
        return version

    @contextmanager
    def open(self, path):
        """A fallback or an earlier file handle cannot confirm folder membership."""
        try:
            with path.open("rb") as file:
                yield file
                if _file_version(os.fstat(file.fileno())) != self.version(path):
                    self.complete = False
        except OSError:
            self.complete = False
            raise

    def current(self):
        if not self.complete or self.members != {name for name in self.expected if is_records_path(name)}:
            return False
        for path, proof in self.items():
            if path.name not in self.expected and proof is None:
                continue
            if not self.matches(path, self.expected.get(path.name)):
                return False
        return True


def _unresolved_link(entry):
    """Only a confirmed link without a records file can be excluded across polls."""
    try:
        return entry.is_symlink() and not Path(entry.path).is_file()
    except OSError:
        return False


def _folder_stamp(folder: Path, previous=None, *, skip=None) -> list[tuple[str, Any]] | None:
    from .runs_find import _record_forms

    prior = dict(previous or ())
    try:
        with os.scandir(folder) as entries:
            found = []
            files = {}
            for entry in entries:
                try:
                    if entry.is_file():
                        files[folder / entry.name] = entry
                except OSError:
                    uncertain = is_records_path(entry.name) and not _unresolved_link(entry)
                    found.append((entry.name, _FileObservation(None, False, None) if uncertain else None))
            active, _ = _record_forms(files)
            for path in active:
                version = None
                try:
                    version = _file_version(files[path].stat())
                    if path.name != skip and (is_records_path(path)
                                              or path.name.endswith((END_SUFFIX, STOP_SUFFIX, _manifest.MANIFEST_SUFFIX))):
                        version = _FileObservation.observe(path, version, prior.get(path.name), decoded=True)
                except OSError:
                    version = _FileObservation(version, False, None) if is_records_path(path) else None
                found.append((path.name, version))
            return sorted(found)
    except OSError:
        return None


def _watched_records(source, trigger, receipt):
    if getattr(trigger, "_watch_attempts", False) is not True:
        return _ev_all_ranks._records_view(source, receipt=receipt), None
    observations = {}

    def judge_rank(own, *, rank, run_manifest, end, recorded, **_):
        observed = _Incremental()
        result = _ev_rank._build_evidence(recorded, observed, run_manifest=run_manifest, end=end)
        observations[rank] = trigger._observe_rank(result, local=observed.current, records=own)
        return result

    read = _ev_all_ranks._records_read(source, judge_rank=judge_rank, receipt=receipt)
    return (_ev_all_ranks._records_view(source, read) if read is not None else None), observations


def _watch_records(source: Path, output: str | Path | None, *, interval: float, polls: int | None, on_update: Any,
                   compact_window: int | None, trigger: Any) -> Path | None:
    """`watch_all_ranks` for a folder of records files (`_records_view`). Each look lists the folder's
    files; when one was added, its size, modification time or permissions changed, or a file could not be read
    at the last look, every rank is judged again from all its records, and the evidence file is replaced only when the
    view changed (its time of writing aside). A look costs what `compare` costs on the run, in proportion to its
    length, so the interval should be seconds, not less."""
    written: Path | None = None
    done = 0
    seen: Any = None
    emitted: str | None = None
    again = True

    def run_looks() -> None:
        nonlocal done, written, seen, emitted, again
        pending = None
        while polls is None or done < polls:
            if done:
                time.sleep(interval)
            done += 1
            if trigger is not None:
                trigger.tick()
            stamp = _folder_stamp(source, seen)
            inputs = _FolderInputs(stamp)
            if stamp is not None and stamp == seen and not again and not inputs.reselected(pending, source):
                pending = inputs.pending()
                continue
            evidence, observations = _watched_records(source, trigger, inputs)
            pending = inputs.pending()
            if evidence is None:
                again = True
                continue
            seen = stamp
            again = (not inputs.current() or "not_read" in evidence["ranks_by_state"]
                     or any(r["code"] == "not_read" for r in evidence["run_state"]["reasons"]))
            key = json.dumps({k: v for k, v in evidence.items() if k != "written_at_ms"}, sort_keys=True, default=str)
            if key == emitted:
                continue
            emitted = key
            path = Path(output) if output else Path(f"{evidence['run_id']}.all-ranks.evidence.json")
            written = _ev_records._write_output(evidence, path, output is not None, compact_window)
            if on_update is not None:
                on_update(_ev_records._replica_settings_cleaned(evidence), written)
            if trigger is not None:
                _trigger_update(trigger, evidence, written, observed=observations)

    try:
        run_looks()
    except KeyboardInterrupt:
        pass
    return written


def _same_record(kept: Mapping[str, Any], given: Mapping[str, Any]) -> bool:
    """Whether `given` is the record `kept` was: the same keys in the same order, each value the same
    object. `build_evidence` copies each record it is handed (`load_records`), so the copies of one
    record of a watcher's `_Tail` share every value; a record read again from a file shares none."""
    return kept is given or (list(kept) == list(given) and all(kept[key] is given[key] for key in kept))


class _Incremental:
    """A watcher's `RankJudge`, kept between its looks (lane AD11, OPEN_BUGS section 9: `--watch` judged
    the whole run again at every look, 8.1 s at 10,000 steps).

    `judge` is handed a look's records as `build_evidence` reads them (every attempt, in the order
    they were written). When the records handed at the last look are the first records of this one,
    each the same record, and the options are the same, only the records after them are fed to the
    judge kept; otherwise, or when the judge answers `"start_over"` (see `RankJudge`), a new judge
    is fed every record in one feed. `path` says which, and why: `("incremental", new records)`
    or `("full", why)`, where `why` is

    - "first look";
    - "thresholds or a whole-run fact changed": another option (the six thresholds), or a record that
      changes a whole-run fact the judge read (a new router or a larger one, the first record that
      clips);
    - "records judged before changed": a file that was cut short, replaced or rewritten and read
      again from the start (`_Tail` says which rewrite it does not detect);
    - the judge's own reason for `"start_over"` (`RankJudge.why`): a row of an attempt that is
      not the newest, a row at or before a step judged, a step that is not a whole number.

    For `judge`, the records handed at the last look are kept here for that comparison; the judge keeps
    no whole record. The watcher calls `judge_tail` instead, which keeps none and compares none. Each look's `samples` is a new list of the samples the judge keeps,
    which readers must not change in place.
    """

    def __init__(self) -> None:
        self.key: Any = None
        self.records: list[Mapping[str, Any]] = []
        self.tail: Any = None
        self.restarts = 0
        self.consumed = 0
        self.scores_through = 0
        self.path: tuple[str, Any] = ("full", "first look")
        self.texts: list[str] = []
        self.current: _ev_rank.RankJudge | None = None

    def judge_tail(self, tail: _ev_records._Tail, options: Mapping[str, Any]) -> "_ev_rank.RankJudge":
        """The judge of `tail.records` with `options` (the six detector options, every one given), for
        `watch`: `judge`'s rule, with the records judged before told by a cursor rather than compared.

        The cursor is the tail itself, its `restarts` and how many of its records the judge was fed. While
        the tail is the same, has not been read again from the start and holds at least those records,
        the records after them are the new ones, and only they are handed to the judge kept
        (`RankJudge.feed`, which copies each and checks its rank and run against the ones fed before):
        no record judged before is copied, compared or read. Otherwise, or with other options, a judge
        stopped by an error, or a judge that answers "start_over", a new judge is fed every record of the
        tail, and `path` says why in `judge`'s words. An error out of a feed is raised; the judge it
        stopped is kept, so the next look judges every record again.

        Measured on an Apple M1 Pro (16 GB, Python 3.12, shared with other work), Dec 11, 2026, a watcher
        over a `.jsonl` file of 1,000, 10,000 and 50,000 records with one record appended a look (median of
        nine looks, from the change to `on_update`). Records of a step number and a loss: 2.19, 15.36 and
        87.90 ms before, every record copied and compared (1,009, 10,009 and 50,009 of each, counted in a
        separate run), and 0.86, 0.70 and 0.80 ms after, with the one new record fed and no other copied,
        compared or walked; with the command line's default rank 2.18, 15.97 and 93.08 ms before and 0.72,
        0.68 and 0.73 after. Records of two MoE routers with gradients and activations (the MoE samples are
        written into the file): 4.02, 34.78 and 165.36 ms before and 1.08, 6.23 and 32.39 ms after. The limit
        is that what remains still grows with the run where the evidence does: the file's samples are joined
        and written at every look (0.39, 3.45 and 20.87 ms of those looks) and the judge's samples list is
        copied into each evidence (`RankJudge._ruled`)."""
        key = repr(sorted(options.items()))
        records = tail.records
        why = None
        if self.current is None:
            why = "first look"
        elif self.current._error is not None:
            why = "the judge stopped at an error"
        elif key != self.key:
            why = "thresholds or a whole-run fact changed"
        elif tail is not self.tail or tail.restarts != self.restarts or len(records) < self.consumed:
            why = "records judged before changed"
        if why is None:
            assert self.current is not None
            new = records[self.consumed:]
            if self.current.feed(new) == "ok":
                self.path = ("incremental", len(new))
            else:
                why = self.current.why
                if why == "a whole-run fact changed":
                    why = "thresholds or a whole-run fact changed"
        if why is not None:
            self.current = _ev_rank.RankJudge(**options)
            self.texts = []
            self.current.feed(records)
            self.path = ("full", why)
        start = self.scores_through if why is None else 0
        self.current._evaluation_rows(row for row in tail.scalars[start:] if _ev_records._score_input(row)
                                      and (not self.current._ranks or row.get("rank", 0) in self.current._ranks))
        self.scores_through = len(tail.scalars)
        self.key, self.records = key, []
        self.tail, self.restarts, self.consumed = tail, tail.restarts, len(records)
        return self.current

    def judge(self, records: list[dict[str, Any]], options: Mapping[str, Any]) -> "_ev_rank.RankJudge":
        key = repr(sorted(options.items()))
        kept = self.records
        why = None
        if self.current is None:
            why = "first look"
        elif self.current._error is not None:
            why = "the judge stopped at an error"
        elif key != self.key:
            why = "thresholds or a whole-run fact changed"
        elif len(records) < len(kept) or not all(map(_same_record, kept, records)):
            why = "records judged before changed"
        if why is None:
            new = records[len(kept):]
            assert self.current is not None
            if self.current._take(new) == "ok":
                self.path = ("incremental", len(new))
            else:
                why = self.current.why
                if why == "a whole-run fact changed":
                    why = "thresholds or a whole-run fact changed"
        if why is not None:
            self.current = _ev_rank.RankJudge(**options)
            self.current._take(records)
            self.texts = []
            self.path = ("full", why)
        self.key = key
        self.records = list(records)
        self.tail = None
        assert self.current is not None
        return self.current

    def samples_text(self, evidence: Mapping[str, Any]) -> str | None:
        """The JSON text of `evidence["samples"]` as `write_evidence` writes it, when that is the list
        the judge gave last and none of it was replaced; each sample's text is made once. None
        otherwise, and the writer makes it all."""
        samples = evidence.get("samples")
        if (samples is None or self.current is None or samples is not self.current.handed
                or len(self.texts) > len(samples)):
            return None
        for sample in samples[len(self.texts):]:
            self.texts.append(_ev_records._json_text(sample))
        return "[" + ",".join(self.texts) + "]"
