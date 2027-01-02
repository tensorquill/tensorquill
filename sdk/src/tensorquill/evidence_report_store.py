"""The report of a run kept in a server's store (`runs/<run_id>`, or one rank's `rank=<N>` folder in it), read after
the server stopped or while it runs, and how far each rank's judgment reached: what `tensorquill report` writes for
such a folder (`evidence_report._main` looks for a store before a folder of records files). The report is made and
sealed once by `evidence_report._summary`, given what the store says beside the all-ranks view.

The default reading is the all-ranks view of a store (`evidence_all_ranks`): each rank's stored report
(`incidents.json`, read by `read_server_report`), its order of attempts (`attempts.json`), the names of its parts, the
run's status (`watchdog.json`) and manifest (`run.json`). No part is opened, so it needs neither pyarrow nor a running
server, and no detector runs. Two rules are the report's own and are applied to the view's looks before the view is
built, so that every block of it says them: when the current ranks' stored reports were judged under different
thresholds, none of them is current (`other_thresholds`, freshness `thresholds_changed`); and a rank whose
`attempts.json` is there but cannot be read is never current, since which attempt is its newest is then not known
(`earlier_attempt`, with `order_unreadable`). A store without that file is ordered by attempt number, as the readers
order a store written before the file existed (`attempt_order` `numeric`).

Each rank's freshness is `_rank_freshness`, from its look's state and two places, `(attempt, step)` of its report and
of its newest stored part, compared whole (`evidence_status._same_place`): equal step numbers of two attempts are never
one place. A rank that is not current gives no finding as the run's; its report is kept as `last_known`, with the
attempt and step it was judged through, its incidents and when the store wrote it. The run state is the view's, so a
rank that is not current is among its unknown ranks (`ranks_unknown`) and the run reads no healthier than the stored
reports; where no current report judged a step while a stored report judged steps that are not current, the reason
says, for each such rank, why it is not current and how far that judgment and the records reach
(`report_not_current`; "behind the records" only of `records_newer`), in the view itself (`_as_the_report_says`), so
that every reader of the view says it alike, never "no step has been judged yet". Such a rank gets one next
check of the group `coverage_recovery` and no row of the coverage buckets: a reason of the run state is not a check.
The run's freshness is current only when every rank the status or the store names has a current stored report: a rank
with nothing stored is not current (`nothing_judged`), is among `scope.ranks_stale_or_unjudged` and is the only kind
of rank in `scope.ranks_missing`; with no rank judged the freshness is not current. One rank's folder is reported, by
both readings, from three sources: from its own folder, the incidents of its stored report (or of its parts), its
places and whether its stored report is current; from the run's status, read whole, its reasons and the incidents it
holds itself, whichever rank they name; from another rank's folder, only the thresholds the rule of thresholds
compares among the current ranks. Nothing else of another rank's folder is said: not its incidents, nor whether its
stored report is current.

The reading is stamped (`evidence_report._stamp`) before and after: the run's `run.json` and `watchdog.json`, which
`rank=<N>` folders there are, and each rank's `incidents.json`, `attempts.json` and parts. When a stamp changed the
store is read once more; when one changes again the report says so and names what changed, by its place inside the run
folder.

`--recompute` (`recompute=True`) judges every rank's parts here (`evidence_records.load_records`, which needs
pyarrow) by the judging the report of a records file uses (`evidence_report._judged`, the default thresholds), and
compares, rank by rank, every incident the stored report holds with every incident found here, through the stored
report's place: its attempt through its last step, and every earlier attempt whatever the step (`_compared`). The run's
state is the one the same rows give as a folder of records, with the reasons the store's own status gives. Without
pyarrow it is refused before anything is read.

Waiting on the status. The status is read once (`evidence_status.read_status_once`), which waits only for a status
whose time disagrees with this machine's clock. A server killed with SIGKILL leaves a status that still says it runs
(`server_running` true); measured on Dec 25, 2026 on an Apple M1 Pro (macOS 27.3, Python 3.12.3, a machine other jobs
shared), with the server's status rewritten every 0.6 s before the kill: the whole reading took 0.03 s just after the
kill and 0.01 s at 3 s and at 13 s after it, and the status read alone under 0.01 s each time. No wait was seen; a
status written by a clock that disagrees with this one was not measured.

Every name is private. Imports the standard library and the package's own modules that import no optional package.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from pathlib import Path
from typing import Any, Mapping

from . import evidence_all_ranks as _ev_all_ranks
from . import evidence_common as _ev_common
from . import evidence_records as _ev_records
from . import evidence_report as _ev_report
from . import evidence_status as _ev_status
from . import evidence_thresholds as _ev_thresholds
from . import manifest as _manifest

_NOT_JUDGED = ("missing", "unreadable", "unusable")
_NO_PYARROW = "--recompute judges the store's parts here: reading Parquet parts needs pyarrow: pip install pyarrow"
_ORDER_UNREADABLE = ("its attempts.json could not be read, so whether its report is of its newest attempt is not"
                     " known")


def _store_target(path: Path, said: str | None = None) -> tuple[Path, int | None] | None:
    """The run folder and, for one rank's folder, the rank, when `path` is a folder of a server's store; else None.
    A run folder is in a folder named `runs` and holds a `rank=<N>` folder or `watchdog.json`. A path that cannot be
    examined is `evidence_report._Refused` naming `said`, the path as the user typed it."""
    path = Path(path)
    said = str(path) if said is None else said
    try:
        path = _ev_records._store_directory(path)
    except OSError as error:
        raise _ev_report._Refused(f"{said} could not be examined ({error.strerror})") from None
    rank = _ev_records.rank_number(path.name)
    run = path.parent if rank is not None else path
    if run.parent.name != "runs" or not _ev_report._is_kind(run, said) or not _ev_report._is_kind(path, said):
        return None
    if (not _ev_all_ranks._discover_rank_folders(run)
            and not _ev_report._is_kind(run / "watchdog.json", said, stat.S_ISREG)):
        return None
    return run, rank


def _store_root(path: Path, said: str) -> bool:
    """Whether `path` is a server's store root: `store.json` and a `runs` folder in it."""
    return (_ev_report._is_kind(Path(path) / "store.json", said, stat.S_ISREG)
            and _ev_report._is_kind(Path(path) / "runs", said))


def _rank_freshness(state: str, judged: Mapping[str, Any] | None, stored: Mapping[str, Any] | None, *,
                    order_unreadable: bool, thresholds_match: bool | None) -> dict[str, Any]:
    """One rank's freshness from its look's `state` and its judged and stored places (`{"attempt", "step"}` or None).
    Current only when both places are one, compared whole, the look is current (or its capture stopped there), the
    thresholds agree and the order of its attempts could be read. Otherwise `why` is `thresholds_changed` (the
    current ranks' reports disagree on thresholds), `earlier_attempt` (the order could not be read, the status shows
    another attempt, or the report is of another attempt than the newest stored, equal step numbers or not),
    `records_newer` (the same attempt, with later steps or late parts at the same tip, whose width is unknown) or
    `nothing_judged` (no report this version can use, or nothing stored of the rank)."""
    whole = _ev_records._whole_attempt
    out: dict[str, Any] = {"current": False, "why": None, "judged_place": dict(judged) if judged else None,
                           "stored_place": dict(stored) if stored else None, "thresholds_match": thresholds_match,
                           "unjudged_steps": None}
    if order_unreadable:
        out["order_unreadable"] = True
    if state == "nothing_stored":
        out["why"] = "nothing_judged"
        return out
    places = [*(judged or {}).values(), *(stored or {}).values()]
    if state in _NOT_JUDGED or judged is None or stored is None or len(places) != 4 or any(
            whole(value) is None for value in places):
        out.update(why="nothing_judged", judged_place=None if state in _NOT_JUDGED or judged is None
                   else out["judged_place"])
        return out
    same = _ev_status._same_place((judged["attempt"], judged["step"]), (stored["attempt"], stored["step"]))
    if thresholds_match is False:
        out["why"] = "thresholds_changed"
    elif order_unreadable or state == _ev_status.EARLIER_ATTEMPT:
        out["why"] = "earlier_attempt"
    elif same and state in ("current", _ev_status.CAPTURE_STOPPED_LOOK):
        out.update(current=True, unjudged_steps=0)
    elif judged["attempt"] == stored["attempt"] and stored["step"] >= judged["step"]:
        out.update(why="records_newer", unjudged_steps=None if same else stored["step"] - judged["step"])
    else:
        out["why"] = "earlier_attempt"
    return out


def _freshness_rows(view: Mapping[str, Any], unreadable: Any, disagree: bool, keep: list[int]) -> list[dict[str, Any]]:
    """Each rank of `keep` that the view holds, with its freshness (`_rank_freshness`, from its look's state and its
    judged and stored places), its look's state and reason and its order of attempts: the start of a row of the
    report's `progress.ranks`, and the row the MCP server's tools give (`mcp_render._freshness`)."""
    entries = {e["rank"]: e for e in view["ranks"]}
    rows = []
    for n in keep:
        entry = entries.get(n)
        if entry is None:
            continue
        d = entry["detection"]
        judged = ({"attempt": d.get("report_attempt"), "step": d.get("report_last_step")}
                  if "report_attempt" in d else None)
        stored = ({"attempt": d.get("stored_attempt"), "step": d.get("stored_last_step")}
                  if "stored_attempt" in d else None)
        fresh = _rank_freshness(d["state"], judged, stored, order_unreadable=n in unreadable,
                                thresholds_match=(not disagree) if judged is not None else None)
        if _ev_status._changed_parts(d):
            fresh["unjudged_steps"] = None
        rows.append({"rank": n, **fresh, "report_state": d["state"], "report_reason": d.get("reason"),
                     **({"attempt_order": d["attempt_order"]} if d.get("attempt_order") else {})})
    return rows


def _run_freshness(ranks: list[Mapping[str, Any]], status: Mapping[str, Any] | None) -> dict[str, Any]:
    """The run's freshness from its ranks' rows (`_freshness_rows`): current only when there is a rank and every rank
    is current; otherwise the first of thresholds_changed, earlier_attempt, records_newer and nothing_judged that a
    rank reads. With one rank, the steps it was judged and stored through and its unjudged steps."""
    stale = [r["rank"] for r in ranks if not r["current"]]
    run_why = None if ranks and not stale else next(
        (w for w in ("thresholds_changed", "earlier_attempt", "records_newer", "nothing_judged")
         if any(r["why"] == w for r in ranks)), "nothing_judged")
    written = _ev_status.status_time_ms((status or {}).get("written_at_ms"))
    freshness = {"stated": True, "current": run_why is None, "why": run_why,
                 "status_written_at_utc": _utc(written / 1000) if written is not None else None,
                 "unjudged_steps": None if run_why else 0, "judged_to_step": None, "records_to_step": None}
    if len(ranks) == 1:
        freshness.update(judged_to_step=(ranks[0]["judged_place"] or {}).get("step"),
                         records_to_step=(ranks[0]["stored_place"] or {}).get("step"),
                         unjudged_steps=ranks[0]["unjudged_steps"])
    return freshness


def _utc(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def _store_stamps(run: Path) -> dict[str, Any]:
    """Every file the reading reads, by its place inside the run folder, with its stamp; and each `rank=<N>` folder."""
    found: dict[str, Any] = {name: _ev_report._stamp(run / name) for name in ("run.json", "watchdog.json")}
    for number, folder in sorted(_ev_all_ranks._discover_rank_folders(run).items()):
        found[folder.name] = "folder"
        for name in ("incidents.json", _ev_records.ATTEMPT_ORDER_FILE):
            found[f"{folder.name}/{name}"] = _ev_report._stamp(folder / name)
        for part in _ev_records._parquet_parts(folder, number, scalars=True):
            found[part.relative_to(run).as_posix()] = _ev_report._stamp(part)
    return found


def _stored_text(folder: Path, revision: Any) -> dict[str, Any] | None:
    """The rank's stored report as its text gives it, when that text is the one the reader read (`revision`)."""
    try:
        text = (folder / "incidents.json").read_text(encoding="utf-8")
        mtime = os.stat(folder / "incidents.json").st_mtime
    except (OSError, UnicodeDecodeError):
        return None
    if revision is None or hashlib.sha256(text.encode("utf-8")).hexdigest() != revision:
        return None
    try:
        report = json.loads(text)
    except ValueError:
        return None
    return {"report": report, "written_at_utc": _utc(mtime)} if isinstance(report, dict) else None


def _store_rules(folders: Mapping[int, Path], looks: Mapping[int, Mapping[str, Any]],
                 status=None, *, memory=None) -> dict[str, Any]:
    """The report's two rules on one look at every rank of a store's run folder: when the current ranks' reports were
    judged under different thresholds, every current rank is `other_thresholds`, with the thresholds of each group;
    otherwise a current rank whose `attempts.json` is there but cannot be read is `earlier_attempt`, with why. Gives
    the looks with the rules applied (`adjusted`), those ranks (`unreadable`) and whether the thresholds disagree
    (`disagree`). The status determines which reports still apply to the run and its comparison.
    A rejected judgment cannot supply a later wait for a replacement."""
    unreadable = _unreadable_orders(folders, looks)
    current = {n: look for n, look in looks.items() if look["state"] == "current"}
    groups = _ev_thresholds._thresholds_by_rank({n: _ev_thresholds.applied_thresholds(look["report"])
                                                 for n, look in current.items()})
    disagree = len(groups) > 1
    adjusted = {}
    for n, look in looks.items():
        if look["state"] == "current" and disagree:
            look = {**look, "state": "other_thresholds", "reason": "the ranks' stored reports were judged under"
                    " different thresholds: " + "; ".join(
                        f"ranks {g['rank_ranges']}: " + ", ".join(f"{k} {v!r}" for k, v in g["thresholds"].items())
                        for g in groups)}
        if n in unreadable:
            if look["state"] in (*_NOT_JUDGED, "other_thresholds"):
                look = {**look, "reason": f"{look['reason']}, and {_ORDER_UNREADABLE}"}
            elif look["state"] == "current":
                look = {**look, "state": _ev_status.EARLIER_ATTEMPT, "reason": _ORDER_UNREADABLE}
        adjusted[n] = look
    current = _ev_all_ranks._earlier_attempt_looks(adjusted, status)
    if memory is not None:
        for n, look in current.items():
            if look["state"] in (_ev_status.EARLIER_ATTEMPT, "other_thresholds") and (
                    n in memory and memory[n].last_current_look is looks[n]):
                memory[n].reset()
    return {"adjusted": adjusted, "unreadable": unreadable, "disagree": disagree, "current": current,
            "comparison": _ev_all_ranks._comparison_for_looks(status, current)}


def _unreadable_orders(folders: Mapping[int, Path], looks: Mapping[int, Mapping[str, Any]]) -> set[int]:
    """An observed order read failure, including a malformed file that has since been replaced."""
    return {n for n, look in looks.items() if n in folders and look.get("order_unreadable")}


def _as_the_report_says(view: dict[str, Any], folders: Mapping[int, Path], looks: Mapping[int, Mapping[str, Any]],
                        status: Mapping[str, Any] | None, ruled: Mapping[str, Any] | None = None) -> None:
    """The all-ranks view of a store's run folder made to say its run state and freshness as the report says them,
    from the report's rows of the view's ranks (`_freshness_rows`): its `no_steps` replaced where a stored report
    judged steps that are not current (`_behind_not_unjudged`), and its freshness block, where that says no rank was
    judged (`nothing_judged`), given the run's `why` (`_run_freshness`) and the lowest step a stored judgment
    reaches when every rank has one. A block the watcher made from what it remembers of a rank's last current
    report is kept as it is. Every reader of a store's view gets it from
    here (`evidence_all_ranks._all_ranks_whole`): the report, `all_ranks_evidence`, the watcher, the evidence it
    writes and the MCP server's tools. `looks` have the report's two rules applied; `ruled` is `_store_rules`'s, which
    the watcher does not keep: without it the ranks whose order could not be read are found again from `looks` and
    `folders`. A look under other thresholds, the other ranks' or the reader's own, reads `thresholds_changed`."""
    disagree = bool(ruled and ruled["disagree"]) or any(look.get("state") == "other_thresholds"
                                                         for look in looks.values())
    ranks = _freshness_rows(view, ruled["unreadable"] if ruled else _unreadable_orders(folders, looks), disagree,
                            sorted(e["rank"] for e in view["ranks"]))
    view["run_state"] = _behind_not_unjudged(view.get("run_state"), ranks)
    block, fresh = view.get("freshness"), _run_freshness(ranks, status)
    if isinstance(block, Mapping) and block.get("why") == "nothing_judged" and fresh["current"] is False:
        judged = [(r["judged_place"] or {}).get("step") for r in ranks]
        lowest = min(judged) if judged and all(type(s) is int for s in judged) else None
        view["freshness"] = {**block, "judged_to_step": lowest, "why": fresh["why"]}


def _store_look(run: Path, rank: int | None = None, *, watchdog: str | Path | None = None,
                thresholds: Mapping[str, Any] | None = None,
                other: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One look at a run folder of a store with the report's two rules applied (`_store_rules`): the run's status,
    each rank's folder and look (`looks`, as read; `adjusted`, with the rules), the ranks whose `attempts.json` is
    there but cannot be read (`unreadable`), whether the current ranks' reports were judged under different
    thresholds (`disagree`), and the all-ranks view built from the adjusted looks. With `rank` (one rank's folder) the
    view is built from that rank's folder alone; the status is still read whole and the rule of thresholds still
    compares every current rank of the run. `watchdog` names another status file, `thresholds` are a reader's own
    (`all_ranks_evidence`), and `other` holds the TrainCheck and flight-recorder sources of the view. No part and no
    stored text is read, and nothing is judged: this is the reading of the report's default path, of
    `all_ranks_evidence` and of the MCP server's tools alike (`mcp_source.all_ranks_look`)."""
    status = _ev_status.read_status_once(_ev_all_ranks._all_ranks_status_file(run, watchdog))
    folders, looks, _ = _ev_all_ranks._look_at_ranks(run, status, {}, dict(thresholds or {}),
                                                     _ev_status.REPORT_GRACE_SECONDS)
    ruled = _store_rules(folders, looks, status)
    adjusted, current = ruled["adjusted"], ruled["current"]
    if rank is not None:
        folders = {n: folder for n, folder in folders.items() if n == rank}
        adjusted = {n: look for n, look in adjusted.items() if n == rank}
        current = {n: current[n] for n in adjusted}
    other = dict(other) if other else {"traincheck": None, "flight_recorder": None, "flight_recorder_prefix": None}
    view = _ev_all_ranks._all_ranks_whole(run, folders, current, status, _ev_status._status_age(status), other,
                                          ruled=ruled)
    return {"view": view, "status": status, "comparison": ruled["comparison"], "current": current,
            "looks": looks, "adjusted": adjusted, "unreadable": ruled["unreadable"],
            "disagree": ruled["disagree"], "folders": folders}


def _selected_folders(folder):
    """Establish membership before a selected or peer reading can update the watcher."""
    number = _ev_records.rank_number(folder.name)
    for _ in range(2):
        folders = _ev_all_ranks._discover_rank_folders(folder.parent)
        if folders.get(number) == folder:
            return folders
    raise _ev_records._SelectionChanged(f"{folder}: the selected rank could not be listed")


def _selected_rules(folder, folders, status, *, memory=None, grace=0, selected=None):
    folders, looks, _ = _ev_all_ranks._look_at_ranks(
        folder.parent, status, memory if memory is not None else {}, {}, grace, folders=folders,
        selected=(folder, selected) if selected is not None else None)
    return _store_rules(folders, looks, status, memory=memory)


def _judgment_records(source, rank, status, attempt_order=None, *, score_gaps=None):
    """A direct judgment uses one listing of each report and its order for rows, guidance and comparison."""
    folder = _ev_records._rank_folder(source, rank)
    if folder is None:
        return _ev_records._ordered_records(source, rank, scalars=True, score_gaps=score_gaps), status, None
    folder = _ev_records._store_directory(folder)
    number = _ev_records.rank_number(folder.name)
    for attempt in range(2):
        rules = _selected_rules(folder, _selected_folders(folder), status)
        if number in rules["unreadable"] and not (attempt_order or {}).get((folder.parent.name, number)):
            raise _ev_report._Refused(f"cannot recompute rank {number}: {_ORDER_UNREADABLE}")
        look = rules["current"][number]
        try:
            records = _ev_records._ordered_records(source, rank, look["selection"], scalars=True, score_gaps=score_gaps)
            return records, rules["comparison"], look
        except _ev_records._SelectionChanged as error:
            if attempt:
                raise _ev_report._Refused(str(error)) from None


def _one_reading(run: Path, recompute: bool, rank: int | None = None) -> dict[str, Any]:
    """One reading of the store: the look of `_store_look` (the view built from the looks with the report's two
    rules applied), each rank's stored text, and with `recompute` each rank judged from its parts. With `rank` (one
    rank's folder) the texts and the judging are of that rank alone."""
    look = _store_look(run, rank)
    looks, folders = look["looks"], look["folders"]
    texts = {n: _stored_text(folders[n], looks[n].get("revision")) for n in looks if n in folders}
    reading = {"view": look["view"], "status": look["status"], "looks": look["adjusted"], "texts": texts,
               "unreadable": look["unreadable"], "disagree": look["disagree"], "folders": folders}
    if recompute:
        if failed := sorted(set(folders) & look["unreadable"]):
            raise _ev_report._Refused(f"cannot recompute rank {failed[0]}: {_ORDER_UNREADABLE}")
        reading["comparison"] = look["comparison"]
        reading["recomputed"] = {n: _recompute_rank(n, folders[n], looks[n]) for n in sorted(folders)}
    return reading


def _recompute_rank(rank: int, folder: Path, look) -> dict[str, Any]:
    """One rank's parts judged here, as the report of a records file judges a rank's records: every attempt's rows,
    rolled back or not, in the rank's stored order of attempts (`load_records` with `all_attempts`, which reads the
    parts in the order the judge reads them), so that each incident is named in the attempt the judge named it in."""
    from . import evidence_report_runs as _ev_report_runs

    gaps = []
    every = _ev_records._ordered_records(folder, rank, look["selection"], scalars=True, score_gaps=gaps)
    training, _ = _ev_records.set_apart_scalars(every)
    evidence, judge = _ev_report._judged(every, rank=rank, path=None, end=None, run_manifest=folder, score_gap=bool(gaps))
    return {"evidence": evidence, "parts": _ev_report_runs._rank_parts(rank, every, training, judge, 0),
            "records": training}


def _changed(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    return sorted(name for name in {*before, *after} if before.get(name) != after.get(name))


def _incident_key(incident: Mapping[str, Any]) -> dict[str, Any]:
    return {"kind": incident.get("kind"), "step": incident.get("step"), "attempt": incident.get("attempt")}


def _compared(rank: int, stored: Mapping[str, Any] | None, found: Mapping[str, Any],
              order: Any = None) -> dict[str, Any]:
    """The stored report of `rank` against its recomputation, through the stored report's place (its attempt and last
    step): every incident of either that is of an earlier attempt than that one, in the rank's stored order of attempts
    (`order`, by number without it), whatever its step, or of that attempt at or before that step. Incidents are
    matched by kind, step and attempt; one that names no attempt is matched by kind and step with one that does, and
    is within the place when its step is. No incident is counted twice."""
    report = (stored or {}).get("report") or {}
    attempt, last = report.get("attempt"), report.get("last_step")
    through = {"attempt": attempt, "step": last}
    if _ev_records._whole_attempt(attempt) is None or _ev_records._whole_attempt(last) is None:
        return {"rank": rank, "compared_through": None, "same": [], "only_stored": [], "only_recomputed": [],
                "thresholds_match": None}
    at = _ev_records._attempt_place(order, attempt)

    def within(key: Mapping[str, Any]) -> bool:
        if not isinstance(key["step"], int) or isinstance(key["step"], bool):
            return False
        if key["attempt"] is None or key["attempt"] == attempt:
            return key["step"] <= last
        return _ev_records._whole_attempt(key["attempt"]) is not None and _ev_records._attempt_place(
            order, key["attempt"]) < at

    def common(items: Any) -> list[dict[str, Any]]:
        return [k for k in (_incident_key(i) for i in items or () if isinstance(i, Mapping)) if within(k)]

    from . import judge as _judge

    old, new = common(report.get("incidents")), common(found["evidence"].get("incidents"))
    same, only_stored, left = [], [], list(new)
    for key in old:
        match = next((k for k in left if k == key), None) or next(
            (k for k in left if (k["kind"], k["step"]) == (key["kind"], key["step"])
             and None in (k["attempt"], key["attempt"])), None)
        if match is None:
            only_stored.append(key)
        else:
            left.remove(match)
            same.append(key if key["attempt"] is not None else match)
    applied = _ev_thresholds._read_thresholds(report)[0]
    # The thresholds as a judge lists them in the report it would make of the same evidence.
    used = _ev_thresholds._read_thresholds(_judge.report_from_evidence(found["evidence"], attempt=0, last_step=None,
                                                                       steps=0))[0]
    return {"rank": rank, "compared_through": through, "same": same, "only_stored": only_stored,
            "only_recomputed": left,
            "thresholds_match": all(_ev_thresholds._same_threshold(applied[name], used[name])
                                    for name in _ev_thresholds.THRESHOLD_NAMES)}


def _store_document(path: Path, *, generated_at_utc: str, recompute: bool = False,
                    said: str | None = None, observed=None) -> tuple[dict[str, Any], list[str]]:
    """The sealed report of the run whose store folder is `path` (a run folder, or one rank's folder: that rank's
    folder, with the run's status whole and the thresholds of the run's current ranks),
    and the places of what changed during the second reading too. `_Refused`, naming `said` (the path as the user
    typed it), for a store's root, a folder that is not a run folder of a store, and `recompute` without pyarrow."""
    path = Path(path)
    said = str(path) if said is None else said
    target = _store_target(path, said)
    if target is None:
        if _store_root(path, said):
            raise _ev_report._Refused(f"{said} is a server's store root; give one run's folder, "
                                      f"{os.path.join(said, 'runs', '<run_id>')}, or a rank's folder in it")
        raise _ev_report._Refused(f"{said} holds no rank=<n> folder and no watchdog.json: it is not a run folder in a"
                                  " tensorquill-server store (runs/<run_id>), or nothing has been stored for the run yet.")
    run, rank = target
    if recompute:
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            raise _ev_report._Refused(_NO_PYARROW) from None
    changed: list[str] = []
    for attempt in range(2):
        before = _store_stamps(run)
        try:
            reading = _one_reading(run, recompute, rank)
        except _ev_records._SelectionChanged as error:
            if attempt:
                raise _ev_report._Refused(str(error)) from None
            continue
        changed = _changed(before, _store_stamps(run))
        if not changed:
            break
    if observed is not None:
        observed.update(before)
    return _document(run, rank, reading, generated_at_utc, changed, recompute), changed


def _setup_order(look, attempts=()):
    """Unlisted or reversed attempts contradict the store. A numeric fallback cannot verify order."""
    from .evidence_provenance import _SETUP_CONFLICT, _stored_subsequence

    if look.get("setup_unlisted"):
        return _SETUP_CONFLICT
    order = look.get("stored_order") if look.get("attempt_order") == "first_seen" else None
    if order is not None and attempts:
        observed = (a["attempt"] for a in attempts if a["rank"] == 0)
        if not _stored_subsequence(observed, order):
            return _SETUP_CONFLICT
    return order


def _document(run: Path, rank: int | None, reading: Mapping[str, Any], generated_at_utc: str, changed: list[str],
              recompute: bool) -> dict[str, Any]:
    """The report of one reading, sealed once by `evidence_report._summary`, which is given what the store says beside
    the all-ranks view (`store`)."""
    view, texts = reading["view"], reading["texts"]
    manifest = _manifest.find_manifest(run)
    entries = {e["rank"]: e for e in view["ranks"]}
    keep = sorted(entries) if rank is None else [rank]
    ranks = _freshness_rows(view, reading["unreadable"], reading["disagree"], keep)
    for item in ranks:
        n, fresh = item["rank"], item
        d = entries[n]["detection"]
        judged = {"attempt": d.get("report_attempt"), "step": d.get("report_last_step")} if "report_attempt" in d else None
        text = texts.get(n)
        report = (text or {}).get("report") or {}
        revision = report.get("judge_revision")
        item.update({"judge_revision": revision if _ev_records._whole_attempt(revision) is not None else None,
                     "report_written_at_utc": (text or {}).get("written_at_utc")})
        if not fresh["current"] and fresh["judged_place"] is not None:
            item["last_known"] = {"attempt": judged["attempt"], "through_step": judged["step"],
                                  "report_written_at_utc": (text or {}).get("written_at_utc"),
                                  "incidents": [{"kind": i.get("kind"), "step": i.get("step"),
                                                 "attempt": i.get("attempt"), "class": i.get("class")}
                                                for i in report.get("incidents") or () if isinstance(i, Mapping)]}
    stale = [r["rank"] for r in ranks if not r["current"]]
    scope: dict[str, Any] = {"ranks_stale_or_unjudged": stale}
    if rank is not None:
        said = [view.get("world_size"), (view.get("watchdog") or {}).get("world_size"),
                manifest.get("world_size") if isinstance(manifest, Mapping) else None, view.get("rank_count")]
        world = next((n for n in map(_ev_report._whole, said) if n is not None), None)
        scope.update(rank=rank, single_rank_disclaimer=(
            f"This report covers rank {rank} alone; the run has "
            + (f"{world} ranks" if world is not None else "a number of ranks the store does not state")
            + ", and no other rank's evidence is in it."),
            rank_states=[{"rank": e["rank"], "state": e["detection"].get("state"), "reason": e["detection"].get("reason")}
                         for e in view["ranks"] if e["rank"] == rank])
    if recompute:
        from . import compare as _compare

        found = reading["recomputed"]
        evidence = _ev_all_ranks._combine_rank_evidence(
            {n: {**found[n]["evidence"], "last_step": _compare._last_step(found[n]["records"])} for n in keep
             if n in found}, status=reading["status"], status_expected=True, comparison=reading["comparison"])
        evidence.update(run_id=view.get("run_id"), run=view.get("run"))
        folder_read = _recomputed_folder(keep, found, view)
        for item in ranks:
            item.update(_rank_freshness("current", folder_read["places"].get(item["rank"]),
                                        folder_read["places"].get(item["rank"]), order_unreadable=False,
                                        thresholds_match=True))
            item.pop("last_known", None)
        setup_order = _setup_order(reading["looks"].get(0, {}), folder_read["attempts"]) if 0 in keep else ()
        store = {"source_kind": _ev_report._RECOMPUTED_SOURCE, "progress": {"ranks": ranks}, "scope": scope,
                 "checks": [], "limitations": [], "unsaid": [], "judged_in": "here from the ranks' parts in the store",
                 "provenance": {"records": [r for n in keep if n in found for r in found[n]["records"]],
                                "source_kind": "store", "setup_order": setup_order, "setup_run_id": run.name,
                                "ranks": sorted(n for n in keep if n in found)},
                 "recompute": [_compared(n, texts.get(n), found[n], reading["looks"].get(n, {}).get("stored_order"))
                               for n in keep if n in found]}
        return _ev_report._summary(evidence, generated_at_utc=generated_at_utc, manifest=manifest,
                                   changed_sources=tuple(changed), concurrent_modification_detected=bool(changed),
                                   records_folder=folder_read, store=store)
    evidence = dict(view)
    evidence["incident_groups"] = [g for g in view.get("incident_groups") or () if rank is None or rank in g.get("ranks", ())]
    evidence = _ev_common._with_judged_attempts(evidence, {n: look.get("found_by") for n, look in reading["looks"].items()})
    evidence.pop("freshness", None)
    scope["ranks_missing"] = [r["rank"] for r in ranks if r["report_state"] == "nothing_stored"]
    freshness = _run_freshness(ranks, reading["status"])
    nowhere = {"attempt": None, "step": None}
    progress = {"freshness": freshness, "ranks": ranks, "stored_place": dict(nowhere), "judged_place": dict(nowhere),
                "compute_at_risk": {"available": False, "label": "at risk", "reason": (
                    "not available from stored server reports alone (pass --recompute, which judges the store's"
                    " parts here)")}}
    if len(ranks) == 1:
        progress["stored_place"] = dict(ranks[0]["stored_place"] or nowhere)
        progress["judged_place"] = dict(ranks[0]["judged_place"] or nowhere)
    attempts = _attempts_of(reading, keep)
    setup_order = _setup_order(reading["looks"].get(0, {}), attempts) if 0 in keep else ()
    store = {"source_kind": _ev_report._STORE_SOURCE, "progress": progress, "scope": scope,
             "memory_by_rank": {n: look.get("report") for n, look in reading["looks"].items()},
             "attempts": attempts, "checks": _next_checks(ranks), "limitations": _limitations(),
             "unsaid": _unjudged(ranks), "judged_in": "in the server's stored reports of the current ranks",
             "provenance": {"records": (), "source_kind": "store", "ranks": keep, "parts_closed": True,
                            "setup_order": setup_order, "setup_run_id": run.name}}
    return _ev_report._summary(evidence, generated_at_utc=generated_at_utc, manifest=manifest,
                               changed_sources=tuple(changed), concurrent_modification_detected=bool(changed),
                               store=store)


def _behind_not_unjudged(state: Any, ranks: list[Mapping[str, Any]]) -> Any:
    """The view's run state with its `no_steps` ("no step has been judged yet") replaced when a stored report judged
    steps that are not current: the reason `report_not_current` then says, rank by rank, why the rank's judgment is
    not current, the place the stored judgment reaches and the place the stored records reach. Only a rank whose
    records were stored past its judged step in the same attempt (`records_newer`) is said to be behind the records;
    every other rank is said to be not current with its freshness `why`, and with "its order of attempts could not be
    read" when that is so. Its state stays `unknown`."""
    behind = [r for r in ranks if not r["current"] and r["judged_place"] is not None
              and _ev_records._whole_attempt(r["judged_place"].get("step")) is not None]
    if not isinstance(state, Mapping) or not behind or not any(
            isinstance(x, Mapping) and x.get("code") == "no_steps" for x in state.get("reasons") or ()):
        return state

    def place(where: Mapping[str, Any] | None) -> str:
        return "nothing" if not where else f"attempt {where.get('attempt')}, step {where.get('step')}"

    def why(rank: Mapping[str, Any]) -> str:
        if rank["why"] == "records_newer":
            return "the stored judgment is behind the records"
        return (f"the stored judgment is not current ({rank['why']}"
                + ("; its order of attempts could not be read" if rank.get("order_unreadable") else "") + ")")

    said = "; ".join(f"{why(r)}: rank {r['rank']}'s stored report reaches {place(r['judged_place'])}, its stored "
                     f"records {place(r['stored_place'])}" for r in behind)
    reasons = [_ev_status._reason("unknown", "report_not_current", said)
               if isinstance(x, Mapping) and x.get("code") == "no_steps" else x for x in state.get("reasons") or ()]
    return {**state, "reasons": reasons}


def _attempts_of(reading: Mapping[str, Any], keep: list[int]) -> list[dict[str, Any]]:
    """Each rank's attempts in their stored order, with the steps the names of their parts give: no row is read, so
    no attempt is given a status."""
    out = []
    for n, folder in sorted(reading["folders"].items()):
        if n not in keep:
            continue
        order = reading["looks"].get(n, {}).get("stored_order")
        spans: dict[int, list[int]] = {}
        for part in _ev_records._parquet_parts(folder, n):
            found = _ev_records._PART_NAME.search(part.name)
            number = _ev_records._attempt_number(part.parent.name.partition("=")[2])
            if found and number is not None:
                low, high = int(found.group(1)), int(found.group(2))
                span = spans.setdefault(number, [low, high])
                span[0], span[1] = min(span[0], low), max(span[1], high)
        for number in sorted(spans, key=lambda a: _ev_records._attempt_place(order, a)):
            out.append({"rank": n, "attempt": number, "first_step": spans[number][0], "last_step": spans[number][1]})
    return out


def _unjudged(ranks: list[Mapping[str, Any]]) -> list[str]:
    """What the incidents' note says of each rank that is not current."""
    said = []
    for r in ranks:
        if r["current"] or r["report_state"] == "nothing_stored":
            continue
        stored, judged = r["stored_place"] or {}, r["judged_place"]
        said.append(f"rank {r['rank']} is not current ({r['why']}): stored through attempt {stored.get('attempt')},"
                    f" step {stored.get('step')}, judged "
                    + (f"through attempt {judged['attempt']}, step {judged['step']}" if judged else "nowhere")
                    + "; what it stored past its judged place is unjudged")
    return said


def _next_checks(ranks: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One recovery check for each rank that is not current, put before the report's other checks."""
    return [{"group": "coverage_recovery", "reason": r["why"], "incident": None,
             "action": f"Judge rank {r['rank']}'s stored steps: start the judge on this store again (python -m"
                       " tensorquill serve), or report with --recompute, which judges its parts here"}
            for r in ranks if not r["current"] and r["report_state"] != "nothing_stored"]


def _limitations() -> list[dict[str, Any]]:
    said = {
        "evaluations": "Logged evaluations are scalar-only records in the store's parts, which this reading does not"
                       " open; pass --recompute to read them.",
        "attempts.superseded_rows": "The attempts are laid out from their parts' names; the rows an attempt wrote"
                                    " past a later one's start are in the parts.",
        "attempts.resume": "Where an attempt resumed from is in its rows, in the parts.",
        "last_probe": "The newest probe is in the rows, in the parts.",
        "compute_at_risk": "A stored report leaves out compute at risk.",
    }
    return [{"section": "store", "field": field, "reason": _ev_report._NOT_STORED, "detail": detail}
            for field, detail in said.items()]


def _recomputed_folder(keep: list[int], found: Mapping[int, Any], view: Mapping[str, Any]) -> dict[str, Any]:
    """What `evidence_report._summary` reads beside the evidence for ranks judged here from their parts."""
    parts = {n: found[n]["parts"] for n in keep if n in found}
    places = {n: dict(p["place"]["stored_place"]) for n, p in parts.items()}
    steps = [p["step"] for p in places.values() if p["step"] is not None]
    every = bool(steps) and all(places.get(n, {}).get("step") is not None for n in keep)
    same = len({(p["attempt"], p["step"]) for p in places.values()}) == 1
    return {
        "rank_states": [{"rank": e["rank"], "state": e["detection"]["state"], "reason": e["detection"].get("reason")}
                        for e in view["ranks"] if e["rank"] in keep],
        "file_name_disagreements": [],
        "ranks_missing": [n for n in keep if n not in parts],
        "unread": [],
        "stop_details": {},
        "ranks": [p["place"] for p in parts.values()],
        "place": dict(next(iter(places.values()))) if places and same else {"attempt": None, "step": None},
        "place_limit": None if places and same else {"section": "progress", "field": "stored_place.attempt",
                                                     "reason": "ranks_apart", "detail": _ev_report._RANKS_APART},
        "freshness": {"stated": True, "current": every, "why": None if every else "nothing_judged",
                      "judged_to_step": max(steps, default=None), "records_to_step": max(steps, default=None),
                      "unjudged_steps": 0 if every else None},
        "memory_by_rank": parts,
        "attempts": [a for p in parts.values() for a in p["attempts"]],
        "rows": {k: v for p in parts.values() for k, v in p["rows"].items()},
        "evaluations": [e for p in parts.values() for e in p["evaluations"]],
        "places": places,
    }
