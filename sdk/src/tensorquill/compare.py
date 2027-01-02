"""Compare two or more runs: their setup, what was checked, and their incidents.

    python -m tensorquill compare A B [C ...] [--source FOLDER] [--project P] [-o compare.json]

    import tensorquill
    result = tensorquill.compare_runs("baseline", "after-the-fix", source="tensorquill-out")

Each run is given by its run ID or its name, looked up at `--source` (a folder of local files
or a server's store, as `python -m tensorquill runs` lists it; default `tensorquill-out`), or
as a path: a `.jsonl` capture, a run folder of a store, or one rank's `evidence.json`. An
exact run ID wins; a name that fits several runs is refused with their IDs.

The result has four parts, in this order, and the printed summary keeps the order:

1. `setup`: project, group, role, world size, hardware, versions, readers, capture options,
   observed datasets, declared `config` keys, and each of the run's numerical settings
   that differs (`numerical_settings.<what was read>`, as `init` found them on rank 0, from the manifest; a run
   whose manifest is older than them is `numerical_settings_not_recorded`, never compared). A run
   started again is compared by its latest start, and `numerical_settings_starts_differ` names a
   run whose own starts differ in them. `init`'s `pinned_flush` switch differs as `pinned_flush`
   between runs that recorded it; a run whose manifest is older is `pinned_flush_not_recorded`.
   Within a run read from local files, `numerical_settings_ranks` sets each rank above 0's
   settings (its `<run_id>.rank<N>.settings.json`) against rank 0's. `provenance` holds each run's
   recorded facts, including the step histories when available. `not_comparable` tells why
   a comparison cannot use a field, such as a private path or an incomplete digest.
2. `checked`: the runs' `kind_checks` side by side. A kind checked in one run and not
   configured, unavailable or not yet with enough history in another is listed here, before
   any incident, so "no incident" in one run is never set against "not looked for" in another.
3. `incidents`: by kind and what the incident names (the layer and router, the parameters,
   the modules; for the run's own incidents, such as a stall or a stuck collective, how it
   stopped or which collective, with each run's ranks in `where`), with the runs that show it
   and each run's first step. For a run that does not show it, the entry says whether that
   run looked.
4. `divergence`: where two runs part (`where_runs_part`, which calls `divergence.first_divergence`).

Every rank of each run is compared unless `rank=` selects one. Rank-zero setup can include
starts recorded in any of the run's local files, including shared files. A run of
several ranks is compared as a whole, by the all-ranks view's rules: its incidents are every
judged rank's, grouped across ranks (an entry's `ranks` names the ranks that show it), and a
kind is `checked` for the run only when every judged rank checked it with enough history. A
run in a server's store is read through the all-ranks view (`all_ranks_evidence`: each rank's
`incidents.json` and the status). Current reports supply judgments directly. By default, setup
history and divergence read the recorded steps separately. A rank whose report is stale is
unknown in the all-ranks view. The command line judges its parts when they can be read.
When they cannot (no `pyarrow`, a torn part), the rank stays unknown with why
(`read_from.unknown_why`), for one rank read alone too: the comparison is still made, and
never counts that rank as clean. Local files are judged here by the Python detectors with the default thresholds,
each rank on its own, and put together by the same rules (`combine_rank_evidence`). A local
run's ranks are the ranks its records hold, its files are named for and its manifest's
`world_size` counts: one of them that no file holds a record of is unknown, with why, as a
store's rank its status expects that stored nothing. Ranks
that are not judged are named (`other_ranks_not_compared`, `read_from.unknown_ranks`), never
counted as clean. A run of one rank is read as before.

Part 4 compares rank r of one run with rank r of the other, for each rank, and gives the
earliest divergence with its rank. Runs whose ranks differ are not compared there
(`ranks_differ`); nothing is ever made across ranks. A rank whose step records cannot be read
is named (`ranks_not_read`) and the other ranks are still compared.

A run's `last_step` is where it stands after any resume: the highest step of the records the
detectors judge (`evidence.resolve_attempts`), not of every attempt. A rank whose records are
in several local files is read from all of them, the attempts resolved across them.

A run in a server's store whose server dropped rows (`dropped_rows` and `dropped_row_keys` on a
rank's entry of `watchdog.json`), for a null key or a `schema_version` it does not support, has
`dropped_rows` on its entry in `runs` (`runs.dropped_rows`: in all, by key and by rank; with
`rank`, that rank's alone) and a line under it in the summary. The count is an upper bound: a
batch sent again after a lost acknowledgement is counted again (L22, lane AA5, Nov 20, 2026).
Batches the server refused whole, because a key column was missing or of another type
(`refused_batches` and `refused_batch_keys`), are `refused_batches` beside it, in the same
shape counted in batches (`runs.refused_batches`), with a line of their own; the two are
never added together (lane AB5). Both are read from `watchdog.json` on every store path: from
the server's reports alone, and where a rank's parts are judged here. A run that dropped and
refused none, and every local run, has neither key, and its result is as before.
Rows the server received and did not store because their step was not above one it had kept
for their attempt (`rows_not_newer` and `late_steps_confirmed` on a rank's entry, L30,
WAVE_AE_CONTRACT.md, section 6) are `rows_not_newer` beside them (`runs.rows_not_newer`), with the
page's sentence as their note and line; never added to the rows dropped, and absent when the
status has neither key. A run named by an ID that is not found, which a file there holds among
the records of several runs, is refused with that file and its IDs (section 5).

`compare_runs` returns the result and writes nothing. The command line writes `compare.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from . import manifest as _manifest
from . import runs_find as _runs_find
from . import runs_not_stored as _runs_not_stored
from . import runs_ranks as _runs_ranks
from . import runs_rows as _runs_rows
from .jsontext import loads as _json_loads
from .identity import MalformedRecordError, is_scalar_record
from .evidence_records import _PartNotRead
from . import evidence_records as _ev_records
from .evidence_rank import judged_rank, rank_conflict
from . import evidence_kinds as _ev_kinds
from . import evidence_moe as _ev_moe
from . import evidence_provenance as _ev_provenance
from .sink import _rank_marker, is_records_path

COMPARE_VIEW = "compare"
COMPARE_VIEW_VERSION = 1
DEFAULT_OUTPUT = "compare.json"
SETUP_FIELDS = ("project", "group", "world_size", "sdk_version", "torch_version")
_WHERE_NAMES = 8


def _labels(count: int) -> list[str]:
    return [chr(ord("A") + i) if i < 26 else f"R{i + 1}" for i in range(count)]



def _is_step(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def not_read_just_now(name: str, error: BaseException) -> str:
    """A path-free refusal. The exception may repeat the raw file name or carry other private text."""
    import errno
    import os

    from . import evidence_report_runs as _report_runs

    said = _report_runs._said(type(error).__name__)
    if isinstance(error, OSError) and type(error.errno) is int and error.errno in errno.errorcode:
        said += f": {os.strerror(error.errno)}"
    return (f"not read: its file {_report_runs._said(name)} could not be read just now ({said[:300]}), so it is not"
            " current; the next look reads it again")


def _read_local(path: Path, scalars: bool = False, *, receipt=None) -> tuple[list[dict[str, Any]], int]:
    """Every record of a `.jsonl` file as `read_jsonl` reads it (with `scalars`, the scalar-only records too, in
    their place), and the number of incomplete lines left out. A whole last line with no newline is read
    whether or not another line was left out: a second read up to the last newline dropped it after one torn line,
    and a NaN on the last step then read as healthy."""
    return _ev_records._load_counted(path, None, scalars=scalars, receipt=receipt)


def _rank_of(record: Mapping[str, Any]) -> int:
    return int(record.get("rank", 0))


def _record_key(record: Mapping[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, default=str)


NO_RECORD = object()


def _rank_end(files: list[Mapping[str, Any]], newest: Any = NO_RECORD) -> tuple[str, Mapping[str, Any]]:
    """The file of a rank whose end is the rank's, and that end, when the rank's records lie in several files. `files`
    are the rank's files in reading order, each as a summary, so a reader that streams the files keeps few records for
    it: `path`; `new`, the attempts of its records not already read from an earlier file; `last`, for each attempt it
    holds a record of, its last record of that attempt (one record per attempt, so a reader that streams keeps no
    more); `end`, its `sink.read_end_marker`. A scalar-only record counts in `new` and `last` as any record: its
    session wrote the file. `newest` is the rank's newest record, the last record of the last attempt in the attempts'
    order across the files (`NO_RECORD` when the files hold none).

    A rank's end is told by the files that hold its newest attempt's newest record: the file it was read from and every
    other file whose last record of that attempt is that record (`_record_key`), a whole copy under another name,
    whatever its keys' order and whichever is read first. Among those files a stop notice of that attempt wins; else a
    raised end marker of that attempt; else a marker that cannot be read (`unreadable`) or that more records followed
    (`written_after_close`), the read-from file's before another's; else a clean end marker of that attempt; else the
    rank did not close (the end of the file the record was read from when that says it did not close, else
    `not_closed`). A marker or a notice in a file that does not hold that record tells nothing of the rank's end. Since
    the rule compares records whatever their keys' order and not which of two copies was taken as new, a reader that
    sets copies apart by their text and one that sets them apart by their records give the same end. Apart from that
    rule, a file of the rank with no new record, its name naming no rank, whose stop notice names a newer attempt than
    the newest record's is the stop of a later session that recorded nothing (`sink.stop_notice_names` places such a
    file): that notice is the rank's end. A file whose name names a rank (a second process's) is never among `files`: it
    is another writer, and the rank is held out as `rank_collision`. Every reader of a records folder takes a rank's end
    from here, so the files' names and order never change what is said."""
    found = newest is not NO_RECORD
    key = _record_key(newest) if found else None
    newest = newest.get("attempt") if found else None
    path = next((f["path"] for f in reversed(files) if found and newest in f["new"]), files[0]["path"])
    end = next(f["end"] for f in files if f["path"] == path)
    if found:
        holders = [f for f in files
                   if f["path"] == path or (newest in f["last"] and _record_key(f["last"][newest]) == key)]
        told = [f for f in holders if f["end"].get("attempt") in (None, newest)]
        told.sort(key=lambda f: f["path"] != path)
        chosen = (next((f for f in told if f["end"].get("state") == "capture_stopped"), None)
                  or next((f for f in told if f["end"].get("state") == "closed" and f["end"].get("outcome") == "raised"),
                          None)
                  or next((f for f in told if f["end"].get("state") in ("unreadable", "written_after_close")), None)
                  or next((f for f in told if f["end"].get("state") == "closed"), None))
        if chosen is not None:
            path, end = chosen["path"], chosen["end"]
        elif end.get("state") in ("closed", "capture_stopped"):
            end = {"state": "not_closed", "detail": "no file that holds the rank's newest record has an end marker or a "
                                                    f"stop notice of its attempt ({newest})"}
    for f in files:
        attempt = f["end"].get("attempt")
        if (not f["new"] and getattr(f["end"], "empty", False)
                and f["end"].get("state") == "capture_stopped" and _whole(attempt)
                and (not _whole(newest) or attempt > newest)):
            path, end, newest = f["path"], f["end"], attempt
    return path, end


def _rank_reading(path: Path, more: tuple[Path, ...], rank: int | None, every: list[dict[str, Any]], cut: Any,
                  ended: Mapping[str, Any], load: Callable[[Path], tuple[list[dict[str, Any]], Any]],
                  ends: Mapping[str, Mapping[str, Any]] | None = None, *, required=(),
                  ) -> tuple[list[dict[str, Any]], Any, Mapping[str, Any], dict[str, Any]]:
    """A rank's records and its end when they lie in `path` (`every`, `cut`, `ended` already read from it) and in its
    further files `more`, whose names name no rank (`more_files`), each read with `load`: the records of each further
    file not already read, in the attempts' order across the files (`_across_files`), the lines left out of them all,
    the end `_rank_end` gives from the rank's records (`rank` None: every record's), each further file's end marker
    taken from `ends` when it is there and read otherwise, and what is said of the reading: `order`, what
    `_across_files` says of the order, `new_in`, the further files that held a record not already read, and
    `end_file`, the file whose end is the rank's.

    `every` and `load` give every record, the scalar-only ones in their place, and so does the result: a scalar-only
    record says that its session wrote the file, so the file is not empty and its attempt is among the rank's
    attempts when the rank's end is chosen; it is never a training step, and the caller that judges sets it apart.
    Every reader of a records folder, of one rank or of every rank, reads a rank so, so the files' names and order
    never change which attempt is the active one or how the rank ended."""
    from .sink import read_end_marker

    seen = {_record_key(record) for record in every}
    per_file = [list(every)]
    lasts = [{r.get("attempt"): r for r in every if rank is None or int(r.get("rank", 0)) == rank}]
    for extra in more:
        found, extra_cut = load(extra)
        lasts.append({r.get("attempt"): r for r in found if rank is None or int(r.get("rank", 0)) == rank})
        per_file.append(_not_read_yet(found, seen))
        cut = cut + extra_cut
    for member, held in zip((path, *more), lasts):
        if member in required and not held:
            raise _runs_find.RunLookupError(not_read_just_now(member.name, OSError()))
    every, said = _across_files(per_file, [path.name, *(extra.name for extra in more)])
    files = dict(zip(map(str, [path, *more]), per_file))
    own = [r for r in every if rank is None or int(r.get("rank", 0)) == rank]
    marks = {p: ended if p == str(path) else ends[p] if ends and p in ends else read_end_marker(p) for p in files}
    if own:
        marks = {p: _rank_marker(mark, _ev_records.run_of(own[0]), _rank_of(own[0])) for p, mark in marks.items()}
    mine = [{r.get("attempt") for r in records if rank is None or int(r.get("rank", 0)) == rank}
            for records in per_file]
    end_file, end = _rank_end([{"path": p, "new": new, "last": last, "end": marks[p]}
                               for p, new, last in zip(files, mine, lasts)],
                              own[-1] if own else NO_RECORD)
    return every, cut, end, {"order": said, "new_in": [str(extra) for extra, found in zip(more, per_file[1:]) if found],
                             "end_file": end_file}


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _not_read_yet(found: list[dict[str, Any]], seen: set[str]) -> list[dict[str, Any]]:
    """Of the records of one of a rank's several files, those not already read, whole and
    identical, from another of its files; `seen` then holds this file's too. A copy of a file
    (`x.rank0.bak.jsonl`) is read once, not as a second attempt: twice gave `repeated_steps`.
    A step written twice within one file is kept, as one file is read (lane V4, CLI-13)."""
    new = [record for record in found if _record_key(record) not in seen]
    seen.update(_record_key(record) for record in found)
    return new


def _last_step(records: list[dict[str, Any]]) -> int | None:
    """The last step of one rank's records as the run stands: the highest step of the records
    `resolve_attempts` keeps, the same records the detectors judge. After a resume from an
    earlier checkpoint, the steps the later attempt rolled back are not the run's (lane V4, E2:
    the highest step of every attempt was taken, and a run that ended at 199 read as 299)."""
    from .evidence_records import resolve_attempts

    steps = [r["step"] for r in resolve_attempts([r for r in records if not is_scalar_record(r) and _is_step(r.get("step"))])]
    return max(steps) if steps else None


def _across_files(per_file: list[list[dict[str, Any]]], names: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A rank's records from several files, with its attempts put in contract 1's order across
    files (each file's own order first, then `ts`, then number; never path order: lane W3), and
    what `read_from` says of that order: `attempt_order`, and `reason` and `files` when the files
    disagree, or `by_number` when attempt numbers decided."""
    from .evidence_records import attempt_order_report, in_attempt_order

    report = attempt_order_report(per_file, names)
    ordered = in_attempt_order([r for records in per_file for r in records], {k: v["order"] for k, v in report.items()})
    said: dict[str, Any] = {}
    for info in report.values():
        said = {"attempt_order": info["attempt_order"],
                **({"attempt_order_reason": info["reason"], "attempt_order_files": names} if "reason" in info else {}),
                **({"attempts_by_number": info["by_number"]} if "by_number" in info else {})}
        if info["attempt_order"] == "numeric":
            break
    return ordered, said


def _world_size(manifest: Mapping[str, Any] | None) -> int:
    """The run manifest's `world_size`, or 0 when it does not say one that can be counted."""
    from .identity import MAX_EXPECTED_RANKS

    world = (manifest or {}).get("world_size")
    return world if isinstance(world, int) and not isinstance(world, bool) and 0 < world <= MAX_EXPECTED_RANKS else 0


def _world_over_cap(manifest: Mapping[str, Any] | None) -> int:
    """The run manifest's `world_size` when it is above the ranks a reader lists
    (`MAX_EXPECTED_RANKS`), else 0. Such a run is never judged as the ranks it has files of
    (XC6, lane Y3): the others are counted, not listed, and are unknown."""
    from .identity import MAX_EXPECTED_RANKS

    world = (manifest or {}).get("world_size")
    return world if isinstance(world, int) and not isinstance(world, bool) and world > MAX_EXPECTED_RANKS else 0


def _local_sources(run, files, held_out, *, receipt=None, setup=None):
    """Read each member once. A missing file withholds all ranks known to depend on it."""
    from . import sink as _sink

    members = _runs_ranks._participating_files(files, run.get("more_files"))
    claimed = {rank for ranks in run["source_ranks"].values() for rank in ranks}
    reassigned = {p for paths in run.get("reassigned", {}).values() for p in paths}
    added = {}
    sources = {}
    for path, ranks in members.items():
        end = _sink.read_end_marker(path) if receipt is None else _sink._read_end_marker(path, receipt)
        try:
            rows, cut = _read_local(path, scalars=True, **({"receipt": receipt} if receipt is not None else {}))
        except OSError as error:
            if setup is not None:
                setup.observe(path, ())
            missing = ranks
            why = not_read_just_now(path.name, error)
        else:
            if setup is not None:
                setup.observe(path, rows)
            if path in reassigned:
                actual = {_rank_of(r) for r in rows if _ev_records.run_of(r) == run["run_id"]}
                if actual - run["source_ranks"].get(path, set()):
                    added[path] = actual
            # Keep unassigned peers visible, but do not import another owner's rows into a known rank.
            if not run.get("direct_file"):
                rows = [r for r in rows if _rank_of(r) in ranks or _rank_of(r) not in claimed]
            sources[path] = (rows, cut, end)
            expected = ranks & run["source_ranks"].get(path, set())
            missing = expected - {_rank_of(r) for r in rows}
            if not missing:
                continue
            why = not_read_just_now(path.name, OSError())
        if held_out is None:
            raise _runs_find.RunLookupError(why)
        for rank in missing:
            held_out.setdefault(rank, ("not_read", why))
    if added:
        from . import evidence_report_runs as _report_runs

        roles = _runs_ranks._expanded_roles(run, added)
        for rank in roles.get("other_writers", {}):
            reason = _report_runs.collision_refused(roles, rank)
            if held_out is not None:
                held_out.setdefault(rank, ("rank_collision", reason))
            elif rank in files:
                raise _runs_find.RunLookupError(reason)
    return sources


def _comparison_rows(rows, training):
    """The training owner supplies the scores. Divergence checks the whole scalar series separately."""
    if not training:
        return []
    owner = _ev_records.run_of(training[0])
    return [r for r in rows if not is_scalar_record(r) or
            (_ev_records._score_input(r) and _ev_records.run_of(r) == owner)]


def _open_local(run: dict[str, Any], rank: int | None, *, rows_read=None, setup=None) -> dict[str, Any]:
    from . import evidence_rank as _ev_rank
    from .evidence_status import capture_stopped_in

    files: Mapping[int, Path] = run.get("files") or {}
    key = rank if rank in files else min(files, default=rank)
    others = {n: paths for n, paths in (run.get("other_writers") or {}).items() if rank is None or n in (rank, key)}
    if others:
        number = min(others)
        if (run.get("misnamed") or {}).get(number):
            from . import evidence_report_runs as _report_runs

            raise _runs_find.RunLookupError(_report_runs.collision_refused(run, number))
        names = [p.name for p in ([files[number]] if number in files else []) + list(others[number])]
        raise _runs_find.RunLookupError(
            f"run {run['run_id']}: rank {number} was written by two processes at once, each in a file of its own "
            f"({', '.join(names)}), so its records are not one rank's and are not compared. Give each process its "
            "own rank (start it under torchrun or srun, or set RANK and WORLD_SIZE) or its own run_id="
        )
    if not files:
        raise _runs_find.RunLookupError(f"run {run['run_id']} has a manifest and no records yet: nothing to compare")
    path = files[key]
    held_out = {}
    sources = _local_sources(run, files if rank is None else {key: path}, held_out if rank is None else None,
                             setup=setup)
    for state, reason in held_out.values():
        if state == "rank_collision":
            raise _runs_find.RunLookupError(reason)
    every = [r for rows, _, _ in sources.values() for r in rows]
    held = sorted({_rank_of(r) for r in every if not is_scalar_record(r)})
    ranks = sorted(set(files) | set(run.get("expected", {})) | {_rank_of(r) for r in every})
    if run.get("direct_file"):
        from .sink import records_stem

        # A file carries no selection. Only the requested rank's training can identify its owner.
        training = [r for r in every if not is_scalar_record(r)
                    and (rank is None or len(ranks) == 1 or _rank_of(r) == rank)]
        if training:
            _ev_records.check_one_run(training)
            owner = _ev_records.run_of(training[0])
            if not owner or owner != run.get("record_id", run["run_id"]):
                run["run_id"] = owner or records_stem(path)
                run["record_id"] = owner
                run["manifest"] = _manifest.find_manifest(path, owner) if owner else None
    if rank is None and (held_out or len(ranks) > 1 or _world_over_cap(run.get("manifest"))
                         or any(n not in ranks for n in range(_world_size(run.get("manifest"))))):
        return _open_local_all_ranks(run, files, sources, held_out=held_out, rows_read=rows_read)
    written, unfinished, ended = sources[path]
    extra = tuple(p for p in sources if p != path)
    if not held:
        raise _runs_find.RunLookupError(f"run {run['run_id']} has no whole record in {path} yet: nothing to compare")
    picked = rank if rank in held else held[0] if rank is None or len(ranks) == 1 else None
    if picked is None:
        raise _runs_find.RunLookupError(f"run {run['run_id']} has no rank {rank} here: it has rank{'s' if len(ranks) != 1 else ''} "
                                   f"{', '.join(map(str, ranks))}")
    own = [r for r in every if _rank_of(r) == picked]
    # Given a file directly, divergence reports mixed scalar series separately from training.
    checked = [r for r in own if not is_scalar_record(r)] if run.get("direct_file") else own
    origin = path if any(_rank_of(r) == picked for r in written) else next(
        p for p in extra if any(_rank_of(r) == picked for r in sources[p][0]))
    if why := _ev_records._other_run(checked, run.get("record_id", run["run_id"]), origin):
        raise _runs_find.RunLookupError(why)
    torn = unfinished
    order_said: dict[str, Any] = {}
    if extra:
        own, torn, ended, read = _rank_reading(
            path, extra, picked, [r for r in written if _rank_of(r) == picked], unfinished, ended,
            lambda p: ([r for r in sources[p][0] if _rank_of(r) == picked], sources[p][1]),
            {str(p): source[2] for p, source in sources.items()})
        order_said = read["order"]
    ended = _rank_marker(ended, run.get("record_id", run["run_id"]), picked)
    records = [r for r in own if not is_scalar_record(r)]
    scoped = _comparison_rows(own, records)
    evidence = _ev_rank._build_evidence(scoped, None, score_cut=bool(torn), run_manifest=run.get("manifest") or {},
                                        records_file=_ev_rank._folder_file(run, key), end=ended)
    stop = capture_stopped_in(None, [picked], {picked: ended}).get(picked)
    if rows_read is not None:
        rows_read.update(rank_records={picked: records}, run_ends={picked: ended})
    every = [str(path), *map(str, extra)] if extra else None
    return {
        "evidence": evidence, "last_step": _last_step(records),
        "read_from": {"path": str(path), "kind": "local records", "rank": picked, "ranks": ranks,
                      **({"unknown_ranks": [picked], "capture_stopped": {str(picked): stop},
                          "unknown_why": {picked: _unknown_said({"capture_stopped": {str(picked): stop}}, picked)}}
                         if stop is not None else {}),
                      **({"paths": every} if every else {}), **order_said,
                      "judged_by": "the Python detectors, here, with the default thresholds",
                      **({"unfinished_lines_left_out": True} if torn else {})},
        "records": {"path": str(path), "rank": picked, **({"paths": every} if every else {})},
    }


def _all_ranks_run(combined: Mapping[str, Any]) -> dict[str, Any]:
    """The run-level evidence parts 2 and 3 read, from the all-ranks view or
    `combine_rank_evidence`: the view's keys, with `incidents` the grouped incidents (one for
    each group, whatever its ranks) and the run's own."""
    groups = [g for g in combined.get("incident_groups") or () if isinstance(g, Mapping) and isinstance(g.get("incident"), Mapping)]
    run_incidents = [i for i in combined.get("run_incidents") or () if isinstance(i, Mapping)]
    return {**combined, "incidents": [g["incident"] for g in groups] + run_incidents}


def _open_local_all_ranks(run: Mapping[str, Any], files: Mapping[int, Path], files_read, *,
                          held_out: dict[int, tuple[str, str]],
                          rows_read: dict[str, Any] | None = None,
                          judge_rank: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """Every rank of a run kept as local files: each rank judged here by `build_evidence`, as
    one rank's is, and the ranks put together by the all-ranks view's rules
    (`combine_rank_evidence`). The ranks are those the records hold, the files' names and the
    run manifest's `world_size`: a rank named by a file or counted by the world size that no
    file holds a record of is unknown, with why. `files_read` is the single read of all the files from
    `_local_sources`, including their ends and scalar-only rows. Keep `held_out` ranks out of judgment.
    `rows_read` receives each eligible rank's training rows and end. A supplied `judge_rank` gets the
    same complete history for the report's timeline and judges just its training rows."""
    from .identity import MAX_EXPECTED_RANKS
    from .evidence_status import RUN_STATES
    from . import evidence_rank as _ev_rank
    from .evidence_all_ranks import combine_rank_evidence

    first = files[min(files)]
    by_rank: dict[int, list[dict[str, Any]]] = {}
    paths: dict[int, str] = {}
    held_in: dict[str, set[int]] = {}
    unfinished_in: list[str] = []
    extra_read: dict[int, list[str]] = {}
    per_file: dict[int, dict[str, list[dict[str, Any]]]] = {}
    torn_in: dict[str, Any] = {}
    ends: dict[str, Mapping[str, Any]] = {}
    for path, (found, torn, end) in files_read.items():
        ends[str(path)] = end
        if torn:
            unfinished_in.append(str(path))
        torn_in[str(path)] = torn
        for record in found:
            number = _rank_of(record)
            if number in held_out:
                continue
            per_file.setdefault(number, {}).setdefault(str(path), []).append(record)
            if not is_scalar_record(record):
                held_in.setdefault(str(path), set()).add(number)
                paths.setdefault(number, str(path))
    for number, sources in per_file.items():
        rows = [r for part in sources.values() for r in part]
        if run.get("direct_file") and number in paths:
            rows = [r for r in rows if not is_scalar_record(r)]
        if why := _ev_records._other_run(rows, run.get("record_id", run["run_id"]), Path(next(iter(sources)))):
            held_out[number] = ("other_run_id", why)
        elif number in paths:
            by_rank[number] = sources[paths[number]]
        else:
            held_out[number] = ("nothing_stored", "no training record of this rank was read")
    if not by_rank and not any(state in ("nothing_stored", "not_read") for state, _ in held_out.values()):
        names = ", ".join(sorted({p.name for p in files.values()}))
        raise _runs_find.RunLookupError(f"run {run['run_id']} has no whole record in any of its files ({names}) yet: nothing to compare")
    unknown = {n: why for n, (_, why) in held_out.items()}
    expected = {**run.get("expected", {}), **files}
    for number in sorted(n for n in expected if n not in by_rank and n not in unknown):
        named = expected[number]
        holds = sorted(held_in.get(str(named)) or ())
        unknown[number] = (f"its file {named.name} holds no record of rank {number}: its whole records are "
                           f"{_rank_text(holds)}'s" if holds else f"its file {named.name} holds no whole record yet")
    world = _world_size(run.get("manifest"))
    names = ", ".join(sorted({p.name for p in files.values()}))
    why = (f"the run manifest says world size {world}, and only {names} {'was' if len(files) == 1 else 'were'} given: "
           "this rank was not read" if run.get("files_given") else
           f"the run manifest says world size {world}, and no file holds a record of this rank")
    unknown.update((n, why) for n in range(world) if n not in by_rank and n not in unknown)
    orders_said: dict[int, dict[str, Any]] = {}
    per_rank = {}
    for number in sorted(by_rank):
        sources = per_file[number]
        assigned = [str(files[number])] if number in files else []
        assigned.extend(str(p) for p in (run.get("more_files") or {}).get(number, ()))
        path, *more = [p for p in dict.fromkeys([*assigned, *sources]) if p in ends]
        paths[number] = path
        every = sources.get(path, [])
        end, cut = _rank_marker(ends[path], run.get("record_id", run["run_id"]), number), torn_in[path]
        if more:
            every, cut, end, read = _rank_reading(
                Path(path), tuple(map(Path, more)), number, every, cut, end,
                lambda p: (sources.get(str(p), []), torn_in[str(p)]), ends)
            extra_read[number] = read["new_in"]
            if read["new_in"]:
                orders_said[number] = read["order"]
        own = by_rank[number] = [r for r in every if not is_scalar_record(r)]
        judged = (_ev_rank._build_evidence(_comparison_rows(every, own), None, score_cut=bool(cut),
                                          run_manifest=run.get("manifest") or {}, end=end)
                  if judge_rank is None else judge_rank(own, rank=number, path=Path(path), end=end,
                                                        run_manifest=run.get("manifest") or {}, recorded=every, cut=cut))
        per_rank[number] = {**judged, "last_step": _last_step(own), "run_end": end}
    combined = combine_rank_evidence(per_rank, unknown_ranks=unknown,
                                     replica_records=[r for n in sorted(by_rank) for r in by_rank[n]])
    last = combined.get("last_step")
    ranks = sorted(set(per_rank) | set(unknown))
    over = _world_over_cap(run.get("manifest"))
    beyond = max(over - len(ranks), 0)
    if beyond:
        said = (f"the run manifest says world size {over:,}, more than the {MAX_EXPECTED_RANKS:,} ranks this reader "
                f"lists: {beyond:,} rank{'s' if beyond != 1 else ''} beside the {len(ranks)} read {'are' if beyond != 1 else 'is'}"
                " not judged")
        if isinstance(combined.get("expert_load"), Mapping):
            combined["expert_load"] = _ev_moe._group_load(
                {n: per_rank[n].get("expert_load") for n in combined["judged_ranks"]}, ranks, over)
        state = combined.get("run_state") or {}
        combined["run_state"] = {
            **state, "state": max((state.get("state") or "unknown", "unknown"), key=RUN_STATES.index),
            "reasons": [*(state.get("reasons") or ()), {"state": "unknown", "code": "ranks_not_counted",
                                                        "count": beyond, "detail": said}],
        }
    if rows_read is not None:
        rows_read.update(rank_records=by_rank, run_ends={n: per_rank[n]["run_end"] for n in per_rank},
                    unread_ranks={n: why for n, (state, why) in held_out.items() if state == "not_read"})
    return {
        "evidence": _all_ranks_run(combined), "last_step": last.get("max") if isinstance(last, Mapping) else None,
        "read_from": {"path": str(first.parent if len(set(files.values())) > 1 else first), "kind": "local records",
                      "rank": None, "ranks": ranks, "all_ranks": True,
                      "judged_ranks": combined["judged_ranks"], "unknown_ranks": combined["unknown_ranks"],
                      **({"capture_stopped": dict(combined["capture_stopped"]),
                          **({"judged_to_stop": dict(combined["judged_to_stop"])} if combined.get("judged_to_stop") else {})} if combined.get("capture_stopped") else {}),
                      **({"unknown_why": {n: unknown.get(n) or _unknown_said(combined, n) for n in combined["unknown_ranks"]}}
                         if combined["unknown_ranks"] else {}),
                      **({"ranks_not_counted": beyond, "ranks_not_counted_why": said} if beyond else {}),
                      **({"attempt_orders": orders_said} if orders_said else {}),
                      "judged_by": "the Python detectors, here, with the default thresholds, on each rank; the ranks put "
                                   "together by the all-ranks view's rules",
                      **({"unfinished_lines_left_out": True, "unfinished_in": unfinished_in} if unfinished_in else {})},
        "records": {"path": str(first), "rank": None,
                    **({"record_id": ""} if run.get("record_id") == "" else {}),
                    "ranks": {n: [paths[n], *extra_read[n]] if extra_read.get(n) else paths[n] for n in sorted(per_rank)}},
    }


def _open_store(run: Mapping[str, Any], rank: int | None, read_parts: bool, rows_read=None) -> dict[str, Any]:
    from . import evidence_report_store as _ev_store
    from . import evidence_status as _ev_status
    from .evidence_thresholds import applied_thresholds
    from . import evidence_batch as _ev_batch
    from . import evidence_rank as _ev_rank
    from . import evidence_records as _ev_records

    folder = Path(run["path"])
    store = _ev_store._store_look(folder)
    folders, looked = store["folders"], store["status"]
    if rows_read is not None:
        rows_read["status"] = looked
        rows_read["selections"] = {n: store["looks"][n]["selection"] for n in folders}
    if not folders:
        raise _runs_find.RunLookupError(
            f"run {run['run_id']} at {folder} has no rank=<n> folder yet: nothing to compare")
    if rank is None and len(store["looks"]) > 1:
        return _open_store_all_ranks(run, folder, folders, read_parts, rows_read, looked=store)
    picked = rank if rank in folders else min(folders) if rank is None or len(folders) == 1 else None
    if picked is None:
        raise _runs_find.RunLookupError(f"run {run['run_id']} has no rank {rank}: its store holds ranks "
                                   f"{', '.join(map(str, sorted(folders)))}")
    look = store["adjusted"][picked]
    if rows_read is not None and picked == 0:
        rows_read["setup_order"] = _ev_store._setup_order(look)
    if read_parts and picked in store["unreadable"]:
        why = _unreadable_order_reason(look)
        return _unread_store_rank(run, folder, folders, picked, looked, why, refused=True)
    if look["state"] == "current":
        detection = store["current"][picked]
        if detection["state"] == _ev_status.EARLIER_ATTEMPT:
            return _unread_store_rank(run, folder, folders, picked, looked,
                                      f"{_ev_status.EARLIER_ATTEMPT}: {detection['reason']}")
        current = store["comparison"]
        evidence = _ev_status._report_evidence(folders[picked], look, current)
        last = look["report"].get("last_step")
        judged = "the server's report (incidents.json), with the thresholds the server applied; no part was read"
    elif not read_parts:
        raise _runs_find.RunLookupError(
            f"run {run['run_id']} rank {picked} has no current report from its server: it is {look['state']} "
            f"({look['reason']}). Nothing current to compare without reading its parts and judging them here, which "
            f"`python -m tensorquill compare` does")
    else:
        applied = applied_thresholds(look["report"]) if isinstance(look.get("report"), Mapping) else {}
        end = _ev_batch.ended_entry(looked, picked) or _ev_batch.STILL_OPEN
        try:
            gaps = []
            records = _ev_records._ordered_records(folder, picked, look["selection"], scalars=True, score_gaps=gaps)
        except _ev_records._SelectionChanged as error:
            return _unread_store_rank(run, folder, folders, picked, looked, str(error), refused=True)
        except _PartNotRead as error:
            return _unread_store_rank(run, folder, folders, picked, looked,
                                      f"{look['state']}: {look['reason']}; its parts could not be read here ({error})")
        except MalformedRecordError:
            raise
        except (OSError, ValueError, ImportError) as error:
            return _unread_store_rank(run, folder, folders, picked, looked,
                                      f"{look['state']}: {look['reason']}; its parts could not be read here ({error})")
        if not any(not is_scalar_record(r) for r in records):
            return _unread_store_rank(run, folder, folders, picked, looked,
                                      f"{look['state']}: {look['reason']}; its parts hold no record")
        stale = _ev_status._stale_rank_comparison(looked, _ev_status._detection(look, "python", picked))
        current = _ev_status._without_comparison(looked) if stale else looked
        evidence = _ev_rank._build_evidence(records, None, score_gap=bool(gaps), watchdog=current if current is not None else {},
                                   run_manifest=run.get("manifest") or {}, end=end, **applied)
        last = _last_step(records)
        judged = ("the Python detectors, here, on the stored parts, with "
                  + ("the thresholds the server's last report applied" if applied else "the default thresholds")
                  + f": the server's report is {look['state']} ({look['reason']})")
        if rows_read is not None:
            rows_read["rank_records"] = {picked: records}
    if current is not looked:
        _ev_status._comparison_pending(evidence["run_state"], looked)
    stop = _ev_status.capture_stopped_in(looked, [picked]).get(picked)
    return {
        "evidence": evidence, "last_step": last if _is_step(last) else None,
        "read_from": {"path": str(folder), "kind": "server store", "rank": picked, "ranks": sorted(folders),
                      **({"unknown_ranks": [picked], "capture_stopped": {str(picked): stop},
                          "unknown_why": {picked: _unknown_said({"capture_stopped": {str(picked): stop}}, picked)}}
                         if stop is not None else {}),
                      "judged_by": judged},
        "records": {"path": str(folder), "rank": picked},
    }


def _unknown_said(combined: Mapping[str, Any], rank: int) -> str:
    """Why an unknown rank of a run put together by `combine_rank_evidence` is unknown, when nothing else said: its
    capture's stop (`evidence.capture_stopped_words`), or that the all-ranks rules left it out."""
    from .evidence_status import CAPTURE_STOPPED_LOOK, capture_stopped_words

    stop = (combined.get("capture_stopped") or {}).get(str(rank))
    if isinstance(stop, Mapping):
        return f"{CAPTURE_STOPPED_LOOK}: {capture_stopped_words({rank: stop})}"
    return "not judged: the all-ranks rules left it out, and gave no reason"


def _unreadable_order_reason(look):
    from . import evidence_report_store as _ev_store

    if look["state"] in (*_ev_store._NOT_JUDGED, "other_thresholds"):
        return f"{look['state']}: {look['reason']}"
    return f"earlier_attempt: {_ev_store._ORDER_UNREADABLE}"


def _unread_store_rank(run: Mapping[str, Any], folder: Path, folders: Mapping[int, Path], picked: int,
                       status: Mapping[str, Any] | None, why: str, *, refused=False) -> dict[str, Any]:
    """One rank of a store whose report is not current and whose parts cannot be read here (no
    `pyarrow`, a torn part): unknown, with why, as the all-ranks path leaves such a rank. Its
    evidence is the all-ranks rules' over no judged rank: no incident of its own, what was
    checked not stated, the run state unknown; the server's status still counts."""
    from .evidence_all_ranks import combine_rank_evidence

    combined = combine_rank_evidence({}, status=status, status_expected=True,
                                     unknown_ranks={picked: why})
    return {
        "evidence": _all_ranks_run(combined), "last_step": None,
        "read_from": {"path": str(folder), "kind": "server store", "rank": picked, "ranks": sorted(folders),
                      "judged_ranks": [], "unknown_ranks": [picked], "unknown_why": {picked: why},
                      **({"capture_stopped": dict(combined["capture_stopped"]),
                          **({"judged_to_stop": dict(combined["judged_to_stop"])} if combined.get("judged_to_stop") else {})} if combined.get("capture_stopped") else {}),
                      "judged_by": f"nothing: rank {picked} is not judged ({why})"},
        "records": {"path": str(folder), "rank": picked, **({"not_read": {picked: why}} if refused else {})},
    }


def _open_store_all_ranks(run: Mapping[str, Any], folder: Path, folders: Mapping[int, Path],
                          read_parts: bool, rows_read=None, *, looked=None) -> dict[str, Any]:
    """Every rank of a run in a server's store: the all-ranks view (`all_ranks_evidence`),
    which reads each rank's report and the status and opens no part. A rank whose report is
    not current is in no value there. With `read_parts`, such a rank's parts are read and
    judged here, as for one rank, and the ranks are put together by the same rules
    (`combine_rank_evidence`); a rank whose parts cannot be read (no `pyarrow`, a torn part)
    stays unknown, with why."""
    from .evidence_status import _report_evidence
    from . import evidence_report_store as _ev_store
    from .evidence_all_ranks import _combine_rank_evidence
    from .evidence_thresholds import applied_thresholds
    from . import evidence_rank as _ev_rank
    from . import evidence_records as _ev_records

    if looked is None:
        looked = _ev_store._store_look(folder)
    if rows_read is not None and 0 in folders:
        rows_read["setup_order"] = _ev_store._setup_order(looked["looks"].get(0, {}))
    view = looked["view"]
    reasons = {entry["rank"]: f"{entry['detection'].get('state')}: {entry['detection'].get('reason')}"
               for entry in view.get("ranks") or () if entry.get("rank") in view.get("unknown_ranks", ())}
    stale = [n for n in view.get("unknown_ranks") or () if n in folders]
    if not view.get("judged_ranks") and not (read_parts and stale):
        raise _runs_find.RunLookupError(
            f"run {run['run_id']} has no rank with a current report from its server ("
            + "; ".join(f"rank {n} {why}" for n, why in sorted(reasons.items())[:4])
            + "). Nothing current to compare without reading its parts and judging them here, which "
              "`python -m tensorquill compare` does")
    judged_here: list[int] = []
    not_read: dict[int, str] = {}
    if read_parts and stale:
        status = looked["status"]
        per_rank: dict[int, dict[str, Any]] = {}
        memory: dict[int, Any] = {}
        unknown = {n: why for n, why in reasons.items() if n not in folders}
        orders: dict[int, Any] = {}
        for number in sorted(folders):
            look = looked["adjusted"][number]
            orders[number] = look.get("stored_order")
            if number in looked["unreadable"]:
                unknown[number] = not_read[number] = _unreadable_order_reason(look)
                continue
            if look["state"] == "current":
                report = look["report"]
                per_rank[number] = {**_report_evidence(folders[number], look, looked["comparison"]), "last_step": report.get("last_step")}
                memory[number] = report.get("memory")
                continue
            applied = applied_thresholds(look["report"]) if isinstance(look.get("report"), Mapping) else {}
            try:
                gaps = []
                records = _ev_records._ordered_records(folder, number, look["selection"], scalars=True, score_gaps=gaps)
            except _PartNotRead as error:
                unknown[number] = not_read[number] = (f"{look['state']}: {look['reason']}; its parts could not be read "
                                                      f"here ({error})")
                continue
            except MalformedRecordError:
                raise
            except (OSError, ValueError, ImportError) as error:
                unknown[number] = not_read[number] = (f"{look['state']}: {look['reason']}; its parts could not be read "
                                                      f"here ({error})")
                continue
            if not any(not is_scalar_record(r) for r in records):
                unknown[number] = not_read[number] = f"{look['state']}: {look['reason']}; its parts hold no record"
                continue
            per_rank[number] = {**_ev_rank._build_evidence(records, None, score_gap=bool(gaps), watchdog=looked["comparison"] if status is not None else {},
                                                 run_manifest=run.get("manifest") or {}, **applied),
                                "last_step": _last_step(records)}
            judged_here.append(number)
            if rows_read is not None and len(stale) == 1:
                # Reuse a single rejudged rank. Never hold every rank for the setup pass.
                rows_read["rank_records"] = {number: records}
        combined = _combine_rank_evidence(per_rank, status=status, status_expected=True, unknown_ranks=unknown,
                                          memory=memory, stored_orders=orders, comparison=looked["comparison"])
    else:
        combined, unknown = view, reasons
    last = combined.get("last_step")
    judged = ("the all-ranks view: each rank's report from its server (incidents.json), with the thresholds the "
              "server applied, and the server's status; no part was read")
    if judged_here:
        judged += (f", but for rank{'s' if len(judged_here) != 1 else ''} {', '.join(map(str, judged_here))}, whose "
                   "reports are not current: the Python detectors judged their stored parts here, with the thresholds "
                   "the server's last report applied")
    unknown_now = list(combined.get("unknown_ranks") or ())
    for number in unknown_now:
        if not unknown.get(number):
            unknown[number] = reasons.get(number) or _unknown_said(combined, number)
    return {
        "evidence": _all_ranks_run(combined), "last_step": last.get("max") if isinstance(last, Mapping) else None,
        "read_from": {"path": str(folder), "kind": "server store", "rank": None,
                      "ranks": sorted(set(folders) | set(unknown_now)), "all_ranks": True,
                      "judged_ranks": list(combined.get("judged_ranks") or ()), "unknown_ranks": unknown_now,
                      **({"capture_stopped": dict(combined["capture_stopped"]),
                          **({"judged_to_stop": dict(combined["judged_to_stop"])} if combined.get("judged_to_stop") else {})}
                         if isinstance(combined.get("capture_stopped"), Mapping) and combined["capture_stopped"] else {}),
                      **({"judged_here": judged_here} if judged_here else {}),
                      **({"unknown_why": {n: unknown.get(n) for n in unknown_now}} if unknown_now else {}),
                      "judged_by": judged},
        "records": {"path": str(folder), "rank": None, "ranks": {n: str(folder) for n in sorted(folders) if n not in not_read},
                    **({"not_read": not_read} if not_read else {})},
    }


def _open_evidence_file(path: Path, rank: int | None) -> dict[str, Any]:
    try:
        evidence = _json_loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise _runs_find.RunLookupError(f"{path} cannot be read as an evidence file ({error})") from None
    if isinstance(evidence, dict) and evidence.get("view") == "all_ranks" and isinstance(evidence.get("incident_groups"), list):
        if rank is not None:
            raise _runs_find.RunLookupError(
                f"{path} is an all-ranks view; to read rank {rank} alone, give the run folder")
        return _open_all_ranks_file(path, evidence)
    if not isinstance(evidence, dict) or "incidents" not in evidence:
        raise _runs_find.RunLookupError(f"{path} is not one rank's evidence or an all-ranks view")
    from . import evidence_status as _ev_status

    _ev_status._mark_unjudged_loss(evidence)
    own, note = judged_rank(evidence), rank_conflict(evidence)
    if rank is not None and own is not None and own != rank:
        raise _runs_find.RunLookupError(f"{path} is rank {own}'s evidence, not rank {rank}'s")
    run_id = evidence.get("run_id")
    block = evidence.get("run") if isinstance(evidence.get("run"), Mapping) else None
    return {
        "run_id": run_id, "manifest": None,
        "block": {**_manifest.run_block(run_id, block), "run_id": run_id},
        "evidence": evidence, "last_step": None,
        "read_from": {"path": str(path), "kind": "evidence file", "rank": own, "ranks": None,
                      **({"rank_note": note} if note else {}),
                      "judged_by": "whatever wrote the file" + (" (compact)" if isinstance(evidence.get("compact"), Mapping) else "")},
        "records": None,
    }


def _open_all_ranks_file(path: Path, view: Mapping[str, Any]) -> dict[str, Any]:
    """An all-ranks view as the watcher wrote it (`--rank all`): read as it stands."""
    run_id = view.get("run_id")
    block = view.get("run") if isinstance(view.get("run"), Mapping) else None
    last = view.get("last_step")
    ranks = sorted(e["rank"] for e in view.get("ranks") or () if isinstance(e, Mapping) and _is_step(e.get("rank")))
    return {
        "run_id": run_id, "manifest": None,
        "block": {**_manifest.run_block(run_id, block), "run_id": run_id},
        "evidence": _all_ranks_run(view),
        "last_step": last.get("max") if isinstance(last, Mapping) and _is_step(last.get("max")) else None,
        "read_from": {"path": str(path), "kind": "evidence file", "rank": None, "ranks": ranks, "all_ranks": True,
                      "judged_ranks": list(view.get("judged_ranks") or ()),
                      "unknown_ranks": list(view.get("unknown_ranks") or ()),
                      **({"capture_stopped": dict(view["capture_stopped"]),
                          **({"judged_to_stop": dict(view["judged_to_stop"])} if view.get("judged_to_stop") else {})}
                         if isinstance(view.get("capture_stopped"), Mapping) and view["capture_stopped"] else {}),
                      "judged_by": "whatever wrote the file (the all-ranks view)"},
        "records": None,
    }


def open_run(wanted: str | Path, source: str | Path | None = None, project: str | None = None,
             rank: int | None = None, *, paths: bool = True, read_parts: bool = True) -> dict[str, Any]:
    """One run, ready to compare: its manifest, one rank's evidence and where both were read.

    `wanted` is a run ID or name at `source`, or (with `paths`) a path. The lookup at `source`
    comes first, so an ID never changes meaning because a file of that name appears.
    `read_parts=False` leaves the store's step records closed for setup and judgment.
    The comparison then needs current reports. Recorded omissions stay explicit.
    """
    return _open_run(wanted, source, project, rank, paths, read_parts, {})


def _open_run(wanted, source, project, rank, paths, read_parts, listings, *, keep_selection=False):
    from . import evidence_report as _ev_report
    from . import evidence_report_runs as _report_runs

    def available(where):
        if where not in listings:
            listings[where] = _report_runs._reader_runs(where, setup=True)
        return listings[where]

    source = Path(source) if source is not None else Path(_runs_find.DEFAULT_SOURCE)
    run: dict[str, Any] | None = None
    lookup_error: Exception | None = None
    if isinstance(wanted, str):
        try:
            found, unread_by_run = available(source)
            run = _runs_find.find_run(source, wanted, project, runs=found)
        except (FileNotFoundError, _ev_report._Refused) as error:
            lookup_error = _runs_find.RunLookupError(str(error))
        except _runs_find.AmbiguousRunName:
            raise
        except _runs_find.RunLookupError as error:
            lookup_error = error
    if run is None:
        path = Path(wanted)
        if not paths or not path.exists():
            if lookup_error is not None:
                raise _held_among_several(source, wanted, lookup_error)
            raise _runs_find.RunLookupError(f"{path} does not exist")
        if path.is_file() and not is_records_path(path):
            return _open_evidence_file(path, rank)
        found, unread_by_run = available(path)
        if len(found) != 1:
            raise _runs_find.RunLookupError(
                f"{path} holds {len(found)} runs; name one by its ID or name with source={str(path)!r}")
        run = {**found[0], "direct_file": path.is_file()}
    rows = {}
    if run["source"] == "local":
        run = _report_runs._selected_sources(run, single=rank is not None)
        setup = _ev_provenance._LocalSetup.for_run(run)
        opened = _open_local(run, rank, rows_read=rows, setup=setup)
        if setup is not None:
            rows["setup_order"] = setup.order(run.get("record_id", run["run_id"]), opened["read_from"]["rank"])
    else:
        opened = _open_store(run, rank, read_parts, rows)
    if run.get("_unverified_local") or run["run_id"] in unread_by_run:
        opened["evidence"]["run_state"] = _report_runs._uncertain_state(opened["evidence"]["run_state"])
    facts = {**run, **opened}
    read_from = opened["read_from"]
    if run["source"] == "local":
        records = (row for rank in sorted(rows["rank_records"]) for row in rows["rank_records"][rank])
    else:
        records = _store_setup_records(opened, rows) if read_parts else ()
    unread = rows.setdefault("unread_ranks", {})
    parts_closed = run["source"] == "store" and not read_parts
    if not parts_closed:
        # The stop leaves the rank unknown from then on. Its judged prefix remains readable.
        for number in set(read_from.get("unknown_ranks", ())) - _setup_ranks(read_from):
            unread[number] = "read_error"
    sidecars = _compare_rank_settings([facts], [run["run_id"]]).get(run["run_id"])
    if sidecars:
        opened["sidecars"] = sidecars
    opened["provenance"] = _ev_provenance.provenance_summary(
        run.get("manifest"), records, source_kind=run["source"], rank_ends=rows.setdefault("run_ends", {}),
        ranks=read_from["ranks"] if rank is None else [read_from["rank"]], rank_settings=sidecars, unread=unread,
        parts_closed=parts_closed, setup_order=rows.get("setup_order", ()),
        setup_run_id=run.get("record_id", run["run_id"]),
        starts_differ=_starts_differ(_ev_provenance.numerical_settings(run.get("manifest"))), evidence=opened["evidence"])

    read = opened["read_from"].get("rank") if rank is not None else None
    if keep_selection and "selections" in rows:
        opened["_selections"] = rows["selections"]
    dropped = _store_dropped(rows.get("status"), read)
    refused = _store_refused(rows.get("status"), read)
    not_newer = _store_not_newer(rows.get("status"), read)
    return {"run_id": run["run_id"], "manifest": run.get("manifest"),
            "block": _manifest.run_block(run["run_id"], run.get("manifest")), **opened,
            **({"dropped_rows": dropped} if dropped is not None else {}),
            **({"refused_batches": refused} if refused is not None else {}),
            **({"rows_not_newer": not_newer} if not_newer is not None else {})}


def _setup_ranks(read):
    if "judged_ranks" not in read:
        return {read["rank"]}
    return set(read["judged_ranks"]) | {int(n) for n in read.get("judged_to_stop", {})}


def _store_setup_records(opened, rows):
    """Reports supply judgments. Scan the training histories one checked part at a time, in store order."""
    from . import evidence_batch as _ev_batch
    from . import evidence_records as _ev_records

    read = opened["read_from"]
    folder = Path(read["path"])
    status = rows["status"]
    for number in sorted(_setup_ranks(read)):
        rows["run_ends"][number] = _ev_batch.ended_entry(status, number)
        if number in rows.get("rank_records", {}):
            yield from rows["rank_records"][number]
            continue
        seen = False
        try:
            for part in _ev_records._parquet_parts(folder, number, selection=rows["selections"][number]):
                records = _ev_records.load_records(part, rank=number, all_attempts=True)
                if records:
                    seen = True
                    yield from records
        except _ev_records._SelectionChanged as error:
            opened["records"].setdefault("not_read", {})[number] = str(error)
            rows["unread_ranks"][number] = "read_error"
        except _PartNotRead:
            rows["unread_ranks"][number] = "read_error"
        except MalformedRecordError:
            raise
        except (OSError, ValueError, ImportError):
            rows["unread_ranks"][number] = "read_error"
        if not seen:
            rows["unread_ranks"][number] = "read_error"


def _held_among_several(source: Path, wanted: Any, error: Exception) -> Exception:
    """A run that was not found by its ID, and a file at `source` that holds that ID among the
    records of several runs: the error names the file and the IDs it holds (WAVE_AE_CONTRACT.md,
    section 5; the file's run is listed as `several_run_ids`). Otherwise `error` as it is."""
    if not isinstance(wanted, str) or isinstance(error, _runs_find.AmbiguousRunName):
        return error
    held = _runs_find.files_holding_run(source, wanted)
    if not held:
        return error
    said = "; ".join(f"{Path(item['path']).name} holds, for {_runs_ranks._rank_list(item['ranks'])}, the records "
                     f"of runs {_runs_ranks._run_ids_text(item['run_ids'])}" for item in held)
    return _runs_find.RunLookupError(
        f"{error}. {wanted!r} is in a file that holds more than one run's records: {said}. Its rows are not read as one "
        "run: give each run's records in a file of its own"
    )


def _store_dropped(status: Mapping[str, Any] | None, rank: int | None) -> dict[str, Any] | None:
    """The rows a store run's server dropped, for a null key or an unsupported schema version
    (`runs.dropped_rows`, from its `watchdog.json`; L22, lane AA5, Nov 20, 2026): the whole
    run's, or with `rank` (the rank
    read) that rank's alone, in the same shape. None when none was dropped (of that rank), so such a run's result
    is as before. An upper bound: a batch sent again after a lost acknowledgement is counted
    again. Never raises."""
    dropped = _runs_not_stored.dropped_rows(status)
    if dropped is None or rank is None:
        return dropped
    mine = [item for item in dropped["ranks"] if item.get("rank") == rank]
    if not mine:
        return None
    (item,) = mine
    note = (_runs_not_stored.DROPPED_ROWS_NOTE_WITH_VERSIONS
            if _runs_not_stored.UNSUPPORTED_VERSION_KEY in (item.get("by_key") or {})
            else _runs_not_stored.DROPPED_ROWS_NOTE)
    return {"rows": item["rows"], **({"by_key": item["by_key"]} if item.get("by_key") else {}), "ranks": mine,
            "upper_bound": True, "note": note}


def _store_refused(status: Mapping[str, Any] | None, rank: int | None) -> dict[str, Any] | None:
    """The batches a store run's server refused whole (`runs.refused_batches`, from its
    `watchdog.json`; RS10, lane AB5, Nov 20, 2026): the whole run's, or with `rank` (the rank
    read) that rank's alone, in the same shape. None when none was refused (of that rank).
    Never added to `_store_dropped`. Never raises."""
    refused = _runs_not_stored.refused_batches(status)
    if refused is None or rank is None:
        return refused
    mine = [item for item in refused["ranks"] if item.get("rank") == rank]
    if not mine:
        return None
    (item,) = mine
    return {"batches": item["batches"], **({"by_key": item["by_key"]} if item.get("by_key") else {}), "ranks": mine,
            "note": refused["note"]}


def _store_not_newer(status: Mapping[str, Any] | None, rank: int | None) -> dict[str, Any] | None:
    """The rows a store run's server received and did not store because their step was not above
    one it had kept for their attempt (`runs.rows_not_newer`, from its `watchdog.json`; L30,
    WAVE_AE_CONTRACT.md, section 6): the whole run's, or with `rank` (the rank read) that rank's
    alone, in the same shape with the note of its own counts. None when there are none (of that
    rank), so such a run's result is as before. Never added to `_store_dropped`. Never raises."""
    found = _runs_not_stored.rows_not_newer(status)
    if found is None or rank is None:
        return found
    mine = [item for item in found["ranks"] if item.get("rank") == rank]
    if not mine:
        return None
    (item,) = mine
    late = item.get("late_steps_confirmed", 0)
    return {"rows": item["rows"], **({"late_steps_confirmed": late} if late else {}), "ranks": mine,
            "includes_replays": True, "note": _runs_not_stored.rows_not_newer_note(item["rows"], late)}



def _differ(values: list[Any]) -> bool:
    return any(json.dumps(v, sort_keys=True, default=str) != json.dumps(values[0], sort_keys=True, default=str)
               for v in values[1:])


_SETTING_COMPARED = _manifest.SETTING_COMPARED


def _starts_differ(block: Mapping[str, Any]) -> dict[str, Any] | None:
    """For a run started again whose starts' numerical settings differ (`earlier_starts`, see
    `manifest.merge_numerical_settings`): how many earlier starts are kept, how many were left out
    and whether one was not recorded, and the settings that differ among its starts. None for a
    run of one start or of starts with the same settings. Two runs are still compared by their
    latest start (`settings`)."""
    earlier = [e for e in block.get("earlier_starts") or () if isinstance(e, Mapping)]
    left_out = block.get("earlier_starts_left_out")
    left_out = left_out if isinstance(left_out, int) and not isinstance(left_out, bool) and left_out > 0 else 0
    if not earlier and not left_out:
        return None
    starts = [*earlier, block]
    names: list[str] = []
    for start in reversed(starts):
        settings = start.get("settings")
        names += [str(n) for n in (settings if isinstance(settings, Mapping) else ()) if str(n) not in names]

    def entry(start: Mapping[str, Any], name: str) -> Any:
        settings = start.get("settings")
        found = settings.get(name) if isinstance(settings, Mapping) else None
        return ({k: found[k] for k in _SETTING_COMPARED if k in found} if isinstance(found, Mapping)
                else {"not_read": start.get("not_read")})

    return {
        "earlier_starts": len(earlier),
        **({"earlier_starts_left_out": left_out} if left_out else {}),
        **({"earlier_starts_not_recorded": True} if block.get("earlier_starts_not_recorded") else {}),
        "settings": [name for name in names if _differ([entry(start, name) for start in starts])],
    }


def _compare_numerical_settings(known: list[tuple[str, Mapping[str, Any]]],
                                differs: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """The runs' numerical settings (`manifest.numerical_settings`) set side by side: each setting
    that differs is added to `differs` as `numerical_settings.<name>`, with `not_read_in` for a run
    that could not read it (and its reason). Returns the names that are the same in every run that
    recorded them, and the runs whose manifest is older than the settings: those are said, never
    compared, so a setting not recorded is never taken for its default."""
    blocks = [(label, _ev_provenance.numerical_settings(m)) for label, m in known]
    not_recorded = [label for label, block in blocks if not block["recorded"]]
    recorded = []
    for label, block in blocks:
        if block["recorded"]:
            settings = block.get("settings")
            whole = block.get("not_read") if isinstance(block.get("not_read"), str) else None
            recorded.append((label, settings if isinstance(settings, Mapping) else {}, whole))
    same: list[str] = []
    if len(recorded) < 2:
        return same, not_recorded
    names = list(dict.fromkeys(str(name) for _, settings, _ in recorded for name in settings))
    for name in names:
        entries = []
        for _, settings, whole in recorded:
            entry = settings.get(name)
            entries.append(entry if isinstance(entry, Mapping) else
                           {"not_read": whole or "the run manifest does not list this setting"})
        labelled = [(label, entry) for (label, _, _), entry in zip(recorded, entries)
                    if not _ev_provenance.limitation(entry.get("value"))]
        entries = [entry for _, entry in labelled]
        if len(entries) < 2 or all("value" not in entry for entry in entries):
            continue
        if not _differ([{key: entry[key] for key in _SETTING_COMPARED if key in entry} for entry in entries]):
            if all("value" in e and "cut_from_length" not in e for e in entries):
                same.append(name)
            continue
        unread = {label: str(entry.get("not_read")) for label, entry in labelled if "value" not in entry}
        cut = {label: entry["cut_from_length"] for label, entry in labelled if "cut_from_length" in entry}
        differs.append({
            "field": f"{_manifest.NUMERICAL_SETTINGS_KEY}.{name}",
            "values": {label: entry.get("value") for label, entry in labelled},
            **({"not_read_in": unread} if unread else {}),
            **({"cut_from_length": cut} if cut else {}),
        })
    return same, not_recorded


def _rank_files(run: Mapping[str, Any]) -> dict[int, Path]:
    """The records file of each rank a local run was read from (`records`), by rank."""
    records = run.get("records") if isinstance(run.get("records"), Mapping) else {}
    ranks = records.get("ranks")
    found: dict[int, Path] = {}
    if isinstance(ranks, Mapping):
        for number, where in ranks.items():
            first = where[0] if isinstance(where, (list, tuple)) and where else where
            if isinstance(number, int) and isinstance(first, (str, Path)):
                found[number] = Path(first)
    elif isinstance(records.get("rank"), int) and isinstance(records.get("path"), (str, Path)):
        found[records["rank"]] = Path(records["path"])
    return found


def _compare_rank_settings(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    """Within each run read from local files, each rank above 0's numerical settings (its
    `<run_id>.rank<N>.settings.json`, `manifest.write_rank_settings`) set against rank 0's (the
    manifest's), by the latest start of each: the ranks compared, the ones that differ with the
    settings that do, and the ranks whose file is not there (a run recorded before the file
    existed, or a write that failed). Only runs with a rank above 0 read and rank 0's settings
    recorded. A run in a server's store is not here, since the store never has the file. Rank N
    of one run is not set against rank N of another: the runs are compared by rank 0's."""
    found: dict[str, Any] = {}
    for label, run in zip(labels, opened):
        if (run.get("read_from") or {}).get("kind") != "local records":
            continue
        zero = _ev_provenance.numerical_settings(run.get("manifest"))
        files = _rank_files(run)
        if not files or not zero["recorded"]:
            continue
        others = {n for n in files if n > 0}
        discovered = {}
        if run["read_from"].get("all_ranks"):
            # A settings file can precede the first complete training row.
            files.update(run.get("files") or {})
            others.update(n for n in files if n > 0)
            if not run.get("files_given"):
                others.update(n for n in run["read_from"]["ranks"] if n > 0)
                if others - files.keys():
                    discovered = _manifest.rank_settings(next(iter(files.values())).parent, run["run_id"])
        if not others:
            continue
        compared, differ, missing, gaps = [], [], [], {}
        for number in sorted(others):
            document = discovered.get(number)
            if number in files:
                try:
                    path = _manifest.rank_settings_path(files[number], run["run_id"], number)
                except ValueError:  # invalid run IDs cannot name files
                    document = None
                else:
                    document = _manifest.read_rank_settings(path)
            if document is None or document.get("run_id") != run["run_id"] or document.get("rank") != number:
                missing.append(number)
                continue
            block = _ev_provenance.numerical_settings(document)
            valid, changed, failures = False, [], {}
            entries = [start["settings"] if isinstance(start.get("settings"), dict) else {} for start in (zero, block)]
            for name in dict.fromkeys(key for entry in entries for key in entry):
                values = []
                for rank, entry, start in zip((0, number), entries, (zero, block)):
                    reading = entry.get(name, start if "not_read" in start else None)
                    fact = _ev_provenance._reading("local.rank_settings." + name, reading,
                                                   start.get("omitted_reason", "not_recorded_older_sdk"),
                                                   scope="rank", rank=rank)
                    if "reason_code" in fact:
                        failures[name] = fact
                        break
                    values.append(fact["value"])
                else:
                    valid = True
                    if _differ(values):
                        changed.append(name)
            if not valid and not failures:
                failures["settings"] = _ev_provenance._reading("local.rank_settings", block,
                                                             block.get("omitted_reason", "read_error"),
                                                             scope="rank", rank=number)
            if failures:
                gaps[str(number)] = failures
            if valid:
                compared.append(number)
            if changed:
                differ.append({"rank": number, "settings": changed})
        found[label] = {"compared_with_rank_0": compared, **({"differ": differ} if differ else {}),
                        **({"not_recorded": missing} if missing else {}), **({"not_comparable": gaps} if gaps else {})}
    return found


def _partial_config_changes(values: dict[str, Any]) -> set[str]:
    """Find runs that disagree at a recorded position. A gap says nothing about that position's value."""
    kinds, leaves, children = {}, {}, {}
    lengths, names = {}, {}
    for label, value in values.items():
        if isinstance(value, list):
            lengths[label] = len(value)
            items = enumerate(value)
        elif isinstance(value, dict) and "_tq_redacted" not in value and "_tq_truncated" not in value:
            aliases = _ev_provenance._config_key_aliases(value)
            if not aliases:
                lengths[label] = len(value)
            names[label] = frozenset(k for k in value if k not in aliases and not _ev_provenance._unsafe_name(k))
            # A collision preserves the public endpoints but obscures which value belongs to each.
            items = ((k, value[k]) for k in names[label] if not aliases or "://" not in k)
        else:
            if _ev_provenance.limitation(value):
                continue
            # A complete fingerprint and a literal can disagree on type or length without another hash.
            if isinstance(value, dict):
                kinds[label], lengths[label] = value["type"], value["len"]
            else:
                kinds[label] = type(value).__name__
                if isinstance(value, str):
                    lengths[label] = len(value)
            leaves.setdefault(type(value), {})[label] = value
            continue
        kinds[label] = type(value).__name__
        for key, item in items:
            children.setdefault(key, {})[label] = item
    if len(set(kinds.values())) > 1:
        return set(kinds)
    changed = set()
    for facts in (lengths, names):
        if len(set(facts.values())) > 1:
            changed.update(facts)
    for group in leaves.values():
        if _differ(list(group.values())):
            changed.update(group)
    for group in children.values():
        if len(group) > 1:
            changed.update(_partial_config_changes(group))
    return changed


def compare_setup(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    known = [(label, run["manifest"]) for label, run in zip(labels, opened) if isinstance(run.get("manifest"), Mapping)]
    differs: list[dict[str, Any]] = []
    same: list[str] = []
    provenance = {
        label: run.get("provenance") or _ev_provenance.provenance_summary(run.get("manifest"), source_kind="evidence")
        for label, run in zip(labels, opened)
    }
    unavailable = {}
    for label, facts in provenance.items():
        for source in ("rank_divergence", "local_rank_settings", "replica_settings"):
            gap = facts["numerical_settings"].get(source, {}).get("reason_code")
            if gap:
                unavailable.setdefault("numerical_settings." + source, {})[label] = gap

    def compare(field, facts, *, changed=None):
        gaps = {label: fact["reason_code"] for label, fact in facts.items() if "reason_code" in fact}
        if gaps:
            unavailable.setdefault(field, {}).update(gaps)
        partial = {label: fact["partial"] for label, fact in facts.items() if "partial" in fact}
        if partial:
            unavailable.setdefault(field, {}).update(partial)
        values = {label: fact["value"] for label, fact in facts.items() if label not in gaps}
        if len(values) > 1:
            if changed is None:
                changed = _differ(list(values.values()))
            if changed:
                differs.append({"field": field, "values": values})
            elif not partial:
                same.append(field)

    for field in (*SETUP_FIELDS, "python_version", "role"):
        group = "identity" if field in ("project", "group", "role") else "hardware" if field == "world_size" else "versions"
        compare(field, {label: one[group][field] for label, one in provenance.items()})
    for key in _ev_provenance._HARDWARE:
        compare(f"hardware.{key}", {label: one["hardware"][key] for label, one in provenance.items()})
    for key in sorted({key for one in provenance.values() for key in one["capture"]}):
        if key == "loss_weighting":  # independent windows, not a run-wide setting
            continue
        name = "readers" if key == "readers" else "capture." + key
        facts = {label: one["capture"].get(key, {"reason_code": "not_recorded_older_sdk"})
                 for label, one in provenance.items()}
        if key == "batch_plan":
            facts = {label: _ev_provenance.batch_plan_comparison(fact) for label, fact in facts.items()}
        if key == "readers" and any(f.get("families_missing") for f in facts.values()):
            # Compare each family among runs that recorded it. A partial third
            # selection cannot invalidate two other runs' explicit choices.
            changed_families = set()
            for family in _ev_provenance._FAMILIES:
                choices = [f["value"][family] for f in facts.values()
                           if "reason_code" not in f and family in f["value"]]
                if len(choices) > 1 and _differ(choices):
                    changed_families.add(family)
            for label, fact in facts.items():
                if "reason_code" in fact:
                    continue
                values = {k: v for k, v in fact["value"].items() if k in changed_families}
                facts[label] = {"value": values}
                if fact.get("families_missing"):
                    facts[label]["reason_code" if changed_families and not values else "partial"] = "not_recorded_older_sdk"
        compare(name, facts)
    datasets, changed = _ev_provenance.dataset_comparison({label: one["datasets"] for label, one in provenance.items()})
    compare("dataset", datasets, changed=changed)
    for label, one in provenance.items():
        for name in ("git", "config"):
            if "reason_code" in one[name]:
                unavailable.setdefault(name, {})[label] = one[name]["reason_code"]
    config_unknown = [label for label, m in known if m.get("config_left_out")]
    configs = {label: _ev_provenance.comparable_config(provenance[label]["config"], manifest)
               for label, manifest in known if "value" in provenance[label]["config"]}
    same_config: list[str] = []
    for key in sorted({key for config in configs.values() for key in config}):
        field = f"config.{key}"
        values = {label: config.get(key) for label, config in configs.items()}
        missing = [label for label, config in configs.items() if key not in config]
        gaps = {label: why for label, value in values.items()
                if (why := _ev_provenance.limitation(value, provenance[label]["manifest_ledger"]))}
        conflicts = set()
        if gaps:
            conflicts = _partial_config_changes({label: config[key] for label, config in configs.items() if key in config})
        for label in missing:
            omitted = provenance[label]["manifest_ledger"].get("counts", {}).get("keys_omitted")
            gaps[label] = "field_truncated_size_limit" if omitted else "not_declared"
        if gaps:
            unavailable[field] = gaps
        values = {label: value for label, value in values.items()
                  if label in conflicts or label not in gaps or gaps[label] == "not_declared"}
        missing = [label for label in missing if label in values]
        if len(values) < 2 or len(values) == len(missing):
            continue
        if conflicts or missing or _differ(list(values.values())):
            differs.append({"field": field, "values": values, **({"not_set_in": missing} if missing else {})})
        else:
            same_config.append(key)
    switches = [(label, _manifest.pinned_flush_of(m)) for label, m in known]
    with_switch = [(label, value) for label, value in switches if value is not None]
    switch_unknown = [label for label, value in switches if value is None] if with_switch else []
    if len(with_switch) > 1 and _differ([value for _, value in with_switch]):
        differs.append({"field": _manifest.PINNED_FLUSH_KEY, "values": dict(with_switch)})
    settings_same, settings_unknown = _compare_numerical_settings(known, differs)
    starts_differ = {}
    for label, one in provenance.items():
        settings = one["numerical_settings"]
        if "value" in settings.get("starts_differ", {}):
            starts_differ[label] = settings["starts_differ"]["value"]
        for name, item in settings["settings"].items():
            if "reason_code" in item:
                unavailable.setdefault("numerical_settings." + name, {})[label] = item["reason_code"]
    by_rank = {label: {k: v for k, v in run["sidecars"].items() if k != "not_comparable"}
               for label, run in zip(labels, opened) if "sidecars" in run}
    return {
        "differs": differs,
        "same": same,
        "config_keys_same": same_config,
        "provenance": provenance, "not_comparable": unavailable,
        **({"config_not_known": config_unknown} if config_unknown else {}),
        **({"pinned_flush_not_recorded": switch_unknown} if switch_unknown else {}),
        "numerical_settings_same": settings_same,
        **({"numerical_settings_not_recorded": settings_unknown} if settings_unknown else {}),
        **({"numerical_settings_starts_differ": starts_differ} if starts_differ else {}),
        **({"numerical_settings_ranks": by_rank} if by_rank else {}),
        "no_manifest": [label for label, run in zip(labels, opened) if not isinstance(run.get("manifest"), Mapping)],
    }



def _check_of(evidence: Mapping[str, Any], kind: str) -> Mapping[str, Any] | None:
    checks = evidence.get("kind_checks")
    found = checks.get(kind) if isinstance(checks, Mapping) else None
    return found if isinstance(found, Mapping) else None


def _looked(evidence: Mapping[str, Any], kind: Any) -> str:
    """Whether one run's evidence looked for `kind`: `checked`, `not_enough_history` (checked,
    but its slowest rule has not had the records it needs), `not_configured`, `unavailable`,
    or `not_said` for evidence without `kind_checks` or a kind it does not list. For a run of
    several ranks read whole, also `history_not_stated`: checked on every judged rank, and
    some rank does not say whether it had the records it needs."""
    check = _check_of(evidence, kind) if isinstance(kind, str) else None
    if check is None:
        return "not_said"
    value = check.get("value")
    if value == "checked" and "judged_ranks" in evidence:
        from .evidence_checks import kind_history

        return {"enough": "checked", "not_enough": "not_enough_history"}.get(kind_history(check), "history_not_stated")
    if value == "checked":
        return "checked" if check.get("enough_history", True) else "not_enough_history"
    return value if isinstance(value, str) else "not_said"


def compare_checked(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    from .evidence_kinds import INCIDENT_CLASSES

    kinds = list(INCIDENT_CLASSES)
    for run in opened:
        checks = run["evidence"].get("kind_checks")
        kinds += [kind for kind in (checks if isinstance(checks, Mapping) else ()) if kind not in kinds]
    not_said = [label for label, run in zip(labels, opened) if not isinstance(run["evidence"].get("kind_checks"), Mapping)]
    said = [(label, run) for label, run in zip(labels, opened) if label not in not_said]
    differs: list[dict[str, Any]] = []
    same = 0
    for kind in kinds:
        states = {label: _looked(run["evidence"], kind) for label, run in said}
        if len(set(states.values())) <= 1:
            same += 1
            continue
        entry: dict[str, Any] = {"kind": kind, "looked": states}
        for field in ("records", "records_needed"):
            values = {label: (_check_of(run["evidence"], kind) or {}).get(field) for label, run in said}
            if any(value is not None for value in values.values()):
                entry[field] = values
        needs = next((c["needs"] for _, run in said if (c := _check_of(run["evidence"], kind)) and c.get("needs")), None)
        if needs:
            entry["needs"] = needs
        by_rank = {label: c["ranks"] for label, run in said
                   if (c := _check_of(run["evidence"], kind)) and isinstance(c.get("ranks"), Mapping)}
        if by_rank:
            entry["ranks"] = by_rank
        differs.append(entry)
    whole = {label: run["read_from"].get("judged_ranks") or [] for label, run in zip(labels, opened)
             if run["read_from"].get("all_ranks")}
    below = {label: {key: found[key] for key in ("count", "step", "ranks", "optimizer", "reason") if key in found}
             for label, run in said if isinstance(found := (_check_of(run["evidence"], "stalled_weights") or {})
                                                     .get("below_precision"), Mapping)}
    return {
        "ranks_read": {label: run["read_from"].get("rank") for label, run in zip(labels, opened)},
        **({"all_ranks_read": whole} if whole else {}),
        "differs": differs,
        "same": same if len(said) > 1 else 0,
        "not_said_by": not_said,
        **({"below_precision": below} if below else {}),
        **({"not_said_why": {label: (run["evidence"].get("kind_checks_not_stated") or {}).get("detail")
                             for label, run in zip(labels, opened)
                             if label in not_said and isinstance(run["evidence"].get("kind_checks_not_stated"), Mapping)}}
           if any(isinstance(run["evidence"].get("kind_checks_not_stated"), Mapping) for run in opened) else {}),
    }



RUN_LEVEL_KINDS = ("job_stalled", "rank_silent", "duplicate_batches", "memory_imbalance", "collective_hang",
                   "collective_desync", "traincheck_violation", "replica_activation_mismatch")
_STALL_KINDS = ("job_stalled", "rank_silent")
_COLLECTIVE_KINDS = ("collective_hang", "collective_desync")
_HANG_ASSESSMENTS = ("suspected_hang", "confirmed_hang")


def _run_level_parts(incident: Mapping[str, Any]) -> list[Any]:
    """What names one of the run's own incidents and stays the same whenever the run is read."""
    kind = incident.get("kind")
    if kind in _STALL_KINDS:
        assessment = incident.get("assessment")
        return ["hang" if assessment in _HANG_ASSESSMENTS else assessment]
    if kind in _COLLECTIVE_KINDS:
        group = incident.get("group") if isinstance(incident.get("group"), Mapping) else {}
        return [incident.get("collective"), group.get("id"), group.get("desc"), group.get("size")]
    if kind == "traincheck_violation":
        return sorted({str(v.get("display_name")) for v in incident.get("violations") or () if isinstance(v, Mapping)})
    if kind == "replica_activation_mismatch":
        return [str(block) for block in incident.get("blocks") or ()] if isinstance(incident.get("blocks"), list) else []
    return []


def incident_identity(incident: Mapping[str, Any]) -> str:
    """What makes two runs' incidents "the same": the kind and what it names, without the step.

    It is the identity the all-ranks view groups one incident across ranks by
    (`evidence._incident_identity`), with the step taken out, since two runs meet the same
    fault at different steps. For the two MoE kinds it is cut down to the layer and router:
    which experts are overloaded or starved differs from run to run on the same router, and
    each run's own experts are listed in the entry.

    The run's own kinds (`RUN_LEVEL_KINDS`) carry readings of the moment they were read (times,
    seconds since progress, severity, steps, byte counts, sequence numbers), so their identity is
    what names the fault and stays the same whenever the run is read, and the ranks they name are
    each run's own, listed in the entry (`incident_where`), as which ranks show a per-rank
    incident is: a stall (`job_stalled`, `rank_silent`) by how it stopped, a hang (suspected or
    confirmed) or a lost connection; a stuck collective (`collective_hang`, `collective_desync`)
    by the collective and its process group; `traincheck_violation` by the invariants violated;
    `replica_activation_mismatch` by the blocks whose outputs differ (its launch and group of ranks
    are each run's own); `duplicate_batches` and `memory_imbalance` by the kind alone. A
    `routing_entropy_collapse` is named by its routers, without the step it was confirmed at, as
    the attention kinds are. A `replica_drift` from the ranks' observations is named by its
    parameters and its source: its launch is each launch's own and its group of ranks each run's,
    shown in `where`.
    """
    from .evidence_common import ATTN_KINDS
    from .evidence_all_ranks import _incident_identity

    if incident.get("kind") in RUN_LEVEL_KINDS:
        return json.dumps([incident["kind"], _run_level_parts(incident)], sort_keys=True, default=str)
    kind, _, parts = json.loads(_incident_identity(incident))
    if kind == "packed_position_mismatch":
        # The policy names the violated rule. Each run has its own note and totals.
        parts = incident.get("position_policy")
    elif kind in ("packed_first_token_supervised", "packed_padding_supervised"):
        parts = []
    elif kind == "moe_imbalance" and isinstance(parts, list):
        parts = parts[:2]
    elif kind == "starved_experts" and isinstance(parts, list):
        parts = sorted({json.dumps(part[:2]) for part in parts if isinstance(part, list)})
    elif (kind in ATTN_KINDS or kind == "routing_entropy_collapse") and isinstance(parts, list) and len(parts) == 2:
        parts = parts[1]
    elif kind == "replica_drift" and incident.get("source") is not None and isinstance(parts, list):
        parts = parts[:2]
    elif isinstance(parts, dict):
        parts = {k: v for k, v in parts.items() if k not in ("step", "class")}
    return json.dumps([kind, parts], sort_keys=True, default=str)


def _name(item: Any) -> Any:
    if not isinstance(item, Mapping):
        return item
    for key in ("name", "module", "rank", "display_name"):
        if key in item:
            return item[key]
    if "expert" in item:
        return {key: item[key] for key in ("layer", "router", "expert") if key in item}
    if "router" in item:
        return item["router"]
    return dict(item)


_WHERE_LISTS = ("overloaded", "dead", "parameters", "modules", "layers", "gradients", "experts", "ranks", "missing_ranks",
                "violations", "blocks", "routers")


def incident_where(incident: Mapping[str, Any]) -> dict[str, Any]:
    """What an incident names: the MoE layer and router with its experts, and the parameters,
    modules, layers, gradients or experts. For the run's own kinds: the collective and its
    process group, how a stall stopped (`assessment`), the `category` of a batch plan, the ranks, the ranks missing (never
    connected, or not in the stuck collective) and the invariants violated. For an activation
    mismatch the group of ranks compared and the blocks whose outputs differ; for a routing
    entropy collapse of more than one router, every router besides the first; for a replica drift
    from the ranks' observations the group of ranks compared. At most eight
    names of each list, with the count beyond."""
    kind = incident.get("kind")
    where: dict[str, Any] = _ev_kinds._packed_where(incident)
    for key in ("layer", "router"):
        if incident.get(key) is not None:
            where[key] = incident[key]
    if kind in _COLLECTIVE_KINDS:
        group = incident.get("group") if isinstance(incident.get("group"), Mapping) else {}
        for key, value in (("collective", incident.get("collective")), ("group", group.get("desc") or group.get("id"))):
            if value is not None:
                where[key] = value
    if kind in _STALL_KINDS and incident.get("assessment") is not None:
        where["assessment"] = incident["assessment"]
    if kind == "batch_plan_mismatch" and incident.get("category") is not None:
        where["category"] = incident["category"]
    group_shown = kind == "replica_activation_mismatch" or (kind == "replica_drift" and incident.get("source") is not None)
    if group_shown and isinstance(incident.get("group"), list):
        where["group"] = list(incident["group"])
    for key in _WHERE_LISTS:
        if key == "routers" and not (isinstance(incident.get(key), list) and len(incident[key]) > 1):
            continue
        value = incident.get(key)
        names = list(value) if isinstance(value, Mapping) else [_name(i) for i in value] if isinstance(value, list) else None
        if names is None or not (names or key in ("overloaded", "dead")):
            continue
        where[key] = names[:_WHERE_NAMES]
        if len(names) > _WHERE_NAMES:
            where[f"{key}_count"] = len(names)
    return where


def compare_incidents(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    from .evidence_kinds import INCIDENT_CLASSES, incident_class

    groups: dict[str, dict[str, Any]] = {}
    for label, run in zip(labels, opened):
        for incident, ranks in _shown_incidents(run["evidence"]):
            group = groups.setdefault(incident_identity(incident), {"kind": incident["kind"], "runs": {}})
            step = incident.get("step") if _is_step(incident.get("step")) else None
            shown = group["runs"].get(label)
            reportable = incident.get("reportable_step") if incident.get("since_start") is True else None
            if shown is None:
                shown = group["runs"][label] = {"first_step": step, "count": 1, "where": incident_where(incident), "ranks": set(),
                                                "reportable_step": reportable}
            else:
                shown["count"] += 1
                if step is not None and (shown["first_step"] is None or step < shown["first_step"]):
                    shown.update(first_step=step, where=incident_where(incident), reportable_step=reportable)
            if ranks is not None:
                shown["ranks"].update(ranks)
    order = {kind: index for index, kind in enumerate(INCIDENT_CLASSES)}
    entries: list[dict[str, Any]] = []
    for group in groups.values():
        shown = group["runs"]
        first_steps = [s["first_step"] for s in shown.values() if s["first_step"] is not None]
        absent: dict[str, str] = {}
        for label, run in zip(labels, opened):
            if label in shown:
                continue
            looked = _looked(run["evidence"], group["kind"])
            if looked == "checked" and first_steps and run.get("last_step") is not None and run["last_step"] < min(first_steps):
                looked = "ended_before_step"
            absent[label] = looked
        own_class = incident_class(group["kind"])
        entries.append({
            "kind": group["kind"],
            "class": own_class or "unclassified",
            "in": [label for label in labels if label in shown],
            "first_step": {label: shown[label]["first_step"] for label in labels if label in shown},
            **({"reportable_step": {label: shown[label]["reportable_step"] for label in labels
                                    if label in shown and shown[label]["reportable_step"] is not None}}
               if any(s["reportable_step"] is not None for s in shown.values()) else {}),
            "where": {label: shown[label]["where"] for label in labels if label in shown},
            **({"count": {label: s["count"] for label, s in shown.items()}} if any(s["count"] > 1 for s in shown.values()) else {}),
            **({"ranks": {label: sorted(shown[label]["ranks"]) for label in labels if label in shown and shown[label]["ranks"]}}
               if any(s["ranks"] for s in shown.values()) else {}),
            "absent_from": absent,
        })
    entries.sort(key=lambda e: (min((s for s in e["first_step"].values() if s is not None), default=float("inf")),
                                order.get(e["kind"], len(order)), json.dumps(e["where"], sort_keys=True, default=str)))
    only = {label: [i for i, e in enumerate(entries) if e["in"] == [label]] for label in labels}
    other: dict[str, list[int]] = {}
    for label, run in zip(labels, opened):
        read = run["read_from"]
        if read.get("all_ranks"):
            unread = [n for n in read.get("unknown_ranks") or () if str(n) not in (read.get("capture_stopped") or {})]
            if unread:
                other[label] = unread
        elif (read.get("ranks") and len(read["ranks"]) > 1) or read.get("unknown_ranks"):
            judged_alone = str(read.get("rank")) in (read.get("capture_stopped") or {}) and read.get("judged_ranks") != []
            listed = sorted({r for r in read.get("ranks") or () if r != read["rank"]}
                            | {r for r in read.get("unknown_ranks") or () if not (judged_alone and r == read["rank"])})
            if listed:
                other[label] = listed
    return {
        "entries": entries,
        "only_in": only,
        "in_all": [i for i, e in enumerate(entries) if len(e["in"]) == len(labels)],
        "counts": {label: sum(1 for e in entries if label in e["in"]) for label in labels},
        **({"other_ranks_not_compared": other} if other else {}),
    }


def _shown_incidents(evidence: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], list[int] | None]]:
    """A run's incidents, each with the ranks that show it: from the incident groups for a run
    read on every rank (the run's own incidents, such as a stall, have no ranks of their own
    here), and with None for one rank's evidence."""
    found: list[tuple[Mapping[str, Any], list[int] | None]] = []
    if "incident_groups" in evidence:
        for group in evidence.get("incident_groups") or ():
            if isinstance(group, Mapping) and isinstance(group.get("incident"), Mapping) and "kind" in group["incident"]:
                found.append((group["incident"], [r for r in group.get("ranks") or () if _is_step(r)]))
        found += [(i, None) for i in evidence.get("run_incidents") or () if isinstance(i, Mapping) and "kind" in i]
        return found
    return [(i, None) for i in evidence.get("incidents") or () if isinstance(i, Mapping) and "kind" in i]



def where_runs_part(opened: list[Mapping[str, Any]], labels: list[str], *, read_parts: bool = True) -> dict[str, Any]:
    """Part 4: the first step, and the layer or parameter, where a series leaves two runs' own
    early agreement and stays out (`divergence.first_divergence`, which reads both runs' step
    records). The block always carries a `state` and a `detail`, which `summary_text` prints.

    `state` is the rule's own answer (`diverged`, `no_divergence`, `no_answer`), or says why it
    was not asked: `not_asked` (it is for two runs only), `no_records` (a run was given as an
    evidence file, or its records could not be read), `not_read` (`read_parts=False` and a run
    is in a server's store, whose parts are not opened then) or `ranks_differ`. It is for paired
    runs, so `no_answer` is common and correct, and no step is ever given without `diverged`.
    Of the rule's per-series table only the series that do not agree are kept: on a 700-series
    model the whole table is half a megabyte. A `.jsonl` file the job is still writing is read on
    its whole lines, as parts 2 and 3 read it; `unfinished_lines_left_out` names the runs (and
    ranks) where a line was left out, and `detail` ends by saying so.
    """
    if len(opened) != 2:
        return {"state": "not_asked", "detail": f"where runs part is answered for two runs only, and {len(opened)} were given"}
    without = [label for run, label in zip(opened, labels) if not run.get("records")]
    if without:
        return {"state": "no_records", "detail": f"where the two runs part needs both runs' step records, and {' and '.join(without)} "
                f"{'was' if len(without) == 1 else 'were'} given as an evidence file"}
    stored = [label for run, label in zip(opened, labels) if (run.get("read_from") or {}).get("kind") == "server store"]
    if stored and not read_parts:
        return {"state": "not_read", "detail": f"where the two runs part reads every step record, and the stored parts of "
                f"{' and '.join(stored)} are not opened here: use the command line"}
    if any(run["records"].get("rank") is None for run in opened):
        return _where_ranks_part(opened, labels)
    ranks = [run["records"]["rank"] for run in opened]
    if ranks[0] != ranks[1]:
        return {"state": "ranks_differ", "detail": f"where the two runs part compares one rank of each run, and rank {ranks[0]} of "
                f"{labels[0]} and rank {ranks[1]} of {labels[1]} were read"}
    for label, run in zip(labels, opened):
        if why := run["records"].get("not_read", {}).get(ranks[0]):
            return {"state": "no_answer", "detail": f"{label} rank {ranks[0]}: {why}"}
    from .divergence import divergence_summary, first_divergence

    try:
        read = [_step_records(run["records"].get("paths") or run["records"]["path"], run["records"]["rank"], run)
                for run in opened]
    except _ev_records._SelectionChanged as error:
        return {"state": "no_answer", "detail": str(error)}
    except _PartNotRead as error:
        return {"state": "no_records", "detail": f"the step records could not be read for where the runs part ({error})"}
    except MalformedRecordError:
        raise
    except (OSError, ValueError, ImportError) as error:
        return {"state": "no_records", "detail": f"the step records could not be read for where the runs part ({error})"}
    left_out = {label: [rank] for label, rank, (_, torn) in zip(labels, ranks, read) if torn}
    found = first_divergence(read[0][0], read[1][0], rank=ranks[0], resolved=True)
    lines = divergence_summary(found)
    series = found.get("series") or {}
    kept = {name: entry for name, entry in series.items() if entry.get("status") != "agrees"}
    return {
        "state": found["answer"], "detail": found["reason"] + _left_out_text(left_out, of_ranks=False), "lines": lines,
        "labels": {"a": labels[0], "b": labels[1]},
        **{key: value for key, value in found.items() if key not in ("answer", "reason", "series")},
        "series": kept, "series_agreeing": len(series) - len(kept),
        **({"unfinished_lines_left_out": left_out} if left_out else {}),
    }


def _step_selection(run, path: Path, rank: int):
    """Use the run's selection. A separate call on public open_run results can verify their surviving marks."""
    from . import evidence_status as _ev_status

    if "_selections" in run:
        return run["_selections"][rank]
    folder = path / f"rank={rank}"
    look = _ev_status._report_with_setup_order(folder)
    if look["order_unreadable"]:
        raise _ev_records._SelectionChanged(_unreadable_order_reason(look))
    evidence = run["evidence"]
    own = next((r for r in evidence.get("ranks", ()) if r["rank"] == rank), evidence)
    previous = own.get("detection", {})
    if previous.get("state") in ("current", _ev_status.CAPTURE_STOPPED_LOOK):
        marks = _ev_status._detection(look, "server", rank)
        count = previous.get("report_training_parts")
        if ((count is not None and count != look["selection"].training)
                or any(key in previous and previous[key] != marks.get(key)
                       for key in ("stored_attempt", "stored_last_step", "attempt_order"))):
            raise _ev_records._SelectionChanged(f"{folder}: the training parts or attempt order changed since opening the run")
    return look["selection"]


def _step_records(path: str | Path | list[str], rank: int,
                  run: Mapping[str, Any] | None = None) -> tuple[list[dict[str, Any]], bool]:
    """One rank's step records for part 4, as `load_records(path, rank=rank, scalars=True)` reads
    them, and whether a line that is not whole was left out: a `.jsonl` file the job is still
    writing (or one with a line torn by a killed process) is read on the lines `read_jsonl` reads,
    in the file's order, as `_open_local` reads it (`_read_local`: a whole last line with no
    newline is among them), with the attempts resolved as
    `load_records` resolves them. A list is a rank's several files: every attempt of each, in
    that order, then resolved together (lane V4, CLI-13): part 4 opens a rank's files again for its series, in the
    same attempts' order as `_rank_reading` (`attempt_order_report`), and takes no end from them. The scalar-only
    records are among them,
    in their place, resolved with the training records' cutoffs: `first_divergence` reads them as
    series points (WAVE_AL_CONTRACT.md Q8 a).

    Either way the records come with each rank's attempts oldest first (`in_attempt_order`), one
    attempt's in the order read, so the order `first_divergence` reads from them is the whole
    stream's: once a rollback has left out every training record of an older attempt, its late
    scalar-only point would otherwise come after the newer attempt's records and stand (BUG-20)."""
    from .evidence_records import _load_counted, resolve_attempts_across, run_of

    if run and run["read_from"]["kind"] == "server store":
        selection = _step_selection(run, Path(path), rank)
        return _in_stream_order(_ev_records._ordered_records(Path(path), rank, selection, scalars=True)), False
    several = isinstance(path, (list, tuple))
    parts = path if several else [path]
    per_file: list[list[dict[str, Any]]] = []
    seen: set[str] = set()
    torn = False
    for one in parts:
        found, left_out = _load_counted(one, rank, scalars=True)
        torn = torn or bool(left_out)
        per_file.append(_not_read_yet(found, seen) if several else found)
    if run and run["read_from"]["kind"] == "local records":
        rows = [r for group in per_file for r in group]
        if len({run_of(r) for r in rows}) > 1:
            return rows, torn  # first_divergence names both owners, even across a rollback.
        expected = (run["records"].get("record_id", run["run_id"]) if run["read_from"].get("all_ranks")
                    else run["evidence"].get("run_id") or "")
        if why := _ev_records._other_run(rows, expected, Path(parts[0])):
            raise _runs_find.RunLookupError(why)
    return (resolve_attempts_across(per_file) if several else _in_stream_order(per_file[0])), torn


def _in_stream_order(every: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`resolve_attempts(every)`, the records it keeps with each rank's attempts in the order they
    first appear in `every` (`attempts_first_seen`), oldest first: the same records `load_records`
    keeps, in the order `resolve_attempts_across` gives a rank's several files."""
    from .evidence_records import attempts_first_seen, in_attempt_order, resolve_attempts

    order = attempts_first_seen(every)
    return resolve_attempts(in_attempt_order(every, order), order=order)


def _left_out_text(left_out: Mapping[str, list[int]], *, of_ranks: bool) -> str:
    """The sentence part 4's `detail` ends with when a line that is not whole was left out."""
    if not left_out:
        return ""
    whose = " and ".join(f"{label}'s records" + (f" ({_rank_text(ranks)})" if of_ranks else "")
                         for label, ranks in left_out.items())
    return f" A line that is not whole was left out of {whose}: the run{'s' if len(left_out) > 1 else ''} may still be going."


def _where_ranks_part(opened: list[Mapping[str, Any]], labels: list[str]) -> dict[str, Any]:
    """Part 4 for runs read on every rank: rank r of one run against rank r of the other, for
    each rank, by the same rule as for one rank. Nothing is made across ranks. Runs whose
    ranks differ are not compared: a rank's share of the data depends on how many there are.

    The answer is the earliest divergence over the ranks (the lowest rank on a tie), with the
    keys one rank's answer has, read from that rank; `no_divergence` only when every rank
    says so; else `no_answer`, naming the ranks without one. `by_rank` has each rank's answer
    in brief: a rank without an answer carries its reason when it is not the chosen rank's.

    A rank whose step records cannot be read, in either run, is left out with why
    (`ranks_not_read`, and `detail` names it) and the other ranks are still compared: one torn
    part never ends part 4 for every rank (lane V4, CLI-08). A rank whose parts were already
    found unreadable or empty when the run was opened (`records["not_read"]`) is not read again.
    `no_records` only when no rank could be read in both runs.
    """
    from .divergence import divergence_summary, first_divergence

    paths: list[dict[int, Any]] = []
    sets: list[list[int]] = []
    not_read: dict[int, list[str]] = {}
    for label, run in zip(labels, opened):
        for rank, why in sorted((run["records"].get("not_read") or {}).items()):
            not_read.setdefault(rank, []).append(f"{label}: {why}")
    for run in opened:
        records = run["records"]
        own = dict(records["ranks"]) if records.get("rank") is None else {records["rank"]: records["path"]}
        paths.append(own)
        listed = run["read_from"].get("ranks") if records.get("rank") is None else None
        sets.append(sorted(set(listed or ()) | set(own)))
    if sets[0] != sets[1]:
        return {"state": "ranks_differ", "ranks": {labels[0]: sets[0], labels[1]: sets[1]},
                "detail": f"where the two runs part compares each rank with the same rank of the other run, and {labels[0]} "
                          f"has {_rank_text(sets[0])} where {labels[1]} has {_rank_text(sets[1])}: with other ranks a rank reads another share of the data, so no rank is "
                          "compared"}
    without = {rank: [label for label, own in zip(labels, paths) if rank not in own] for rank in sets[0]
               if rank not in not_read}
    without = {rank: missing for rank, missing in without.items() if missing}
    compared = [rank for rank in sets[0] if rank not in without and rank not in not_read]
    answers: dict[int, dict[str, Any]] = {}
    summaries: dict[int, str] = {}
    torn_in: dict[str, list[int]] = {}
    for rank in compared:
        read = []
        for label, own, run in zip(labels, paths, opened):
            try:
                read.append(_step_records(own[rank], rank, run))
            except _PartNotRead as error:
                not_read.setdefault(rank, []).append(f"{label}: its step records could not be read ({error})")
            except MalformedRecordError:
                raise
            except (OSError, ValueError, ImportError) as error:
                not_read.setdefault(rank, []).append(f"{label}: its step records could not be read ({error})")
        if rank in not_read:
            del read
            continue
        for label, (_, torn) in zip(labels, read):
            if torn:
                torn_in.setdefault(label, []).append(rank)
        pair = [records for records, _ in read]
        del read
        found = first_divergence(pair[0], pair[1], rank=rank, resolved=True)
        summaries[rank] = divergence_summary(found)
        series = found.get("series") or {}
        answers[rank] = {**found, "series": {name: e for name, e in series.items() if e.get("status") != "agrees"},
                         "series_agreeing": sum(1 for e in series.values() if e.get("status") == "agrees")}
        del pair
    unread = {rank: "; ".join(why) for rank, why in sorted(not_read.items())}
    unread_text = ("" if not unread else f" Not read: {_rank_text(sorted(unread))} ("
                   + "; ".join(f"rank {rank}: {why}" for rank, why in list(unread.items())[:8]) + ").")
    if not answers:
        found = {"state": "no_records", **({"ranks_without_records": without} if without else {}),
                 **({"ranks_not_read": unread} if unread else {})}
        if unread:
            return {**found, "detail": "where the two runs part needs both runs' step records of a rank, and no rank's "
                                       "could be read in both" + unread_text}
        return {**found, "detail": "where the two runs part needs both runs' step records of a rank, and no rank has "
                                   "them in both"}
    diverged = [r for r, found in answers.items() if found["answer"] == "diverged"]
    unanswered = [r for r, found in answers.items() if found["answer"] == "no_answer"]

    def step(rank: int) -> float:
        value = (answers[rank].get("divergence") or {}).get("step")
        return value if _is_step(value) else float("inf")

    if diverged:
        picked = min(diverged, key=lambda r: (step(r), r))
        state = "diverged"
        detail = (f"on rank {picked}, earliest of the {len(diverged)} of {len(answers)} ranks that part: "
                  f"{answers[picked]['reason']}")
    elif unanswered:
        picked = unanswered[0]
        state = "no_answer"
        detail = (f"no answer on {_rank_text(unanswered)} of the {len(answers)} compared"
                  + (", and no divergence on the others" if len(unanswered) < len(answers) else "")
                  + f"; rank {picked}: {answers[picked]['reason']}")
    else:
        picked = min(answers)
        state = "no_divergence"
        detail = f"no divergence on any of the {len(answers)} ranks compared; rank {picked}: {answers[picked]['reason']}"
    if without:
        detail += (f" Not compared: {_rank_text(sorted(without))}, with no step records yet in "
                   + "; ".join(f"rank {rank}: {' and '.join(missing)}" for rank, missing in sorted(without.items())[:8]) + ".")
    detail += unread_text
    left_out = {label: torn_in[label] for label in labels if label in torn_in}
    detail += _left_out_text(left_out, of_ranks=True)
    chosen = answers[picked]
    brief = []
    for rank, found in answers.items():
        item: dict[str, Any] = {"rank": rank, "answer": found["answer"]}
        if found["answer"] == "diverged":
            item.update(step=(found.get("divergence") or {}).get("step"), series=(found.get("divergence") or {}).get("series"))
        elif found["answer"] == "no_answer" and (rank == picked or found["reason"] != chosen["reason"]):
            item["reason"] = found["reason"]
        brief.append(item)
    return {
        "state": state, "detail": detail,
        "lines": f"On rank {picked}: {summaries[picked]}",
        "labels": {"a": labels[0], "b": labels[1]},
        **{key: value for key, value in chosen.items() if key not in ("answer", "reason")},
        "ranks_compared": sorted(answers),
        **({"ranks_without_records": without} if without else {}),
        **({"ranks_not_read": unread} if unread else {}),
        "by_rank": brief,
        **({"unfinished_lines_left_out": left_out} if left_out else {}),
    }



def _ev_budget() -> Any:
    from .evidence_status import STATUS_RECHECK_BUDGET_SECONDS, status_wait_budget

    return status_wait_budget(STATUS_RECHECK_BUDGET_SECONDS)


def compare_runs(*runs: str | Path, source: str | Path | None = None, project: str | None = None,
                 rank: int | None = None, paths: bool = True, read_parts: bool = True) -> dict[str, Any]:
    """Compare two or more runs and return the result (see the module's text). Nothing is written.

    Each of `runs` is a run ID or a name at `source` (default `tensorquill-out`), or a path.
    Local setup history includes rank-zero starts visible only in scalar records or shared
    files. With `read_parts=False` step histories in a server store stay unavailable, including
    when the server judgment is current.
    `project` narrows a name to one project. `rank` is the one rank read of every run
    (default: every rank of each run; a run of one rank is read on the rank it has). `paths=False` takes IDs and names only. `read_parts=False`
    refuses a run in a server's store whose report is not current; otherwise its parts are read
    and judged here.
    Raises `runs.RunLookupError` (a `ValueError`) for a run that is not found, a name that fits
    several runs, or fewer than two runs.
    """
    if len(runs) < 2:
        raise _runs_find.RunLookupError("compare needs at least two runs")
    with _ev_budget():
        listings = {}
        opened = [_open_run(wanted, source, project, rank, paths, read_parts, listings, keep_selection=True)
                  for wanted in runs]
    seen: dict[tuple[str, str], int] = {}
    for index, run in enumerate(opened):
        key = (str(run["run_id"]), run["read_from"]["path"])
        if key in seen:
            raise _runs_find.RunLookupError(
                f"{runs[seen[key]]!r} and {runs[index]!r} are the same run ({run['run_id']}): nothing to compare")
        seen[key] = index
    labels = _labels(len(opened))
    result: dict[str, Any] = {
        "view": COMPARE_VIEW,
        "view_version": COMPARE_VIEW_VERSION,
        "written_at_ms": int(time.time() * 1000),
        "runs": [{
            "label": label, "asked_for": str(wanted), **run["block"],
            "has_manifest": isinstance(run.get("manifest"), Mapping),
            "run_state": (run["evidence"].get("run_state") or {}).get("state"),
            "last_step": run["last_step"],
            **{key: run["evidence"][key] for name in ("passes", "expert_parameters", "retention", "training_diagnostics", "integrity", "numerical_health")
               for key in (name, name + "_by_rank") if read_parts and key in run["evidence"]},
            "incidents": len([i for i in run["evidence"].get("incidents") or () if isinstance(i, Mapping)]),
            "rank_count": (len(run["read_from"]["ranks"]) if run["read_from"].get("ranks")
                           and not run["read_from"].get("ranks_not_counted") else None),
            "read_from": run["read_from"],
            **({"dropped_rows": run["dropped_rows"]} if run.get("dropped_rows") else {}),
            **({"refused_batches": run["refused_batches"]} if run.get("refused_batches") else {}),
            **({"rows_not_newer": run["rows_not_newer"]} if run.get("rows_not_newer") else {}),
            **({"status_clock": clock} if (clock := _runs_rows._status_clock_cell(run["evidence"])) else {}),
        } for label, wanted, run in zip(labels, runs, opened)],
        "setup": compare_setup(opened, labels),
        "checked": compare_checked(opened, labels),
        "incidents": compare_incidents(opened, labels),
        "divergence": where_runs_part(opened, labels, read_parts=read_parts),
    }
    result["summary"] = summary_text(result)
    return result


_LOOKED_TEXT = {
    "checked": "checked",
    "not_enough_history": "checked, not yet with enough history",
    "not_configured": "not configured",
    "unavailable": "unavailable",
    "not_said": "not said",
    "history_not_stated": "checked, without saying whether it had enough history on every rank",
}
def _rank_text(ranks: list[int]) -> str:
    from .evidence_common import _rank_ranges

    return f"rank{'s' if len(ranks) != 1 else ''} {_rank_ranges(ranks, 8)}"


_ABSENT_TEXT = {
    "checked": "{run} checked this kind and found none",
    "not_enough_history": "{run} checked this kind without enough history yet, so its silence is not a \"none\"",
    "not_configured": "{run} did not look: the kind is not configured there",
    "unavailable": "{run} did not look: the kind was unavailable there",
    "not_said": "{run}'s evidence does not say whether it looked",
    "ended_before_step": "{run} ended before this step",
    "history_not_stated": "{run} checked this kind on every rank, and some rank does not say whether it had enough "
                          "history, so its silence is not a \"none\"",
}


def _value(value: Any) -> str:
    return "not set" if value is None else json.dumps(value, default=str) if not isinstance(value, str) else repr(value)


def _where_text(where: Mapping[str, Any]) -> str:
    parts = []
    if "train_mb" in where:
        parts.extend(f"{label} {where[key]}" for key, label in (("rank", "rank"), ("attempt", "attempt"),
                     ("train_mb", "training microbatch"), ("mb", "note")) if key in where)
    if "layer" in where or "router" in where:
        parts.append(" ".join(str(x) for x in (f"layer {where['layer']}" if "layer" in where else None,
                                               f"router {where['router']}" if "router" in where else None) if x))
    for key in ("collective", "group", "assessment", "category"):
        if where.get(key) is not None:
            value = where[key]
            parts.append(f"{key} {', '.join(map(str, value)) if isinstance(value, list) else value}")
    for key in _WHERE_LISTS:
        if where.get(key):
            more = where.get(f"{key}_count")
            names = ", ".join(str(n) if not isinstance(n, Mapping) else json.dumps(n, sort_keys=True) for n in where[key])
            parts.append(f"{key.replace('_', ' ')} {names}" + (f" and {more - len(where[key])} more" if more else ""))
    return "; ".join(parts)


def summary_text(result: Mapping[str, Any]) -> str:
    runs = result["runs"]
    labels = [run["label"] for run in runs]
    lines = [f"Comparing {len(runs)} runs"]
    for run in runs:
        read = run["read_from"]
        if read.get("all_ranks"):
            judged, unknown = read.get("judged_ranks") or [], read.get("unknown_ranks") or []
            from .evidence_status import capture_stopped_words, judged_to_stop_words

            stopped = read.get("capture_stopped") or {}
            others = [n for n in unknown if str(n) not in stopped]
            rank = (f"all {len(read['ranks'])} ranks" if not unknown
                    else f"{len(judged)} of {len(read['ranks'])} ranks ("
                    + "; ".join([*([f"{_rank_text(others)} not judged"] if others else []),
                                 *([capture_stopped_words(stopped)] if stopped else []),
                                 *([said] if (said := judged_to_stop_words(read.get("judged_to_stop"))) else [])]) + ")")
            if read.get("ranks_not_counted"):
                rank = (f"{len(judged)} of {len(read['ranks']) + read['ranks_not_counted']:,} ranks "
                        f"({read['ranks_not_counted']:,} beyond the ranks read are not judged)")
            of = ""
        else:
            rank = f"rank {read['rank']}" if read.get("rank") is not None else "one rank"
            of = f" of {len(read['ranks'])}" if read.get("ranks") and len(read["ranks"]) > 1 else ""
            stop = (read.get("capture_stopped") or {}).get(str(read.get("rank")))
            if isinstance(stop, Mapping) and read.get("judged_ranks") != []:
                from .evidence_status import capture_stopped_words

                of += f" ({capture_stopped_words({read['rank']: stop})})"
            elif read.get("unknown_ranks"):
                why = (read.get("unknown_why") or {}).get(read["rank"], "no current report")
                if isinstance(stop, Mapping) and str(why).find("capture stopped") < 0:
                    from .evidence_status import capture_stopped_words

                    why = f"{why}; {capture_stopped_words({read['rank']: stop})}"
                of += f" (not judged: {why})"
        lines.append(
            f"  {run['label']}  {run['name']} (run ID {run['run_id']}, project {run['project']}): "
            f"{run['run_state'] or 'state unknown'}, "
            + (f"last step {run['last_step']}, " if run["last_step"] is not None else "")
            + f"{run['incidents']} incident{'s' if run['incidents'] != 1 else ''}; {rank}{of} from {read['path']}"
            + (" (a line that is not whole was left out: the run may still be going)" if read.get("unfinished_lines_left_out") else "")
        )
        from . import evidence_diagnostics as _ev_diagnostics

        lines.extend(f"      {line}" for line in _ev_diagnostics.lines({**run, "rank": read.get("rank")}))
        if run.get("dropped_rows"):
            lines.append(f"      {run['label']}: {_runs_not_stored._dropped_text(run['dropped_rows'])}")
        if run.get("refused_batches"):
            lines.append(f"      {run['label']}: {_runs_not_stored._refused_text(run['refused_batches'])}")
        if run.get("rows_not_newer"):
            lines.append(f"      {run['label']}: {_runs_not_stored._not_newer_text(run['rows_not_newer'])}")
        if isinstance(run.get("status_clock"), Mapping):
            lines.append(f"      {run['label']}: {run['status_clock'].get('detail')}")

    setup = result["setup"]
    lines.append(f"1. Setup: {len(setup['differs'])} difference{'s' if len(setup['differs']) != 1 else ''}")
    if gaps_count := len(setup["not_comparable"]):
        lines[-1] += f", {gaps_count} field{'s' if gaps_count != 1 else ''} not comparable across all runs"
    partial_config = set()
    for item in setup["differs"]:
        field = item["field"]
        if field.startswith("config.") and any(label in item["values"] and why != "not_declared"
                                               for label, why in setup["not_comparable"].get(field, {}).items()):
            partial_config.add(field)
        unread, cut = item.get("not_read_in") or {}, item.get("cut_from_length") or {}
        lines.append(f"   {item['field']}: " + ", ".join(
            f"{label} not read ({unread[label]})" if label in unread else
            f"{label} not declared" if label in item.get("not_set_in", ()) else
            f"{label} null" if item["field"].startswith("config.") and value is None else
            f"{label} {_value(value)}" + (f" (the first characters of {cut[label]:,})" if label in cut else "")
            for label, value in item["values"].items()))
    for field, gaps in setup["not_comparable"].items():
        if field.startswith("config.") or field in ("python_version", "role", "readers", "git", "dataset"):
            limit = "not fully comparable" if field in partial_config else "not comparable"
            lines.append(f"   {field} {limit} in " + ", ".join(f"{k} ({v})" for k, v in gaps.items()))
    for label, facts in setup["provenance"].items():
        datasets = facts["datasets"]
        for event in datasets.get("value", ()):
            where = f"{label} rank {event['rank']} attempt {event['attempt']}"
            step = event["first_observed_step"]
            revision = event["revision"]
            if "value" in revision:
                lines.append(f"   {where} first recorded revision {revision['value']!r} at step {step}"
                             f" (steps before {step} unknown for this revision)")
            else:
                lines.append(f"   {where} dataset at step {step} ({revision['reason_code']})")
        if datasets.get("revision_changed"):
            lines.append(f"   {label} dataset revision changed")
        settings = facts["numerical_settings"]
        if settings.get("rank_divergence", {}).get("reason_code") == "streamed_rank_settings_unavailable":
            lines.append(f"   {label} streamed_rank_settings_unavailable (the store has incomplete rank settings)")
    for key in setup["config_keys_same"]:
        value = next((one["config"]["value"][key] for label, one in setup["provenance"].items()
                      if key in one["config"].get("value", {})
                      and label not in setup["not_comparable"].get("config." + key, {})), None)
        if isinstance(value, dict) and value.get("_tq_truncated") is True:
            lines.append(f"   config.{key} same by type, length and sha256 ({value['sha256']})")
    if setup.get("config_not_known"):
        lines.append(f"   the config of {', '.join(setup['config_not_known'])} was left out at the manifest size "
                     "limit and cannot be compared")
    if setup["no_manifest"]:
        lines.append(f"   no run manifest for {', '.join(setup['no_manifest'])}: "
                     "its setup is not known and is left out of the differences")
    if setup.get("pinned_flush_not_recorded"):
        lines.append(f"   pinned_flush not recorded for {', '.join(setup['pinned_flush_not_recorded'])}: its manifest was "
                     "written before TensorQuill recorded the switch, so it is left out of the differences")
    if setup.get("numerical_settings_not_recorded"):
        lines.append(f"   numerical settings not recorded for {', '.join(setup['numerical_settings_not_recorded'])}: "
                     "its manifest was written before TensorQuill recorded them, so they are left out of the "
                     "differences")
    for label, found in (setup.get("numerical_settings_starts_differ") or {}).items():
        kept = found["earlier_starts"]
        notes = [f"{kept} earlier start{'s' if kept != 1 else ''} kept"]
        if found.get("earlier_starts_left_out"):
            notes.append(f"{found['earlier_starts_left_out']} more left out")
        if found.get("earlier_starts_not_recorded"):
            notes.append("one recorded before the settings were")
        lines.append(f"   {label}'s own starts differ in their numerical settings: "
                     f"{', '.join(found['settings']) or 'none of those kept'} ({'; '.join(notes)}); "
                     "it is compared by its latest start")
    for label, found in (setup.get("numerical_settings_ranks") or {}).items():
        for item in found.get("differ") or ():
            lines.append(f"   {label}'s rank {item['rank']} differs from its rank 0 in its numerical settings: "
                         f"{', '.join(item['settings'])}")
        settings = setup["provenance"][label]["numerical_settings"]
        fact = settings.get("local_rank_settings") or settings.get("rank_divergence", {})
        local = fact["value"] if isinstance(fact.get("value"), Mapping) else fact
        for rank, failures in local.get("not_comparable", {}).items():
            for name, item in failures.items():
                lines.append(f"   {label}'s rank {rank} vs rank 0, {name} not compared: "
                             f"{item.get('detail', item['reason_code'])} (rank {item['rank']})")
        if found.get("not_recorded"):
            missing = found["not_recorded"]
            lines.append(f"   numerical settings of {label}'s rank{'s' if len(missing) != 1 else ''} "
                         f"{', '.join(map(str, missing))} not recorded (no settings file beside "
                         f"{'their' if len(missing) != 1 else 'its'} records): only rank 0's are compared there")

    checked = result["checked"]
    whole = checked.get("all_ranks_read") or {}
    ranks = ", ".join(f"{label} rank {rank}" if rank is not None else
                      f"{label} {_rank_text(whole[label])}" if label in whole else f"{label} one rank"
                      for label, rank in checked["ranks_read"].items())
    lines.append(f"2. What was checked: {len(checked['differs'])} kind{'s' if len(checked['differs']) != 1 else ''} differ"
                 f"{'s' if len(checked['differs']) == 1 else ''} ({ranks})")
    for item in checked["differs"]:
        states = []
        for label, state in item["looked"].items():
            text = _LOOKED_TEXT.get(state, state)
            records, needed = (item.get("records") or {}).get(label), (item.get("records_needed") or {}).get(label)
            if state in ("checked", "not_enough_history") and records is not None and needed is not None:
                text += f" ({records} of the {needed} records its slowest rule needs)" if state == "not_enough_history" else f" ({records} records)"
            within = (item.get("ranks") or {}).get(label)
            if within:
                text += " (" + ", ".join(f"{_LOOKED_TEXT.get(value, value)} on {_rank_text(ranks)}" for value, ranks in within.items()) + ")"
            states.append(f"{text} in {label}")
        lines.append(f"   {item['kind']}: " + "; ".join(states))
    from .evidence_summary import optimizer_words

    for label, found in (checked.get("below_precision") or {}).items():
        ranks = found.get("ranks") or ()
        lines.append(f"   stalled_weights in {label}: {found.get('count')} weight(s) held as 16-bit floats unchanged from step"
                     f" {found.get('step')}{f' on {_rank_text(ranks)}' if ranks else ''}, shown and not an incident"
                     f" ({found.get('reason')}; {optimizer_words(found.get('optimizer'))})")
    if checked["not_said_by"]:
        lines.append(f"   the evidence of {', '.join(checked['not_said_by'])} does not say what was checked")
        for label, why in (checked.get("not_said_why") or {}).items():
            if why:
                lines.append(f"      {label}: {why}")

    incidents = result["incidents"]
    entries = incidents["entries"]
    counts = [f"{len(incidents['only_in'][label])} in {label} only" for label in labels]
    some = len(entries) - sum(len(v) for v in incidents["only_in"].values()) - len(incidents["in_all"])
    counts.append(f"{len(incidents['in_all'])} in {'both' if len(labels) == 2 else 'all'}")
    if some:
        counts.append(f"{some} in some")
    lines.append("3. Incidents: " + ", ".join(counts))
    for entry in entries:
        shown = entry["in"]
        if len(shown) == len(labels):
            head = "both" if len(labels) == 2 else "all"
        else:
            head = (", ".join(shown) + " only") if len(shown) == 1 else ", ".join(shown)
        on = entry.get("ranks") or {}
        since = entry.get("reportable_step") or {}
        steps = ", ".join((f"{label} step {step}" if step is not None else f"{label} (no step)")
                          + (f" (collapsed since step {step}, reportable at step {since[label]})" if label in since else "")
                          + (f" (on {_rank_text(on[label])})" if label in on else "")
                          for label, step in entry["first_step"].items())
        first = entry["where"][shown[0]]
        where = _where_text(first)
        lines.append(f"   {head}: {entry['kind']} ({entry['class']}), first at {steps}" + (f": {where}" if where else ""))
        for label in shown[1:]:
            if entry["where"][label] != first:
                lines.append(f"      in {label}: {_where_text(entry['where'][label])}")
        for label, why in entry["absent_from"].items():
            lines.append("      " + _ABSENT_TEXT.get(why, "{run}: " + why).format(run=label))
    other = incidents.get("other_ranks_not_compared")
    if other:
        lines.append("   incidents on other ranks were not compared: " + "; ".join(
            f"{label} ranks {', '.join(map(str, ranks))}" for label, ranks in other.items())
            + (" (not judged: no current report or evidence)" if any(
                run["read_from"].get("all_ranks") or run["read_from"].get("unknown_ranks")
                for run in runs if run["label"] in other) else ""))
    lines.append(f"4. Where the runs part: {result['divergence']['detail']}")
    from .evidence_common import one_line

    return "\n".join(one_line(line) for line in lines)



def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="tensorquill compare", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="RUN", help="a run ID or name at --source, or a path "
                        "(a .jsonl capture, a run folder of a server's store, or one rank's evidence.json)")
    parser.add_argument("--source", type=Path, default=Path(_runs_find.DEFAULT_SOURCE),
                        help=f"where IDs and names are looked up: a folder of local files or a server's store "
                        f"(default: {_runs_find.DEFAULT_SOURCE})")
    parser.add_argument("--project", help="look a name up in this project only")
    parser.add_argument("--rank", type=int, help="read this one rank of every run (default: every rank)")
    parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT),
                        help=f"where the comparison is written (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args(argv)
    if is_records_path(args.output) or args.output.exists() and any(
            Path(run).exists() and args.output.samefile(run) for run in args.runs):
        parser.error(f"-o {args.output} names a records file or an input: the comparison is never written over records")
    try:
        result = compare_runs(*args.runs, source=args.source, project=args.project, rank=args.rank)
    except MalformedRecordError:
        raise
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    from .evidence_records import write_evidence

    written = write_evidence(result, args.output)
    print(result["summary"])
    print(f"wrote comparison -> {written}")
