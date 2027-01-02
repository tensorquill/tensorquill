"""The run a report of a folder of records files is made of (`tensorquill report <folder> [--run RUN_ID] [--rank N]`),
and what the report reads of it.

The runs of a folder are the run IDs its records hold, each records file read for the run IDs and ranks of its lines
as the run listing reads them (the last megabyte parsed, the part before it scanned): a file's name only finds the
file. A file that cannot be read is a file of the run and rank its name names when the folder's records hold that run
(the all-ranks reading then says the rank was not read); otherwise its run is not known. A run is chosen only where
there is one to choose: a folder whose records hold one run ID, and that holds no file of an unknown run, is that run;
any other folder is refused until `--run` names one by its whole run ID, byte for byte (no prefix, no name, no other
case of letters), and each run is listed by its ID, name, project, the time its manifest says it was created and the
time its latest attempt started, sorted by run ID and never by time, and each file of an unknown run by its name and
why it could not be read. This rule is the report's own: the evidence command still reads the run written to last.

A run's ranks are the ranks its records hold. A rank's file is its file named `<run_id>.rank<N>.jsonl`, else another
file whose name names a rank, else the first by name. Every other file whose name names a rank (a second writer's
`<run_id>.rank<N>.<pid>.jsonl`, or a file named for another run or rank) is another writer of the rank, so the
all-ranks reading holds the rank out as `rank_collision`, the files named, and judges none of them, whichever name
sorts first; a file whose name names no rank (a resumed job that wrote another file) is one more file of the rank,
read with it as the run listing and the evidence command read it. A file whose records hold a run ID its name does
not, or a rank its name does not, is listed under `file_name_disagreements` in the report of every run its name or its
records name.

The reading (`_folder_report`): the all-ranks view of the folder (`evidence_all_ranks._records_read`, the run given),
each rank's training records judged once, by the function the report of one rank's file judges it with
(`evidence_report._judged`); its scalar-only records are kept from that same reading for the attempts and
evaluations. The records of each rank held out are read separately for how far they reach. The run's membership
(the names of the files its records are in) and every file the reading reads are stamped before the run and its
manifest are read again and after the reading: each records file,
its end marker, stop notice and rank settings file (the settings compared inside the reading), and the run's manifest.
When one changed, or a file joined or left the run, everything is read once more; when that happens again the report
says so and names the files. The folder is listed once to choose the run and twice a reading (before, for the
manifest, and after, for the membership).

Every name is private. Imports the standard library and the package's own modules that import no optional package.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

from .runs_ranks import _expanded_roles, _file_roles, _ordering_files, _recorded, _participating_files

from . import evidence_common as _ev_common
from . import manifest as _manifest


def _said(value: Any) -> str:
    """A value of the run as one line of a terminal: through the sanitizer, then `one_line`."""
    if value is None:
        return "not recorded"
    return _ev_common.one_line(_manifest.sanitize_text(str(value)))


def _misnamed_said(rank: int, names: list[str]) -> str:
    """Why a rank whose records are also in a file named for another run or rank is held out (`rank_collision`)."""
    return (f"rank {rank}'s records are in {'two' if len(names) == 2 else len(names)} files ({', '.join(names)}): a"
            " file's name names another run or rank than the records it holds, so they are refused and not combined,"
            " and the rank is not judged")


def collision_refused(run: Mapping[str, Any], rank: int) -> str | None:
    """Why the readers of one rank of a folder refuse `rank` of `run` (`_folder_runs`), when another writer also wrote
    it (a second process's `<run_id>.rank<N>.<pid>.jsonl`, or a file named for another run or rank that holds its
    records): the all-ranks reading's own reason (`evidence_all_ranks.collision_said`), which holds such a rank out
    and judges it from none of its files, and how one process's records can be read. None for any other rank."""
    from . import evidence_all_ranks as _ev_all_ranks

    others = (run.get("other_writers") or {}).get(rank)
    if not others:
        return None
    if misnamed := (run.get("misnamed") or {}).get(rank):
        said = _misnamed_said(rank, [_said(name) for name in misnamed])
    else:
        files = run.get("files") or {}
        said = _ev_all_ranks.collision_said(rank, ", ".join(
            _said(p.name) for p in ([Path(files[rank])] if rank in files else []) + [Path(p) for p in others]))
    return f"{said}. To read one process's records, give its file alone"


def _unavailable_owner(name):
    """A canonical candidate limits its named run. A bare candidate could belong to any local run."""
    from .sink import records_file_parts

    named = records_file_parts(name)
    return named[0] if named is not None else None


def _unread_limits(unknown: list[tuple[str, str]], field: str, run_id: str) -> list[dict[str, Any]]:
    """The source limitations of the files of a folder that could not be read and whose run is not known (`_folder_runs`):
    each may hold any run's records, so none of them is in the report."""
    return [{"section": "scope", "field": field, "reason": "not_read",
             "detail": f"its file {name} could not be read just now ({why}), so the run its records hold is not known and"
                       " none of them is in this report"} for name, why in unknown
            if _unavailable_owner(name) in (None, run_id)]


def _unread_reason(error: OSError) -> str:
    """Why a file could not be read, without its path."""
    return f"{type(error).__name__}: {error.strerror or 'not readable'}"


def _folder_runs(folder: Path) -> tuple[list[dict[str, Any]], list[tuple[str, str]]] | None:
    """The runs the records of `folder` hold, sorted by run ID, each as the run listing gives a local run (`run_id`,
    `source`, `path`, `files` by rank, `other_writers` and `more_files` by rank, `manifest`) with `latest_attempt` and
    `file_name_disagreements`, and the files that could not be read whose run is not known, with why; None when
    `folder` is not a folder of records files (`runs.records_folder_runs`) and holds no records file it cannot read.
    A file that cannot be read is a file of the run and rank its name names when the folder's records hold that run,
    so the all-ranks reading reads it and says it was not read; otherwise its run is not known."""
    from .runs_find import _has_primary, _local_entries, _setup_inputs

    unavailable = {}
    records, _, _ = _local_entries(folder, unavailable, standalone=True)
    scanned = {path: _recorded(path) for path in records}
    if not unavailable and not _has_primary(records) and not any(found.error for found in scanned.values()):
        return None
    runs, unknown = _by_identity(folder, scanned)
    _setup_inputs(runs, (p for p in records if not scanned[p].error))
    # A failed classification establishes neither a writer nor a rank.
    unknown.extend((path.name, _unread_reason(error)) for path, error in sorted(unavailable.items()))
    for run in runs:
        run["observations"] = scanned
    return runs, unknown


def _by_identity(folder: Path, scanned: dict, *, receipt=None) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Group each record file by its observed run and rank, identifying competing writers before selection."""
    from . import evidence_records as _ev_records
    from . import sink as _sink
    from .sink import records_file_parts

    files = sorted(scanned)
    unreadable = {path: _unread_reason(read.error) for path, read in scanned.items() if read.error}
    held: dict[str, dict[Path, set[int]]] = {}
    disagree: list[tuple[set[str], dict[str, Any]]] = []
    for path in files:
        if path in unreadable:
            continue
        by_rank = scanned[path].owners
        if not by_rank and (noticed := _sink._stop_notice_names(path, receipt)) is not None:
            held.setdefault(noticed[0], {}).setdefault(path, set()).add(noticed[1])
        for rank, ids in sorted(by_rank.items()):
            for run_id in ids - {""}:
                held.setdefault(run_id, {}).setdefault(path, set()).add(rank)
        named = records_file_parts(path)
        run_ids = sorted({i for ids in by_rank.values() for i in ids if i})
        ranks = sorted(by_rank)
        if named is not None and by_rank and (run_ids != [named[0]] or ranks != [named[1]]):
            disagree.append(({named[0], *run_ids}, {"file": path.name, "named_run_id": named[0],
                                                    "named_rank": named[1], "recorded_run_ids": run_ids,
                                                    "recorded_ranks": ranks}))
    unknown: list[tuple[str, str]] = []
    for path, why in unreadable.items():
        parts = records_file_parts(path)
        if parts is not None and parts[0] in held:
            held[parts[0]].setdefault(path, set()).add(parts[1])
        else:
            unknown.append((path.name, why))
    runs = []
    for run_id in sorted(held):
        roles = _file_roles(run_id, held[run_id])
        latest = max((scanned[p].latest.get(run_id, 0) for p in _ordering_files(roles)), default=0)
        own = roles["files"]
        first = own[min(own)] if own else min(held[run_id])
        manifest = (_ev_records._records_manifest(folder / f"{run_id}{_manifest.MANIFEST_SUFFIX}", run_id, receipt)
                    if "/" not in run_id and "\\" not in run_id and run_id not in (".", "..") else None)
        runs.append({"run_id": run_id, "source": "local", "path": first, **roles, "manifest": manifest,
                     "latest_attempt": latest or None,
                     "file_name_disagreements": [entry for names, entry in disagree if run_id in names]})
    return runs, unknown


_UNREAD_RECORDS = ("A records file could not be read and its run is not known, so this run's records may be"
                   " incomplete.")


def _uncertain_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """An unassignable file could be a later session. It supplies neither a rank nor a verdict."""
    reason = {"state": "unknown", "code": "not_read", "detail": _UNREAD_RECORDS}
    return {**state, "state": "unhealthy" if state.get("state") == "unhealthy" else "unknown",
            "reasons": [*(state.get("reasons") or ()), reason]}


def _gzip_heads(source, limit: int):
    """Read the bounded prefix once, delivering complete members until the first usable identity.

    Ordinary gzip members have no declared length. Give the sink a small window, doubling it
    only for an incomplete member. Otherwise it can look ahead to the end for every member.
    """
    from io import BytesIO

    from .sink import read_members

    head = BytesIO()
    at = loaded = 0
    while at < limit:
        stop = min(at + 4096, limit)
        while True:
            if stop > loaded:
                head.seek(loaded)
                want = min(limit - loaded, max(4096, stop - loaded))
                got = head.write(source.read(want))
                loaded += got
                if got < want:
                    stop = limit = loaded
            member = read_members(head, at, stop, most_bytes=0)
            if member.end > at:
                break
            if stop == limit:
                return
            stop = min(limit, stop + (stop - at))
        yield BytesIO(member.data)
        at = member.end


def _named_owner(path: Path, *, receipt=None) -> tuple[str, int] | None:
    """The first complete identity within the first megabyte. Never derive one from a torn record."""
    from . import sink as _sink
    from .identity import MalformedRecordError, check
    from .runs_scan import _HEAD_BYTES, _reading, _record_of

    try:
        with _reading(path, receipt) as source:
            left = _HEAD_BYTES
            heads = _gzip_heads(source, left) if _sink.is_gzip_records(path) else (source,)
            for head in heads:
                while left and (line := head.readline(left)):
                    left -= len(line)
                    if not line.endswith(b"\n") and not left:
                        break
                    row = _record_of(line)
                    if not row or not isinstance(row.get("run_id"), str) or not row["run_id"]:
                        continue
                    try:
                        check(row)
                    except MalformedRecordError:
                        continue
                    return row["run_id"], row.get("rank", 0)
                if not left:
                    break
    except OSError:
        return None
    notice = _sink._stop_notice_names(path, receipt)
    return notice[:2] if notice is not None else None


def _reader_runs(folder: Path, *, newest: bool = False, receipt=None,
                 listing: bool = False, setup: bool = False) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Resolve writers and return the unread reason of each local run with incomplete coverage."""
    from . import compare as _compare
    from . import sink as _sink
    from .runs_find import _newest_records, _once, _records_candidates, _sources

    unavailable, unknown = {}, set()
    if newest:
        local = _records_candidates(folder, receipt=receipt, unavailable=unavailable, listing=listing)
        stored = []
    else:
        local, stored = _sources(folder, unavailable=unavailable, missing=unknown, listing=listing, setup=setup)
    if newest:
        selected = sorted((run for run in local if run["files"]),
                          key=lambda run: _newest_records(run, receipt=receipt), reverse=True)
    else:
        selected = _once(local, stored)
    if unavailable and not selected:
        from . import evidence_report as _ev_report

        raise _ev_report._Refused(f"{folder} holds no records file that can be read")
    reasons = {}
    for path, error in sorted(unavailable.items()):
        owner = _unavailable_owner(path.name) if path != folder else None
        if owner is not None and receipt is not None:
            receipt.unavailable(path)
        reasons.setdefault(owner, _compare.not_read_just_now(path.name, error))
        if path != folder:
            unknown.add(owner or _sink.records_stem(path))
    unread = {}
    for run in selected:
        if run["source"] == "store":
            if run["run_id"] in unknown:
                run["_unverified_local"] = True
        elif issue := reasons.get(run.get("record_id", run["run_id"]), reasons.get(None)):
            unread[run["run_id"]] = issue
    return selected, unread


def _local_projection(folder, owner=None, *, receipt=None):
    """The newest folder run or a pinned owner, with the files of all its observed ranks."""
    runs, unread = _reader_runs(folder, newest=True, receipt=receipt)
    chosen = next((run for run in runs if owner is None or run.get("record_id", run["run_id"]) == owner), None)
    if chosen is None:
        return None, runs, None
    chosen = _selected_sources(chosen, single=owner is not None, receipt=receipt)
    return chosen, runs, unread.get(chosen["run_id"])


def _selected_sources(run, *, single=True, receipt=None):
    """Project observations onto selected ranks independently of the bounded collision lookup."""
    from . import compare as _compare
    from .runs_find import RunLookupError

    observations = run.get("observations", {})
    membership = {}
    owner = run.get("record_id", run["run_id"])
    for path in _ordering_files(run):
        observed = observations.get(path) or _recorded(path, receipt=receipt)
        if observed.error:
            if receipt is not None:
                receipt[path] = object()
            if single:
                raise RunLookupError(_compare.not_read_just_now(path.name, observed.error))
            continue
        membership[path] = observed.ranks_for(owner)
    selected = _expanded_roles(run, membership)
    if run.get("files_given"):
        selected["expected"] = run["files"]
    return {**selected, "source_ranks": membership}


def _required_files(run, rank):
    """Members observed with this rank before reading. Empty sessions have no recorded rows."""
    return {p for p, ranks in run["source_ranks"].items() if rank in ranks}


def _line(run: Mapping[str, Any]) -> str:
    block = _manifest.run_block(run["run_id"], run.get("manifest"))
    created = (run.get("manifest") or {}).get("created_at")
    started = run.get("latest_attempt")
    return (f"  {_said(run['run_id'])} · name {_said(block['name'])} · project {_said(block['project'])}"
            f" · created {_said(created)} · last attempt started "
            + _said(None if started is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started / 1000))))


def _choose(folder: Path, wanted: str | None) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """The run of `folder` the report is of and the folder's runs, or None when `folder` is not a folder of records
    files; `evidence_report._Refused`, with the runs listed, when there are several, or one and a file that could not
    be read whose run is not known, and none is named, or the one named is not there by its exact ID, or no records
    file of the folder can be read."""
    from . import evidence_report as _ev_report

    found = _folder_runs(folder)
    if found is None:
        return None
    runs, unknown = found
    unread = [f"  {_said(name)} · could not be read ({_said(why)})" for name, why in unknown]
    if not runs:
        raise _ev_report._Refused("\n".join([f"{folder} holds no records file that can be read:", *unread]))
    if wanted is not None:
        chosen = [run for run in runs if run["run_id"] == wanted]
        if chosen:
            return chosen[0], runs
        head = f"{folder} holds no run with the ID {_ev_common.one_line(repr(wanted))}; the run IDs there:"
    elif len(runs) == 1 and not unknown:
        return runs[0], runs
    else:
        head = (f"{folder} holds {len(runs)} run{'s' if len(runs) > 1 else ''}"
                + (f" and {len(unknown)} records file{'s' if len(unknown) > 1 else ''} that could not be read, whose"
                   " run is not known" if unknown else "") + "; choose one with --run RUN_ID (its whole ID):")
    raise _ev_report._Refused("\n".join([head, *map(_line, runs), *unread]))


def _members(run: Mapping[str, Any], folder: Path) -> tuple[tuple[str, ...], list[Path]]:
    """The names of the files the run's records are in (its membership) and every file the report reads of it: each
    records file, its end marker, stop notice and rank settings file, and the run's manifest."""
    from . import sink as _sink

    files = _participating_files(run["files"], run.get("more_files"), writers=run.get("other_writers"))
    sources: list[Path] = []
    for path in files:
        sources += [path, _sink.end_marker_path(path), _sink.stop_notice_path(path)]
        parts = _sink.records_file_parts(path)
        if parts is not None:
            sources.append(_manifest.rank_settings_path(path, parts[0], parts[1]))
    if "/" not in run["run_id"] and "\\" not in run["run_id"]:
        sources.append(folder / f"{run['run_id']}{_manifest.MANIFEST_SUFFIX}")
    sources.extend(run.get("shared_setup_files", ()))
    return tuple(sorted(p.name for p in files)), list(dict.fromkeys(sources))


def _one_reading(folder: Path, run: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    """One reading of `run`: the all-ranks view, each rank judged once (`evidence_report._judged`, keeping each
    rank's judge), and each judged rank's every record, the scalar-only ones in their place, with its count of lines
    left out, for the rank's attempts and evaluations. A rank the view did not judge
    is still opened file by file for its reach, the highest step any of its files holds. Setup uses the
    matching rank-zero observations from the run's physical inputs independently of judgment."""
    from . import compare as _compare
    from . import evidence_all_ranks as _ev_all_ranks
    from . import evidence_records as _ev_records
    from . import evidence_report as _ev_report

    judges: dict[int, Any] = {}
    every: dict[int, list[dict[str, Any]]] = {}
    left_out: dict[int, int] = {}

    def judge_rank(own: list[dict[str, Any]], *, rank: int, path: Path, end: Any, run_manifest: Any,
                   recorded: list[dict[str, Any]], cut: int) -> dict[str, Any]:
        every[rank], left_out[rank] = recorded, cut
        evidence, judges[rank] = _ev_report._judged(recorded, rank=rank, path=path, end=end, run_manifest=run_manifest, score_cut=bool(cut))
        return evidence

    read = _ev_all_ranks._records_read(folder, (run, runs), judge_rank=judge_rank)
    view = _ev_all_ranks._records_view(folder, read)
    run = read["run"]
    opened = read["opened"] or {}
    settings = (_compare._compare_rank_settings([{**read["run"], **opened}], [run["run_id"]]).get(run["run_id"])
                if opened else None)
    reach: dict[int, int | None] = {}
    unread: dict[int, tuple[str, str]] = {}
    for entry in view["ranks"]:
        rank = entry["rank"]
        paths = [p for p in [run["files"].get(rank), *(run.get("other_writers") or {}).get(rank, ()),
                             *(run.get("more_files") or {}).get(rank, ())] if p is not None]
        if rank in judges or not paths:
            continue
        steps: list[int] = []
        for path in paths:
            try:
                steps += [int(r["step"]) for r in _ev_records._load_counted(path, rank)[0]
                          if _ev_records.run_of(r) == run["run_id"]]
            except OSError as error:
                unread[rank] = (path.name, _unread_reason(error))
                break
        reach[rank] = None if rank in unread else max(steps, default=None)
    return {"read": read, "view": view, "judges": judges, "every": every, "left_out": left_out, "settings": settings,
            "reach": reach, "reach_unread": unread}


def _rank_parts(rank: int, every: list[dict[str, Any]], training: list[dict[str, Any]], judge: Any,
                left_out: int) -> dict[str, Any]:
    """Of one judged rank: its attempts laid out from every record written (the layout of one rank's file report),
    each with `rank`; its rows by (rank, attempt, step); its evaluations; and its place."""
    from . import evidence_records as _ev_records
    from . import evidence_report as _ev_report

    attempts, scalars = _ev_records._attempt_timeline(every)
    by_attempt: dict[Any, list[dict[str, Any]]] = {}
    rows: dict[tuple[int, Any, int], int] = {}
    for record in training:
        key = (rank, record.get("attempt", 0), int(record["step"]))
        rows[key] = rows.get(key, 0) + 1
        by_attempt.setdefault(record.get("attempt", 0), []).append(record)
    for n, span in enumerate(attempts):
        span.update(_ev_report._resume_keys(by_attempt.get(span["attempt"], []), n == 0))
    parts = judge._parts()
    place = {"attempt": parts["attempt"], "step": parts["last_step"] if training else None}
    entry = {"rank": rank, "stored_place": place, "judged_place": dict(place), "current": place["step"] is not None,
             "why": None if place["step"] is not None else "The rank's records hold no training row, so no step was"
                                                              " judged.",
             **({"lines_left_out": left_out} if left_out else {})}
    return {"attempts": [{"rank": rank, **span} for span in attempts], "rows": rows, "place": entry,
            "memory": parts["memory"],
            "evaluations": [{"rank": rank, **s, "association": _ev_report._UNASSOCIATED} for s in scalars]}


def _folder_report(folder: Path, run: dict[str, Any], runs: list[dict[str, Any]], *,
                   generated_at_utc: str, protected=None) -> tuple[dict[str, Any], list[str]]:
    """The sealed report of every rank of `run` in `folder`, and the names of the files that changed during the
    second reading too (see the module's docstring).

    Cost, measured once on Dec 25, 2026 on an Apple M1 Pro (macOS, Python 3.12.3, a machine other jobs shared): a
    folder of 4 ranks of 5,000 training steps each (1.2 MB a file, written by `sink.JsonlSink`) took 1.94 s for the
    whole command, `tensorquill report <folder>`, where `tensorquill <folder> --rank all` took 1.52 s on the same
    folder; each run once, wall clock."""
    from . import evidence_report as _ev_report
    from .runs_find import _setup_files

    def found_now() -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[tuple[str, str]]]:
        every, unknown = _folder_runs(folder) or ([], [])
        return next((r for r in every if r["run_id"] == run["run_id"]), None), every, unknown

    changed: list[str] = []
    for _ in range(2):
        setup_before = set(_setup_files(run))
        members, sources = _members(run, folder)
        before = [_ev_report._stamp(p) for p in sources]
        chosen, every, unknown = found_now()
        if chosen is None:
            raise _ev_report._Refused(f"run {_said(run['run_id'])} left {folder} while it was read")
        run, runs = chosen, every
        reading = _one_reading(folder, run, runs)
        after = found_now()[0]
        after_members = _members(after, folder)[0] if after is not None else ()
        setup_used = set(_setup_files(run))
        setup_after = set(_setup_files(after or {}))
        if protected is not None:
            protected.extend(sources)
            protected.extend(setup_used)
        changed = sorted({p.name for p, b in zip(sources, before) if _ev_report._stamp(p) != b}
                         | set(members).symmetric_difference(after_members)
                         | {p.name for p in (setup_before ^ setup_used) | (setup_used ^ setup_after)})
        if not changed:
            break
        run = after if after is not None else run
    read, view = reading["read"], reading["view"]
    rows_read = read["rows_read"]
    setup_order = rows_read.get("setup_order", ())
    if changed and any(p.name in changed for p in setup_before | setup_used | setup_after):
        setup_order = None
    if 0 in read["held_out"] and read["held_out"][0][0] == "rank_collision":
        from .evidence_provenance import _SETUP_CONFLICT

        setup_order = _SETUP_CONFLICT
    training = {n: r for n, r in (rows_read.get("rank_records") or {}).items() if n in reading["judges"]}
    parts = {n: _rank_parts(n, reading["every"][n], training[n], reading["judges"][n], reading["left_out"].get(n, 0))
             for n in sorted(reading["judges"])}
    states = [{"rank": e["rank"], "state": e["detection"]["state"], "reason": e["detection"].get("reason")}
              for e in view["ranks"]]
    for said in states:
        if said["state"] == "not_read" and said["rank"] in reading["reach_unread"]:
            name, why = reading["reach_unread"][said["rank"]]
            said["reason"] = f"its file {name} could not be read just now ({why})"
        names = (run.get("misnamed") or {}).get(said["rank"])
        if said["state"] == "rank_collision" and names:
            said["reason"] = _misnamed_said(said["rank"], names)
    world = (run.get("manifest") or {}).get("world_size")
    if isinstance(world, int) and not isinstance(world, bool):
        named = {said["rank"] for said in states}
        states += [{"rank": n, "state": "nothing_stored", "reason": f"the run manifest says world size {world}, and"
                    " no file holds a record of this rank"} for n in range(world) if n not in named]
        states.sort(key=lambda said: said["rank"])
    reach, state_of = reading["reach"], {said["rank"]: said["state"] for said in states}
    places = sorted([p["place"] for p in parts.values()] + [
        {"rank": n, "stored_place": {"attempt": None, "step": None}, "judged_place": {"attempt": None, "step": None},
         "current": False,
         "why": f"The rank's records were not judged ({state_of[n]}); "
                + (f"they reach step {step}." if step is not None else "they could not be read, so how far they"
                   " reach is not known." if n in reading["reach_unread"] else "they hold no training row.")}
        for n, step in reach.items()], key=lambda p: p["rank"])
    held_out = sorted(reach)
    same = len({(p["stored_place"]["attempt"], p["stored_place"]["step"]) for p in places}) == 1
    steps = [x["place"]["stored_place"]["step"] for x in parts.values() if x["place"]["stored_place"]["step"] is not None]
    plural = len(held_out) > 1
    out = (f"rank{'s' if plural else ''} {_ev_common._rank_ranges(held_out, 8)} of the run, held out as"
           f" {', '.join(sorted({state_of[n] for n in held_out}))},") if held_out else ""
    why = (None if steps and not held_out else "No rank's records hold a training row, so no step was judged."
           if not held_out else f"No rank of the run was judged: the records of {out} were not judged." if not steps
           else f"The records of {out} were not judged, so how many of the run's steps are unjudged is not known;"
                f" the judged ranks' records reach step {max(steps)}.")
    folder_read = {
        "rank_states": states,
        "file_name_disagreements": run.get("file_name_disagreements") or [],
        "ranks_missing": sorted(said["rank"] for said in states if said["rank"] not in parts),
        "unread": _unread_limits(unknown, "rank_states", run["run_id"]),
        "stop_details": {int(n): end.get("detail") for n, end in (rows_read.get("run_ends") or {}).items()
                         if isinstance(end, Mapping) and end.get("state") == "capture_stopped"},
        "ranks": places,
        "place": (dict(places[0]["stored_place"]) if places and same and not held_out
                  else {"attempt": None, "step": None}),
        "place_limit": (None if places and same and not held_out else
                        {"section": "progress", "field": "stored_place.attempt",
                         "reason": "ranks_not_judged" if held_out else "ranks_apart",
                         "detail": (f"The records of {out} were not judged; each rank's place, and why, is under"
                                    " progress.ranks.") if held_out else _ev_report._RANKS_APART}),
        "freshness": {"stated": True, "current": bool(steps) and not held_out, "why": why,
                      "judged_to_step": max(steps, default=None),
                      "records_to_step": None if held_out else max(steps, default=None),
                      "unjudged_steps": 0 if steps and not held_out else None},
        "memory_by_rank": parts,
        "attempts": [a for p in parts.values() for a in p["attempts"]],
        "rows": {k: v for p in parts.values() for k, v in p["rows"].items()},
        "evaluations": [e for p in parts.values() for e in p["evaluations"]],
        "provenance": {"records": [r for n in sorted(training) for r in training[n]],
                       "setup_order": setup_order, "setup_run_id": run["run_id"],
                       "ranks": sorted(e["rank"] for e in view["ranks"]), "rank_settings": reading["settings"],
                       "rank_ends": dict(rows_read.get("run_ends") or {})},
    }
    report = _ev_report._summary(view, generated_at_utc=generated_at_utc, manifest=run.get("manifest"),
                      changed_sources=tuple(changed), concurrent_modification_detected=bool(changed),
                      records_folder=folder_read)
    return report, changed


def _from_folder(args: Any, parser: Any, now: str) -> tuple[dict[str, Any], list[str], dict[str, Any], list[Path]] | None:
    """Report the selected run or one rank of it. Preserve the selection through each file read."""
    from . import evidence_common as _common
    from . import evidence_report as _ev_report

    try:
        found = _choose(args.input, args.run)
    except _ev_report._Refused as error:
        parser.error(str(error))
    if found is None:
        parser.error(f"{args.input} is not a folder of records files: it holds no records file of a run"
                     " directly in it")
    run, runs = found
    if args.rank is not None:
        try:
            run = _selected_sources(run)
        except ValueError as error:
            parser.error(str(error))
        from . import evidence_rank as _ev_rank

        if refused := collision_refused(run, args.rank):
            parser.error(refused)
        more = tuple((run.get("more_files") or {}).get(args.rank, ()))
        unknown = _unread_limits((_folder_runs(args.input) or ([], []))[1], "rank_files", run["run_id"])
        selected = _ev_rank._folder_file(run, args.rank) if args.rank in run["files"] else None
        if selected is not None:
            from .runs_find import _setup_files

            protected = [run["files"][args.rank], *more]

            def refresh_setup():
                found = _choose(args.input, run["run_id"])
                if found is None:
                    raise _ev_report._Refused(f"run {_said(run['run_id'])} left {args.input} while it was read")
                current, _ = found
                if reason := collision_refused(current, args.rank):
                    raise _ev_report._Refused(reason)
                files = _setup_files(current)
                protected.extend(files)
                return files

            # An empty selection can gain setup inputs on retry. None keeps the fixed rank-file scope.
            setup_files = _setup_files(run) if args.rank == 0 else None
            if setup_files:
                protected.extend(setup_files)
            try:
                report, changed = _ev_report._rank_file_report(
                    run["files"][args.rank], generated_at_utc=now, rank=args.rank, more=more, unread=unknown,
                    records_file=selected, expected_run=run["run_id"], required=_required_files(run, args.rank),
                    setup_files=setup_files, refresh_setup=refresh_setup,
                    **{name: getattr(args, name) for name in _ev_report._RECORDS_ONLY if name != "rank"})
            except _ev_report._Refused as error:
                parser.error(str(error))
            except (OSError, ValueError) as error:
                parser.error(f"{args.input} cannot be read as a folder of records files: {_said(error)}")
            return report, changed, {"run_id": run["run_id"]}, list(dict.fromkeys(protected))
        ranks = sorted(run["files"])
        parser.error(f"run {_said(run['run_id'])} in {args.input} has no records file of rank "
                     f"{args.rank}; its records files are of rank{'s' if len(ranks) > 1 else ''} "
                     f"{_common._rank_ranges(ranks, 8)}")
    for name in _ev_report._RECORDS_ONLY:
        if name != "rank" and getattr(args, name) is not None:
            parser.error(f"--{name.replace('_', '-')} is read with one rank's records file; with a folder of records"
                         " files, give --rank N")
    try:
        protected = []
        report, changed = _folder_report(args.input, run, runs, generated_at_utc=now, protected=protected)
    except _ev_report._Refused as error:
        parser.error(str(error))
    except (OSError, ValueError) as error:
        parser.error(f"{args.input} cannot be read as a folder of records files: {_said(error)}")
    return report, changed, {"run_id": run["run_id"]}, list(dict.fromkeys(protected))
