"""Finding runs: every run at a folder of local files, a server's store, one run folder of a store or one records
file (`discover_runs`; a run kept both ways is one), the runs of a folder as `tensorquill.init` writes them, newest
first (`records_folder_runs`, which the command line uses to place a folder it is given), one run by ID or name for
`compare` (`find_run`, which raises `RunLookupError` or `AmbiguousRunName`), and, for a run not found, the files
of which a rank holds it among other run IDs (`files_holding_run`). `DEFAULT_SOURCE` is the folder read when none
is given.

Divided out of `runs.py` on Dec 6, 2026, moved without a change: `tensorquill.runs` still gives every name
defined here. `compare` reads `files_holding_run` as an attribute
of `runs`, so a test that replaces it there still reaches `compare`.

Imports: the standard library and, of the package, `manifest`, `sink`, `runs_scan` and `runs_ranks`, and
`evidence_records` in folder discovery. It must not import `runs` or the `runs_*` modules
that import it, nor `evidence` at its top: `evidence` imports `runs` at its top.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import manifest as _manifest
from .sink import (
    is_gzip_records,
    is_records_path,
    other_form,
    records_file_parts,
    records_stem,
    stop_notice_names,
    writers_of,
)
from .runs_scan import _first_record, _membership_rows, _last_attempts
from .runs_ranks import (
    _file_roles, _source_role, _ordering_files, _run_ids_by_rank, _several_run_ids, _named_rank, _participating_files,
    _recorded,
)


DEFAULT_SOURCE = "tensorquill-out"


class RunLookupError(ValueError):
    """A run named by ID or name was not found, or cannot be read for a comparison."""


class AmbiguousRunName(RunLookupError):
    """A name fits several runs. Never guessed around: the message lists their IDs."""



def _rank_of_file(path: Path, first: Mapping[str, Any] | None) -> int:
    named = _named_rank(path)
    if named is not None:
        return named
    value = (first or {}).get("rank")
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _folder_entries(folder: Path, unavailable, *, standalone=False):
    """None for a run of the store, otherwise the observed entries for local and child discovery.

    An interrupted scan cannot undo a store observation. Keep partial local writers only
    when no scan saw a rank and no complete listing was possible.
    """
    from . import evidence_records as _ev_records

    try:
        if not folder.is_dir():
            return []
        directory = _ev_records._store_directory(folder)
        if standalone and ((folder / "runs").is_dir() or _ev_records.rank_number(directory.name) is not None):
            return None
        if (folder / _manifest.STORE_MANIFEST).is_file() or (folder / "watchdog.json").is_file():
            return None
    except OSError as error:
        raise _ev_records._SelectionChanged(f"{folder} could not be examined ({error})") from None
    partial = {}
    conflict = None
    for _ in range(3):
        entries = []
        failure = None
        try:
            with os.scandir(folder) as listed:
                entries.extend(listed)
        except OSError as error:
            failure = error
        try:
            if any(_ev_records._listed_rank(entry) is not None for entry in entries):
                if failure is None:
                    return None
                conflict = failure
        except OSError as error:
            conflict = failure = error
        if failure is None:
            if conflict is None:
                return entries
            break
        partial.update((entry.name, entry) for entry in entries)
    if conflict is not None or not partial:
        raise _ev_records._SelectionChanged(f"{folder}: the ranks could not be listed ({conflict or failure})")
    unavailable[folder] = failure
    return list(partial.values())


def _is_run_folder(folder: Path) -> bool:
    from . import evidence_records as _ev_records

    try:
        return _folder_entries(folder, {}) is None
    except _ev_records._PartNotRead:
        # A child part belongs to the enclosing reader, never to run discovery.
        return False


def _store_runs(runs_folder: Path, entries=None) -> list[dict[str, Any]]:
    from . import evidence_records as _ev_records

    found = []
    if entries is None:
        try:
            _ev_records._store_directory(runs_folder)
            with os.scandir(runs_folder) as listed:
                entries = list(listed)
        except (OSError, _ev_records._PartNotRead):
            return []
    for entry in sorted(entries, key=lambda entry: entry.name):
        folder = Path(entry.path)
        try:
            if _is_run_folder(folder):
                found.append({"run_id": entry.name, "source": "store", "path": folder,
                              "manifest": _manifest.find_manifest(folder, entry.name)})
        except (OSError, _ev_records._SelectionChanged):
            continue
    return found


def _record_forms(paths):
    """Implicit readers use plain files in preference to their compressed twins."""
    twins = {plain: p for p in paths if is_gzip_records(p) and (plain := other_form(p)) in paths}
    return set(paths).difference(twins.values()), twins


def _local_entries(folder: Path, unavailable, *, standalone=False, entries=None):
    """Classify each candidate once. Preserve observed files across entry or iterator failures."""
    from . import evidence_records as _ev_records

    if entries is None:
        entries = _folder_entries(folder, unavailable, standalone=standalone)
        if entries is None:
            return [], [], {}
    records, manifests = set(), []
    for entry in entries:
        path = folder / entry.name
        if entry.name.endswith(_manifest.MANIFEST_SUFFIX):
            manifests.append(path)
        candidate = is_records_path(entry.name)
        if not candidate and not standalone:
            continue
        try:
            if entry.is_dir():
                if standalone and _is_run_folder(path):
                    return [], [], {}
            elif candidate and path.is_file():
                records.add(path)
        except (OSError, _ev_records._SelectionChanged) as error:
            if candidate:
                unavailable[path] = error
    if folder in unavailable and not _has_primary(records):
        raise _ev_records._SelectionChanged(f"{folder}: the ranks could not be listed ({unavailable[folder]})")
    active, twins = _record_forms(records)
    return sorted(active), manifests, twins


def _named_sources(named, missing, snapshots, receipt):
    """Resolve connected collisions before any bare source is attached to a run."""
    from collections import Counter
    from . import evidence_report_runs as _report_runs

    observed = {}
    links = {}
    for path, parts in named.items():
        key = parts[:2]
        owner = _report_runs._named_owner(path, receipt=receipt)
        if owner and owner != key and owner[0] == key[0]:
            recorded = _recorded(path, receipt=receipt)
            snapshots[path] = recorded
            if key[0] in recorded.owners.get(key[1], ()):
                owner = key
        observed[path] = owner
        if owner and owner != key:
            links.setdefault(key, set()).add(owner)
            links.setdefault(owner, set()).add(key)

    # Follow disagreements both ways. A file named for a colliding rank can itself
    # belong to a third rank. An independent mismatch keeps its diagnostic label.
    writers = Counter(observed[path] or parts[:2] for path, parts in named.items())
    connected = {owner for owner in links if writers[owner] > 1}
    connected.update(owner for path, owner in observed.items()
                     if owner and owner != named[path][:2] and named[path][0] in missing)
    pending = list(connected)
    while pending:
        further = links[pending.pop()] - connected
        connected.update(further)
        pending.extend(further)
    for path, parts in named.items():
        owner = observed[path]
        assigned = owner if owner in connected else parts[:2]
        yield path, assigned, assigned == owner and _source_role(parts, *assigned) != "competing"


def _setup_inputs(runs, active):
    """Keep discovery's active forms before grouping. A plain path has no exclusive owner."""
    shared = tuple(path for path in active if records_file_parts(path) is None)
    for run in runs:
        if run.get("files_given") or "setup_provenance" in (run.get("manifest") or {}):
            run["shared_setup_files"] = shared


def _setup_files(run):
    """Only the selected run needs a union of its named inputs and the shared candidates."""
    if "shared_setup_files" not in run:
        return ()
    return tuple(dict.fromkeys([*_ordering_files(run), *run["shared_setup_files"]]))


def _local_runs(folder: Path, files: Iterable[Path] | None = None, *, receipt=None, unavailable=None,
                missing=None, standalone=False, listing=False, setup=False, entries=None) -> list[dict[str, Any]]:
    from . import evidence_records as _ev_records
    from . import sink as _sink

    unavailable = {} if unavailable is None else unavailable
    if files is None:
        listed, manifests, twins = _local_entries(folder, unavailable, standalone=standalone, entries=entries)
    else:
        listed = list(dict.fromkeys(p for path in files for p in writers_of(path)))
        manifests, twins = [], {}

    named, bare, legacy, snapshots = {}, {}, {}, {}
    held, established = {}, set()
    missing = set() if missing is None else missing
    for path in listed:
        if receipt is not None:
            receipt.members.add(path.name)
        if parts := records_file_parts(path):
            named[path] = parts
            continue
        first = _first_record(path, receipt=receipt)
        if first is None and (noticed := _sink._stop_notice_names(path, receipt)) is not None:
            held.setdefault(noticed[0], {}).setdefault(path, set()).add(noticed[1])
            established.add(noticed[0])
            continue
        label = records_stem(path)
        rank = _rank_of_file(path, first)
        if first and first.get("run_id"):
            owner = str(first["run_id"])
            bare[path] = owner, rank
        elif first:
            legacy.setdefault(label, {}).setdefault(path, set()).add(rank)
        else:
            if files is None:
                try:
                    with path.open("rb"):
                        pass
                except OSError as error:
                    unavailable[path] = error
                    missing.add(label)
                    continue
            held.setdefault(label, {}).setdefault(path, set()).add(rank)

    if files is None:
        for path, (owner, rank), confirmed in _named_sources(named, missing, snapshots, receipt):
            if confirmed and listing and named[path][:2] != (owner, rank) and path not in snapshots:
                snapshots[path] = _recorded(path, receipt=receipt)
            ranks = snapshots[path].ranks_for(owner) if path in snapshots else set()
            held.setdefault(owner, {})[path] = ranks or {rank}
            if confirmed or ranks:
                established.add(owner)
    else:
        for path, (owner, rank, _) in named.items():
            held.setdefault(owner, {}).setdefault(path, set()).add(rank)

    # A failed or contradicted observation cannot establish an owner for another file.
    if files is None and len(established | {owner for owner, _ in bare.values()}) > 1:
        for path, (owner, rank) in list(bare.items()):
            observed = _recorded(path, receipt=receipt)
            if observed.error or owner not in observed.owners.get(rank, ()):
                unavailable[path] = observed.error or OSError()
                missing.add(owner)
                del bare[path]
            else:
                snapshots[path] = observed
    established.update(owner for owner, _ in bare.values())
    for path, (owner, rank) in bare.items():
        held.setdefault(owner, {}).setdefault(path, set()).add(rank)
        if path in snapshots:
            for number, owners in snapshots[path].owners.items():
                for other in (owners & established) - {owner}:
                    held.setdefault(other, {}).setdefault(path, set()).add(number)

    for path in manifests:
        held.setdefault(path.name[: -len(_manifest.MANIFEST_SUFFIX)], {})
    runs = []
    for owner in sorted(held.keys() | legacy.keys()):
        unnamed = owner not in held
        roles = _file_roles(owner, legacy[owner] if unnamed else held[owner])
        own = roles["files"]
        manifest = folder / f"{owner}{_manifest.MANIFEST_SUFFIX}"
        run = {"run_id": owner, "source": "local", "path": own[min(own)] if own else manifest,
               "manifest": None, **roles}
        if unnamed:
            run["record_id"] = ""
        elif "/" not in owner and "\\" not in owner and owner not in (".", ".."):
            run["manifest"] = _ev_records._records_manifest(manifest, owner, receipt)
        if files is not None:
            run["files_given"] = True
        if snapshots or twins:
            members = _participating_files(own, roles.get("more_files"), writers=roles.get("other_writers"))
            for path, ranks in members.items():
                if path in snapshots:
                    run.setdefault("observations", {})[path] = snapshots[path]
                if path in twins:
                    for rank in sorted(ranks):
                        run.setdefault("other_forms", {}).setdefault(rank, []).append(twins[path])
        runs.append(run)
    if setup:
        _setup_inputs(runs, (p for p in listed if p not in unavailable) if files is None else ())
    return runs


def _local_claim(run: dict[str, Any]) -> bool | None:
    """Can this local candidate take precedence over the store's run of the same name?

    One matching rank establishes ownership. A failed read cannot establish absence. A truly empty
    canonical file retains its no-record outcome, but an anonymous label gives no claim.
    """
    owner = run["run_id"]
    unread = canonical_empty = False
    for path in _participating_files(run["files"], run.get("more_files")):
        snapshot = run.get("observations", {}).get(path)
        if snapshot is not None:
            if snapshot.error:
                unread = True
                continue
            held = snapshot.owners
        else:
            try:
                held = _run_ids_by_rank(*_membership_rows(path))
            except (OSError, ValueError):
                unread = True
                continue
        if any(owner in ids for ids in held.values()):
            return True
        if not held:
            notice = stop_notice_names(path)
            if notice is not None and notice[0] == owner:
                return True
            if notice is None and _manifest.run_id_of_file(path) == owner:
                canonical_empty = True
    return None if unread else canonical_empty


def _once(local: list[dict[str, Any]], stored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runs of one folder that holds local files and a store, each run once (lane V4,
    CLI-21: a run kept both ways was listed twice). The run ID is the identity. A run with
    local records is read from them, as `find_run` always read it, since they hold every record;
    the entry says where its store copy is (`also_in_store`). A run whose local side is only
    its manifest is read from the store, with the local manifest when the store has none."""
    kept = list(local)
    by_id = {run["run_id"]: index for index, run in enumerate(kept)}
    for run in stored:
        index = by_id.get(run["run_id"])
        if index is None:
            kept.append(run)
        elif kept[index]["files"]:
            mine = kept[index]
            claimed = True if mine.get("other_writers") else _local_claim(mine)
            if claimed is None:
                kept[index] = {**run, "_unverified_local": True}
            elif claimed:
                mine.pop("record_id", None)
                mine["also_in_store"] = run["path"]
            else:
                kept[index] = run
        else:
            mine = kept[index]
            kept[index] = {**run, "manifest": run["manifest"] or mine["manifest"], "also_local": mine["path"]}
    return kept


def discover_runs(source: str | Path) -> list[dict[str, Any]]:
    """Every run at `source`, each as `{"run_id", "source", "path", "manifest"}` (and `files`,
    a `.jsonl` file per rank, for local files). `source` is a folder of local files, a
    server's store (the folder that holds `runs/`, or `runs/` itself), one run folder of a
    store, or one `.jsonl` file. A folder may hold local files and a store both; a run kept both
    ways is one entry (`_once`). A run folder given alone has the run ID of the name it was given
    under, as the store lists it, also when that name is a link to a folder of another name.

    `files` keeps one file a rank. A rank whose records are in several files (a restart that
    wrote a file of a name of its own) has the others in `more_files`, by rank, so no file is
    left out (lane V4, CLI-13). A rank that two processes wrote at once has the second
    process's `<run_id>.rank<N>.<pid>.jsonl` files in `other_writers`, by rank (`sink.JsonlSink`),
    never in `more_files`: they are not a restart of the rank. A file given alone brings them."""
    return _public_runs(source)


def _public_runs(source, *, newest=False):
    from . import evidence_report as _report
    from . import evidence_report_runs as _report_runs

    try:
        runs, _ = _report_runs._reader_runs(Path(source), newest=newest, listing=True)
    except _report._Refused:
        return []
    for run in runs:
        # Discovery displays an unopposed rank's files in name order.
        for rank, more in run.get("more_files", {}).items():
            if rank not in run.get("other_writers", {}):
                ordered = sorted([run["files"][rank], *more])
                run["files"][rank], run["more_files"][rank] = ordered[0], ordered[1:]
        if run.get("files"):
            run["path"] = run["files"][min(run["files"])]
        for key in ("observations", "misnamed", "reassigned"):
            run.pop(key, None)
    return runs


def _sources(source: Path, *, unavailable=None, missing=None, listing=False,
             setup=False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep local and store candidates separate until a reader has identified the local writers."""
    if not source.exists():
        raise FileNotFoundError(f"{source} does not exist: nothing to list")
    if source.is_file():
        if not is_records_path(source):
            raise ValueError(f"{source} is not a folder of runs or a .jsonl capture (or a .jsonl.gz one)")
        return _local_runs(source.parent, [source], setup=setup), []
    unavailable = {} if unavailable is None else unavailable
    entries = _folder_entries(source, unavailable)
    if entries is None:
        from . import evidence_records as _ev_records

        folder = _ev_records._store_directory(source)
        return [], [{"run_id": folder.name, "source": "store", "path": source,
                 "manifest": _manifest.find_manifest(source, folder.name)}]
    children = source / "runs" if (source / "runs").is_dir() else source
    local = _local_runs(source, unavailable=unavailable, missing=missing, listing=listing, setup=setup, entries=entries)
    siblings = [] if source in unavailable else entries
    return local, _store_runs(children, siblings if children == source else None)


def records_folder_runs(folder: str | Path) -> list[dict[str, Any]] | None:
    """The runs of a folder of records files as `tensorquill.init` writes them (`tensorquill-out/`), newest
    first, each as `discover_runs` gives a local run, with at least one records file; or None when `folder`
    is not such a folder: not a folder, a folder that holds a store's `runs/`, a store's `runs/` folder (one
    that holds a run folder), a run folder of a store or a `rank=<n>` folder in one, or a folder with no
    records file of a run directly in it.

    The newest run is the one written to last: the one whose latest attempt started last, read from the
    `attempt` (its `init`'s start, in Unix milliseconds) on the last record of each of its files, and for a
    run whose files' last records give none (a torn last line), the time its files were last changed; a tie
    goes to the files changed last. It is not the order `list_runs` shows, which is by the time a run first
    started (the manifest keeps the first start's `created_at` when a run is resumed): a run started early and
    resumed after a later one is listed first there and is the newest here."""
    return _public_runs(folder, newest=True) or None


def _has_primary(records):
    """A PID file alone is not a standalone records folder."""
    return any((named := records_file_parts(path)) is None or named[2] is None for path in records)


def _records_candidates(folder: Path, *, receipt=None, unavailable=None, listing=False) -> list[dict[str, Any]]:
    """Include PID files and preserve usable candidates alongside an uninspectable entry."""
    try:
        return _local_runs(folder, receipt=receipt, unavailable=unavailable, standalone=True, listing=listing)
    except OSError:
        return []


def _newest_records(run: dict[str, Any], *, receipt=None) -> tuple[int, int]:
    """Latest attempt and last write in nanoseconds, including the last-write fallback."""
    written, attempt = 0, None
    owner = run.get("record_id", run["run_id"])
    for path in _ordering_files(run):
        snapshot = run.get("observations", {}).get(path)
        try:
            latest = snapshot.latest if snapshot is not None else _last_attempts(path, receipt=receipt, owner=owner)
        except Exception:  # noqa: BLE001  a last line that cannot be read: the files' time decides
            if receipt is not None:
                receipt.complete = False
            latest = {}
        if latest and owner not in latest:
            continue
        if found := latest.get(owner):
            attempt = found if attempt is None else max(attempt, found)
        version = receipt.version(path) if receipt is not None else None
        try:
            written = max(written, version.modified if version is not None else path.stat().st_mtime_ns)
        except OSError:
            pass
    return (attempt * 1_000_000 if attempt is not None else written), written


def find_run(source: str | Path, wanted: str, project: str | None = None,
             runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The run at `source` whose run ID is `wanted`, or else the one run named `wanted`.

    The run ID is the identity, so an exact ID wins whatever the project. A name is a label
    and may repeat: `project` narrows the search to one project, and a name that still fits
    several runs raises `AmbiguousRunName` (a `RunLookupError`) with their IDs. A run kept both as local files and in
    a store under one folder is read from the local files, which hold every record.
    """
    runs = discover_runs(source) if runs is None else runs
    by_id = [run for run in runs if run["run_id"] == wanted]
    if by_id:
        return next((run for run in by_id if run["source"] == "local"), by_id[0])
    blocks = [(run, _manifest.run_block(run["run_id"], run["manifest"])) for run in runs]
    named = [(run, block) for run, block in blocks
             if block["name"] == wanted and (project is None or block["project"] == project)]
    ids = sorted({run["run_id"] for run, _ in named})
    within = f" in project {project!r}" if project is not None else ""
    if len(ids) > 1:
        listed = ", ".join(f"{run['run_id']} (project {block['project']})"
                           for run, block in sorted(named, key=lambda item: item[0]["run_id"]))
        raise AmbiguousRunName(
            f"the name {wanted!r} fits {len(ids)} runs{within} at {source}: {listed}. "
            "A name is a label and may repeat; give the run ID."
        )
    if not named:
        known = ", ".join(f"{run['run_id']}" + (f" ({block['name']})" if block["name"] != run["run_id"] else "")
                          for run, block in blocks[:20]) or "none"
        raise RunLookupError(f"no run with the ID or name {wanted!r}{within} at {source}. Runs there: {known}")
    return next((run for run, _ in named if run["source"] == "local"), named[0][0])


def files_holding_run(source: str | Path, wanted: str) -> list[dict[str, Any]]:
    """The local files at `source` of which a rank holds `wanted` among more than one run ID, each
    as `{"path", "ranks", "run_ids"}` (`_several_run_ids`): where a run that is not found by its
    ID may be (WAVE_AE_CONTRACT.md, section 5). Every line of each file is read for its run ID, as
    the listing reads it (the last megabyte parsed and the scan of the part before it). Only for a
    run not found, so a lookup that finds its run reads nothing more. Never raises."""
    try:
        found_runs = discover_runs(source)
    except (OSError, ValueError):
        return []
    paths: list[Path] = []
    for run in found_runs:
        if run.get("source") != "local":
            continue
        paths += list((run.get("files") or {}).values())
        paths += [path for more in (run.get("more_files") or {}).values() for path in more]
    run_ids: dict[Path, dict[int, set[str]]] = {}
    for path in dict.fromkeys(paths):
        try:
            tail, scanned = _membership_rows(path)
        except (OSError, ValueError):
            continue
        run_ids[path] = _run_ids_by_rank(tail, scanned)
    return [item for item in _several_run_ids(run_ids, paths) if wanted in item["run_ids"]]
