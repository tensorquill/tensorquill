"""What a call of the MCP server's tools reads: the run at PATH, read again at every call (`Source`), and the
call's whole-number arguments (`_integer`), with `ToolError`, the one way a tool refuses a call.

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence_common`, `evidence_records`, `evidence_status`,
`evidence_rank`, `evidence_all_ranks`, `sink`, `identity`, `manifest` and `jsontext`. It must not import `mcp_server` or
another `mcp_*` module: every other module of the server imports this one.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import manifest as _manifest
from . import sink as _sink
from .jsontext import loads as _json_loads
from .identity import MalformedRecordError, check as check_identity, in_file, is_scalar_record
from . import evidence_rank as _ev_rank
from . import evidence_batch as _ev_batch
from .sink import GZIP_SUFFIX, RECORDS_SUFFIX, _FileObservation, _file_version, _rank_marker, is_records_path, read_end_marker, read_records, writers_block
from .evidence_common import ALL_RANKS_VIEW
from . import evidence_all_ranks as _ev_all_ranks
from .evidence_all_ranks import _discover_rank_folders, all_ranks_evidence
from .evidence_records import (
    _load_counted, _parquet_parts, rank_number, attempts_first_seen, check_one_run, load_records, resolve_attempts,
    scalar_points_in_order, set_apart_scalars,
)
from . import evidence_records as _ev_records
from . import evidence_status as _ev_status


SERIES_KINDS = ("layer", "parameter", "router", "scalar", "data", "head", "attention")


RUN_LEVEL = ("grad_norm", "clip_grad_norm", "grad_scale", "lr", "data_wait", "step_time", "microbatches")
DATA_SCALARS = (
    "input_tokens", "pad_tokens", "non_pad_tokens", "loss_tokens", "loss_frac", "counted_loss_frac",
    "min_loss_tokens", "max_loss_tokens", "min_loss_frac", "max_loss_frac", "zero_loss_batches",
)


SERIES_KEPT = 8


def _run_folder(path: Path) -> tuple[Path, int | None]:
    """The run folder a folder of a store belongs to, and the rank when the folder is one rank's.

    A folder is read by the name it was given under, whatever a link in its path points to: a `rank=<n>` folder
    belongs to the folder it is named in, and any other folder is the run folder itself. Following the links first
    took a linked run folder's runs from the folder its target is kept in, and a linked `rank=<n>` folder whose
    target has another name for a run folder. Only a folder whose own name is no rank's is looked up through its
    links, so a link of another name to a `rank=<n>` folder is still that rank of its target's run. A relative
    path is completed from the working directory as the system reports it."""
    folder = _ev_records._store_directory(path)
    own = rank_number(folder.name)
    return (folder.parent, own) if own is not None else (folder, None)


class ToolError(Exception):
    """A tool call that cannot be answered. Its text goes to the agent, and the server carries on."""


class SeriesIndex:
    """What `get_series` derives from one rank's records as `Source.rank_records` read them under one stamp, kept
    beside those records and dropped with them when the stamp changes or another rank is read: the judge's
    refusal of routers over every record (`refused`), each router's routing source and entropy scoring as the
    records say them (`routers`), and at most `SERIES_KEPT` series, the least recently asked dropped first
    (`series`). One worker thread answers the tool calls in turn, so nothing here is locked."""

    __slots__ = ("refused", "routers", "series")

    def __init__(self) -> None:
        self.refused: tuple[list[dict[str, Any]], dict[str, dict[str, Any]]] | None = None
        self.routers: dict[str, tuple[Any, str | None]] = {}
        self.series: OrderedDict[Any, Any] = OrderedDict()



def _stamp(path: Path, previous, version=None) -> _FileObservation:
    try:
        return _FileObservation.observe(path, version or _file_version(path.stat()), previous, decoded=True)
    except OSError as error:
        raise ToolError(f"{path} cannot be read ({error}).") from None


_NUMERIC_ORDER = ("The store has no readable record of the order its attempts arrived in, so they are ordered by"
                  " number, a start time on the training host's clock, which need not be the order they ran in.")


def _parts_stamp(folder: Path, rank: int) -> tuple[tuple[str, int | None, int | None], ...]:
    """Every part `load_records(folder, rank=rank, scalars=True)` reads, with its time of change
    and size, the `scalars-*` objects among them (WAVE_AL_CONTRACT.md section 4.5). Not the newest
    part's `(attempt, last step)` alone: a late part of an older attempt, or a part written again,
    leaves that the same (CLI-22, lane V5, Nov 19, 2026)."""
    found = []
    for part in _parquet_parts(folder, rank, scalars=True):
        try:
            stat = part.stat()
        except OSError:
            found.append((str(part), None, None))
        else:
            found.append((str(part), stat.st_mtime_ns, stat.st_size))
    return tuple(found)


def _rank_of(record: Mapping[str, Any]) -> int:
    rank = record.get("rank", 0)
    return rank if isinstance(rank, int) and not isinstance(rank, bool) else 0


def _capture_owner(records, rank):
    """An implicit rank comes from training, even when another rank logged a scalar first."""
    if rank is None:
        rank = next((_rank_of(r) for r in records if not is_scalar_record(r)), None)
    return next((_ev_records.run_of(r) for r in records if rank is None or _rank_of(r) == rank), None)


def _step_of(record: Mapping[str, Any]) -> int | None:
    step = record.get("step")
    return step if isinstance(step, int) and not isinstance(step, bool) else None


def _step_range(records: list[dict[str, Any]]) -> dict[str, int]:
    steps = [record["step"] for record in records]
    return {"first": min(steps), "last": max(steps), "records": len(steps)}


def _ranges(ranks: Iterable[Any]) -> str:
    """Ranks as ranges: `0-63`, `0-3, 5`."""
    spans: list[list[int]] = []
    for number in sorted({r for r in ranks if isinstance(r, int) and not isinstance(r, bool)}):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def _complete_lines(path: Path) -> tuple[list[dict[str, Any]], int]:
    """The records in a capture that a job may still be writing, and how many lines were left
    out: the last one while it has no newline yet, and any that is not a JSON object."""
    try:
        data, _ = read_records(path)
    except OSError as error:
        raise ToolError(f"{path} cannot be read ({error}).") from None
    records: list[dict[str, Any]] = []
    skipped = 0
    for number, line in enumerate(data[: data.rfind(b"\n") + 1].splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = _json_loads(line)
        except ValueError:
            record = None
        if isinstance(record, dict):
            check_identity(record, in_file(path, number))
            records.append(record)
        else:
            skipped += 1
    return records, skipped + (0 if data.endswith(b"\n") or not data.strip() else 1)


def all_ranks_look(folder: str | Path) -> dict[str, Any]:
    """One look at every rank of a run folder: the all-ranks view (`store_look`'s `view`)."""
    return store_look(folder)["view"]


def store_look(folder: str | Path) -> dict[str, Any]:
    """One look at every rank of a run folder, as `tensorquill report` reads it. For a run folder in a server's store,
    `evidence_report_store._store_look`: each rank's stored report, order of attempts and newest part, with the
    report's two rules applied (when the current ranks' reports were judged under different thresholds none of them
    is current; a rank whose `attempts.json` cannot be read is not current), and the view built from that, so a rank
    that is not current gives no finding as the run's in any tool; `unreadable`, `disagree` and `status` beside it are
    what each rank's freshness is read from. For a folder of records files every rank writes to, the view
    `all_ranks_evidence` gives, alone. No part is opened and no detector runs."""
    if _ev_all_ranks._records_run(Path(folder)) is not None:
        return {"view": all_ranks_evidence(folder)}
    from . import evidence_report_store as _ev_store

    return _ev_store._store_look(_ev_all_ranks._all_ranks_source(folder))


_CALL = threading.local()


def _own(path: Any) -> Any:
    """`path`, noted as one the server itself reads or names while it answers the tool call on this thread, so that
    the answer and an error show it as it is (`mcp_protocol._own_paths`). Outside a call nothing is noted."""
    noted = getattr(_CALL, "paths", None)
    if noted is not None and path is not None:
        noted.add(str(path))
    return path


#: Keys of an evidence that no answer of this version carries but get_expert_load's: each router's expert load is in
#: the evidence file the command writes (with `--rank all`, the group's of a run folder), and in the MCP answers only
#: where that tool asks for it (`keep`).
_NOT_ANSWERED = ("expert_load", "expert_load_by_rank")


def _answered_from(evidence: Any, keep: tuple[str, ...] = ()) -> Any:
    """`evidence`, noted as what the tool call on this thread is answered from: the names its incidents give are
    read from the whole of it, whatever part an answer lists (`mcp_protocol._incident_names`). What `Source.document`,
    `Source.open` and `records_folder_view` hand to a tool passes here first, and the keys of `_NOT_ANSWERED` that are
    not in `keep` are taken out of it here, so no later step sees them and nothing in an answer says they were there."""
    if isinstance(evidence, dict) and any(key in evidence for key in _NOT_ANSWERED if key not in keep):
        evidence = {key: value for key, value in evidence.items() if key not in _NOT_ANSWERED or key in keep}
    noted = getattr(_CALL, "evidence", None)
    if noted is not None:
        noted.append(evidence)
    return evidence



class Source:
    """The path the server was started on. Every call looks at it again; what was read is kept
    only while the file's size and time of change stay the same."""

    @property
    def live(self) -> tuple[int, str] | None:
        """The fixed (loopback port, run ID) selected at startup for measurement and output tools."""
        return self._live

    def __init__(self, path: str | Path, records: str | Path | None = None, runs: str | Path | None = None,
                 *, live: tuple[int, str] | None = None) -> None:
        self.path = Path(path)
        self._live = None
        if live is not None:
            port, run = live
            if (type(port) is not int or not 1 <= port <= 65535 or not isinstance(run, str)
                    or not re.fullmatch(r"[A-Za-z0-9._-]{1,255}", run) or run in (".", "..")
                    or self.path.name.startswith("rank=")
                    or self.path.parent.name == "runs" and self.path.name != run):
                raise ValueError("invalid or ambiguous live selection")
            self._live = port, run
        self.reader = None
        self.pager = None
        self.records_path = Path(records) if records is not None else None
        self.runs_path = Path(runs) if runs is not None else None
        self._kept: dict[Any, tuple[Any, Any]] = {}
        self._observed: dict[Path, _FileObservation] = {}
        self._inputs = None

    def _file_stamp(self, path: Path, version=None) -> _FileObservation:
        """The same pre-read observation for all caches of this file."""
        stamp = _stamp(path, self._observed.get(path), version)
        self._observed[path] = stamp
        return stamp

    def _decoded(self, key, path, read):
        """A decode belongs to the observed generation only if it consumed those bytes.
        A racing read has its own token, shared by its derivatives but never reused."""
        stamp = self._file_stamp(path)
        held = self._kept.get(key)
        if held is not None and held[0] is stamp:
            value = held[1]
        else:
            receipt = {}
            value = read(receipt)
            if stamp.digest is None or stamp.digest != receipt.get(path):
                self._observed.pop(path, None)
                stamp = object()
            self._kept[key] = (stamp, value)
        if self._inputs is not None:
            self._inputs[path] = getattr(stamp, "digest", object())
        return value

    def _keep(self, key: Any, stamp: Any, make: Callable[[], Any]) -> Any:
        held = self._kept.get(key)
        if held is not None and stamp is not None and held[0] == stamp:
            return held[1]
        value = make()
        if isinstance(key, tuple) and key[0] == "records":
            for other in [k for k in self._kept if isinstance(k, tuple) and k[0] == "records"]:
                del self._kept[other]
        self._kept[key] = (stamp, value)
        return value

    def _location(self) -> tuple[str, Path, int | None] | None:
        path = self.path
        try:
            if not path.exists():
                return None
            if path.is_dir():
                folder, rank = _run_folder(path)
                return "store", folder, rank
            return ("capture" if is_records_path(path) else "evidence"), path, None
        except OSError as error:
            raise ToolError(f"{path} cannot be read ({error}).") from None

    def locate(self) -> tuple[str, Path, int | None]:
        """What the path is now: `("store", run folder, rank)`, where the rank is the one a
        `rank=<n>` folder names, `("capture", file, None)` or `("evidence", file, None)`."""
        found = self._location()
        if found is None:
            raise ToolError(
                f"{self.path} does not exist. This server reads that one path: nothing has been written there yet,"
                " or the server was started on the wrong path."
            )
        kind, path, rank = found
        return kind, _own(path) if kind == "store" else path, rank

    def runs_folder(self) -> Path:
        """Where `list_runs` and `compare_runs` look: the folder given at start (`--runs`), or
        the one this run is kept in. For a run folder of a store that is the `runs/` folder
        beside it; for a capture or an evidence file it is the file's own folder."""
        if self.runs_path is not None:
            folder = self.runs_path
        else:
            found = self._location()
            folder = (found[1] if found else self.path.absolute()).parent
        _own(folder)
        if not folder.is_dir():
            raise ToolError(f"{folder} is not a folder: there are no runs to list. Start the server with --runs FOLDER "
                            "to name the folder of local files or the store the runs are kept in.")
        return folder

    def document(self, path: Path, keep: tuple[str, ...] = ()) -> dict[str, Any]:
        def read(receipt) -> dict[str, Any]:
            try:
                raw = path.read_bytes()
                receipt[path] = hashlib.sha256(raw).digest()
                found = _json_loads(raw.decode("utf-8"))
            except OSError as error:
                raise ToolError(f"{path} cannot be read ({error}).") from None
            except ValueError:
                raise ToolError(
                    f"{path} is not a JSON document. An evidence file is one JSON object; a capture of step"
                    " records must be named *.jsonl (or *.jsonl.gz)."
                ) from None
            if not isinstance(found, dict) or not (
                found.get("view") == ALL_RANKS_VIEW or isinstance(found.get("incidents"), list)
            ):
                raise ToolError(
                    f"{path} is JSON but not a TensorQuill evidence file: it has no `incidents` list and is"
                    " not an all-ranks view."
                )
            _ev_status._mark_unjudged_loss(found)
            _ev_status._read_checks(found)
            return found

        key = ("document", path)
        return _answered_from(self._decoded(key, path, read), keep)

    def capture(self, path: Path) -> tuple[list[dict[str, Any]], int]:
        """Every record of a `.jsonl` capture, all ranks and attempts, and the lines left out, as
        `read_jsonl` reads the file and the single-file command judges it: a whole last line with no
        newline is read whether or not another line was left out (a second read up to the last
        newline dropped it after one torn line, and a NaN on the last step then read as healthy).
        The scalar-only records are among them, in their place (WAVE_AL_CONTRACT.md section 4.6):
        whoever reads these sets them apart (`build_evidence` does), and only a series reads them."""

        def read(receipt) -> tuple[list[dict[str, Any]], int]:
            try:
                return _load_counted(path, None, scalars=True, receipt=receipt)
            except MalformedRecordError as error:
                raise ToolError(str(error)) from None
            except OSError as error:
                raise ToolError(f"{path} cannot be read ({error}).") from None
            except (TypeError, KeyError) as error:
                raise ToolError(f"{path} does not hold TensorQuill step records ({error!r}).") from None

        key = ("capture", path)
        return self._decoded(key, path, read)

    def _capture_stamp(self, path: Path) -> Any:
        """The stamp the capture's records now held were read under. What is built from them is
        kept under it, not under a stamp taken later: a line appended between the read and that
        stamp would have kept the shorter file's evidence as the longer one's (CLI-22, lane V5,
        Nov 19, 2026)."""
        return self._kept[("capture", path)][0]

    def capture_evidence(self, path: Path, rank: int) -> dict[str, Any]:
        end = self._capture_end(path)
        records, _ = self.capture(path)
        return self._capture_evidence(path, rank, records, end)

    def _capture_end(self, path: Path) -> dict[str, Any] | None:
        """The capture's end marker, read before its records: a run that closes in between is still open."""
        if not is_records_path(path):
            return None
        return read_end_marker(path) if self._inputs is None else _sink._read_end_marker(path, self._inputs)

    def _capture_evidence(self, path: Path, rank: int, records: list[dict[str, Any]],
                          end: dict[str, Any] | None) -> dict[str, Any]:
        """One rank's evidence from `records`, the capture's records as last read, and `end`, read before them: an
        answer that also says something of the records themselves reads them once and builds from those."""

        def build() -> dict[str, Any]:
            try:
                return _ev_rank._build_evidence([r for r in records if _rank_of(r) == rank], None, run_manifest=manifest or {}, end=end)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ToolError(f"the detectors could not read the records in {path} ({error!r}).") from None

        owner = _capture_owner(records, rank)
        end = _rank_marker(end, owner, rank)
        manifest = _ev_records._records_manifest(path, owner)
        stamp = self._capture_stamp(path)
        if stamp is not None and (digest := _ev_status._layout_digest(manifest)):
            stamp = (stamp, digest, manifest.get("run_id"))
        if stamp is not None and end is not None:
            stamp = (stamp, hashlib.sha256(json.dumps(_ev_batch.end_stamp(end)).encode("ascii")).digest())
        evidence = self._keep(("evidence", path, rank), stamp, build)
        run_id = evidence.get("run_id")
        evidence = {**evidence, "run": _manifest.run_block(run_id, manifest)}
        if not is_records_path(path):
            return evidence
        return _ev_rank.with_writers(_ev_rank.with_run_end(evidence, end), writers_block(path))

    def rank_records(self, rank: int | None, *, history: bool = False) -> tuple[
            list[dict[str, Any]], dict[str, dict[str, None]], dict[str, Any], list[dict[str, Any]]] | None:
        """One rank's step records in step order, the names they carry by kind, where they came
        from, and the rank's scalar-only records (WAVE_AL_CONTRACT.md section 4.6), resolved with
        the step records' cutoffs and set apart from them; None when the path is an evidence file
        with no records beside it. The scalar names are the step records' and the scalar-only
        records'. With `history`, the rank's attempts (`attempt_history`) are read with them, from the
        same read, and kept beside them; without it nothing more is kept than the resolved records."""
        kind, where, own_rank = self.locate()
        default_rank = own_rank
        if kind == "evidence":
            document = self.document(where)
            where = self._records_beside(where, document)
            if where is None:
                return None
            kind = "store" if where.is_dir() else "capture"
            if kind == "store" and _run_folder(where)[1] is not None:
                where, default_rank = _run_folder(where)
            if default_rank is None:
                default_rank = _judged_rank(document)
            _own(where)
        if kind == "capture":
            every, _ = self.capture(where)
            stamp: Any = self._capture_stamp(where)
            ranks = self._keep(("ranks", where), stamp, lambda: sorted({_rank_of(r) for r in every}))
            picked = _pick_rank(rank, default_rank, ranks, f"the capture {where}")

            def read() -> list[dict[str, Any]]:
                return load_records(every, rank=picked, all_attempts=True, scalars=True)
        else:
            folders = _discover_rank_folders(where)
            ranks = sorted(folders)
            if not ranks:
                raise ToolError(f"{where} holds no rank=<n> folder yet, so there are no step records to read.")
            picked = _pick_rank(rank, default_rank, ranks, f"the run folder {where}")
            parts = _parts_stamp(where, picked)
            stamp = {"parts": parts, "order": _ev_records._read_attempt_order(folders[picked])}

            def read() -> list[dict[str, Any]]:
                try:
                    return [r for part, _, _ in parts for r in _ev_records._checked_part(Path(part))
                            if r.get("rank", 0) == picked]
                except MalformedRecordError as error:
                    raise ToolError(str(error)) from None
                except ImportError:
                    raise ToolError(
                        "reading a store's step records needs pyarrow (the SDK's `flight` extra), which is not"
                        " installed here. The incidents and the all-ranks status do not need it."
                    ) from None
                except Exception as error:
                    raise ToolError(f"rank {picked}'s stored parts under {where} could not be read ({error}).") from None

        def index(with_history: bool) -> tuple[list[dict[str, Any]], dict[str, dict[str, None]], list[dict[str, Any]],
                                               SeriesIndex, dict[str, Any] | None]:
            every = read()
            how = "first_seen"
            if kind != "capture":
                # Use the order observed after reading these parts for both resolution and cache identity.
                stamp["order"] = _ev_records._read_attempt_order(folders[picked])
                stored, how, _ = stamp["order"]
                places = {a: _ev_records._attempt_place(stored, a) for a in {r.get("attempt", 0) for r in every}}
                every.sort(key=lambda r: places[r.get("attempt", 0)])
            made = _attempt_history(every, how) if with_history else None
            order = attempts_first_seen(every)
            records, scalar_only = set_apart_scalars(resolve_attempts(every))
            scalar_only = scalar_points_in_order(scalar_only, order=order)
            try:
                records = sorted(records, key=lambda r: int(r["step"]))
            except (KeyError, TypeError, ValueError) as error:
                raise ToolError(f"the records under {where} are not TensorQuill step records ({error!r}).") from None
            try:
                check_one_run([*records, *scalar_only])
            except ValueError as error:
                raise ToolError(f"rank {picked}'s step records in {where} cannot give a series: {error}.") from None
            names = _names(records)
            for record in scalar_only:
                logged = record.get("scalars")
                if isinstance(logged, Mapping):
                    names["scalar"].update(dict.fromkeys(str(n) for n in logged))
            return records, names, scalar_only, SeriesIndex(), made

        key = ("records", where, picked)
        kept = self._kept.get(key)
        if history and kept is not None and kept[0] == stamp and kept[1][4] is None:
            del self._kept[key]
        records, names, scalar_only, _, _ = self._keep(key, stamp, lambda: index(history))
        origin = {"records": str(where), "rank": picked}
        if kind == "store" and stamp["order"][2]:
            origin.update(attempt_order="numeric", attempt_note=_NUMERIC_ORDER)
        if len(ranks) > 1:
            origin["ranks_here"] = _ranges(ranks)
        return records, names, origin, scalar_only

    def _records_current(self, where: Path, rank: int, rows: list[dict[str, Any]]) -> bool:
        """Whether the selected rows still describe this rank when joining them to its findings."""
        stamp, kept = self._kept[("records", where, rank)]
        if kept[0] is not rows:
            return False
        if not isinstance(stamp, dict):
            return stamp == self._file_stamp(where)
        return (stamp["parts"] == _parts_stamp(where, rank)
                and stamp["order"] == _ev_records._read_attempt_order(where / f"rank={rank}"))

    def series_index(self, records: list[dict[str, Any]]) -> SeriesIndex | None:
        """The series index kept with `records` when they are the very list `rank_records` last gave for a rank
        and still holds under its stamp; None for records from anywhere else, which are then read whole."""
        for key, (_, value) in self._kept.items():
            if isinstance(key, tuple) and key[0] == "records" and value[0] is records:
                return value[3]
        return None

    def attempt_history(self, records: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Every attempt of the rank whose resolved records `rank_records(..., history=True)` last gave as `records`
        (`_attempt_history`); None for records from anywhere else, and for records a call without `history` read.

        A call without `history` keeps what it kept before: every record read is let go once the attempts are
        resolved. The first call with `history` for a state of the source reads the rank again, resolved rows and
        history from that one read, and keeps both in the entry, which goes when the stamp changes or another rank is
        read, so a call that asks for no attempt pays nothing for it. Measured on Dec 25, 2026 (Apple M1 Pro, Python
        3.12.3, `tracemalloc` after a collection) on 20,000 rows of one attempt and 2,000 of a later one resumed from
        step 2,000 (18,000 rows rolled back), 16 layers a row: after one default call a store held 48.3 MiB and a
        capture 126.0 MiB, as before this was added; after a call with `attempt` 146.4 MiB and 134.8 MiB."""
        for key, (_, value) in self._kept.items():
            if isinstance(key, tuple) and key[0] == "records" and value[0] is records:
                return value[4]
        return None

    def _records_beside(self, path: Path, document: Mapping[str, Any]) -> Path | None:
        """Where an evidence file's step records are: `--records`, the capture the command line
        writes it next to (`x.jsonl` for `x.evidence.json`, and for `x.evidence.compact.json`,
        the compact file `--compact` writes and a trigger hands an agent), or an all-ranks view's
        run folder."""
        if self.records_path is not None:
            if not self.records_path.exists():
                raise ToolError(f"{self.records_path}, given as --records, does not exist.")
            return self.records_path
        for ending in (".evidence.compact.json", ".evidence.json"):
            if path.name.endswith(ending):
                for suffix in (RECORDS_SUFFIX, GZIP_SUFFIX):
                    capture = path.with_name(path.name[: -len(ending)] + suffix)
                    if capture.is_file():
                        return capture
                break
        folder = document.get("run_folder")
        if document.get("view") == ALL_RANKS_VIEW and isinstance(folder, str) and Path(folder).is_dir():
            return Path(folder)
        return None

    def open(self, rank: int | None, keep: tuple[str, ...] = ()) -> dict[str, Any]:
        """The evidence to answer from: `{"shape", "evidence", "source"}`. `shape` is `rank` for
        one rank's evidence and `all_ranks` for the view of a whole run folder. `keep` names the keys of
        `_NOT_ANSWERED` the evidence keeps (`_answered_from`). For a run folder of a store and for a capture,
        `found_by` beside the evidence holds `_found_by` of each rank of a store's run folder, or of the
        capture's rank this answer is of, which no answer carries."""
        kind, where, own_rank = self.locate()
        source: dict[str, Any] = {"path": str(self.path), "kind": kind}
        if kind == "capture":
            end = self._capture_end(where)
            records, skipped = self.capture(where)
            ranks = sorted({_rank_of(r) for r in records})
            picked = _pick_rank(rank, None, ranks, f"the capture {where}")
            evidence = self._capture_evidence(where, picked, records, end)
            source["rank"] = picked
            written = [r for r in records if _rank_of(r) == picked and _step_of(r) is not None and not is_scalar_record(r)]
            current = resolve_attempts(written)
            if current:
                source["steps"] = _step_range(current)
            if len(current) != len(written):
                source["steps_all_attempts"] = _step_range(written)
                source["steps_note"] = (
                    "a later attempt resumed from an earlier step, so what earlier attempts wrote from that step on is"
                    " rolled back: `steps` is the run as it stands, `steps_all_attempts` every record written"
                )
            if len(ranks) > 1:
                source["ranks_here"] = _ranges(ranks)
                source["note"] = f"this file holds ranks {_ranges(ranks)}; this answer is rank {picked} (pass rank= for another)"
            if skipped:
                source["lines_left_out"] = skipped
            shape = "rank"
        elif kind == "evidence":
            evidence = self.document(where, keep)
            shape = "all_ranks" if evidence.get("view") == ALL_RANKS_VIEW else "rank"
            if shape == "all_ranks":
                source["kind"] = "all_ranks_evidence"
                source["written_at_ms"] = evidence.get("written_at_ms")
            else:
                own = _judged_rank(evidence)
                if rank is not None and isinstance(own, int) and own != rank:
                    raise ToolError(f"{where} is rank {own}'s evidence; it says nothing about rank {rank}.")
                if isinstance(own, int):
                    source["rank"] = own
                if note := _ev_rank.rank_conflict(evidence):
                    source["rank_note"] = note
        else:
            from . import evidence_report_store as _ev_store

            look = _ev_store._store_look(_ev_all_ranks._all_ranks_source(where))
            if not look["folders"] and look["status"] is None:
                raise ToolError(
                    f"{where} holds no rank=<n> folder and no watchdog.json: it is not a run folder in a"
                    " tensorquill-server store (runs/<run_id>), or nothing has been stored for the run yet."
                )
            evidence = look["view"]
            source["path"] = str(where)
            shape = "all_ranks"
        source["run_id"] = evidence.get("run_id")
        opened = {"shape": shape, "evidence": _answered_from(evidence, keep), "source": source, "default_rank": own_rank}
        if kind == "store":
            opened["store"] = {key: look[key] for key in ("unreadable", "disagree", "status")}
            opened["found_by"] = {n: _found_by(one.get("found_by") or ()) for n, one in look["adjusted"].items()}
        elif kind == "capture":
            at = {_step_of(r): r.get("attempt") for r in current}
            opened["found_by"] = {picked: _found_by([i.get("kind"), i.get("step"), at.get(i.get("step"))]
                                                    for i in evidence.get("incidents") or ()
                                                    if isinstance(i, dict) and type(i.get("step")) is int)}
        return opened


def _found_by(found: Iterable[Any]) -> dict[str, dict[int, list[int]]]:
    """One rank's attempts that found each kind at each step (kind, then step), from `[kind, step, attempt]`: a store's
    from what its judge wrote on each incident (`read_server_report`'s `found_by`), a capture's from the attempt of the
    resolved record at the incident's step. Kept in `Source.open`'s answer beside the evidence, never in it, and read
    by `list_incidents`' cursor alone (`mcp_incidents._attempts`)."""
    by: dict[str, dict[int, list[int]]] = {}
    for kind, step, attempt in found:
        if isinstance(kind, str) and type(step) is int and type(attempt) is int:
            held = by.setdefault(kind, {}).setdefault(step, [])
            if attempt not in held:
                held.append(attempt)
                held.sort()
    return by


def records_folder_view(where: Path, keep: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """`Source.open`'s answer for the all-ranks view of a folder of records files every rank writes to
    (`all_ranks_evidence`: its run written to last, every rank judged here from its records), or None for any other
    folder. `keep` is `Source.open`'s."""
    if _ev_all_ranks._records_run(where) is None:
        return None
    evidence = _answered_from(all_ranks_evidence(where), keep)
    return {"shape": "all_ranks", "evidence": evidence, "default_rank": None,
            "source": {"path": str(_own(where)), "kind": "records_folder", "run_id": evidence.get("run_id")}}


def _attempt_history(every: list[dict[str, Any]], order: str) -> dict[str, Any]:
    """One rank's every attempt from every record read, training and scalar-only, before any is resolved away or set
    apart: the rank timeline (`_attempt_timeline`, the order the records give: a file's order of writing, a store's
    stored order) with `superseded_from_step` and `superseded_rows` only where a later attempt replaced the attempt,
    each attempt's training records in the order written and its scalar-only records, the names every attempt's
    records carry, and how the order was set (`order`)."""
    spans, _ = _ev_records._attempt_timeline(every)
    training: dict[Any, list[dict[str, Any]]] = {}
    scalar_only: dict[Any, list[dict[str, Any]]] = {}
    for record in every:
        (scalar_only if is_scalar_record(record) else training).setdefault(record.get("attempt", 0), []).append(record)
    names = _names(r for r in every if not is_scalar_record(r))
    for record in every:
        logged = record.get("scalars")
        if is_scalar_record(record) and isinstance(logged, Mapping):
            names["scalar"].update(dict.fromkeys(str(n) for n in logged))
    return {"spans": spans, "training": training, "scalar_only": scalar_only, "names": names, "order": order}


def _judged_rank(document: Mapping[str, Any]) -> int | None:
    return _ev_rank.judged_rank(document)


def _pick_rank(asked: int | None, default: int | None, ranks: list[int], what: str) -> int:
    """The rank to read: the one asked for, else the one the path names, else the lowest."""
    wanted = asked if asked is not None else default
    if wanted is None:
        return ranks[0] if ranks else 0
    if wanted not in ranks:
        held = f"it holds rank{'s' if len(ranks) != 1 else ''} {_ranges(ranks)}" if ranks else "it holds no step records yet"
        raise ToolError(f"rank {wanted} is not in {what}: {held}.")
    return wanted


def _names(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, None]]:
    """The names step records carry, by kind, in the order they first appear."""
    found: dict[str, dict[str, None]] = {kind: {} for kind in SERIES_KINDS}
    fields = (("layers", "layer"), ("grad_norms", "parameter"), ("weight_norms", "parameter"), ("update_rms", "parameter"),
              ("moe", "router"), ("scalars", "scalar"))
    for record in records:
        for field, kind in fields:
            value = record.get(field)
            if isinstance(value, dict):
                found[kind].update(dict.fromkeys(value))
        for field in RUN_LEVEL:
            if record.get(field) is not None:
                found["scalar"].setdefault(field)
        data = record.get("data")
        if isinstance(data, Mapping):
            for field in DATA_SCALARS:
                if data.get(field) is not None:
                    found["data"].setdefault(field)
        probe = record.get("probe")
        if isinstance(probe, Mapping) and "error" not in probe:
            head, attention = probe.get("head"), probe.get("attention")
            if isinstance(head, Mapping) and isinstance(head.get("module"), str):
                found["head"].setdefault(head["module"])
            if isinstance(attention, Mapping):
                found["attention"].update(dict.fromkeys(k for k, v in attention.items() if isinstance(v, Mapping)))
    return found


def _integer(arguments: Mapping[str, Any], name: str, *, minimum: int | None = None, maximum: int | None = None) -> int | None:
    value = arguments.get(name)
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"`{name}` must be a whole number, not {value!r}.")
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        bounds = f"between {minimum} and {maximum}" if minimum is not None and maximum is not None else f"{minimum} or more"
        raise ToolError(f"`{name}` must be {bounds}, not {value}.")
    return value
