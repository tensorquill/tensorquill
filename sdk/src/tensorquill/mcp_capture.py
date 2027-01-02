"""Validated capture records for the private measurement reader."""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
import re
import zlib

from . import evidence_continuity as _ev_continuity
from . import evidence_rank as _ev_rank
from . import evidence_records as _ev_records
from . import manifest, sink
from .identity import check, in_file, is_scalar_record
from .mcp_observations import observations
from .mcp_access import STALE_SELECTION, UNAVAILABLE, _SIZE
from .mcp_source import ALL_RANKS_VIEW, ToolError, _judged_rank
from .sink import is_records_path


CAPTURE_BYTES = 128 * 1024 * 1024
FRAME_BYTES = 8 * 1024 * 1024
_FIELDS = frozenset("""
    schema_version step ts scalars measurements whole grad_norm weight_norm grad_scale clip_grad_norm
    clip_grad_norm_whole microbatches microbatches_noted clip_calls step_time data_wait lr training_loss
    training_loss_requested grad_norms weight_norms update_rms replica_spread replica_spread_scope moe
    moe_source moe_top_k moe_left_out moe_unassigned layers_not_read weights_not_read grads_not_read update_not_read
    moe_refused token_entropy_refused layers moe_stats token_entropy step_skipped data checkpoint
    passes expert_parameters evaluation integrity numerical_context
    resume_position weights_unchanged weights_unchanged_16bit weight_dtypes loss_weighting step_skipped_part
    step_skipped_not_read step_skipped_by step_skipped_from scaler_applied batch_plan batch_units phase
    frozen_weights replica system clipping probe
""".split())


def configured(source):
    """Only a configured capture or a companion of the named evidence file."""
    if getattr(source, "export_selection", None) is not None or not source.path.is_file():
        return None
    if is_records_path(source.path):
        return Capture(source, source.path)
    records = source._records_beside(source.path, {})
    if (records is None or not is_records_path(records) or not records.is_file()
            or source.records_path is None and records.is_symlink()):
        return None
    return Capture(source, records)


def _batches(records, run):
    """Keep rejected labels distinct and outside the dashboard's label alphabet."""
    batch = []
    size = 0
    for record in records:
        row = observations({key: value for key, value in record.items() if key in _FIELDS}, capture=True)
        block = row.get("measurements")
        if isinstance(block, dict) and isinstance(block.get("entries"), list) and not _ev_continuity._identified(record):
            # Keep the attachment ordinal but never assign a legacy default to a checkpoint.
            for entry in block["entries"]:
                if isinstance(entry, dict) and entry.get("source") == "continuity":
                    entry.pop("value", None)
        row.update(run_id=run, rank=record.get("rank", 0), attempt=record.get("attempt", 0))
        if is_scalar_record(record):
            row.update(record="scalars", seq=record["seq"])
        length = len(json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()) + 1
        if length > FRAME_BYTES - 128:
            raise ToolError(_SIZE)
        if len(batch) == 1024 or size + length > FRAME_BYTES - 128:
            yield batch
            batch = []
            size = 0
        batch.append(row)
        size += length
    if batch:
        yield batch


def _check_cut(file, start, end, remaining):
    """The sink treats a member beyond its inflation limit like a torn one. Refuse oversize input."""
    boundaries = itertools.chain((start,), sink._sink_headers(file, start + 1, end))
    for at, stop in itertools.pairwise(boundaries):
        inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
        file.seek(at)
        budget = remaining
        while file.tell() < stop and not inflater.eof:
            block = file.read(min(65536, stop - file.tell()))
            if not block:
                break
            try:
                budget -= len(inflater.decompress(block, budget + 1))
            except zlib.error:
                break
            if budget < 0:
                raise ToolError(_SIZE)


def _pieces(path):
    """Bound the bytes offered to the line decoder, including ignored fields and torn lines."""
    remaining = CAPTURE_BYTES
    with path.open("rb") as file:
        if not sink.is_gzip_records(path):
            while piece := file.readline(remaining + 1):
                remaining -= len(piece)
                if remaining < 0:
                    raise ToolError(_SIZE)
                yield piece
            return
        at, size = 0, os.fstat(file.fileno()).st_size
        while at < size:
            units = []
            found = sink.read_members(file, at, size, most_bytes=0, final=True, most=remaining, units=units)
            if found.cut:
                _check_cut(file, at, units[0][1], remaining)
            at = found.end
            remaining -= len(found.data)
            if remaining < 0:
                raise ToolError(_SIZE)
            yield from io.BytesIO(found.data)


def _validated(path, proof):
    for number, record in _ev_records._jsonl_lines(path, proof, pieces=_pieces(path)):
        if record is not None:
            check(record, in_file(path, number))
            if record.get("rank", 0) > 99999:
                raise ToolError(UNAVAILABLE)
        yield record


class Capture:
    """Pin the configured locations and verify the observed bytes before using a cached page."""

    def __init__(self, source, path):
        self.source = source
        self.path = path
        self.paths = {p: p.resolve(strict=True) for p in (source.path, path)}
        self.stamps = self.digest = None
        self.skipped = 0

    def _observe(self, previous=None):
        if any(not p.is_file() or p.resolve(strict=True) != target for p, target in self.paths.items()):
            raise ToolError(UNAVAILABLE)
        version = sink._file_version(self.path.stat())
        if not sink.is_gzip_records(self.path) and version.size > CAPTURE_BYTES:
            raise ToolError(_SIZE)
        # Hash the physical file. The legacy stamp decodes gzip before we can impose a limit.
        observed = sink._FileObservation.observe(self.path, version, previous[-1] if previous else None)
        if self.source.path == self.path:
            return (observed,)
        return self.source._file_stamp(self.source.path), observed

    def current(self):
        try:
            return self.stamps is not None and self._observe(self.stamps) == self.stamps
        except (OSError, RuntimeError, ToolError):
            return False

    def matches(self, stamp):
        """A series may reuse measurements only when its own reader consumed the same bytes."""
        return stamp.version == self.stamps[-1].version and stamp.digest == self.digest

    def upload(self, reader):
        """Validate without caching rows, then stream and verify the same input before publishing."""
        stamps = self._observe()
        rank = run = None
        if self.source.path != self.path:
            doc = self.source.document(self.source.path)
            run = doc.get("run_id")
            if not run or _ev_rank.rank_conflict(doc):
                raise ToolError(UNAVAILABLE)
            if doc.get("view") != ALL_RANKS_VIEW:
                rank = _judged_rank(doc)
                if rank is None:
                    raise ToolError(UNAVAILABLE)
        count = skipped = 0
        proof = hashlib.sha256()
        for record in _validated(self.path, proof):
            if record is None:
                skipped += 1
                continue
            if run is None:
                run = _ev_records.run_of(record)
            elif run != _ev_records.run_of(record):
                raise ToolError(UNAVAILABLE)
            if rank is None or record.get("rank", 0) == rank:
                count += 1
        if not count or run and (run in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]{1,255}", run)
                                 or manifest._safe_text(run, ()) != run):
            raise ToolError(UNAVAILABLE)
        if self._observe(stamps) != stamps:
            raise ToolError(STALE_SELECTION)

        def selected():
            for row in _validated(self.path, sent):
                if row is not None:
                    if _ev_records.run_of(row) != run:
                        raise ToolError(STALE_SELECTION)
                    if rank is None or row.get("rank", 0) == rank:
                        yield row

        sent = hashlib.sha256()
        reader.request("capture_begin", {"run_id": run})
        for batch in _batches(selected(), run):
            reader.request("capture_rows", {"rows": batch})
        if proof.digest() != sent.digest() or self._observe(stamps) != stamps:
            raise ToolError(STALE_SELECTION)
        end = {"count": count}
        if skipped:
            end["incomplete_history"] = True
        reader.request("capture_end", end)
        if self._observe(stamps) != stamps:
            raise ToolError(STALE_SELECTION)
        reader.rank = rank
        self.stamps = stamps
        self.digest = sent.digest()
        self.skipped = skipped
