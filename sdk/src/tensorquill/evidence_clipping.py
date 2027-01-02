"""Read clipping evidence from collected training records, independently of the optimizer step."""

from __future__ import annotations

import math
import re
import struct
from collections import Counter
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Any, Iterable, Mapping

from . import evidence_records as _ev_records
from . import evidence_steps as _ev_steps
from . import identity
from .readers import _CLIP_SOURCES


@dataclass(frozen=True, slots=True)
class ClipCall:
    ordinal: int
    source: str | None
    source_version: str | None
    algorithm: str | None
    outcome: str | None
    optimizer: int | None
    group: int | None
    parameters: tuple[int, ...] | None
    scope: str | None
    unscale: str | None
    gradients: str | None
    norm: float | str | None
    norm_type: float | str | None
    limit: float | str | None
    dtype: str | None
    threshold: str | None
    coefficient: float | str | None
    changed: bool | None
    comparison: str | None
    factor: float | None = None
    origin: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ClipUpdate:
    run_id: str | None
    rank: int | None
    attempt: int | None
    step: int | None
    clip_grad_norm: float | str | None
    clip_calls: int | None
    clip_grad_norm_whole: bool | None
    calls: tuple[ClipCall, ...]
    omitted: int | None
    incomplete: str | None
    result: str
    application: str
    reporter: str | None
    optimizers_skipped: int | None
    optimizers: int | None


def _single(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def _half(value):
    try:
        return struct.unpack("e", struct.pack("e", _single(value)))[0]
    except OverflowError:
        return math.inf


def _bfloat(value):
    """Round a binary32 value to its top 16 bits, breaking ties toward even."""
    bits = struct.unpack("I", struct.pack("f", value))[0]
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("f", struct.pack("I", rounded))[0]


_CAST = {"float64": float, "float32": _single, "float16": _half, "bfloat16": _bfloat}


def _torch_factors(norm, limit, dtype) -> set[float | None]:
    """Return possible factors after rounding, including None for unknown device behavior.

    The device is unknown. Some devices flush subnormal intermediates to zero or add
    epsilon in float32 before rounding the result to the norm's dtype.
    """
    cast = _CAST[dtype]

    def factor(denominator):
        reciprocal = 1 / denominator
        product = cast(reciprocal) * (limit if dtype == "float64" else _single(limit))
        tiny = 2.**-1022 if dtype == "float64" else 2.**-126
        if 0 < limit < tiny or 0 < reciprocal < tiny or 0 < product < tiny:
            return None
        return min(cast(product), 1.)

    denominators = {cast(norm + cast(1e-6))}
    if dtype in ("float16", "bfloat16"):
        denominators.add(cast(norm + _single(1e-6)))
    return {factor(d) for d in denominators}


_RELEASES = {f"2.{minor}.0" for minor in range(6, 17)} | {"2.7.1", "2.9.1", "2.12.1", "2.14.1"}
_SOURCES = ("torch", "manual", "explicit", "custom", *_CLIP_SOURCES)


def _choice(value, choices):
    return value if isinstance(value, str) and value in choices else None


def _number(value):
    if type(value) is float and math.isfinite(value) or type(value) is int and abs(value) <= 2**53:
        return float(value)
    return _choice(value, ("nan", "inf", "-inf"))


def _index(value, bound=2**63):
    return value if type(value) is int and 0 <= value < bound else None


def _parameters(value):
    if isinstance(value, list) and len(value) <= 64 and all(_index(i) is not None for i in value):
        return tuple(value)
    return None


def _call(data):
    norm, limit = _number(data.get("norm")), _number(data.get("limit"))
    source = _choice(data.get("source"), _SOURCES)
    version = data.get("source_version")
    if not isinstance(version, str) or len(version) > 32 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version):
        version = None
    outcome = _choice(data.get("outcome"), ("attempted", "completed", "failed", "norm_only"))
    algorithm = _choice(data.get("algorithm"), ("norm", "value", "custom"))
    scope = _choice(data.get("scope"), ("rank", "whole"))
    gradients = _choice(data.get("gradients"), ("present", "none"))
    threshold = None
    if (algorithm == "norm" and scope and isinstance(norm, float) and isinstance(limit, float)
            and norm >= 0 and limit >= 0):
        threshold = "above" if norm > limit else "below" if norm < limit else "equal"
    comparison = _choice(data.get("comparison"), ("all", "sample"))
    parameters = _parameters(data.get("parameters"))
    if not (source and source != "manual" and outcome == "completed" and scope and gradients == "present"
            and parameters != () and type(data.get("changed")) is bool):
        comparison = None
    clip = ClipCall(
        ordinal=data["ordinal"], source=source, source_version=version,
        algorithm=algorithm, outcome=outcome, optimizer=_index(data.get("optimizer"), 2**31),
        group=_index(data.get("group"), 2**31), parameters=parameters,
        scope=scope, unscale=_choice(data.get("unscale"), ("before", "after", "not_scaled")),
        gradients=gradients, norm=norm, norm_type=_number(data.get("norm_type")), limit=limit,
        dtype=_choice(data.get("dtype"), _CAST), threshold=threshold,
        coefficient=_number(data.get("coefficient")), changed=data["changed"] if comparison else None,
        comparison=comparison,
    )
    return _factor(clip, data)


def _factor(clip, data):
    if clip.outcome != "completed":
        return replace(clip, reason=clip.outcome or "invalid")
    if clip.algorithm == "value":
        return replace(clip, reason="value")
    if clip.scope is None:
        return replace(clip, reason="scope")
    if clip.gradients != "present":
        return replace(clip, reason="gradients")
    if (clip.algorithm is None or clip.source in (None, "manual") or clip.parameters == ()
            or "unscale" in data and clip.unscale is None
            or "source_version" in data and clip.source_version is None
            or "dtype" in data and clip.dtype is None and "coefficient" in data
            or "norm_type" in data and clip.norm_type in (None, "nan")):
        return replace(clip, reason="invalid")
    for key, value in (("norm", clip.norm), ("limit", clip.limit)):
        if isinstance(value, str):
            return replace(clip, reason="nonfinite")
        if key in data and (value is None or value < 0):
            return replace(clip, reason="invalid")
    observed = clip.coefficient
    if "coefficient" in data and not (isinstance(observed, float) and 0 <= observed <= 1):
        return replace(clip, reason="invalid")
    if (clip.source == "torch" and clip.algorithm == "norm" and clip.source_version in _RELEASES
            and clip.dtype and clip.norm is not None and clip.limit is not None
            and clip.norm_type not in (None, "nan")):
        if _CAST[clip.dtype](clip.norm) != clip.norm:
            return replace(clip, reason="inputs")
        candidates = _torch_factors(clip.norm, clip.limit, clip.dtype)
        if None in candidates:
            if observed is not None:
                return replace(clip, factor=observed, origin="observed")
            return replace(clip, reason="inputs")
        if not all(math.isfinite(value) for value in candidates):
            return replace(clip, reason="nonfinite")
        if observed is None:
            if len(candidates) != 1:
                return replace(clip, reason="inputs")
            return replace(clip, factor=next(iter(candidates)), origin="calculated")
        if observed not in candidates:
            return replace(clip, reason="conflict")
    if observed is not None:
        return replace(clip, factor=observed, origin="observed")
    return replace(clip, reason="unsupported")


def _details(record):
    if "clipping" not in record:
        return (), None, "absent"
    data = record["clipping"]
    invalid = (), None, "invalid"
    if not isinstance(data, Mapping):
        return invalid
    if type(data.get("version")) is not int or data["version"] != 1:
        return (), None, "version"
    rows = data.get("calls")
    if not isinstance(rows, list) or len(rows) > 32:
        return invalid
    omitted = _index(data.get("omitted"))
    incomplete = _choice(data.get("incomplete"), ("compiled", "buffer", "unobserved"))
    if (omitted is None and ("omitted" in data or not incomplete)
            or "incomplete" in data and not incomplete):
        return invalid
    previous = 0
    for index, row in enumerate(rows, 1):
        ordinal = _index(row.get("ordinal")) if isinstance(row, Mapping) else None
        if not ordinal or ordinal <= previous or omitted is not None and ordinal > index + omitted:
            return invalid
        previous = ordinal
    aggregate_count = _index(record.get("clip_calls"))
    if omitted == 0 and incomplete is None and (
        aggregate_count is not None and aggregate_count > len(rows)
        or not rows and record.get("clip_grad_norm") is not None
    ):
        incomplete = "invalid"
    return tuple(_call(row) for row in rows), omitted, incomplete


def _result(calls, complete):
    if any(call.factor is not None and call.factor < 1 for call in calls):
        return "reduced"
    if not complete or any(call.factor is None for call in calls):
        return "unknown"
    return "one" if calls else "no_call"


def _application(record):
    """A partial report covers the reported set. It does not identify the optimizers that ran."""
    skipped = record.get("step_skipped")
    unknown = "unknown", None, None, None
    if "diagnostic_context" in record and "step_skipped" not in record:
        from . import capture_context

        return capture_context.observed_application(record), None, None, None
    if type(skipped) is not bool:
        return unknown
    if not skipped:
        if any(k in record for k in ("step_skipped_by", "step_skipped_part", "step_skipped_not_read", "scaler_applied")):
            return unknown
        if "step_skipped_from" in record and not _ev_steps.optimizers_verdict(record):
            return unknown
        return "applied", record.get("step_skipped_from"), None, None
    reporter = _ev_steps.skipped_by(record)
    if ("step_skipped_by" in record and record["step_skipped_by"] != reporter
            or "step_skipped_from" in record and not (reporter == "optimizer" and _ev_steps.optimizers_verdict(record))
            or reporter in ("scaler", "both") and "scaler_applied" in record):
        return unknown
    if "step_skipped_part" in record:
        part = record["step_skipped_part"]
        if reporter != "caller" and isinstance(part, Mapping):
            count, of = _index(part.get("skipped")), _index(part.get("of"))
            if count and of and count < of:
                if "step_skipped_not_read" in record:
                    return "unknown", reporter, None, of
                return "partial", reporter, count, of
        return "unknown", reporter, None, None
    if "step_skipped_not_read" in record:
        return "unknown", reporter, None, None
    return "skipped", reporter, None, None


def clipping_update(record: Mapping[str, Any]) -> ClipUpdate | None:
    """Read one rank's attempted update. Scalar-only rows have no update."""
    from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

    if record.get("seq") is not None or identity.is_scalar_record(record):
        return None
    unread = record.get(COLUMNS_NOT_READ)
    if isinstance(unread, ColumnsNotRead) and "extra_json" in unread:
        calls, omitted, incomplete = (), None, "unreadable"
        whole = aggregate_count = None
        application, reporter, count, of = "unknown", None, None, None
    else:
        calls, omitted, incomplete = _details(record)
        whole = record.get("clip_grad_norm_whole")
        aggregate_count = _index(record.get("clip_calls"))
        application, reporter, count, of = _application(record)
    return ClipUpdate(
        run_id=_ev_records.run_of(record), rank=_index(record.get("rank", 0), 2**31),
        attempt=_index(record.get("attempt", 0)), step=_index(record.get("step")),
        clip_grad_norm=_number(record.get("clip_grad_norm")), clip_calls=aggregate_count,
        clip_grad_norm_whole=whole if type(whole) is bool else None,
        calls=calls, omitted=omitted, incomplete=incomplete,
        result=_result(calls, omitted == 0 and incomplete is None),
        application=application, reporter=reporter, optimizers_skipped=count, optimizers=of,
    )


@dataclass(frozen=True, slots=True)
class ClipRates:
    """Count retained calls and conclusive updates separately.

    omitted_calls counts only reported omissions. incomplete includes updates with unknown coverage.
    """

    reduced_calls: int
    known_calls: int
    unavailable_calls: int
    omitted_calls: int
    incomplete: int
    reduced: int
    one: int
    unknown: int
    no_call: int

    @property
    def updates(self) -> int:
        return self.reduced + self.one + self.unknown + self.no_call

    @property
    def call_fraction(self) -> float | None:
        return self.reduced_calls / self.known_calls if self.known_calls else None

    @property
    def update_fraction(self) -> float | None:
        known = self.reduced + self.one
        return self.reduced / known if known else None


@dataclass(frozen=True, slots=True)
class ClipSummary:
    attempted: ClipRates
    applied: ClipRates
    skipped: int
    partial: int
    unknown: int
    unowned: int
    excluded: int
    run_id: str | None
    rank: int | None


def _count(counts, update, calls):
    known = [c.factor for c in calls if c.factor is not None]
    counts["known"] += len(known)
    counts["reduced_calls"] += sum(f < 1 for f in known)
    counts["unavailable"] += len(calls) - len(known)
    counts["omitted"] += update.omitted or 0
    complete = update.omitted == 0 and update.incomplete is None and len(calls) == len(update.calls)
    counts["incomplete"] += not complete
    counts[_result(calls, complete)] += 1


def _rates(counts):
    return ClipRates(counts["reduced_calls"], counts["known"], counts["unavailable"], counts["omitted"],
                     counts["incomplete"], counts["reduced"], counts["one"], counts["unknown"], counts["no_call"])


def clipping_summary(records: Iterable[Mapping[str, Any]]) -> ClipSummary:
    """Count a resolved training history ordered by retained step on the first row's run and rank.

    A later attempt must start beyond the retained prefix regardless of its numeric ID.
    Exclude foreign, malformed or late rows and extra copies. Conflicting copies leave one
    unknown update. Applied rates require complete success and owned calls.
    """
    attempted, applied, application = Counter(), Counter(), Counter()
    unowned = excluded = 0
    run = rank = None

    def updates():
        nonlocal excluded, run, rank
        previous = None
        for record in records:
            try:
                identity.check(record)
            except identity.MalformedRecordError:
                excluded += 1
                continue
            update = clipping_update(record)
            if update is None:
                continue
            if rank is None:
                run, rank = update.run_id, update.rank
            if (run, rank) != (update.run_id, update.rank):
                excluded += 1
                continue
            if previous is not None and (
                update.step < previous.step or update.step == previous.step and update.attempt != previous.attempt
            ):
                excluded += 1
                continue
            previous = update
            yield update

    for _, copies in groupby(updates(), key=lambda u: (u.attempt, u.step)):
        update = None
        conflict = False
        for other in copies:
            if update is None:
                update = other
                continue
            excluded += 1
            if update != other:
                conflict = True
        if conflict:
            attempted["unknown"] += 1
            attempted["incomplete"] += 1
            application["unknown"] += 1
            continue
        _count(attempted, update, update.calls)
        application[update.application] += 1
        if update.application == "applied":
            owned = tuple(call for call in update.calls if call.optimizer is not None)
            unowned += len(update.calls) - len(owned)
            _count(applied, update, owned)
    return ClipSummary(_rates(attempted), _rates(applied), application["skipped"], application["partial"],
                       application["unknown"], unowned, excluded, run, rank)
