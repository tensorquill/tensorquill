"""Bounded descriptive numerical observations from one rank's effective training rows."""

import copy
import math
from collections import Counter, deque
from collections.abc import Mapping
from statistics import median
from typing import Any, TypedDict

from . import capture_context, capture_health, data_checks, measurements
from . import evidence_clipping as _ev_clipping
from . import evidence_common as _ev_common
from . import evidence_experts as _ev_experts
from . import evidence_loss as _ev_loss
from . import evidence_records as _ev_records
from . import evidence_training as _ev_training
from .flight_rows import _RepeatedNames, _named_values, _numerical_context


class Health(TypedDict):
    v: int
    rank: int
    streaks: list[dict[str, Any]]
    weights: list[dict[str, Any]]
    experts: list[dict[str, Any]]
    peaks: list[dict[str, Any]]
    loss: dict[str, Any] | None
    not_checked: dict[str, int]
    omitted: dict[str, int]


_LIMITS = {"float16": 65504., "bfloat16": (2 - 2**-7) * 2**127, "float32": (2 - 2**-23) * 2**127}
_HISTORY = ("streaks", "weights", "experts", "peaks")
_GAPS = {"missing_context", "invalid_context", "stopped", "duplicate", "gap", "application",
         "pre_clip", "post_clip", "weights", "experts", "dtype", "nonfinite_peak", "loss", "history"}


def _weights(counts):
    _ev_training._fields(counts, "unchanged comparable excluded unreadable")
    for n in counts.values():
        _ev_training._count(n)
    n = counts["comparable"]
    _ev_training._require(counts["unchanged"] <= n and n + counts["unreadable"] < 2**53)
    return dict(counts, method="equal_l2_f64", share=counts["unchanged"] / n if n else None)


def _context(record):
    raw = _numerical_context(record.get("numerical_context"))
    try:
        fields = "v loss_window output_weights dtypes weights"
        if type(raw) is dict and "pre_complete" in raw:
            fields += " pre_complete post_complete"
            _ev_training._require(type(raw["pre_complete"]) is bool and type(raw.get("post_complete")) is bool)
        _ev_training._fields(raw, fields)
        _ev_training._require(type(raw["v"]) is int and raw["v"] == 1 and type(raw["output_weights"]) is list)
        capture_health.declaration({k: raw[k] for k in ("output_weights", "loss_window")})
        dtypes = raw["dtypes"]
        _ev_training._require(type(dtypes) is dict and len(dtypes) <= 128
                              and all(capture_context._name(k) and v in _LIMITS for k, v in dtypes.items()))
        counts = raw["weights"]
        weights = _weights(counts) if counts is not None else None
        return raw, weights
    except (ValueError, TypeError, OverflowError):
        return None, None


def _observations(record, key):
    values = _ev_common._object(record, key)
    if type(values) is not dict and not isinstance(values, _RepeatedNames):
        values = _named_values(values.items())
    repeated = values.repeated.intersection(values) if isinstance(values, _RepeatedNames) else ()
    return values, repeated


def _gradient_scope(record, context, boundary, total):
    """Current readable participants, independent of warnings from earlier excluded reads."""
    if (context.get("post_complete") is not True or boundary["timing"] != "optimizer_pre"
            or not _ev_training._magnitude(total)):
        return None
    norms, repeated = _observations(record, "grad_norms")
    if not norms or repeated:
        return None
    positive = False
    for name, value in norms.items():
        value = _ev_common._wire_float(value)
        if not isinstance(name, str) or not name or not _ev_training._magnitude(value):
            return None
        positive |= value > 0
    return frozenset(norms) if positive == (total > 0) else None


def _median(values):
    result = median(values)
    if math.isfinite(result):
        return result
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle - 1] / 2 + ordered[middle] / 2


def _expert(sample):
    result = dict(observed=0, population=None, minimum_id=None, minimum=None, median=None, ratio=None)
    if not sample or "reason" in sample or sample["layout"] != "stacked":
        return dict(result, reason="unsupported" if sample else "unavailable")
    values = [(float(n), i) for n, i in zip(sample["weight_l2"], sample["expert_ids"]) if n is not None]
    result.update(observed=len(values), population=sample["n_experts"])
    if values:
        result["minimum"], result["minimum_id"] = min(values)
        result["median"] = _median([n for n, _ in values])
    if len(values) != sample["n_experts"]:
        return dict(result, reason="incomplete")
    if result["median"] == 0:
        return dict(result, reason="zero_median")
    return dict(result, reason=None, ratio=result["minimum"] / result["median"])


def _comparison(before, after):
    change = after - before
    ratio = after / before if before else None
    reason = None if before else "zero_baseline"
    if not math.isfinite(change):
        change, reason = None, "overflow"
    if ratio is not None and not math.isfinite(ratio):
        ratio, reason = None, "overflow"
    return dict(change=change, ratio=ratio, reason=reason)


def _objective(record, loss):
    if not measurements._label(loss.get("name"), key=True) or not _ev_training._finite(loss.get("value")):
        return None
    key = loss["name"], loss["contributions"]
    if "loss_weighting" not in record:
        return key
    note = _ev_common._object(record, "loss_weighting")
    if (note.get("objective") in _ev_loss.OBJECTIVES and note.get("rank_reduction") in _ev_loss.REDUCTIONS
            and note.get("precision") in _ev_loss.PRECISIONS and "state" not in note):
        return (*key, note["objective"], note["rank_reduction"], note["precision"])
    return None


class _Windows:
    """A window becomes eligible as a reference exactly size updates after it closes."""

    def __init__(self):
        self.reset(None)

    def reset(self, key):
        self.key = key
        self.best = self.result = None
        self.duration = 0
        self.recent = deque()
        self.waiting = deque()

    def add(self, record, size):
        loss = _ev_records.training_loss(record)
        key = _objective(record, loss)
        if self.key != (key, size):
            self.reset((key, size))
        if key is None:
            return "loss"
        self.recent.append(loss["value"])
        if len(self.recent) < size:
            return "history"
        step = record["step"]
        window = dict(first=str(step + 1 - size), last=str(step), median=_median(self.recent))
        self.recent.popleft()
        self.waiting.append(window)
        if len(self.waiting) <= size:
            return "history"
        eligible = self.waiting.popleft()
        if self.best is None or eligible["median"] < self.best["median"]:
            self.best = eligible
        self.duration = self.duration + 1 if window["median"] > self.best["median"] else 0
        self.result = dict(attempt=str(record.get("attempt", 0)), objective=key[0], size=size,
                           reference=self.best, recent=window, duration=self.duration,
                           **_comparison(self.best["median"], window["median"]))
        return "loss" if self.result["reason"] else None


class NumericalHealth:
    """Consume RankJudge's resolved updates and annotate only its existing activation spike."""

    def __init__(self):
        self.rank = self.last = self.attempt = None
        self.rows = {key: [] for key in _HISTORY}
        self.active = {}
        self.scope = {}
        self.baseline = False
        self.windows = _Windows()
        self.omitted = Counter()
        self.gaps = Counter()

    def _add(self, key, row):
        rows = self.rows[key]
        rows.append(row)
        if len(rows) > 32:
            if key == "streaks":
                oldest = min(range(len(rows)), key=lambda i: int(rows[i]["last"]))
            else:
                oldest = next(i for i, item in enumerate(rows) if not item.get("spike"))
            rows.pop(oldest)
            self.omitted[key] += 1

    def _grad(self, timing, scope, value, where, signature):
        prior = self.active.pop(timing, None)
        if not _ev_training._magnitude(value):
            self.gaps[timing] += 1
        elif value == 0:
            if prior and prior["scope"] == scope and self.scope[timing] == signature:
                prior["last"] = where["step"]
                prior["count"] += 1
            else:
                prior = dict(attempt=where["attempt"], first=where["step"], last=where["step"],
                             count=1, timing=timing, scope=scope)
                self._add("streaks", prior)
            self.active[timing] = prior
            self.scope[timing] = signature

    def _gradients(self, record, context, boundary, update, where):
        whole = record.get("clip_grad_norm_whole", False)
        valid = type(whole) is bool and update.incomplete not in ("invalid", "unreadable")
        calls = tuple((c.scope, c.parameters, c.unscale) for c in update.calls)
        pre = _ev_common._wire_float(record.get("clip_grad_norm"))
        post = _ev_common._wire_float(record.get("grad_norm"))
        scope = _gradient_scope(record, context, boundary, post)
        if pre == 0:
            participation = {c.gradients for c in update.calls if c.algorithm != "value"}
            valid &= context.get("pre_complete") is True and update.clip_calls in (None, 1) and participation != {"none"}
            if whole:
                valid &= "present" in participation or scope is not None
        self._grad("pre_clip", "job" if whole else "rank", pre if valid else None,
                   where, (update.clip_calls, calls))
        self._grad("post_clip", "rank", post if scope is not None else None, where, scope)

    def _peaks(self, record, dtypes, where, spike):
        hits = {m["module"] for m in spike["modules"]} if spike and record["step"] == spike["step"] else set()
        layers, repeated = _observations(record, "layers")
        if repeated:
            self.gaps["duplicate"] += len(repeated)
        for name, stats in layers.items():
            if name in repeated or not isinstance(stats, Mapping):
                continue
            peak = _ev_common._wire_float(stats.get("abs_max"))
            dtype = dtypes.get(name) if isinstance(name, str) else None
            if not _ev_training._magnitude(peak):
                self.gaps["nonfinite_peak"] += 1
            elif not dtype or peak > _LIMITS[dtype]:
                self.gaps["dtype"] += 1
            else:
                limit = _LIMITS[dtype]
                self._add("peaks", dict(where, module=str.__str__(name), dtype=dtype, peak=peak, limit=limit,
                                        at_limit=peak == limit, spike=name in hits))

    def _reset(self, gap=None):
        if gap:
            self.gaps[gap] += 1
        self.windows.reset(None)
        self.active.clear()
        self.scope.clear()
        if gap != "application":
            self.baseline = False

    def _check_weights(self, record, weights, where):
        if weights is None and "weight_norms" not in record:
            return
        norms = _ev_common._object(record, "weight_norms")
        same = _ev_common._unchanged_names(record)
        finite = sum(map(_ev_training._magnitude, norms.values()))
        if (weights is None or (same is None and (weights["comparable"] or "weights_unchanged" in record))
                or same is not None and (
                    len(set(same)) != len(same)
                    or any(not _ev_training._magnitude(norms.get(name)) for name in same)
                    or not weights["unchanged"] <= len(same) <= weights["unchanged"] + weights["excluded"]
                    or weights["comparable"] - weights["unchanged"] > finite - len(same))):
            self.gaps["weights"] += 1
            self.baseline = False
            return
        if not self.baseline:
            weights["unreadable"] += weights["comparable"]
            weights.update(unchanged=0, comparable=0, share=None)
        self.baseline = True
        self._add("weights", dict(where, **weights))
        if not weights["comparable"] or weights["unreadable"]:
            self.gaps["weights"] += 1

    def feed(self, records, spike, occurrences):
        for record in records:
            if record.get("seq") is not None:
                continue
            if "numerical_context" not in record:
                if self.rank is not None:
                    self._reset("missing_context")
                continue
            self.rank = record.get("rank", 0)
            context, weights = _context(record)
            boundary = capture_context.checked(record.get("diagnostic_context"))
            update = _ev_clipping.clipping_update(record)
            if not context or not boundary or not update or update.step is None or update.attempt is None:
                self._reset("invalid_context")
                continue
            if record.get("capture_stopped"):
                self._reset("stopped")
                continue
            if self.attempt != update.attempt:
                self._reset()
            elif update.step <= self.last:
                self._reset("duplicate")
                continue
            elif update.step != self.last + 1:
                self._reset("gap")
            if data_checks._load(record) is not None:
                self._reset()
            self.attempt, self.last = update.attempt, update.step
            where = dict(attempt=str(update.attempt), step=str(update.step))
            unique = occurrences.get((self.rank, update.attempt, update.step)) == 1
            self._peaks(record, context["dtypes"], where, spike if unique else None)
            self._check_weights(record, weights, where)
            if context["output_weights"]:
                parameters = _ev_experts.expert_parameters(record)["parameters"]
                for name in context["output_weights"]:
                    item = _expert(parameters.get(name))
                    self._add("experts", dict(where, parameter=name, **item))
                    if item["reason"]:
                        self.gaps["experts"] += 1
            if update.application != "applied" or boundary["outcome"] != "applied":
                self._reset("application")
                continue
            self._gradients(record, context, boundary, update, where)
            reason = self.windows.add(record, context["loss_window"])
            if reason and reason != "history":
                self.gaps[reason] += 1

    def result(self) -> Health | None:
        if self.rank is None:
            return None
        gaps = self.gaps.copy()
        if self.windows.result is None:
            gaps["history"] += 1
        for key in ("weights", "experts"):
            if not self.rows[key] and not gaps[key]:
                gaps[key] = 1
        if not self.rows["peaks"] and not gaps["dtype"] and not gaps["nonfinite_peak"]:
            gaps["dtype"] = 1
        return copy.deepcopy(dict(v=1, rank=self.rank, **self.rows, loss=self.windows.result,
                                  omitted=dict(self.omitted), not_checked=dict(gaps)))


def _equal(value, expected):
    _ev_training._require(value is None if expected is None else _ev_training._finite(value) and value == expected)


def _check_expert(row):
    _ev_training._fields(row, "attempt step parameter minimum_id minimum median ratio observed population reason")
    _ev_training._require(capture_context._name(row["parameter"]))
    n = _ev_training._count(row["observed"], _ev_experts.MAX_SLICES + 1)
    total = row["population"]
    if total is None:
        _ev_training._require(n == 0 and row["reason"] in ("unavailable", "unsupported"))
    else:
        _ev_training._require(_ev_training._count(total, 2**31) >= max(n, 1))
    low, center = row["minimum"], row["median"]
    if n:
        _ev_training._count(row["minimum_id"], total)
        _ev_training._require(_ev_training._magnitude(low) and _ev_training._magnitude(center) and low <= center
                              and (n > 1 or low == center))
    else:
        _ev_training._require(low is None and center is None and row["minimum_id"] is None)
    if total is not None:
        reason = "incomplete" if n < total else "zero_median" if not center else None
        _ev_training._require(row["reason"] == reason)
    _equal(row["ratio"], low / center if n == total and center else None)


def _check_loss(loss):
    _ev_training._fields(loss, "attempt objective size duration reference recent ratio change reason")
    _ev_training._index(loss["attempt"])
    _ev_training._require(measurements._label(loss["objective"], key=True) and _ev_training._count(loss["size"], 129) >= 3)
    reference, recent = loss["reference"], loss["recent"]
    for window in (reference, recent):
        _ev_training._fields(window, "first last median")
        _ev_training._require(_ev_training._finite(window["median"]) and
                              _ev_training._index(window["last"]) - _ev_training._index(window["first"]) + 1 == loss["size"])
    _ev_training._require(int(reference["last"]) < int(recent["first"]))
    before, after = reference["median"], recent["median"]
    duration = _ev_training._count(loss["duration"])
    _ev_training._require((duration > 0) == (after > before) and duration <= int(recent["first"]) - loss["size"] + 1)
    expected = _comparison(before, after)
    _ev_training._require(loss["reason"] == expected["reason"])
    for key in ("ratio", "change"):
        _equal(loss[key], expected[key])


def _check_row(kind, row):
    if kind == "streaks":
        _ev_training._fields(row, "attempt first last count scope timing")
        _ev_training._require(row["timing"] in ("pre_clip", "post_clip") and row["scope"] in ("rank", "job")
                              and (row["timing"] == "pre_clip" or row["scope"] == "rank"))
        first, last = _ev_training._index(row["first"]), _ev_training._index(row["last"])
        _ev_training._require(first <= last and _ev_training._count(row["count"]) == last - first + 1)
    elif kind == "weights":
        _ev_training._fields(row, "attempt step unchanged comparable excluded unreadable share method")
        expected = _weights({k: row[k] for k in ("unchanged", "comparable", "excluded", "unreadable")})
        _ev_training._require(row["method"] == expected["method"])
        _equal(row["share"], expected["share"])
    elif kind == "experts":
        _check_expert(row)
    else:
        _ev_training._fields(row, "attempt step module dtype peak limit at_limit spike")
        _ev_training._require(capture_context._name(row["module"]) and row["dtype"] in _LIMITS
                              and type(row["spike"]) is bool and _ev_training._magnitude(row["peak"]))
        limit = _LIMITS[row["dtype"]]
        _ev_training._require(row["limit"] == limit and row["peak"] <= limit
                              and row["at_limit"] is (row["peak"] == limit))
    _ev_training._index(row["attempt"])
    if kind != "streaks":
        _ev_training._index(row["step"])


def checked_health(value, rank) -> Health | None:
    """Reject an untrusted projection before exposing any of its fields."""
    try:
        _ev_training._fields(value, "v rank streaks weights experts peaks loss omitted not_checked")
        _ev_training._require(type(value["v"]) is int and value["v"] == 1 and type(rank) is int
                              and _ev_training._count(value["rank"], 2**31) == rank)
        for kind in _HISTORY:
            _ev_training._require(type(value[kind]) is list and len(value[kind]) <= 32)
            for row in value[kind]:
                _check_row(kind, row)
        if value["loss"] is not None:
            _check_loss(value["loss"])
        for counts, keys in ((value["not_checked"], _GAPS), (value["omitted"], set(_HISTORY))):
            _ev_training._require(type(counts) is dict and counts.keys() <= keys
                                  and all(_ev_training._count(n) > 0 for n in counts.values()))
        return value
    except (TypeError, ValueError, OverflowError):
        return None
