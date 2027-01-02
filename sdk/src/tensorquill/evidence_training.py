"""Descriptive rank-local summaries over effective training records."""

import copy
import math
from collections import Counter, defaultdict
from statistics import median

from . import capture_context
from . import evidence_clipping as _ev_clipping
from . import evidence_common as _ev_common
from . import evidence_experts as _ev_experts
from . import evidence_records as _ev_records


def _finite(value):
    return type(value) is float and math.isfinite(value) or type(value) is int and abs(value) < 2**53


def _magnitude(value):
    return _finite(value) and value >= 0


def _comparisons(factors, norms, timing):
    groups = defaultdict(dict)
    rows = []
    for name in sorted(factors):
        item = factors[name]
        key = item["adapter"], item["factor"], item["role"], tuple(item["shape"]), item["scale"]
        norm = norms.get(name)
        reason = None
        if not item["trainable"]:
            reason = "frozen"
        elif timing is None:
            reason = "unknown_timing"
        elif item["scale"] is None:
            reason = "unknown_scale"
        else:
            groups[key][name] = norm
        rows.append((key, dict(item, name=name, norm=norm, reason=reason, peers=0, missing=0,
                               median=None, relative=None)))
    for key, row in rows:
        if row["reason"] is not None:
            continue
        peers = [v for name, v in groups[key].items() if name != row["name"] and v is not None]
        row["peers"] = len(peers)
        row["missing"] = len(groups[key]) - len(peers) - 1
        if peers:
            center = median(peers)
            if not math.isfinite(center):
                center = median(v / 2 for v in peers) * 2
            row["median"] = center
        if row["norm"] is None:
            row["reason"] = "missing_gradient"
        elif not peers:
            row["reason"] = "no_peers"
        elif not row["median"]:
            row["reason"] = "zero_reference"
        else:
            relative = row["norm"] / row["median"]
            if math.isfinite(relative):
                row["relative"] = relative
            else:
                row["reason"] = "nonfinite"
    return [row for _, row in rows]


def _gradients(record, context, gaps):
    norms = _ev_common._object(record, "grad_norms")
    unread = _ev_common._object(record, "grads_not_read")
    linked = {p for names in context["routers"].values() for p in names}
    experts = _ev_common._object(_ev_common._object(record, "expert_parameters"), "parameters")
    factors = {k: v for k, v in context["factors"].items() if k not in linked and k not in experts}
    observed = {k: norms[k] for k in factors if k not in unread and _magnitude(norms.get(k))}
    omitted = min(2**53 - 1, context["omitted"] + len(context["factors"]) - len(factors))
    if omitted:
        gaps["omitted"] += 1
    if not factors or any(k not in observed for k, v in factors.items() if v["trainable"]):
        gaps["factors"] += 1
    if not factors and not omitted:
        return None
    return dict(step=str(record["step"]), attempt=str(record.get("attempt", 0)), timing=context["timing"],
                unit="gradient_l2", omitted=omitted, factors=copy.deepcopy(factors), norms=observed)


def _parameters(names, parameters, count, expert, gaps):
    readings = []
    if not names:
        gaps["mapping"] += 1
    for name in names:
        item = parameters.get(name, {})
        if item.get("n_experts") != count or expert - 1 not in item["expert_ids"]:
            gaps["mapping"] += 1
            continue
        index = item["expert_ids"].index(expert - 1)
        grad, update = item["grad_l2"][index], item["update_rms"][index]
        if grad is None or update is None:
            gaps["expert_measurement"] += 1
        readings.append(dict(name=name, grad_l2=grad, update_rms=update))
    return readings


class _Starvation:
    """Each judged router window has starved_shares, including a judged empty flag set."""

    def __init__(self):
        self.segments = []
        self.eligible = self.omitted = 0
        self.active = {}
        self.points = {}
        self.attempt = None

    def observe(self, record, context, samples, gaps):
        step, attempt = record["step"], record.get("attempt", 0)
        if self.attempt != attempt:
            self.points.clear()
            self.active.clear()
            self.attempt = attempt
        sources = _ev_common._object(record, "moe_source")
        parameters = None
        previous, self.active = self.active, {}
        if not samples:
            gaps["routing"] += 1
        for sample in samples:
            name = sample["router"]
            if not capture_context._name(name):
                gaps["routing"] += 1
                continue
            if name in sources and (name in self.points or len(self.points) < 32):
                point = _ev_common._routing_source(sources[name]).get("point")
                self.points[name] = point if point in ("requested", "dispatched") else None
            if "starved_shares" not in sample:
                gaps["eligibility"] += 1
                continue
            self.eligible += 1
            counts = sample["counts"]
            flags = set(sample["starved"])
            names = context["routers"].get(name, [])
            identity = len(counts), tuple(names)
            continuing = {}
            for (router, expert), (segment, scope) in previous.items():
                if (router != name or scope != identity or sample.get("source_changed")
                        or int(segment["last"]) + 1 != step or expert in sample["dead"]):
                    continue
                if expert in flags:
                    continuing[expert] = segment
                elif counts[expert - 1] > 0:
                    segment["recovery"] = str(step)
            for expert in sample["starved"]:
                if len(self.active) == 32:
                    gaps["omitted"] += 1
                    break
                if counts[expert - 1] >= 2**53:
                    gaps["omitted"] += 1
                    continue
                segment = continuing.get(expert)
                if segment is None:
                    warmup = context["warmup"]
                    if warmup is None:
                        gaps["warmup"] += 1
                    segment = dict(router=name, expert=expert, attempt=str(attempt), first=str(step),
                                   consecutive=0, recovery=None, warmup=None if warmup is None else step < warmup)
                if parameters is None:
                    parameters = _ev_experts.expert_parameters(record)["parameters"]
                segment.update(last=str(step), consecutive=segment["consecutive"] + 1, point=self.points.get(name),
                               count=counts[expert - 1],
                               parameters=_parameters(names, parameters, len(counts), expert, gaps))
                self.active[name, expert] = segment, identity
        if self.active:
            current = [segment for segment, _ in self.active.values()]
            kept = {id(segment) for segment in current}
            recent = [segment for segment in self.segments if id(segment) not in kept] + current
            self.omitted += max(len(recent) - 32, 0)
            self.segments = recent[-32:]

    def result(self):
        return dict(eligible=self.eligible, omitted=self.omitted, segments=self.segments)


def _trace():
    return dict(first=None, peak=None, latest=None, change=None, observed=0, nonfinite=None)


def _add(trace, record, value, baseline, gaps, key):
    if type(value) is float and not math.isfinite(value):
        value = str(value)
    point = dict(step=str(record["step"]), attempt=str(record.get("attempt", 0)), value=value)
    if value in ("nan", "inf", "-inf"):
        trace["nonfinite"] = point
    elif _finite(value) and (key == "loss" or value >= 0):
        if baseline:
            trace["first"] = point
        if trace["peak"] is None or value > trace["peak"]["value"]:
            trace["peak"] = point
        trace["latest"] = point
        delta = value - trace["peak"]["value"]
        trace["change"] = delta if _finite(delta) else None
    else:
        gaps[key] += 1
        return
    trace["observed"] += 1


def _interval(context):
    if context["canary"]:
        return "canary", *context["canary"]
    if context["budget"]:
        return "initial", 0, (context["budget"] + 4) // 5
    return "observed", None, None


class _Early:
    def __init__(self, interval):
        self.interval = interval
        kind, start, stop = interval
        self.loss_name = None
        self.value = dict(kind=kind, start=str(start) if start is not None else None,
                          stop=str(stop) if stop is not None else None, first=None, last=None, observed=0,
                          complete=False, loss=_trace(), gradient=dict(_trace(), timing="pre_clip", unit="gradient_l2"),
                          clipped=0, clip_checked=0, skipped=0, outcome_checked=0)

    def observe(self, record, context, gaps):
        value, step = self.value, record["step"]
        _, start, stop = self.interval
        if self.interval != _interval(context):
            gaps["interval"] += 1
            return
        if start is not None and step < start:
            return
        if stop is not None and step >= stop:
            if value["kind"] != "observed" and value["observed"]:
                return
            value.update(kind="observed", start=None, stop=None)
        if value["first"] is None:
            value["first"] = str(step)
        value["last"] = str(step)
        value["observed"] += 1
        value["complete"] = (value["kind"] != "observed" and step + 1 == stop
                             and value["observed"] == stop - start)
        loss = _ev_records.training_loss(record)
        if self.loss_name is None:
            self.loss_name = loss.get("name")
        observed = loss.get("value") if loss.get("name") == self.loss_name else None
        _add(value["loss"], record, observed, step == start, gaps, "loss")
        update = _ev_clipping.clipping_update(record)
        norm = record.get("clip_grad_norm") if update.clip_grad_norm_whole is not True else None
        _add(value["gradient"], record, norm, step == start, gaps, "gradient")
        if update.result in ("reduced", "one"):
            value["clip_checked"] += 1
            value["clipped"] += update.result == "reduced"
        else:
            gaps["clipping"] += 1
        if update.application in ("applied", "skipped"):
            value["outcome_checked"] += 1
            value["skipped"] += update.application == "skipped"
        else:
            gaps["outcome"] += 1


class TrainingDiagnostics:
    """Consume only RankJudge's effective rows and corresponding, already marked router samples."""

    def __init__(self):
        self.rank = self.gradients = self.early = self.last = None
        self.starvation = _Starvation()
        self.gaps = Counter()

    def feed(self, records, made):
        if not records:
            return
        width = len(made) // len(records)
        for i, record in enumerate(records):
            if record.get("seq") is not None:
                continue
            if "diagnostic_context" not in record:
                if self.rank is not None:
                    self.gaps["missing_context"] += 1
                    self.starvation.active.clear()
                    self.gradients = None
                continue
            self.rank = record.get("rank", 0)
            context = capture_context.checked(record["diagnostic_context"])
            if context is None or record.get("capture_stopped"):
                self.gaps["invalid_context" if context is None else "stopped"] += 1
                self.starvation.active.clear()
                self.gradients = None
                continue
            self.gradients = _gradients(record, context, self.gaps)
            if self.early is None:
                self.early = _Early(_interval(context))
            if self.last is not None and record["step"] <= self.last:
                self.gaps["duplicate"] += 1
                self.starvation.active.clear()
                for segment in self.starvation.segments:
                    if segment["recovery"] == str(record["step"]):
                        segment["recovery"] = None
            else:
                self.early.observe(record, context, self.gaps)
            self.last = record["step"]
            self.starvation.observe(record, context, made[i * width:(i + 1) * width], self.gaps)

    def result(self):
        if self.rank is None:
            return None
        early = self.early.value if self.early else None
        gaps = self.gaps.copy()
        if early and not early["complete"]:
            gaps["interval"] += 1
        gradients = None
        if self.gradients is not None:
            gradients = self.gradients.copy()
            gradients["factors"] = _comparisons(gradients["factors"], gradients.pop("norms"), gradients["timing"])
        return copy.deepcopy(dict(v=1, rank=self.rank, gradients=gradients, starvation=self.starvation.result(),
                                  early=early, not_checked=dict(gaps)))


def _require(condition):
    if not condition:
        raise ValueError("invalid training diagnostics")


def _fields(value, names):
    _require(type(value) is dict and value.keys() == set(names.split()))


def _index(value):
    _require(type(value) is str and 0 < len(value) <= 19 and value.isascii() and value.isdecimal())
    number = int(value)
    _require(number < 2**63 and value == str(number))
    return number


def _count(value, limit=2**53):
    _require(type(value) is int and 0 <= value < limit)
    return value


def _check_gradients(group):
    _fields(group, "step attempt unit timing omitted factors")
    _index(group["step"])
    _index(group["attempt"])
    _count(group["omitted"])
    _require(group["unit"] == "gradient_l2" and group["timing"] in (None, "optimizer_pre"))
    rows = group["factors"]
    _require(type(rows) is list and len(rows) <= 128)
    factors, norms = {}, {}
    for row in rows:
        _fields(row, "name adapter role factor shape scale trainable norm median relative peers missing reason")
        name = row["name"]
        item = {k: row[k] for k in ("adapter", "role", "factor", "shape", "scale", "trainable")}
        capture_context._factor(name, item, stored=True)
        _require(name not in factors)
        for key in ("norm", "median", "relative"):
            _require(row[key] is None or _magnitude(row[key]))
        _count(row["peers"], 128)
        _count(row["missing"], 128)
        norms[name], factors[name] = row["norm"], item
    _require(rows == _comparisons(factors, norms, group["timing"]))


def _check_starvation(value):
    _fields(value, "eligible omitted segments")
    eligible = _count(value["eligible"])
    _count(value["omitted"])
    rows = value["segments"]
    _require(type(rows) is list and len(rows) <= 32)
    for row in rows:
        _fields(row, "router expert attempt first last consecutive recovery warmup point count parameters")
        _require(capture_context._name(row["router"]) and _count(row["expert"], 2**31) > 0)
        _index(row["attempt"])
        start, end = _index(row["first"]), _index(row["last"])
        _require(0 < _count(row["consecutive"]) == end - start + 1 <= eligible)
        _require(row["recovery"] is None or _index(row["recovery"]) == end + 1)
        _require(row["warmup"] is None or type(row["warmup"]) is bool)
        _require(row["point"] in (None, "requested", "dispatched"))
        _count(row["count"])
        items = row["parameters"]
        _require(type(items) is list and len(items) <= 32)
        seen = set()
        for item in items:
            _fields(item, "name grad_l2 update_rms")
            _require(capture_context._name(item["name"]) and item["name"] not in seen)
            seen.add(item["name"])
            for key in ("grad_l2", "update_rms"):
                _require(item[key] is None or _magnitude(item[key]))


def _check_early(early):
    _fields(early, "kind start stop first last observed complete loss gradient clipped clip_checked skipped outcome_checked")
    observed = _count(early["observed"])
    first = last = start = None
    if observed:
        first, last = _index(early["first"]), _index(early["last"])
        _require(observed <= last - first + 1)
    else:
        _require(early["first"] is None and early["last"] is None)
    if early["kind"] == "observed":
        _require(early["start"] is None and early["stop"] is None and early["complete"] is False)
    else:
        start, stop = _index(early["start"]), _index(early["stop"])
        _require(early["kind"] == "canary" or early["kind"] == "initial" and start == 0)
        _require(start < stop and (not observed or start <= first <= last < stop))
        _require(early["complete"] is (observed == stop - start))
    _require(_count(early["clipped"]) <= _count(early["clip_checked"]) <= observed)
    _require(_count(early["skipped"]) <= _count(early["outcome_checked"]) <= observed)
    for key in ("loss", "gradient"):
        trace = early[key]
        _fields(trace, "first latest peak observed change nonfinite" + (" unit timing" if key == "gradient" else ""))
        if key == "gradient":
            _require(trace["unit"] == "gradient_l2" and trace["timing"] == "pre_clip")
        _require(_count(trace["observed"]) <= observed)
        _require(bool(trace["observed"]) == bool(trace["latest"] or trace["nonfinite"]))
        for role in ("first", "latest", "peak", "nonfinite"):
            point = trace[role]
            if point is None:
                continue
            _fields(point, "attempt step value")
            _index(point["attempt"])
            step = _index(point["step"])
            _require(observed and first <= step <= last and (role != "first" or step == start))
            value = point["value"]
            if role == "nonfinite":
                _require(value in ("nan", "inf", "-inf"))
            else:
                _require(_finite(value) and (key == "loss" or value >= 0))
        peak, latest = trace["peak"], trace["latest"]
        if latest is None:
            _require(peak is None and trace["change"] is None and trace["first"] is None)
        else:
            _require(peak is not None and int(peak["step"]) <= int(latest["step"]))
            delta = latest["value"] - peak["value"]
            _require(delta <= 0 and (trace["first"] is None or trace["first"]["value"] <= peak["value"]))
            _require(_finite(trace["change"]) and trace["change"] == delta if _finite(delta)
                     else trace["change"] is None)


def checked_training(value, rank):
    """Return a bounded saved projection only after checking the rank, labels, types and relationships."""
    try:
        _fields(value, "v rank gradients starvation early not_checked")
        _require(type(value["v"]) is int and value["v"] == 1 and type(rank) is int and _count(value["rank"], 2**31) == rank)
        if value["gradients"] is not None:
            _check_gradients(value["gradients"])
        _check_starvation(value["starvation"])
        if value["early"] is not None:
            _check_early(value["early"])
        gaps = value["not_checked"]
        _require(type(gaps) is dict and gaps.keys() <= {
            "invalid_context", "missing_context", "stopped", "factors", "omitted", "routing", "eligibility",
            "warmup", "mapping", "expert_measurement", "interval", "loss", "gradient", "clipping", "outcome", "duplicate"})
        _require(all(_count(n) > 0 for n in gaps.values()))
        return value
    except (TypeError, ValueError, OverflowError):
        return None
