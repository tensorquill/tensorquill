"""Bounded local research summaries. No task execution or training judgments.

Producers supply UTF-8 JSON with source_version 1, generated_at_utc, the opaque
identity and scope of offline.export_summary, coverage and payload. Each rank
has a coverage state, omitted count and record count. Each record has a unique
opaque id, family, rank, decimal step, status and family-specific data. Use
lowercase SHA-256 references for identifiers. Keep the mapping local.

The caller supplies the original sealed report separately. Matching its scope
does not authenticate supplied measurements, sample identities or saves.
"""

from __future__ import annotations

import json
import math
import statistics
from datetime import datetime
from fractions import Fraction

from . import divergence as _divergence
from . import evidence_kinds as _kinds
from . import evidence_report as _report
from . import offline as _local
from .offline import _digest, _int, _keys, _long, _rank, _require
from .offline_research_rates import resource_rates as _resource_rates


def _utc(value):
    _require(_report._UTC.fullmatch(value))
    datetime.fromisoformat(value)


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value))
    return value


def _save(rank, step, data, window=None):
    """Only a save may attest cumulative training progress through its own occurrence.

    Non-null counts cover training from the start, in elapsed nanoseconds
    and valid tokens counted once across independent data partitions.
    """
    fields = "checkpoint attempt ordinal"
    if window is not None and "progress" in data:
        fields += " progress"
        p = data["progress"]
        _keys(p, "launch training_history through_step verified_from_start elapsed_ns unique_valid_tokens")
        _require(p["launch"] == window["launch"] and p["training_history"] == window["training_history"]
                 and _long(p["through_step"]) == step and p["verified_from_start"] is True)
    _keys(data, fields)
    _digest(data["checkpoint"])
    return rank, _long(data["attempt"]), _long(data["ordinal"]), data["checkpoint"], step


_MAX_SAFE = 2**53 - 1
_FIELDS = "source evaluator settings task dataset revision split scorer key reduction population"
_METRIC = _FIELDS + " unit direction count status"


def _metric(score):
    for name in _FIELDS.split():
        if score[name] is not None:
            _digest(score[name])
    _require(score["unit"] in (None, "points", "fraction", "percent", "nats", "seconds", "count"))
    _require(score["direction"] in (None, "higher", "lower"))
    _require(score["status"] in (None, "complete", "partial", "failed", "unscored"))
    if score["count"] is not None:
        _int(score["count"], _MAX_SAFE)
    return score["status"] == "complete" and score["count"] and all(
        score[name] is not None for name in _METRIC.split())


def _score(score):
    fields = _METRIC + " value"
    _require(type(score) is dict)
    for name in fields.split():
        score.setdefault(name, None)
    _keys(score, fields)
    comparable = _metric(score)
    if score["value"] is not None:
        _number(score["value"])
        _require(score["status"] not in ("failed", "unscored") and score["count"] != 0)
        if comparable:
            return {k: v for k, v in score.items() if k != "value"}
    return None


def _interval(interval):
    _keys(interval, "method level unit lower upper")
    _digest(interval["method"])
    _require(0 < _number(interval["level"]) < 1 and interval["unit"] in ("item", "example", "document", "cluster"))
    _require(_number(interval["lower"]) <= _number(interval["upper"]))


def _difference(a, b):
    """For a mixed pair, round the difference only after subtracting the exact operands."""
    return _number(a - b if type(a) is type(b) else float(Fraction(a) - Fraction(b)))


def _evaluation(data, rank, step, saves):
    _keys(data, "checkpoint verified arrived_at_utc score baseline target interval")
    _utc(data["arrived_at_utc"])
    _require(type(data["verified"]) is bool)
    checkpoint = data["checkpoint"]
    key = _save(rank, step, checkpoint) if checkpoint is not None else None
    linked = data["verified"] and key in saves
    score, baseline = data["score"], data["baseline"]
    identity = _score(score)
    if data["target"] is not None:
        _number(data["target"])
    if data["interval"] is not None:
        _require(score["value"] is not None)
        _interval(data["interval"])
    eligible = linked and identity is not None
    delta = favorable = None
    if baseline is not None and _score(baseline) == identity and eligible:
        delta = _difference(score["value"], baseline["value"])
        favorable = delta > 0 if score["direction"] == "higher" else delta < 0
    return dict(linked=linked, eligible=eligible, delta=delta, favorable=favorable)


def _series(rows):
    groups = {}
    progress = {}
    for row in rows:
        if row["status"] != "complete":
            continue
        data = row["data"]
        if row["family"] == "save":
            progress[row["rank"], data["ordinal"]] = data.get("progress", {})
        elif row["family"] == "score":
            key = row["rank"], tuple(data["score"][name] for name in _METRIC.split())
            groups.setdefault(key, []).append(row)

    def ordinal(row):
        return (row["data"]["checkpoint"] or {}).get("ordinal", "-1")

    def value(row):
        return row["data"]["score"]["value"]

    for (rank, key), points in groups.items():
        points.sort(key=lambda r: (int(r["step"]), int(ordinal(r)), r["id"]))
        metric = dict(zip(_METRIC.split(), key, strict=True))
        eligible = [p for p in points if p["result"]["eligible"]]
        values = sorted(map(value, eligible))
        higher = metric["direction"] == "higher"
        best = (values[-1] if higher else values[0]) if values else None
        change = None
        reasons = []
        if not eligible:
            reasons.append("no_eligible_scores")
        elif len(eligible) > 1:
            if any(ordinal(p) == ordinal(end) and value(p) != value(end)
                   for end in (eligible[0], eligible[-1]) for p in eligible):
                reasons.append("ambiguous_score")
            else:
                try:
                    change = _difference(value(eligible[-1]), value(eligible[0]))
                except (ValueError, OverflowError):
                    reasons.append("outside_numeric_range")
        middle = len(values) // 2
        window = dict(count=len(values), change=change, mean=statistics.mean(values) if values else None,
                      median=statistics.mean(values[(len(values)-1)//2:middle+1]) if values else None,
                      min=values[0] if values else None, max=values[-1] if values else None)
        crossings = {}
        for p in points:
            target = p["data"]["target"]
            if target is None:
                continue
            hit = crossings.setdefault(target, dict(target=target, first=None, elapsed_ns=None, unique_valid_tokens=None))
            if hit["first"] or not p["result"]["eligible"] or (value(p) < target if higher else value(p) > target):
                continue
            at = progress[rank, ordinal(p)]
            hit.update(first=p["id"], elapsed_ns=at.get("elapsed_ns"), unique_valid_tokens=at.get("unique_valid_tokens"))
        yield dict(rank=rank, metric=metric, points=[p["id"] for p in points], window=window, reasons=reasons,
                   best=[p["id"] for p in eligible if value(p) == best], crossings=list(crossings.values()))


def _seeds(data):
    _keys(data, "left right independent metric runs")
    a, b = data["left"], data["right"]
    _digest(a)
    _digest(b)
    _require(a != b and type(data["independent"]) is bool and type(data["runs"]) is list)
    metric = data["metric"]
    _keys(metric, _METRIC)
    _require(_metric(metric))
    by_seed = {}
    for run in data["runs"]:
        _keys(run, "variant seed score")
        arm = run["variant"]
        _require(arm in (a, b))
        _digest(run["seed"])
        values = by_seed.setdefault(run["seed"], {})
        compatible = _score(run["score"]) == metric
        values[arm] = run["score"]["value"] if compatible and arm not in values else None
    pairs = [dict(seed=seed, delta=_difference(values[a], values[b]))
             for seed, values in sorted(by_seed.items()) if len(values) == 2 and None not in values.values()]
    deltas = [p["delta"] for p in pairs]
    independent = data["independent"] and len(pairs) >= 2
    return dict(pairs=pairs, count=len(pairs), mean=statistics.mean(deltas) if independent else None,
                sample_sd=statistics.stdev(deltas) if independent else None)


_DTYPES = ("float64", "float32", "float16", "bfloat16", "float8")
_PROBE = "input mask layer axes heads reader version sampling positions device stage"


def _nonnegative(value):
    _require(_number(value) >= 0)
    return value


def _representation(data, valid, features):
    _keys(data, "probe centered_energy nonzero mean_cosine mean_l2")
    energy = data["centered_energy"]
    _require(type(energy) is list and len(energy) in (features, min(valid, features)))
    scale = max(_nonnegative(x) for x in energy) or 1
    energy = [x / scale for x in energy]
    total = math.fsum(energy)
    nonzero = _int(data["nonzero"], valid)
    mean = _nonnegative(data["mean_l2"])
    _require((mean > 0) == (nonzero > 0))
    # A centered matrix has at most valid - 1 independent rows. Allow
    # dimension-scaled FP32 rounding in singular values, squared for energy.
    tolerance = max(valid, features) * 2**-23
    limit = min(valid - 1, nonzero)
    _require(math.fsum(sorted(energy, reverse=True)[limit:]) <= total * tolerance**2)
    if nonzero:
        spread = math.sqrt(scale) * math.sqrt(total) / mean
        lower = math.sqrt(valid * (valid - nonzero) / nonzero)
        upper = math.sqrt(valid * (valid - 1))
        _require(lower * (1 - tolerance) <= spread <= upper * (1 + tolerance))
    if nonzero < 2:
        _require(data["mean_cosine"] is None)
    else:
        # The squared norm of the sum of normalized rows cannot be negative.
        lower = -1 / (nonzero - 1) if total else 1
        _require(lower - tolerance <= _number(data["mean_cosine"]) <= 1 + tolerance)
    rank = None
    if total:
        shares = (x / total for x in energy)
        rank = math.exp(-math.fsum(p * math.log(p) for p in shares if p))
    variance = scale * (total / (valid * features))
    return dict(effective_rank=rank, variance=variance, pairs=nonzero * (nonzero - 1) // 2)


_PROBES = ("representation", "attention", "inactivity", "recurrent")


def _probe_scope(p, window, step):
    _keys(p, _PROBE + " mode dtype shape rows features valid first_step")
    for field in _PROBE.split():
        _digest(p[field])
    _require(p["mode"] in ("train", "eval") and p["dtype"] in _DTYPES)
    _require(_long(window["first_step"]) <= _long(p["first_step"]) <= step)
    shape = p["shape"]
    _require(type(shape) is list and len(shape) == 2)
    rows, features = _int(p["rows"], 256), _int(p["features"], 128)
    _require(0 < rows <= _int(shape[0], _MAX_SAFE) and 0 < features <= _int(shape[1], _MAX_SAFE))
    if p["valid"] is not None:
        _int(p["valid"], rows)


def _probe(family, data, window, step):
    p = data["probe"]
    _probe_scope(p, window, step)
    valid, features = p["valid"], p["features"]
    _require(valid)
    result = dict(sampled=[p["rows"], features] != p["shape"])
    if family == "representation":
        result.update(_representation(data, valid, features))
    elif family == "attention":
        _keys(data, "probe q_stage k_stage alpha dimension q_rms k_rms")
        stages = (data["q_stage"], data["k_stage"])
        for stage in stages:
            if stage is not None:
                _digest(stage)
        d = _int(data["dimension"], _MAX_SAFE)
        _require(d > 0)
        factors = (_number(data["alpha"]), _nonnegative(data["q_rms"]), _nonnegative(data["k_rms"]), math.sqrt(d))
        result["estimated_scale"] = float(math.prod(map(Fraction, factors))) if None not in stages else None
    elif family == "inactivity":
        _keys(data, "probe always_zero")
        result["inactive_share"] = _int(data["always_zero"], features) / features
    else:
        _keys(data, "probe sequence segment index state_rms previous_segment previous_index change_rms")
        _digest(data["sequence"])
        _digest(data["segment"])
        _nonnegative(data["state_rms"])
        index = _long(data["index"])
        result["change_rms"] = None
        if data["previous_segment"] is None:
            _require(data["previous_index"] is data["change_rms"] is None)
        else:
            _digest(data["previous_segment"])
            previous = _long(data["previous_index"])
            if data["change_rms"] is not None:
                change = _nonnegative(data["change_rms"])
                if data["previous_segment"] == data["segment"] and previous + 1 == index:
                    result["change_rms"] = change
    return result


_SUPPORT = "optimizer group aliases shard positions sampling boundary"


def _optimizer(family, data, window, step):
    left, right = data["left"], data["right"]
    for support in (left, right):
        _keys(support, _SUPPORT + " dtype elements sampled step attempt")
        _long(support["step"])
        _long(support["attempt"])
        for field in _SUPPORT.split():
            _digest(support[field])
        _require(support["dtype"] in _DTYPES)
        _require(0 < _int(support["sampled"], 4096) <= _int(support["elements"], _MAX_SAFE))
    matched = left == right and left["step"] == step and left["attempt"] == window["attempt"]
    sampled = any(s["sampled"] < s["elements"] for s in (left, right))
    if family == "update":
        _keys(data, "left right pre_l2 update_rms basis applied")
        norm, rms = _nonnegative(data["pre_l2"]), _nonnegative(data["update_rms"])
        _require(data["basis"] in ("measured", "predicted"))
        _require(data["applied"] is None or type(data["applied"]) is bool)
        ratio = None
        if matched and norm and data["applied"] is True:
            ratio = float(Fraction(rms) * Fraction(math.sqrt(left["sampled"])) / Fraction(norm))
        return dict(sampled=sampled, ratio=ratio)
    _keys(data, "left right norm_a norm_b dot pre_clip common_scale decomposed reduction microbatch_a microbatch_b")
    a, b, dot = _nonnegative(data["norm_a"]), _nonnegative(data["norm_b"]), _number(data["dot"])
    _require(data["reduction"] in _DTYPES)
    proof = (data["common_scale"], data["pre_clip"], data["decomposed"])
    _require(all(type(v) is bool for v in proof))
    _require(_int(data["microbatch_a"], _MAX_SAFE) != _int(data["microbatch_b"], _MAX_SAFE))
    cosine = None
    if matched and a and b and all(proof) and data["reduction"] in ("float32", "float64"):
        cosine = float(Fraction(dot) / (Fraction(a) * Fraction(b)))
        epsilon = 2**-23 if data["reduction"] == "float32" else 2**-52
        _require(abs(cosine) <= 1 + (left["sampled"] + 2) * epsilon)
        cosine = max(-1.0, min(1.0, cosine))
    return dict(sampled=sampled, cosine=cosine)


_AUDIT = "dataset split revision source window method expected_revision"


def _audit(family, data):
    fields = _AUDIT + " audited_at_utc checked excluded hits "
    for field in _AUDIT.split():
        _digest(data[field])
    _utc(data["audited_at_utc"])
    _int(data["excluded"], _MAX_SAFE)
    checked = _int(data["checked"], _MAX_SAFE)
    hits = _int(data["hits"], checked)
    historical = data["revision"] != data["expected_revision"]
    supported = True
    if family == "contamination":
        _keys(data, fields + "benchmark benchmark_revision threshold")
        _digest(data["benchmark"])
        _digest(data["benchmark_revision"])
        _number(data["threshold"])
    else:
        _keys(data, fields + "layout validated observed")
        _digest(data["layout"])
        _require(type(data["validated"]) is bool and data["observed"] in (None, "attention", "target"))
        supported = data["validated"] and data["observed"] is not None
    return dict(historical=historical, share=hits / checked if checked and supported and not historical else None)


def _resource(family, data):
    fields = "model target phase window start_ns end_ns precision "
    for field in ("model", "target", "phase", "window"):
        _digest(data[field])
    _require(_long(data["start_ns"]) < _long(data["end_ns"]))
    _require(data["precision"] is None or data["precision"] in _DTYPES)
    if family == "allocation":
        _keys(data, fields + "device hourly_price currency peak_flops")
        _digest(data["device"])
        if data["peak_flops"] is not None:
            _require(_number(data["peak_flops"]) > 0 and data["precision"] is not None)
        currency = data["currency"]
        if data["hourly_price"] is None:
            _require(currency is None)
        else:
            _nonnegative(data["hourly_price"])
            _require(type(currency) is str and len(currency) == 3 and currency.isascii()
                     and currency.isalpha() and currency.isupper())
    else:
        _keys(data, fields + "partition unit units convention active_experts flops_per_unit passes recomputation")
        _digest(data["partition"])
        _digest(data["convention"])
        _require(data["unit"] in ("valid_token", "supervised_token", "slot", "example", "row", "update"))
        _long(data["units"])
        _int(data["active_experts"], _MAX_SAFE)
        _require(data["passes"] in ("forward", "backward", "forward_backward")
                 and type(data["recomputation"]) is bool)
        if data["flops_per_unit"] is not None:
            _require(_number(data["flops_per_unit"]) > 0)


def _membership(summary, selected):
    """The ranks read for comparison, independent of later display narrowing."""
    if selected is not None:
        _require(_rank(selected) in summary["scope"])
        return {selected}
    observed = {w["rank"] for w in summary["identity"]["ranks"]}
    return observed | {item["rank"] for item in summary["coverage"]["unjudged"]}


def _comparison(data, basis, rank, through):
    fields = "primary peer reference same differs not_said_by config_changes state common series unit first points"
    _keys(data, fields + " ranks_read" if "ranks_read" in data else fields)
    selection = data.get("ranks_read", {"A": None, "B": None})
    _keys(selection, "A B")
    primary = _local._windows(data["primary"])[rank]
    reference = data["reference"]
    peers = _local._windows(reference)
    _require(peers and data["primary"] == basis["identity"] and reference["run"] != data["primary"]["run"])
    left = _membership(basis, selection["A"])
    _require(rank in left)
    peer, state = data["peer"], data["state"]
    missing = data["not_said_by"]
    _require(missing in ([], ["A"], ["B"], ["A", "B"]))
    _require(state in ("diverged", "no_divergence", "no_answer", "not_read", "no_records", "ranks_differ"))
    if peer is None:
        _require("B" in missing and state in ("no_records", "not_read") and not data["config_changes"]
                 and selection["B"] is None)
    else:
        _local._validate(peer)
        _require(peer["identity"] == reference)
        right = _membership(peer, selection["B"])
        if state == "ranks_differ":
            _require(left != right)
        elif state not in ("no_records", "not_read"):
            _require(left == right and rank in peer["scope"])
    changes = data["config_changes"]
    _require(type(changes) is list and len(changes) == len(set(changes)))
    for change in changes:
        _digest(change)
    same = _int(data["same"], len(_kinds.INCIDENT_CLASSES))
    _require(type(data["differs"]) is list)
    seen = set()
    states = ("checked", "not_enough_history", "not_configured", "unavailable", "not_said", "history_not_stated")
    for item in data["differs"]:
        _keys(item, "kind a b")
        kind = item["kind"]
        _require(kind in _kinds.INCIDENT_CLASSES and kind not in seen)
        _require(item["a"] in states and item["b"] in states and item["a"] != item["b"])
        seen.add(kind)
    _require(same + len(seen) <= len(_kinds.INCIDENT_CLASSES) and (not missing or not (same or seen)))
    _digest(data["series"])
    _digest(data["unit"])
    common = _int(data["common"], _MAX_SAFE)
    _require(type(data["points"]) is list)
    if state in ("no_records", "not_read", "ranks_differ"):
        _require(not common and not data["points"] and data["first"] is None)
        return
    other = peers[rank]
    start = max(_long(primary["first_step"]), _long(other["first_step"]))
    end = min(through, _long(other["last_step"]))
    _require(common <= max(0, end - start + 1))
    if state in ("diverged", "no_divergence"):
        _require(common >= _divergence.EARLY_STEPS + _divergence.SUSTAIN)
    first = _long(data["first"]) if state == "diverged" else None
    if first is not None:
        _require(first - start >= _divergence.EARLY_STEPS and end - first + 1 >= _divergence.SUSTAIN)
    # Scalar-only observations can outnumber the common training steps.
    previous, found = -1, False
    for point in data["points"]:
        _keys(point, "step a b")
        step = _long(point["step"])
        _require(previous < step and start <= step <= end)
        previous = step
        for value in (point["a"], point["b"]):
            if value is not None and value not in _divergence._NON_FINITE:
                _number(value)
        if step == first and point["a"] is not None and point["b"] is not None:
            found = point["a"] != point["b"]
    _require(found if first is not None else data["first"] is None)


def _observations(doc):
    windows = _local._windows(doc["identity"])
    scope = _local._ranks(doc["scope"])
    _require(doc["identity"] == doc["basis"]["identity"] and doc["scope"] == doc["basis"]["scope"])
    rows = doc["payload"]
    _require(type(rows) is list)
    counts = dict.fromkeys(scope, 0)
    saves = set()
    prefixes = []
    ordinals = set()
    seen = set()
    for row in rows:
        _keys(row, "id family rank step status data")
        _digest(row["id"])
        _require(row["id"] not in seen)
        seen.add(row["id"])
        rank, step = _rank(row["rank"]), _long(row["step"])
        counts[rank] += 1
        window = windows[rank]
        _require(_long(window["first_step"]) <= step <= _long(window["last_step"]))
        _require(row["family"] in _PROBES or row["family"] in (
            "save", "score", "comparison", "allocation", "work", "contamination", "leakage",
            "alignment", "update", "seeds"))
        if row["status"] != "complete":
            _require(row["status"] in ("refused", "skipped", "unavailable", "incompatible", "requested"))
            data = row["data"]
            if data is not None:
                _require(row["family"] in _PROBES)
                _keys(data, "probe reason" if "reason" in data else "probe")
                _probe_scope(data["probe"], window, step)
                if "reason" in data:
                    _require(data["reason"] in ("unsupported", "budget", "missing_input", "incompatible",
                                                "read_error", "not_exposed", "no_valid_rows"))
                    if data["reason"] == "no_valid_rows":
                        _require(data["probe"]["valid"] == 0)
            continue
        if row["family"] == "save":
            key = _save(rank, step, row["data"], window)
            _require(key[1] == _long(window["attempt"]) and key[:3] not in ordinals)
            ordinals.add(key[:3])
            saves.add(key)
            if "progress" in row["data"]:
                prefixes.append((key, row["data"]["progress"]))
    latest = {}
    for key, progress in sorted(prefixes):
        for name in ("through_step", "elapsed_ns", "unique_valid_tokens"):
            if progress[name] is not None:
                value = _long(progress[name])
                _require(value >= latest.get((key[0], name), 0))
                latest[key[0], name] = value
    coverage = doc["coverage"]
    _require(type(coverage) is list and [_rank(item["rank"]) for item in coverage] == list(windows))
    for item in coverage:
        _keys(item, "rank state records omitted")
        _int(item["omitted"], _MAX_SAFE)
        records = _int(item["records"])
        if item["state"] != "observed":
            _require(item["state"] in ("missing", "read_error", "not_configured") and not records)
        if item["rank"] in scope:
            _require(records == counts[item["rank"]])
    for row in rows:
        if row["status"] != "complete":
            continue
        family, data = row["family"], row["data"]
        rank, step = row["rank"], row["step"]
        if family == "score":
            row["result"] = _evaluation(data, rank, _long(step), saves)
        elif family == "seeds":
            row["result"] = _seeds(data)
        elif family in _PROBES:
            row["result"] = _probe(family, data, windows[rank], _long(step))
        elif family in ("alignment", "update"):
            row["result"] = _optimizer(family, data, windows[rank], step)
        elif family in ("contamination", "leakage"):
            row["result"] = _audit(family, data)
        elif family in ("allocation", "work"):
            _resource(family, data)
        elif family == "comparison":
            _comparison(data, doc["basis"], rank, _long(step))


def _encode(doc):
    return json.dumps(doc, separators=(",", ":")).encode()


def _read(data):
    doc = _local._load(data, capture=True)
    _keys(doc, "source_version schema_version source_kind generated_at_utc provenance identity scope "
          "coverage basis payload")
    _require(_int(doc["source_version"]) == _int(doc["schema_version"]) == 1
             and doc["source_kind"] == "research" and doc["provenance"] == "user_supplied")
    _utc(doc["generated_at_utc"])
    _local._validate(doc["basis"])
    _observations(doc)
    _local._load(_encode(dict(doc, match="historical")), capture=True)
    return doc


_INVALID = (ValueError, TypeError, KeyError, AttributeError, ArithmeticError)


def export_research(source: bytes, *, report: bytes, occurrence: _local.Occurrence) -> bytes:
    """Attach normalized user-supplied records to their original sealed report."""
    basis = _local.export_summary(report, occurrence=occurrence)
    try:
        doc = _local._load(source, capture=True)
        _keys(doc, "source_version generated_at_utc identity scope coverage payload")
        data = _encode(dict(doc, schema_version=1, source_kind="research", provenance="user_supplied",
                            basis=json.loads(basis)))
        _read(data)
        return data
    except _INVALID:
        raise ValueError("invalid_research") from None


def read_research(data: bytes, *, selected: _local.Occurrence,
                  earlier: tuple[_local.Occurrence, ...] = ()) -> dict:
    """Verify an independent selection and summarize scores by metric and rank.

    Only explicit earlier occurrences may match as historical. Resource estimates require an
    exact selection. They use supplied windows and prices, with MFU in percent. Score series
    refer to payload IDs. Crossings use only the progress attested by the matched save.
    """
    try:
        doc = _read(data)
    except _INVALID:
        raise ValueError("invalid_research") from None
    basis = _local.read_summary(_encode(doc["basis"]), selected=selected, earlier=earlier)
    doc["match"] = basis["match"]
    rows = doc["payload"]
    resources = [r for r in rows if r["family"] in ("allocation", "work")]
    if resources:
        doc["resource_rates"] = list(_resource_rates(doc, resources)) if doc["match"] == "exact" else []
        if not doc["resource_rates"]:
            doc["resource_reason"] = "historical" if doc["match"] == "historical" else "no_complete_windows"
    if any(row["family"] == "score" for row in rows):
        doc["evaluation_series"] = list(_series(rows))
    return doc


def scope_research(data: bytes, *, ranks: tuple[int, ...]) -> bytes:
    """Retain records for a subset of ranks. Coverage still describes the original input."""
    try:
        _read(data)
        doc = _local._load(data, capture=True)
        doc["basis"] = json.loads(_local.scope_summary(_encode(doc["basis"]), ranks=ranks))
        doc["scope"] = doc["basis"]["scope"]
        keep = set(doc["scope"])
        doc["payload"] = [row for row in doc["payload"] if row["rank"] in keep]
        narrowed = _encode(doc)
        _read(narrowed)
        return narrowed
    except _INVALID:
        raise ValueError("invalid_research") from None
