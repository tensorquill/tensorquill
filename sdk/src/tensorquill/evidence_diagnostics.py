"""Bounded rank-local detail from the effective training history."""

from __future__ import annotations

import json
import re
from collections import deque

from . import measurements
from . import evidence_experts as _ev_experts
from . import evidence_passes as _ev_passes


class Diagnostics:
    """Keep at most 16 recent rows and 1 MiB per family. Earlier gaps still count."""

    def __init__(self):
        self.rows = deque()
        self.size = 0
        self.total = 0
        self.gaps = {}

    def add(self, record, value, reasons):
        self.total += 1
        for reason in reasons:
            self.gaps[reason] = self.gaps.get(reason, 0) + 1
        row = {"rank": record.get("rank", 0), "attempt": str(record.get("attempt", 0)),
               "step": str(int(record["step"])), "value": value}
        text = json.dumps(row, separators=(",", ":"), allow_nan=False)
        if len(text) > 1024 * 1024:
            self.gaps["detail_limit"] = self.gaps.get("detail_limit", 0) + 1
            return
        self.rows.append(text)
        self.size += len(text)
        while self.size > 1024 * 1024 or len(self.rows) > 16:
            self.size -= len(self.rows.popleft())

    def result(self):
        return {"rows": [json.loads(row) for row in self.rows], "omitted": self.total - len(self.rows),
                "not_checked": dict(self.gaps)}


def observe(groups, record):
    if "integrity" in record:
        from . import evidence_integrity as _ev_integrity

        value = _ev_integrity.integrity(record)
        if value is not None:
            groups.setdefault("integrity", Diagnostics()).add(record, value, value["not_checked"])
    if "passes" in record:
        value = _ev_passes.pass_diagnostics(record)
        groups.setdefault("passes", Diagnostics()).add(record, value, value["not_checked"])
    if "expert_parameters" in record:
        value = _ev_experts.expert_parameters(record)
        gaps = [value["reason"]] if value["status"] == "not_checked" else []
        groups.setdefault("expert_parameters", Diagnostics()).add(record, value, gaps)


def public_labels(value):
    names = [*value.get("parameters", {}), *(t["name"] for t in value.get("targets", [])),
             *value.get("bypasses", {}), *value.get("bypasses", {}).values()]
    if "block" in value:
        names.append(value["block"])
    return all(len(name) <= 160 and re.fullmatch(r"[\w./-]+", name)
               and not any(part in ("", ".", "..") for part in name.split("/"))
               and not measurements._private_name(name) for name in names)


def checked_history(name, history, rank):
    """Validate one saved history before sharing it outside the run."""
    reasons = {"invalid_passes", "capture_limit", "ambiguous_boundary", "incompatible_routing", "empty_population",
               "incomplete_population", "population_unverified", "population_mismatch", "zero_baseline",
               "unexpected_pass_count", "unknown_expectation", "unreadable", "bypassed", "unobserved",
               "multiple_calls", "no_forwards", "detail_limit", "invalid", "unsupported", "partial", "omitted",
               "incomplete_shard", "stopped"}
    if name == "integrity":
        reasons = {"sequence", "padding", "mode", "schedule", "adam", "detail_limit"}
    if not (isinstance(history, dict) and history.keys() == {"rows", "omitted", "not_checked"}
            and type(history["omitted"]) is int and 0 <= history["omitted"] < 2**53
            and isinstance(history["not_checked"], dict) and history["not_checked"].keys() <= reasons
            and all(type(n) is int and 0 < n < 2**53 for n in history["not_checked"].values())
            and isinstance(history["rows"], list) and len(history["rows"]) <= 16):
        return False
    check = _ev_passes.checked_passes if name == "passes" else _ev_experts.checked_experts
    if name == "integrity":
        from . import evidence_integrity as _ev_integrity

        check = _ev_integrity.checked_integrity
    size = 0
    for row in history["rows"]:
        if (not isinstance(row, dict) or row.keys() != {"rank", "attempt", "step", "value"}
                or type(row["rank"]) is not int or row["rank"] != rank or check(row["value"]) is None
                or not public_labels(row["value"])):
            return False
        size += len(json.dumps(row, separators=(",", ":")))
        if size > 1024 * 1024:
            return False
        for key in ("step", "attempt"):
            number = row[key]
            if not (isinstance(number, str) and len(number) <= 19 and number.isascii() and number.isdecimal()
                    and int(number) < 2**63 and number == str(int(number))):
                return False
    return True


FAMILIES = ("passes", "expert_parameters", "retention", "training_diagnostics", "integrity", "numerical_health")


def checked_block(name, block, rank):
    """Validate a rank projection before copying it from a saved report."""
    if type(rank) is not int or not 0 <= rank < 2**31:
        return False
    if name == "retention":
        from . import evaluation

        value = evaluation._checked_evaluations(block)
        return value is not None and all(row["rank"] == rank for row in value["observations"])
    if name == "training_diagnostics":
        from . import evidence_training as _ev_training

        return _ev_training.checked_training(block, rank) is not None
    if name == "numerical_health":
        from . import evidence_health as _ev_health

        return _ev_health.checked_health(block, rank) is not None
    return name in FAMILIES and checked_history(name, block, rank)


def carried(evidence, name, rank):
    """Copy only verified rank blocks. A malformed sibling cannot add fields to an export."""
    if name in evidence and checked_block(name, evidence[name], rank):
        return {name: evidence[name]}
    key = name + "_by_rank"
    rows = evidence.get(key)
    if not isinstance(rows, list):
        return {}
    valid = [item for item in rows if isinstance(item, dict) and item.keys() == {"rank", name}
             and checked_block(name, item[name], item["rank"])]
    return {key: valid} if valid else {}


def checked_measurement(name, raw, step):
    """Check an exact recorded projection at the measurement reader boundary."""
    if type(raw) is not dict:
        return False
    if name == "integrity":
        from . import evidence_integrity as _ev_integrity

        return _ev_integrity.checked_integrity(raw) is not None
    if name == "numerical_context":
        from . import evidence_health as _ev_health

        return _ev_health._context({name: raw})[0] is not None
    if name == "passes":
        detail = _ev_passes.pass_diagnostics({name: raw})
        return "invalid_passes" not in detail["not_checked"] and public_labels(detail)
    if name == "expert_parameters":
        # A requested raw block does not include the surrounding step flags.
        return any(sample.get("reason") != "invalid" and public_labels(sample)
                   for gap in (None, "skipped", "optimizer_not_observed")
                   for sample in [_ev_experts._project({name: raw}, gap)])
    if name == "evaluation":
        from . import evaluation

        evaluation._checked_envelope(raw, step)
        return True
    return False


def _training_lines(value, rank):
    from . import evidence_training as _ev_training

    if _ev_training.checked_training(value, rank) is None:
        return ["Training diagnostics unavailable."]
    out = []
    early = value["early"]
    if early:
        clipped = (f"{early['clipped']}/{early['clip_checked']} clipped" if early["clip_checked"]
                   else "clipping unavailable")
        skipped = (f"{early['skipped']}/{early['outcome_checked']} skipped" if early["outcome_checked"]
                   else "optimizer outcomes unavailable")
        bounds = "" if early["start"] is None else f" [{early['start']}, {early['stop']})"
        coverage = "complete" if early["complete"] else "partial"
        out.append(f"Rank {rank} · {early['kind']} interval{bounds} · {early['observed']} observations "
                   f"({coverage}), {clipped}, {skipped}.")
        for key, name in (("loss", "Training loss"), ("gradient", "Pre-clip gradient L2")):
            trace = early[key]
            points = []
            for field in ("first", "peak", "latest", "nonfinite"):
                if point := trace[field]:
                    points.append(f"{field} {point['value']} at step {point['step']} (attempt {point['attempt']})")
            if trace["change"] is not None:
                points.append(f"change from peak {trace['change']:+.6g}")
            if points:
                out.append(name + " · " + ", ".join(points) + ".")
    if group := value["gradients"]:
        factors = sorted(group["factors"], key=lambda f: (f["relative"] is None, f["relative"]))
        for f in factors[:8]:
            relative = f["reason"] or f"{f['relative']:.6g}× peer median {f['median']:.6g}"
            out.append(f"Rank {rank} · attempt {group['attempt']} · step {group['step']} · {f['name']} gradient L2 "
                       f"{f['norm'] if f['norm'] is not None else 'unavailable'}, {relative}, "
                       f"{f['peers']} peers, {f['missing']} missing.")
    for segment in value["starvation"]["segments"][-8:]:
        recovery = segment["recovery"] or "unconfirmed"
        phase = {True: "during warm-up", False: "after warm-up", None: "warm-up unknown"}[segment["warmup"]]
        out.append(f"Rank {rank} · {segment['router']} expert {segment['expert']} (one-based) · "
                   f"flagged at steps {segment['first']} to {segment['last']} in attempt {segment['attempt']}, "
                   f"{segment['consecutive']} consecutive observations, first flag {phase}, recovery {recovery}.")
    if value["not_checked"]:
        out.append("Training diagnostics not checked: " + ", ".join(sorted(value["not_checked"])))
    return out


def _deviation(value):
    return (value["mode"] and value["mode"]["unexpected"] or
            any(row[field] for key, field in (("sequence", "over"), ("padding", "visible"),
                                              ("schedule", "mismatch"), ("adam", "rounded"))
                for row in value[key]))


def _integrity_lines(value, where):
    out = []
    if mode := value["mode"]:
        first = f", first at microbatch {mode['first']}" if mode["first"] is not None else ""
        out.append(f"{where} · unexpected evaluation mode on {mode['unexpected']} of "
                   f"{mode['eligible']} training forwards{first}.")
    for s in sorted(value["sequence"], key=lambda s: -s["over"])[:3]:
        out.append(f"{where}, microbatch {s['microbatch']} · {s['unit']} at {s['stage']} · "
                   f"maximum {s['maximum']} tokens, {s['over']} of {s['count']} above {s['limit']}.")
    for p in sorted(value["padding"], key=lambda p: -p["visible"])[:3]:
        out.append(f"{where}, microbatch {p['microbatch']} · {p['convention']} mask · "
                   f"{p['visible']} visible padding positions of {p['padded']}.")
    for g in sorted(value["schedule"], key=lambda g: not g["mismatch"])[:3]:
        match = "mismatch" if g["mismatch"] else "within tolerance"
        out.append(f"{where}, group {g['group']} · learning rate {g['observed']}, expected {g['expected']} "
                   f"after {g['advances']} scheduler advances ({match}, absolute tolerance {g['atol']}).")
    for g in sorted(value["adam"], key=lambda g: not g["rounded"])[:3]:
        out.append(f"{where}, group {g['group']} · Adam β₂ {g['configured']}, effective {g['effective']} "
                   f"in {g['arithmetic']}, complement {g['complement']} from {g['complement_from']} coefficient.")
    if value["not_checked"]:
        out.append(where + " · not checked · " + ", ".join(f"{k} ({v})" for k, v in value["not_checked"].items()))
    return out


def _health_lines(block, rank):
    from . import evidence_health as _ev_health

    if _ev_health.checked_health(block, rank) is None:
        return ["Numerical health unavailable."]
    out = []
    for k in ("streaks", "weights", "experts", "peaks"):
        for item in block[k][-4:]:
            where = f"Rank {rank} · attempt {item['attempt']}"
            if k == "streaks":
                out.append(f"{where} · {item['count']} consecutive zero gradients "
                           f"({item['timing']}, {item['scope']}) on steps {item['first']}–{item['last']}.")
                continue
            where += f" · step {item['step']}"
            if k == "weights":
                share = "unavailable" if item["share"] is None else f"{item['share']:.3%}"
                out.append(f"{where} · equal weight L2 norms for {item['unchanged']} of {item['comparable']} "
                           f"comparable tensors ({share}), {item['excluded']} excluded, {item['unreadable']} unreadable.")
            elif k == "experts":
                if not item["observed"]:
                    out.append(f"{where} · {item['parameter']} output norms unavailable ({item['reason']}).")
                    continue
                ratio = item["reason"] or f"{item['ratio']:.6g}× median"
                out.append(f"{where} · {item['parameter']} · lowest output L2 {item['minimum']} "
                           f"(expert {item['minimum_id']}), median {item['median']}, {ratio}, "
                           f"{item['observed']}/{item['population']} observed.")
            else:
                note = "at limit" if item["at_limit"] else "below limit"
                if item["spike"]:
                    note += ", recorded spike"
                out.append(f"{where} · {item['module']} activation peak {item['peak']}, "
                           f"{item['dtype']} limit {item['limit']} ({note}).")
    if loss := block["loss"]:
        earlier, recent = loss["reference"], loss["recent"]
        change = "unavailable" if loss["change"] is None else f"{loss['change']:+.6g}"
        ratio = loss["reason"] or f"{loss['ratio']:.6g}×"
        out.append(f"Rank {rank} · attempt {loss['attempt']} · {loss['objective']} medians of {loss['size']} updates · "
                   f"best {earlier['median']} on {earlier['first']}–{earlier['last']}, "
                   f"recent {recent['median']} on {recent['first']}–{recent['last']}, "
                   f"change {change} ({ratio}), consecutive observations above reference {loss['duration']}.")
    if block["not_checked"]:
        out.append("Numerical health not checked: " + ", ".join(sorted(block["not_checked"])))
    return out


def lines(evidence):
    """A bounded reading of recorded detail. Unknown inputs cannot supply a comparison."""
    from . import evaluation

    out = []
    for name in FAMILIES:
        ranked = evidence.get(name + "_by_rank", [])
        if not isinstance(ranked, list):
            continue
        for item in [evidence, *ranked[:8]]:
            if not isinstance(item, dict) or name not in item:
                continue
            rank = item.get("rank", 0)
            block = item[name]
            if name == "numerical_health":
                out.extend(_health_lines(block, rank))
                continue
            if name == "training_diagnostics":
                out.extend(_training_lines(block, rank))
                continue
            if name == "retention":
                scores = evaluation._checked_evaluations(block)
                if scores is None or any(row["rank"] != rank for row in scores["observations"]):
                    out.append("Domain scores unavailable.")
                    continue
                if len(scores["observations"]) > 8:
                    out.append(f"Rank {rank} · {len(scores['observations']) - 8} earlier scores omitted.")
                for reading in scores["observations"][-8:]:
                    score = reading["score"]
                    value = score["value"]
                    change = reading["delta"]
                    detail = (reading["reason"] if change is None else
                              f"{change:+.6g} {reading['delta_unit']} from {reading['baseline_score']['value']}")
                    point = reading["checkpoint"]
                    save = (f"attempt {point['attempt']}, event {point['event_id']}, ordinal {point['ordinal']}"
                            if point else "no checkpoint selected")
                    if base := reading["baseline"]:
                        detail += (f", baseline attempt {base['attempt']}, event {base['event_id']}, "
                                   f"ordinal {base['ordinal']} at step {base['after_step']}")
                    out.append(f"Rank {reading['rank']} · {score['domain']} at step {reading['step']} ({save}) · "
                               f"{value if value is not None else 'unavailable'} {score['unit'] or ''} ({detail}).")
                if scores["omissions"]:
                    out.append("Domain scores not checked: " + ", ".join(scores["omissions"]))
                continue
            if not checked_history(name, block, rank) or not block["rows"]:
                out.append(f"{name} detail unavailable.")
                continue
            last = block["rows"][-1]
            value = last["value"]
            where = f"Rank {rank}, attempt {last['attempt']}, step {last['step']}"
            if block["omitted"]:
                out.append(f"Rank {rank} · {name} · {block['omitted']} earlier rows omitted.")
            if block["not_checked"]:
                out.append(f"{where} · {name} history not checked · " + ", ".join(sorted(block["not_checked"])))
            if name == "integrity":
                affected = [r for r in block["rows"][:-1] if _deviation(r["value"])]
                if affected:
                    first = affected[0]
                    out.append(f"Rank {rank} · earlier retained updates with deviations {len(affected)}. Showing the first.")
                    out.extend(_integrity_lines(first["value"], f"Rank {rank}, attempt {first['attempt']}, step {first['step']}"))
                out.extend(_integrity_lines(value, where))
            elif name == "passes":
                if value.get("not_checked"):
                    out.append(f"{where} · pass gaps · " + ", ".join(value["not_checked"]))
                for target in value.get("targets", [])[:4]:
                    metric = "ratio" if target["kind"] == "activation" else "distance"
                    peak = max((p[metric] for p in target["pairs"] if p.get(metric) is not None), default=None)
                    out.append(f"{where} · {target['name']}: {target['readable']} readable calls, "
                               f"{target['paired']} pairs, {target['omitted']} omitted, "
                               f"peak {metric} {peak if peak is not None else 'unavailable'}.")
            else:
                if value.get("reason"):
                    out.append(f"{where} · expert parameter coverage · {value['reason']}.")
                for label, sample in list(value["parameters"].items())[:4]:
                    details = []
                    for key in ("grad_l2", "weight_l2", "update_rms"):
                        top = max(((v, e) for e, v in zip(sample.get("expert_ids", []), sample.get(key, []),
                                                          strict=True) if v is not None), default=None)
                        details.append(f"{key} {top[0]:.6g} (expert {top[1]})" if top else
                                       f"{key} {sample.get('missing', {}).get(key, sample.get('reason'))}")
                    out.append(f"{where} · {label}: " + ", ".join(details) + ".")
    return out
