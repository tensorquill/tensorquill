"""Compare an identified backward sum with the declared weighting of independent losses."""

import copy
import math
import sys

from . import evidence_records as _ev_records
from .identity import is_scalar_record

OBJECTIVES = ("token_mean", "microbatch_mean")
REDUCTIONS = ("local", "ddp_mean", "global")
PRECISIONS = ("float32", "float64")
KIND = "loss_weighting_mismatch"
PENDING = "loss_weighting_participants"
SCOPE = "loss weighting objective or rank reduction is missing or unsupported"
PRECISION = "loss weighting precision is missing or unsupported"
WINDOW = "loss weighting contributions do not match the backward window"
INVALID = "missing or invalid independent loss sums or target counts"
RANGE = "loss weighting inputs are non-finite or out of range"
RANKS = "loss weighting ranks or windows do not agree"
PEERS = "loss weighting requires all declared ranks"
ZERO = "loss weighting mean is undefined for zero targets"
_MAX_COUNT = 2**53 - 1


def _in_range(value, precision):
    maximum = sys.float_info.max if precision == "float64" else (2 - 2**-23) * 2**127
    return type(value) in (int, float) and abs(value) <= maximum


def _reference(note, count, actual):
    terms = note.get("terms")
    if not isinstance(terms, list):
        return INVALID
    if len(terms) != count or actual is not None and (type(actual) is not int or actual != count):
        return WINDOW
    sums, counts = [], []
    for term in terms:
        if not isinstance(term, dict):
            return INVALID
        s, n = term.get("loss_sum"), term.get("target_count")
        if type(n) is not int or n < 0 or (type(s) not in (int, float) and s not in ("nan", "inf", "-inf")):
            return INVALID
        if not _in_range(s, note["precision"]) or n > _MAX_COUNT:
            return RANGE
        if s < 0 or (not n and s):
            return INVALID
        sums.append(s)
        counts.append(n)
    try:
        total = math.fsum(sums)
        means = (tuple(s / n for s, n in zip(sums, counts))
                 if note["objective"] == "microbatch_mean" and all(counts) else None)
    except OverflowError:
        return RANGE
    if not _in_range(total, note["precision"]) or sum(counts) > _MAX_COUNT:
        return RANGE
    return total, sum(counts), means, tuple(sums)


class LossWeighting:
    """The first mismatch, the newest comparison and the gaps in the resolved training prefix."""

    def __init__(self):
        self.compared = 0
        self.missing = 0
        self.last = None
        self.found = None
        self.omissions = {}
        self.packets = []

    def feed(self, records):
        for record in records:
            if "loss_weighting" not in record or is_scalar_record(record):
                continue
            facts = {"step": record["step"], "attempt": record.get("attempt", 0)}
            if type(record.get("step_skipped")) is bool:
                facts["step_skipped"] = record["step_skipped"]
            self._read(record, facts)
        return self

    def _read(self, record, facts):
        loss = _ev_records.training_loss(record)
        if "reason" in loss:
            return self.refuse(facts, loss["reason"])
        note = record["loss_weighting"]
        if not isinstance(note, dict):
            return self.refuse(facts, SCOPE)
        if note.get("state") == "not_checked":
            reason = note.get("reason")
            return self.refuse(facts, reason if reason in (SCOPE, PRECISION, WINDOW, INVALID, RANGE, RANKS) else INVALID)
        if note.get("objective") not in OBJECTIVES or note.get("rank_reduction") not in REDUCTIONS:
            return self.refuse(facts, SCOPE)
        if note.get("precision") not in PRECISIONS:
            return self.refuse(facts, PRECISION)
        facts.update(name=loss["name"], contributions=loss["contributions"], objective=note["objective"],
                     precision=note["precision"], rank_reduction=note["rank_reduction"])
        reference = _reference(note, loss["contributions"], record.get("microbatches"))
        if isinstance(reference, str):
            return self.refuse(facts, reference)
        facts["loss_sum"], facts["target_count"], means, sums = reference
        if not _in_range(loss["value"], note["precision"]):
            return self.refuse(facts, RANGE)
        facts["observed"] = loss["value"]
        if note["rank_reduction"] == "local":
            return self.compare(facts, means)
        world, window = note.get("world_size"), note.get("window_id")
        rank, run = record.get("rank"), record.get("run_id")
        if (type(world) is not int or not 2 <= world <= _MAX_COUNT or type(rank) is not int
                or not 0 <= rank < world or type(window) is not str or not window.strip()
                or type(run) is not str or not run.strip() or type(record.get("attempt")) is not int):
            return self.refuse(facts, RANKS)
        facts.update(world_size=world, window_id=window)
        self.packets.append(dict(facts, rank=rank, run_id=run, sums=sums, means=means))
        self.refuse(facts, PEERS, check=PENDING)

    def refuse(self, facts, reason, check="loss_weighting"):
        self.last = dict(facts, state="not_checked", reason=reason)
        self.missing += 1
        entry = self.omissions.setdefault(reason, dict(check=check, kinds=[KIND], reason=reason,
                                                       step=facts["step"], records=0))
        entry["records"] += 1

    def compare(self, facts, means):
        if facts["objective"] == "token_mean":
            if not facts["target_count"]:
                return self.refuse(facts, ZERO)
            expected = facts["loss_sum"] / facts["target_count"]
        else:
            if means is None:
                return self.refuse(facts, ZERO)
            expected = math.fsum(means) / facts["contributions"]
        epsilon = 2**-23 if facts["precision"] == "float32" else 2**-52
        tolerance = (8 + 2 * facts["contributions"]) * epsilon * max(1., abs(expected))
        if not math.isfinite(tolerance):
            return self.refuse(facts, RANGE)
        self.compared += 1
        self.last = dict(facts, expected=expected, tolerance=tolerance)
        if self.found is None and abs(facts["observed"] - expected) > tolerance:
            self.found = {"kind": KIND, **self.last}
            self.found.pop("attempt", None)

    def block(self):
        if self.last is not None:
            return dict(compared=self.compared, missing=self.missing, last=copy.deepcopy(self.last))

    def join(self, packets):
        """One resolved step, in rank order. The window identity is independent of rank-local attempts."""
        first = packets[0]
        facts = {key: first[key] for key in ("step", "name", "objective", "precision", "rank_reduction",
                                             "world_size", "window_id")}
        ranks = [p["rank"] for p in packets]
        if (any(p["run_id"] != first["run_id"] or any(p[k] != v for k, v in facts.items()) for p in packets)
                or len(set(ranks)) != len(ranks)):
            return self.refuse({"step": first["step"]}, RANKS)
        facts["ranks"] = ranks
        if len(ranks) != facts["world_size"]:
            self.refuse(facts, PEERS)
            if facts["world_size"] <= 65536:
                missing = set(range(facts["world_size"])).difference(ranks)
                entry = self.omissions[PEERS]
                entry["ranks"] = sorted(missing.union(entry.get("ranks", ())))
            return
        facts["attempts"] = {str(p["rank"]): p["attempt"] for p in packets}
        skips = {str(p["rank"]): p["step_skipped"] for p in packets if "step_skipped" in p}
        if skips:
            facts["step_skipped"] = skips
        if facts["rank_reduction"] == "global" and any(p["observed"] != first["observed"] for p in packets):
            return self.refuse(facts, RANKS)
        try:
            observed = (first["observed"] if facts["rank_reduction"] == "global" else
                        math.fsum(p["observed"] for p in packets) / len(packets))
            total = math.fsum(s for p in packets for s in p["sums"])
            means = (None if any(p["means"] is None for p in packets)
                     else (m for p in packets for m in p["means"]))
        except OverflowError:
            return self.refuse(facts, RANGE)
        count = sum(p["target_count"] for p in packets)
        if count > _MAX_COUNT or not _in_range(total, facts["precision"]):
            return self.refuse(facts, RANGE)
        facts.update(loss_sum=total, target_count=count, observed=observed,
                     contributions=sum(p["contributions"] for p in packets))
        self.compare(facts, means)


def distributed(records):
    """Keep scalars in rank and contribution order for one fsum across the entire group."""
    return LossWeighting().feed(r for r in records if isinstance(r.get("loss_weighting"), dict)
                                and r["loss_weighting"].get("rank_reduction") in ("ddp_mean", "global")).packets


class Alignment:
    """Keep completed windows separate from provisional gaps as ranks deliver their next parts."""

    def __init__(self):
        self.positions = {}
        self.windows = {}
        self.pending = set()
        self.completed = LossWeighting()
        self.latest = None

    def update(self, sources):
        if (self.positions.keys() != sources.keys()
                or any(sources[r][0] != gen for r, (gen, _) in self.positions.items())):
            self.__init__()
        changed = set()
        for rank, (generation, packets) in sorted(sources.items()):
            offset = self.positions.get(rank, (None, 0))[1]
            for position in range(offset, len(packets)):
                packet = packets[position]
                key = packet["window_id"]
                self.windows.setdefault(key, []).append((position, packet))
                changed.add(key)
            self.positions[rank] = (generation, len(packets))

        def order(key):
            return min((p["step"], p["rank"], pos) for pos, p in self.windows[key])

        # An earlier window or a duplicate of a completed contributor invalidates the old suffix.
        if self.latest is not None and any(order(k) <= self.latest for k in changed):
            self.completed = LossWeighting()
            self.latest = None
            changed = set(self.windows)
        for key in sorted(changed, key=order):
            packets = sorted((p for _, p in self.windows[key]), key=lambda p: p["rank"])
            first = packets[0]
            self.pending.discard(key)
            if max(sources) >= first["world_size"] or any(p["step"] != first["step"] for p in packets):
                self.completed.refuse({"step": order(key)[0]}, RANKS)
            elif len(packets) < first["world_size"] and len({p["rank"] for p in packets}) == len(packets):
                self.pending.add(key)
                continue
            else:
                self.completed.join(packets)
            self.latest = order(key)
        if not self.pending:
            return self.completed

        # An incomplete window is reported on this look only. The next peer can still complete it.
        result = copy.deepcopy(self.completed)
        by_step = {}
        for key in sorted(self.pending, key=order):
            by_step.setdefault(order(key)[0], []).extend(p for _, p in self.windows[key])
        for step, packets in by_step.items():
            result.join(sorted(packets, key=lambda p: p["rank"]))
        if self.latest and self.latest[0] > result.last["step"]:
            result.last = self.completed.last
        return result
