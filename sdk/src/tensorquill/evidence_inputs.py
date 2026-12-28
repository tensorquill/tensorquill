"""Read optional training observations independently of the step carrying them."""

from __future__ import annotations

import math
from itertools import chain
from typing import NamedTuple

from .identity import is_scalar_record
from .measurements import read_measurements

_GROUP = {"observed_step", "group"}
_POSITION = ("loader", "origin_pass", "batch")
_DRAW = set(_POSITION)
_DATA = {"dataset", "split", "revision", "window"}
_BATCH = _GROUP | _DRAW | _DATA | {
    "mb", "data_mb", "epoch", "plan", "partition", "shard", "rows", "examples", "sequences",
    "slots", "padding", "non_padding", "eligible", "supervised", "masked", "unknown_source", "ignore_index", "weight",
}
_FLAGS = {"consumed", "carried", "dropped", "pending", "packed", "boundaries", "shifted", "caller_shifted", "loss_mask"}


def _require(value):
    if not value:
        raise ValueError


def _count(value):
    return type(value) is int and 0 <= value < 2**63


def _fields(raw, counts, flags=()):
    _require(type(raw) is dict and len(raw) <= 64)
    result = {}
    for key, value in raw.items():
        _require(type(key) is str and len(key) <= 32 and len(result) < 64)
        if key in flags:
            _require(type(value) is bool)
        else:
            _require(key in counts)
            if key == "ignore_index":
                _require(type(value) is int and -(2**63) <= value < 2**63)
            elif key in ("weight", "uncertainty"):
                _require(type(value) is float and math.isfinite(value) or _count(value))
            else:
                _require(_count(value))
        result[key] = value
    return result


def _microbatch_facts(header, details):
    item = _fields(header, _BATCH, _FLAGS)
    for state in ("dropped", "pending"):
        if item.get(state) is False:
            del item[state]
    if item["consumed"]:
        _require(_GROUP | {"mb"} <= item.keys() and not {"pending", "dropped"} & item.keys())
        if item.get("carried"):
            _require(_DRAW <= item.keys())
    else:
        _require(not details)
        _require(_DRAW <= item.keys() <= _DRAW | _DATA | {
            "partition", "shard", "plan", "epoch", "consumed", "pending", "dropped",
        })
        _require(not (item.get("pending") and item.get("dropped")))
        return item, {}

    # Track feasible bounds only. Never put inferred populations in the observation.
    occupied = item.get("non_padding")
    capacity = item.get("slots", 2**63 - 1) - item.get("padding", 0)
    _require(capacity >= 0)
    if "slots" in item and "padding" in item:
        _require(occupied is None or occupied == capacity)
        occupied = capacity
    if occupied is not None:
        _require(occupied <= capacity)
        capacity = occupied
    if item.get("rows") == 0:
        _require(not any(item.get(k) for k in ("slots", "padding", "non_padding", "sequences")))
        capacity = 0
    if item.get("boundaries"):
        sequences = item.get("sequences")
        if sequences == 0:
            _require(not occupied)
            capacity = 0
        if sequences is not None:
            _require(sequences <= capacity)
        if item.get("shifted") and capacity:
            capacity -= sequences if sequences is not None else 1
    counted = item.get("supervised", 0) + item.get("masked", 0)
    _require(counted <= item.get("eligible", counted) <= capacity)
    if {"masked", "supervised", "eligible"} <= item.keys():
        _require(counted == item["eligible"])
    if "caller_shifted" in item:
        _require(item.get("shifted") is True)

    sources, lengths = {}, {}
    for row in details:
        pair = _fields(row, {"source_id", "non_padding", "length", "sequences"})
        if pair.keys() == {"source_id", "non_padding"}:
            _require(pair["source_id"] not in sources)
            sources[pair["source_id"]] = pair["non_padding"]
        else:
            _require(pair.keys() == {"length", "sequences"} and pair["length"] not in lengths)
            _require(pair["length"] > 0)
            lengths[pair["length"]] = pair["sequences"]
    extra = {}
    if sources or "unknown_source" in item:
        _require(sum(sources.values()) + item["unknown_source"] == item["non_padding"])
        extra["sources"] = sources
    if lengths:
        _require(item.get("boundaries") is True and sum(lengths.values()) == item["sequences"])
        _require(sum(size * count for size, count in lengths.items()) == item["non_padding"])
        extra["lengths"] = lengths
    return item, extra


def _update(header, details):
    item = _fields(header, _GROUP | {"expected_contributions", "expected_optimizers"}, {"flushed", "scale_before"})
    _require(_GROUP <= item.keys())
    outcomes, rates = [], []
    reported, groups, indices = set(), set(), set()
    for raw in details:
        row = _fields(raw, {"optimizer", "rate_index", "group_id", "reporter", "cause_id"}, {"skipped"})
        optimizer = row["optimizer"]
        if "rate_index" in row:
            _require(row.keys() == {"optimizer", "group_id", "rate_index"})
            group = (optimizer, row["group_id"])
            _require(row["rate_index"] not in indices and group not in groups)
            groups.add(group)
            indices.add(row["rate_index"])
            rates.append(row)
        else:
            _require(not rates and optimizer not in reported and "group_id" not in row)
            _require(row.get("reporter", 0) <= 2)
            if "cause_id" in row:
                _require(row.get("skipped") is True)
            reported.add(optimizer)
            outcomes.append(row)
    if "expected_optimizers" in item:
        _require(len(reported | {r["optimizer"] for r in rates}) <= item["expected_optimizers"])
    return item, {"outcomes": outcomes, "rates": rates}


def _coverage(header, details):
    required = _DATA | {"examples", "unique"}
    item = _fields(header, required | {"partition", "shard", "equivalence_id", "universe",
                                       "algorithm_id", "uncertainty"}, {"authorized", "stable"})
    _require(not details and required <= item.keys() and item["authorized"] and item["stable"])
    _require(("shard" in item) != ("equivalence_id" in item))
    _require(("uncertainty" in item) == ("algorithm_id" in item))
    _require(item.get("uncertainty", 0) >= 0)
    _require(item["unique"] <= item["examples"])
    if "universe" in item:
        _require(item["unique"] <= item["universe"])
        _require(not item["examples"] or item["universe"] > 0)
    if item["examples"] and "algorithm_id" not in item:
        _require(item["unique"] > 0)
    return item, {}


_READ = {"microbatch": _microbatch_facts, "update": _update, "coverage": _coverage}


class InputEvidence(NamedTuple):
    """Validated observations in submission order, with the transport's refusal counts."""

    microbatches: tuple[dict, ...]
    tails: tuple[dict, ...]
    updates: tuple[dict, ...]
    coverage: tuple[dict, ...]
    omissions: tuple[str, ...]
    overflow: int


_NAMESPACE = ("dataset", "revision", "split", "partition", "shard")


def _draw_claim(item):
    if item["consumed"] or item.get("dropped"):
        state = "outcome"
    else:
        state = "pending" if item.get("pending") else "unknown"
    return (state, *(item.get(k) for k in _POSITION)), tuple(item.get(k) for k in _NAMESPACE)


def _draw_conflicts(batches, tails):
    """Compare provisional notices only within their state. A drop competes with consumption."""
    seen, conflicts = {}, set()
    for item in chain(batches, tails):
        if not _DRAW <= item.keys():
            continue
        claim, scope = _draw_claim(item)
        prior = seen.setdefault(claim, [])
        for previous, other in prior:
            if any(a is not None and b is not None and a != b for a, b in zip(scope, previous)):
                continue
            if item["consumed"] and other["consumed"]:
                if not (item.get("carried") or other.get("carried")):
                    continue
                if all(item[k] == other[k] for k in _GROUP):
                    continue
            elif item["consumed"] == other["consumed"] and scope == previous:
                continue
            conflicts.update(((claim, scope), (claim, previous)))
        prior.append((scope, item))
    return conflicts


def _distinct(items, fields, missing):
    kept = {}
    for item in items:
        key = tuple(item.get(k) for k in fields)
        if key not in kept:
            kept[key] = item
        elif kept[key] is not None and kept[key] != item:
            kept[key] = None
            missing.append("conflict")
    return tuple(item for item in kept.values() if item is not None)


def read_training_inputs(record: dict) -> InputEvidence:
    """Read one row. The rank, attempt and run come from the row.

    Resolve superseded attempts before combining rows. Match observed_step and
    group to the original update, even when attached to a different step.
    Within a row exact retries count once. Conflicts withhold that identity.
    Tails record history. An earlier pending or unknown notice is not the
    current status of a contested or completed draw.
    Empty results are no observation. A missing value is never an observed zero.
    """
    if is_scalar_record(record):
        return InputEvidence((), (), (), (), (), 0)
    block = read_measurements(record)
    missing = [o["reason"] for o in block.omissions if o.get("source", "training") == "training"]
    if block.state == "unreadable" and not missing:
        missing.append("unreadable")
    batches, tails, updates, coverage = [], [], [], []
    for entry in block.entries:
        if entry["source"] != "training":
            continue
        try:
            _require(entry.keys() == {"name", "source", "kind", "version", "value"} and entry["kind"] == "calls")
            head, *details = entry["value"]
            item, extra = _READ[entry["name"]](head, details)
            item.update(extra)
        except (KeyError, TypeError, ValueError):
            missing.append("unreadable")
            continue
        if entry["name"] == "update":
            updates.append(item)
        elif entry["name"] == "coverage":
            coverage.append(item)
        else:
            (batches if item["consumed"] else tails).append(item)
    conflicts = _draw_conflicts(batches, tails)
    batches = _distinct(batches, ("observed_step", "group", "mb"), missing)
    if conflicts:
        missing.extend(["conflict"] * len(conflicts))
        batches = tuple(m for m in batches if _draw_claim(m) not in conflicts)
        tails = [t for t in tails if _draw_claim(t) not in conflicts]
    return InputEvidence(
        batches,
        _distinct(tails, (*_POSITION, *_NAMESPACE, "pending", "dropped"), missing),
        _distinct(updates, ("observed_step", "group"), missing),
        _distinct(coverage, ("dataset", "split", "revision", "window", "partition", "shard",
                             "equivalence_id", "algorithm_id"), missing),
        tuple(missing), block.overflow,
    )
