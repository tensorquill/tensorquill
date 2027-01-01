"""Read optional checkpoint observations independently of their attachment step."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, NamedTuple

from .identity import is_scalar_record
from .manifest import RUN_ID_MAX_BYTES, run_id_problem
from .measurements import read_measurements

_POSITION = {"event_id", "ordinal", "group"}
_PARENT = {"parent_attempt", "parent_rank", "parent_id"}
_FLAGS = {"before_first", "saved_before_first", "remapped", "success", "post_load"}
_MISSING = {"missing", "refused", "redacted", "unavailable"}
_STATES = {"declared", "present", "inspected", "loaded"} | _MISSING
_WITNESS = {"observed", "before_use", "inferred"}
_SCOPE = {"source_id", "boundary_id"}
_TENSOR = {"name_id", "shape_id", "dtype_id", "shard_id", "algorithm_id"}
_COMPONENTS = {
    **{name: (_TENSOR, "fingerprint_id") for name in ("model", "trainable", "scheduler", "scaler")},
    "optimizer": (_TENSOR | {"group_id"}, "fingerprint_id"),
    "rng": ({"stream_id", "algorithm_id"}, "fingerprint_id"),
    "cursor": ({"dataset_id", "sampler_id", "epoch", "partition_id", "unit_id"}, "next_position"),
    "counter": ({"name_id", "unit_id"}, "value"),
    "rate": ({"group_id"}, "value"),
    "loss_scale": (set(), "value"),
    "next_step": (set(), "value"),
    "settings": ({"name_id", "algorithm_id"}, "fingerprint_id"),
}


def _facts(name, facts):
    if (type(name) is not str or len(name) > 32 or name not in _COMPONENTS
            or type(facts) is not dict or not 0 < len(facts) <= 32):
        return False
    scope, reading = _COMPONENTS[name]
    for key, value in facts.items():
        if type(key) is not str or len(key) > 32:
            return False
        if key in _STATES or key in _WITNESS:
            if type(value) is not bool:
                return False
        elif key == "value" and name in ("rate", "loss_scale") and type(value) is float:
            if not math.isfinite(value) or value < 0:
                return False
        elif key in (reading, "basis_id") or key in scope or key in _SCOPE:
            if type(value) is not int or not 0 <= value < 2**63:
                return False
        else:
            return False
    if facts.get("inferred"):
        return "basis_id" in facts and not facts.get("observed")
    return "basis_id" not in facts


def _public_facts(facts):
    if facts.get("redacted"):
        return {key: value for key, value in facts.items() if key in _STATES}
    return facts


def _valid(name, fields):
    for key, value in fields.items():
        if key in _FLAGS:
            if type(value) is not bool:
                return False
        elif type(value) is not int or not 0 <= value < 2**63:
            return False
    if name in _COMPONENTS:
        return fields.keys() == {"event_id", "slot", "post_load"}
    if name == "receipt":
        return fields.keys() == {"event_id", "success"}
    keys = _POSITION | ({"before_first"} if fields.get("before_first") else {"after_step"})
    if name == "save":
        return fields.keys() == keys
    if name != "load":
        return False
    keys.update(("saved_before_first", "remapped"))
    if "saved_after_step" in fields and not fields.get("saved_before_first"):
        keys.add("saved_after_step")
    if "parent_id" in fields or fields.get("remapped"):
        keys.update(_PARENT)
    return fields.keys() == keys and fields.get("parent_rank", 0) < 2**31


class Restoration(NamedTuple):
    component: str
    slot: int
    facts: dict | None
    post_load: dict | None
    result: str | None


def _compare(name, saved, loaded, post):
    if not saved or not loaded or not post or not loaded.get("loaded") or post.get("loaded") is False:
        return "unverified"
    if loaded.get("inferred") or loaded.get("observed") is False:
        return "unverified"
    scope, reading = _COMPONENTS[name]
    for item in saved, loaded, post:
        if (any(item.get(k) for k in _MISSING)
                or item.get("present") is False or item.get("inspected") is False):
            return "unverified"
    for item in saved, post:
        if not (item.get("observed") and item.get("before_use") and reading in item):
            return "unverified"
        if not scope | _SCOPE <= item.keys():
            return "unverified"
    if any(saved[k] != post[k] or loaded.get(k, saved[k]) != saved[k] for k in scope | _SCOPE):
        return "incompatible"
    if reading in loaded and loaded[reading] != saved[reading]:
        return "incompatible"
    return "verified" if saved[reading] == post[reading] else "mismatch"


@dataclass(frozen=True)
class CheckpointEvent:
    attempt: int
    rank: int
    event_id: int
    ordinal: int
    kind: str
    group: int
    after_step: int | None
    receipt: str | None
    saved_after_step: int | None = None
    saved_before_first: bool = False
    parent: tuple[int, int, int] | None = None
    remapped: bool = False
    link: str | None = None
    components: tuple[Restoration, ...] = ()


class Continuity(NamedTuple):
    events: tuple[CheckpointEvent, ...]
    omissions: tuple[str, ...]
    overflow: int


def _checkpoint_link_state(key, parent, facts, events, receipts, conflicts):
    if parent is None:
        return "unknown"
    if parent in conflicts:
        return "conflict"
    if parent not in events:
        return "missing"
    kind, saved = events[parent]
    if (kind != "save" or (key[:2] == parent[:2] and saved["ordinal"] >= facts["ordinal"])
            or (facts["saved_before_first"] and "after_step" in saved)
            or ("saved_after_step" in facts and facts["saved_after_step"] != saved.get("after_step"))):
        return "conflict"
    receipt = receipts.get(parent, "pending")
    return "confirmed" if receipt == "completed" else receipt


def _identified(row):
    """Continuity requires an explicit producer, even in an otherwise readable legacy row."""
    run = row.get("run_id")
    return (type(run) is str and len(run) <= RUN_ID_MAX_BYTES and run_id_problem(run) is None
            and "rank" in row and "attempt" in row)


def read_continuity(records: Iterable[dict]) -> Continuity:
    """Read the training rows of one run, including any historical attempts.

    Ordinals order events only within a producing attempt and rank. Keep
    displaced events. Use the shared attempt history for rollback cutoffs.
    An after_step of None means before-first. On a load saved_after_step
    is unknown when absent unless saved_before_first is true.

    A confirmed link requires the named save and its successful receipt.
    Verification is per component and slot, never a whole-checkpoint claim.
    A missing slot carries no evidence. Inspect omissions and the shared
    overflow count even when a particular observation is available.
    """
    events, receipts, ordinals = {}, {}, {}
    observations = defaultdict(dict)
    conflicts = set()
    missing = []
    run_id = None
    overflow = 0
    for row in records:
        if type(row) is not dict:
            missing.append("unreadable")
            continue
        if is_scalar_record(row):
            continue
        block = read_measurements(row)
        if block.state == "unreadable" and not block.omissions:
            missing.append("unreadable")
        missing.extend(o["reason"] for o in block.omissions if o.get("source", "continuity") == "continuity")
        overflow += block.overflow
        entries = [entry for entry in block.entries if entry["source"] == "continuity"]
        if not entries:
            continue
        run = row.get("run_id")
        if not _identified(row):
            missing.append("unreadable")
            continue
        if run_id is not None and run_id != run:
            return Continuity((), (*missing, "mixed_runs"), overflow)
        run_id = run
        for entry in entries:
            name = entry["name"]
            if (entry.keys() != {"name", "source", "kind", "version", "value"}
                    or entry["kind"] != "calls" or len(entry["value"]) != (2 if name in _COMPONENTS else 1)
                    or not _valid(name, entry["value"][0])
                    or (name in _COMPONENTS and not _facts(name, entry["value"][1]))):
                missing.append("unreadable")
                continue
            fields = entry["value"][0]
            key = row["attempt"], row["rank"], fields["event_id"]
            if name in _COMPONENTS:
                pair = observations[key].setdefault((name, fields["slot"]), {})
                phase, item = fields["post_load"], _public_facts(entry["value"][1])
                if pair.setdefault(phase, item) != item and pair[phase] is not None:
                    pair[phase] = None
                    missing.append("conflict")
            elif name == "receipt":
                status = "completed" if fields["success"] else "failed"
                if receipts.setdefault(key, status) != status:
                    receipts[key] = "conflict"
            else:
                if events.setdefault(key, (name, fields)) != (name, fields):
                    conflicts.add(key)
                owner = ordinals.setdefault((*key[:2], fields["ordinal"]), key)
                if owner != key:
                    conflicts.update((owner, key))
    missing.extend("conflict" for _ in conflicts)
    missing.extend("orphan" for key in observations if key not in events)
    for key, status in receipts.items():
        if key not in events or (key not in conflicts and events[key][0] != "save"):
            missing.append("orphan")
        elif status == "conflict":
            missing.append("conflict")
    result = []
    for key, (kind, facts) in events.items():
        if key in conflicts:
            continue
        parent = link = receipt = None
        if kind == "save":
            receipt = receipts.get(key, "pending")
        else:
            if "parent_id" in facts:
                parent = facts["parent_attempt"], facts["parent_rank"], facts["parent_id"]
            link = _checkpoint_link_state(key, parent, facts, events, receipts, conflicts)
        mapped = link == "confirmed" and (
            facts["remapped"] or (parent[1] == key[1] and events[parent][1]["group"] == facts["group"])
        )
        components = []
        for (name, slot), pair in sorted(observations[key].items()):
            fact, post = pair.get(False), pair.get(True)
            comparison = None
            if kind == "load":
                saved = observations[parent].get((name, slot), {}).get(False) if mapped else None
                comparison = _compare(name, saved, fact, post)
            elif post is not None:
                missing.append("unreadable")
                post = None
            components.append(Restoration(name, slot, fact, post, comparison))
        result.append(CheckpointEvent(*key, facts["ordinal"], kind, facts["group"], facts.get("after_step"),
                                      receipt, facts.get("saved_after_step"), facts.get("saved_before_first", False),
                                      parent, facts.get("remapped", False), link, tuple(components)))
    result.sort(key=lambda event: (event.attempt, event.rank, event.ordinal))
    return Continuity(tuple(result), tuple(missing), overflow)
