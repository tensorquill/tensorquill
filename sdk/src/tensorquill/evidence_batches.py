"""Which recorded batch the update of a numerical incident drew: the `batch` block of `non_finite`, `grad_spike`,
`activation_spike` and `update_spike` (`batch_identity`), and its words (`batch_lines`).

The block is made from the record the rule is reading when it fires, or when a parameter's excursion begins, and is
kept in that rule's state. Nothing looks a batch up by its step afterwards: a step number is used again after a
rollback and on every rank. It says what the update drew, never that the batch caused the event.

Of the evidence modules it imports `evidence_common` and `evidence_records`. It must not import `evidence`, nor a
module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead
from . import evidence_common as _ev_common
from . import evidence_records as _ev_records

KINDS = ("non_finite", "grad_spike", "activation_spike", "update_spike")

NOT_RECORDED = "no batch was recorded for this update"
NOT_READ = "the stored batch record could not be read"
INVALID = "invalid batch record"
OUTSIDE_TRAINING = "batches from outside training share this record"
NO_HASH = "no batch hash: at least one batch was noted without sample ids"
NO_REFERENCES = "no sample references were recorded"
OLDER_REPORT = "the report predates batch identity"

MAX_ENTRIES, MAX_IDS, MAX_CHARS = 16, 128, 128
"""The bounds `data.batch_reference` and a record's `microbatches` keep (`data.py`, which needs torch to import), held
here again because a caller's own `batch_ref=` mapping is recorded as it was given."""
IDS_SHOWN = 8
_EXACT = 2**53
_HASH = re.compile(r"[!-~]{1,64}")


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value < _EXACT else None


def _plain(value: Any) -> int | str | None:
    """A whole number or a text as the block holds it, None for anything else. A number a double cannot tell from its
    neighbour is given as text, since the page and other JSON readers would round it."""
    if type(value) is str:
        return value[:MAX_CHARS]
    if type(value) is not int:
        return None
    if abs(value) < _EXACT:
        return value
    return str(value) if value.bit_length() <= 400 else None


def _reference(ref: Mapping[str, Any]) -> dict[str, Any]:
    """One microbatch's reference with only the keys `data.batch_reference` gives, or nothing when it names no sample
    and no place in the data."""
    out: dict[str, Any] = {}
    for key in ("indices", "ids"):
        values = ref.get(key)
        if not isinstance(values, (list, tuple)) or not values:
            continue
        kept = [_plain(value) for value in values[:MAX_IDS]]
        if None in kept:
            continue
        out[key] = kept
        total = max(_count(ref.get(f"{key}_truncated")) or 0, len(values))
        if total > len(kept):
            out[f"{key}_truncated"] = total
    for key in ("batch_index", "shard", "offset"):
        value = _plain(ref.get(key))
        if value is not None and (key == "shard" or type(ref[key]) is int):
            out[key] = value
    if not out:
        return out
    dataset = ref.get("dataset")
    if isinstance(dataset, Mapping):
        named = {key: dataset[key][:MAX_CHARS] for key in ("revision", "name", "config", "split")
                 if type(dataset.get(key)) is str}
        if named:
            out["dataset"] = named
    if type(ref.get("dataset_revision")) is str:
        out["dataset_revision"] = ref["dataset_revision"][:MAX_CHARS]
    return out


def batch_identity(record: Mapping[str, Any]) -> dict[str, Any]:
    """The `batch` block of one training record. `hash`, `microbatches`, `noted` and `with_references` are None where the
    record does not say, and `incomplete` holds each reason something is missing.

    A record's hash and references cover every batch noted since the record before, an evaluation's too. The record
    says how many were noted in training when that is not all of them (`data.train_batches`), and then neither the
    hash nor a reference is attached, since none can be told to be this update's. A record written before that key
    is compared by its counts, which cannot show an evaluation's batches that number as many as the count the job
    stated."""
    block: dict[str, Any] = {
        "rank": _count(record.get("rank")) or 0, "attempt": _ev_records._whole_attempt(record.get("attempt")) or 0,
        "step": int(record["step"]), "hash": None, "microbatches": _count(record.get("microbatches")), "noted": None,
        "with_references": None, "references": [], "incomplete": []}
    why = block["incomplete"]
    data, mark = record.get("data"), record.get(COLUMNS_NOT_READ)
    if isinstance(mark, ColumnsNotRead) and "data_json" in mark:
        why.append(NOT_READ)
        return block
    if data is None:
        why.append(NOT_RECORDED)
        return block
    batches = _count(data.get("batches")) if isinstance(data, Mapping) else None
    if batches is None:
        why.append(INVALID)
        return block
    if batches == 0:
        block.update(noted=0, with_references=0)
        why.append(NOT_RECORDED)
        return block
    trained = _count(data.get("train_batches", record.get("microbatches_noted", record.get("microbatches", 0))))
    if trained is None:
        why.append(INVALID)
        return block
    block["noted"] = trained
    if trained != batches:
        why.append(OUTSIDE_TRAINING)
    else:
        why += _attach(block, data, batches)
    stated = block["microbatches"]
    if stated is not None and stated != trained:
        why.append(f"the update states {stated} microbatches and {trained} batches were noted")
    return block


def _attach(block: dict[str, Any], data: Mapping[str, Any], batches: int) -> list[str]:
    """Puts the hash and the references of a record whose batches are all training's on `block`, and gives the reasons."""
    held, entries = data.get("batch_hash"), data.get("microbatches")
    if type(held) is str and _HASH.fullmatch(held):
        block["hash"] = held
    invalid = held is not None and block["hash"] is None
    if not isinstance(entries, (list, tuple)):
        invalid, entries = invalid or entries is not None, ()
    for entry in entries[:MAX_ENTRIES]:
        mb = _count(entry.get("mb")) if isinstance(entry, Mapping) else None
        if mb is None or not isinstance(entry.get("ref") or {}, Mapping):
            invalid = True
            continue
        reference = _reference(entry.get("ref") or {})
        if reference:
            block["references"].append({"mb": mb, **reference})
    found = block["with_references"] = len(block["references"])
    why = [INVALID] if invalid else []
    if held is None:
        why.append(NO_HASH)
    if "microbatches_truncated" in data or len(entries) > MAX_ENTRIES:
        why.append(f"microbatch entries were kept for only {min(len(entries), MAX_ENTRIES)} of {batches} microbatches")
    elif not found:
        why.append(NO_REFERENCES)
    elif found < batches:
        why.append(f"{found} of {batches} microbatches have references")
    return why


def batch_of(incident: Mapping[str, Any]) -> dict[str, Any] | None:
    """The incident's block, None for a kind that has none. One of the four kinds without the key comes from a report
    made before it, which is the block's one reason then."""
    if incident.get("kind") not in KINDS:
        return None
    block = incident.get("batch")
    return dict(block) if isinstance(block, Mapping) else {"incomplete": [OLDER_REPORT]}


def without_references(incident: Mapping[str, Any]) -> dict[str, Any]:
    """The incident with its block's sample references left out: what a trigger sends to a command or a webhook."""
    block = incident.get("batch")
    if incident.get("kind") not in KINDS or not isinstance(block, Mapping):
        return dict(incident)
    return {**incident, "batch": {key: value for key, value in block.items() if key != "references"}}


def _said(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _samples(reference: Mapping[str, Any]) -> str:
    for key in ("indices", "ids"):
        values = reference.get(key)
        if isinstance(values, list) and values:
            total = max(_count(reference.get(f"{key}_truncated")) or 0, len(values))
            more = f" and {total - IDS_SHOWN} more" if total > IDS_SHOWN else ""
            return ", ".join(map(_said, values[:IDS_SHOWN])) + more
    return ", ".join(f"{key} {_said(reference[key])}" for key in ("batch_index", "shard", "offset") if key in reference)


def batch_lines(incident: Mapping[str, Any]) -> list[str]:
    """The lines a summary gives the block, under the incident's own."""
    block = batch_of(incident)
    if block is None:
        return []
    where = (f" (rank {block['rank']}, attempt {block.get('attempt')}, step {block.get('step')})" if "rank" in block else "")
    count = block.get("microbatches")
    text = f"  Batch drawn for this update{where}: {block.get('hash') or 'not identified'}"
    if isinstance(count, int):
        text += f", {count} microbatch{'es' if count != 1 else ''}"
    why = block.get("incomplete")
    if isinstance(why, list) and why:
        text += f". Incomplete: {'; '.join(map(str, why))}"
    lines = [text + "."]
    held = block.get("references")
    references = [r for r in held if isinstance(r, Mapping)] if isinstance(held, list) else []
    if references:
        lines.append("  Samples recorded for it: "
                     + "; ".join(f"microbatch {r.get('mb')}: {_samples(r)}" for r in references))
    return [_ev_common.one_line(line) for line in lines]
