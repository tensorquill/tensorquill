"""What every part of the evidence shares: the detectors' default thresholds and their notes, the readers of a
record's fields as the wire carries them (`_wire_float`, `_carried`, `layer_entries`, `_router_counts` and
the like), the robust score beside a ratio (`robust_score`), the values logged around a step (`scalar_context`),
rank numbers in words (`_rank_ranges`) and the few names several views use (`ALL_RANKS`, `NO_PEER_WORDS`,
`UNREAD_SPREAD_STEPS_KEPT`).

Split from `evidence.py` on Dec 6, 2026, its code moved unchanged; `evidence.py` imports every name here again, so
`tensorquill.evidence.<name>` still finds it. It imports none of the other evidence modules. It must not import
`evidence`, nor a module after it in the order `evidence.py`'s docstring gives.
"""

from __future__ import annotations

import bisect
import math
import re
from array import array
from typing import Any, Container, Iterable, Mapping

from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead, _encodable
from .identity import is_scalar_record
from .jsontext import DEPTH_LIMIT
from . import evidence_system as _ev_system


OVERLOAD_THRESHOLD = 0.35
DRIFT_TOLERANCE = 1e-6
STARVE_WINDOW = 50
STARVE_RATIO = 0.1
STARVE_MIN_EXPECTED = 100
DIVERSITY_DROP = 0.6
OVERLOAD_JUMP = 0.25
OVERLOAD_MIN_HISTORY = 10
OVERLOAD_WINDOW = 50
SPIKE_FACTOR = 5.0
SPIKE_WINDOW = 50
SPIKE_MIN_HISTORY = 10
SPIKE_SUSTAIN = 3
UPDATE_ALPHA = 0.05
UPDATE_WINDOW = 100
ACT_SPIKE_FACTOR = 5.0
ACT_WINDOW = 50
ACT_MIN_HISTORY = 10
ACT_DRIFT_FACTOR = 3.0
ACT_RECENT = 10
ACT_DEAD_RISE = 0.25
ACT_DRIFT_NEEDS = 2 * ACT_WINDOW + ACT_RECENT
ATTN_MIN_HISTORY = 2
ATTN_WINDOW = 5
ATTN_SUSTAIN = 2
ATTN_COLLAPSE_RATIO = 0.5
ATTN_UNIFORM = 0.98
ATTN_UNIFORM_RISE = 0.2
ATTN_LOGIT_FACTOR = 2.0
ATTN_KINDS = ("attention_collapse", "attention_uniform", "attention_logit_growth")
ATTN_MODULES = 20
STALL_STEPS = 3
STALL_ONSETS = 20
ENTROPY_COLLAPSE_RATIO = 0.5
ENTROPY_WINDOW = 50
ENTROPY_MIN_HISTORY = 10
ENTROPY_SUSTAIN = 3
ENTROPY_ROUTERS = 20
ENTROPY_GAP = 10
ENTROPY_STEPS_SHOWN = 5
SCALE_SKIP_RUN = 10
SCALE_FLOOR = 1.0


def _is_non_finite(value: Any) -> bool:
    """A recorded NaN or infinity (a float, or the sink's string). An integer too large for a float
    is not one: it is finite, and unreadable where a float is wanted, as the Rust detectors read it
    (`detect/extra_json.rs`), so it raises nothing and is no `non_finite` value (wave AO, BUG-25)."""
    if isinstance(value, str):
        return value in ("nan", "inf", "-inf")
    if isinstance(value, float):
        return not math.isfinite(value)
    return False


_INT64 = (-(2**63), 2**63 - 1)
_WIRE_NON_FINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
_UNCARRIED = object()


def layer_entries(record: Mapping[str, Any]) -> list[tuple[Any, Mapping[str, Any]]]:
    """The layers a record holds, `(name, stats)` in stored order: the entries of its `layers`
    that are objects (WAVE_AL_CONTRACT.md section 1.5). An entry that is not an object (`5`, a
    null struct in protocol 5's column) and a `layers` value that is not an object (`[1, 2]`,
    `null`) are absent to every detector, as Rust reads them, and are never raised on."""
    layers = record.get("layers")
    if not isinstance(layers, Mapping):
        return []
    return [(name, stats) for name, stats in layers.items() if isinstance(stats, Mapping)]


def _recorded_diversity(stats: Any) -> float | None:
    """A router's recorded `diversity` when it is a finite number, else None, so the rule takes it
    from the counts (WAVE_AL_CONTRACT.md section 1.5): as Rust's `Number` reads it, a bool, a
    string (the sink's `"nan"` among them), `null`, a list, an object and a value that is not
    finite are absent, and so is the whole entry when it is not an object."""
    value = stats.get("diversity") if isinstance(stats, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _routing_source(source: Any) -> dict[str, str]:
    """Only recorded assignment forms and compatible observation points can describe counts."""
    if isinstance(source, Mapping):
        form, point = source.get("form"), source.get("point")
        if form in ("counts", "indices", "map", "scores"):
            if "point" not in source:
                return {"form": form}
            if point in ("requested", "dispatched", "unknown") and not (form == "scores" and point == "dispatched"):
                return {"form": form, "point": point}
    return {}


def _router_counts(value: Any) -> list[int] | None:
    """A router's counts as the `moe_counts` column carries them, a list of signed 64-bit integers
    (a bool is not one), else None: that router is then absent from the record, as Rust sees it."""
    if not isinstance(value, list):
        return None
    low, high = _INT64
    if all(isinstance(c, int) and not isinstance(c, bool) and low <= c <= high for c in value):
        return value
    return None


def _router_total(value: Any) -> int | None:
    """The sum of a router's counts when the column carries them (`_router_counts`), else None, in one
    pass over the counts (lane AF-W: the read rule reads a read router's counts once)."""
    if not isinstance(value, list):
        return None
    low, high = _INT64
    total = 0
    for c in value:
        if not isinstance(c, int) or isinstance(c, bool) or not low <= c <= high:
            return None
        total += c
    return total


def _wire_float(value: Any) -> Any:
    """One value as a `float64` column carries it (`flight.py`'s `_float`): a number, None for a
    null, a non-finite float for the sink's "nan", "inf" and "-inf"; `_UNCARRIED` for anything else,
    a bool, other text and an integer too large for a float among them."""
    if value is None:
        return None
    if isinstance(value, bool):
        return _UNCARRIED
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except OverflowError:
            return _UNCARRIED
    if isinstance(value, str) and value in _WIRE_NON_FINITE:
        return _WIRE_NON_FINITE[value]
    return _UNCARRIED


def _carried(value: Any) -> bool:
    """Whether a `float64` column carries `value` (`_wire_float`): a number, or the sink's "nan",
    "inf" or "-inf". A null is no value, and so is anything the column cannot carry (a bool, other
    text), which Rust never sees (its column is null): such a field is absent to every rule."""
    found = _wire_float(value)
    return found is not None and found is not _UNCARRIED


def _gradient_key(records: Iterable[Mapping[str, Any]]) -> str:
    """The run's total gradient norm series: the pre-clipping `clip_grad_norm` once any record holds
    one the column carries (`_carried`), else `grad_norm`, as Rust switches (`Gradients::row`,
    `measure.rs`). A record with `clip_grad_norm` that holds no value does not say the run clips: an
    explicit null switched the whole run off `grad_norm` here and not in Rust (BUG-09)."""
    return "clip_grad_norm" if any(_carried(r.get("clip_grad_norm")) for r in records) else "grad_norm"


def _spread_values(value: Any) -> list[float] | None:
    """One parameter's gathered spread as the `replica_spread` column carries it (WAVE_AJ_CONTRACT.md,
    section 1), a list of floats, a null read as NaN as Rust reads it; else None, and the entry is
    absent. A value that is not finite stays one (`non_finite`); a value that is not a number leaves
    the entry out. `[]` is held and says nothing: it is judged as no drift and covers no parameter."""
    if not isinstance(value, list):
        return None
    values = [_wire_float(v) for v in value]
    if any(v is _UNCARRIED for v in values):
        return None
    return [math.nan if v is None else v for v in values]


def _held_spread_table(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """A record's `replica_spread` when the column holds it: a map with at least one held entry, or
    an empty map. A map whose every entry is refused reads as no `replica_spread` (WAVE_AJ_CONTRACT.md,
    section 2: the column is null, and Rust reads no spread)."""
    table = _spread_table(record)
    if table is None or (table and all(_spread_values(v) is None for v in table.values())):
        return None
    return table


def one_line(text: str) -> str:
    """`text` as one line of a terminal: a character that is not printable (a control character, a line break, a mark
    that turns the reading direction) is given as its escape. Names in a line come from the job, and a layer's or a
    parameter's may hold any character. Replace lone surrogates before a terminal can emit their raw bytes."""
    if text.isprintable():
        return text
    text = re.sub(r"[\ud800-\udfff]", "\ufffd", text)
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text)


_PLAIN = (int, float, bool)
_TOO_DEEP = "<too deep>"


def _sanitized_copy(value: Any, own: tuple[str, ...] = ()) -> tuple[Any, dict[int, Any]]:
    """A copy of `value` (an evidence document or a part of one) in which every string, a key of an object too, is as
    the text cleaner of the readers (`manifest._safe_text`, the MCP server's `_safe`) leaves it, and the original of
    each list, tuple and object of the copy by the copy's `id`. The printed lines are made from the copy and then
    given to `one_line`, so a string of the run passes the cleaner before the one-line formatting: a name that holds a
    private path or a credential is printed as the sanitizer's mark, a sentence is kept up to its first private path,
    a path of `own` (the paths the command was called with) is kept where it stands whole, and a string the cleaner
    keeps is printed as before. The same string is the same text wherever it stands, so a name still finds its sample
    or its entry. Two different strings that the cleaner turns into the same text stay apart: the second is given
    ` #2` after it, the third ` #3`, in the order they are met, so two routers or two frames whose names are both
    private are not told as one. A list or object held twice in `value` is one copy. Below `jsontext.DEPTH_LIMIT`
    levels, the depth the package's JSON reader reads, and where a list or object holds itself, the copy holds
    `_TOO_DEEP` in its place, so a hand-made document of any depth, or one that holds itself, does not raise here.
    `value` is not changed."""
    from . import manifest

    texts: dict[str, str] = {}
    made: dict[str, int] = {}
    copies: dict[int, Any] = {}
    active: set[int] = set()
    originals: dict[int, Any] = {}

    def text(raw: str) -> str:
        clean = texts.get(raw)
        if clean is None:
            clean = manifest._safe_text(raw, own)
            if clean != raw:
                number = made[clean] = made.get(clean, 0) + 1
                clean = clean if number == 1 else f"{clean} #{number}"
            texts[raw] = clean
        return clean

    def walk(raw: Any, depth: int) -> Any:
        if type(raw) in _PLAIN or raw is None:
            return raw
        if isinstance(raw, str):
            return text(raw)
        if not isinstance(raw, (list, tuple, dict)) and not isinstance(raw, Mapping):
            return raw
        done = copies.get(id(raw))
        if done is not None:
            return done
        if depth > DEPTH_LIMIT or id(raw) in active:
            return _TOO_DEEP
        active.add(id(raw))
        out: Any
        if isinstance(raw, list):
            out = [walk(item, depth + 1) for item in raw]
        elif isinstance(raw, tuple):
            out = tuple(walk(item, depth + 1) for item in raw)
        else:
            out = {text(key) if isinstance(key, str) else key: walk(item, depth + 1) for key, item in raw.items()}
        active.discard(id(raw))
        copies[id(raw)] = out
        originals[id(out)] = raw
        return out

    return walk(value, 1), originals


_BATCH_KINDS = ("non_finite", "grad_spike", "activation_spike", "update_spike")
# The kinds whose incident names its own attempt. A judge's report adds an attempt to other rank incidents: the one the
# change an incident lists at its step names, else the one that holds its step; an incident without a whole step and one
# placed by its step before the first step judged get none (`judge._with_attempts`).
_ATTEMPT_KINDS = ("batch_plan_mismatch", "frozen_weights_changed", "packed_first_token_supervised", "packed_padding_supervised",
                  "packed_position_mismatch", "repeated_steps", "reply_terminator_masked")
_BATCH_UNAVAILABLE = "Batch attribution unavailable in this report."


def _batch_coverage(total, trained, digest, refs, reasons):
    """The reasons implied by the visible counts and identity must agree on write and read."""
    if total is None:
        reasons.add("microbatches_unknown")
    if trained is not None and total is not None and trained != total:
        reasons.add("count_mismatch")
    if digest is None:
        reasons.add("hash_unavailable")
    if not refs:
        reasons.add("references_unavailable")
    elif len(refs) < (total if total is not None else trained):
        reasons.add("references_partial")
    order = ("unreadable_evidence", "invalid_evidence", "microbatches_unknown", "no_batch_notes",
             "phase_unknown", "non_training_notes", "count_mismatch", "hash_unavailable",
             "references_unavailable", "references_partial", "references_limited")
    return [reason for reason in order if reason in reasons]


def _without_batch_references(batch):
    reasons = [r for r in batch["incomplete"] if r not in ("references_partial", "references_limited")]
    return {**batch, "references": [], "incomplete": [*reasons, "references_unavailable", "references_limited"]}


def _saved_batch(batch, rank, step):
    """A saved projection must name its own incident and be safe to display in full."""
    if not isinstance(batch, dict) or set(batch) != {
        "rank", "attempt", "step", "step_skipped", "microbatches", "train_batches", "batch_hash", "references", "incomplete"
    }:
        return None
    if (type(rank) is not int or type(step) is not int or batch["rank"] != rank or batch["step"] != step
            or any(type(batch[k]) is not int or batch[k] < 0 for k in ("rank", "attempt", "step"))):
        return None
    for count in (batch["microbatches"], batch["train_batches"]):
        if count is not None and (type(count) is not int or count < 0):
            return None
    digest, refs, reasons = batch["batch_hash"], batch["references"], batch["incomplete"]
    if (type(batch["step_skipped"]) not in (bool, type(None))
            or digest is not None and not _batch_digest(digest)
            or not isinstance(reasons, list) or not all(isinstance(reason, str) for reason in reasons)
            or not isinstance(refs, list) or len(refs) > 16):
        return None
    total, trained = batch["microbatches"], batch["train_batches"]
    withheld = {"unreadable_evidence", "no_batch_notes", "phase_unknown", "non_training_notes"}
    if (digest or refs) and (not trained or (total is not None and trained > total) or withheld.intersection(reasons)):
        return None
    flags = set(reasons).intersection(withheld | {"invalid_evidence", "references_limited"})
    if refs and _batch_references({"microbatches": refs}, trained, flags) != refs:
        return None
    if _batch_coverage(total, trained, digest, refs, flags) != reasons:
        return None
    return batch


def _without_added_attempt(incident):
    """A stored report's incident as the evidence gives it: without the `attempt` a judge's report adds."""
    if isinstance(incident, dict) and "attempt" in incident and incident.get("kind") not in _ATTEMPT_KINDS:
        return {k: v for k, v in incident.items() if k != "attempt"}
    return incident


def _with_judged_attempts(evidence, found_by):
    """`evidence` (one rank's, or the all-ranks view) with each rank incident that has no `attempt` and whose kind
    names none (`_ATTEMPT_KINDS` do) given the attempt its judge wrote on it in the rank's stored report: `found_by` is
    `{rank: read_server_report's found_by}`, and the n-th such incident of a kind at a step of a rank takes the n-th
    that the rank's report wrote there. What `_without_added_attempt` took out, put back for what a reader of a
    server's store makes of an incident (its guidance, the report's line of it), so that it says what the guidance
    the judge made after `judge._with_attempts` says. A copy: the evidence a reader writes or answers from never
    holds it. With no `found_by` (records that no judge read) `evidence` is given as it is."""
    if not found_by:
        return evidence
    taken: dict[Any, int] = {}

    def dated(incident, rank):
        if not isinstance(incident, dict) or "attempt" in incident or incident.get("kind") in _ATTEMPT_KINDS:
            return incident
        key = (rank, incident.get("kind"), incident.get("step"))
        n = taken[key] = taken.get(key, -1) + 1
        there = [entry[2] for entry in found_by.get(rank) or () if [entry[0], entry[1]] == [key[1], key[2]]]
        return {**incident, "attempt": there[n]} if n < len(there) else incident

    if isinstance(evidence.get("incident_groups"), list):
        return {**evidence, "incident_groups": [
            {**group, "incident": dated(group.get("incident"), group.get("incident_rank"))}
            if isinstance(group, dict) else group for group in evidence["incident_groups"]]}
    if isinstance(evidence.get("incidents"), list):
        return {**evidence, "incidents": [dated(incident, evidence.get("rank")) for incident in evidence["incidents"]]}
    return evidence


def _checked_batch_incident(incident, rank):
    if (incident.get("kind") in _BATCH_KINDS and "batch" in incident
            and _saved_batch(incident["batch"], rank, incident.get("step")) is None):
        return {k: v for k, v in incident.items() if k != "batch"}
    return incident


def _batch_digest(value):
    return isinstance(value, str) and re.fullmatch(r"(?:v[23]:)?[0-9a-fA-F]{16}", value) is not None


def _member_batches(incident, group, rank):
    """Use the evidence's rank for one report and each member's rank for a group."""
    step = incident.get("step")
    if group is None:
        batch = _saved_batch(incident.get("batch"), rank, step)
        return {rank: batch} if batch is not None else {}
    if group.get("step") != step:
        return {}
    ranks = {number for number in group["ranks"] if type(number) is int}
    batches = {}

    def consider(number, entry):
        if type(number) is not int or number not in ranks:
            return
        batch = _saved_batch(entry, number, step)
        # The representative normally appears twice. Disagreement has no winner.
        batches[number] = batch if number not in batches or batches[number] == batch else None

    if "batch" in incident:
        consider(group.get("incident_rank"), incident["batch"])
    members = group.get("batches_by_rank")
    if isinstance(members, list):
        for entry in members:
            if isinstance(entry, dict):
                consider(entry.get("rank"), entry)
    return batches


def _sample_reference(ref: Any, reasons: set[str]) -> dict[str, Any] | None:
    """Only the approved sample locator fields of a recorded ref. Custom refs are arbitrary JSON."""
    if not isinstance(ref, dict) or ("ids" in ref and "indices" in ref):
        reasons.add("invalid_evidence")
        return None
    if any(key + "_truncated" in ref and key not in ref for key in ("indices", "ids")):
        reasons.add("invalid_evidence")
        return None
    if "ids" not in ref and "indices" not in ref:
        return None

    def valid(value, *, number=True, text=True):
        if type(value) is int:
            return number and -(2**63) <= value < 2**64
        if not text or type(value) is not str or not 0 < len(value) <= 128 or re.search(r"[\ud800-\udfff]", value):
            return False
        if len(value) == 128:
            reasons.add("references_limited")
        return True

    key = "ids" if "ids" in ref else "indices"
    values = ref[key]
    if not isinstance(values, list) or not values or not all(valid(v, text=key == "ids") for v in values[:128]):
        reasons.add("invalid_evidence")
        return None
    out = {key: values[:128]}
    limit = key + "_truncated"
    if limit in ref:
        size = ref[limit]
        if type(size) is not int or not len(values) < size < 2**63:
            reasons.add("invalid_evidence")
            return None
        out[limit] = size
    elif len(values) > 128:
        out[limit] = len(values)
    if limit in out:
        reasons.add("references_limited")
    for name in ("batch_index", "offset", "shard", "dataset_revision"):
        if name in ref:
            if valid(ref[name], text=name in ("shard", "dataset_revision"), number=name != "dataset_revision"):
                out[name] = ref[name]
            else:
                reasons.add("invalid_evidence")
    return out


def _batch_references(data: Mapping[str, Any], trained: int, reasons: set[str]) -> list[dict[str, Any]]:
    entries = data.get("microbatches", [])
    if not isinstance(entries, list) or len(entries) > 16:
        reasons.add("invalid_evidence")
        return []
    if "microbatches_truncated" in data:
        total = data["microbatches_truncated"]
        if type(total) is not int or total != trained or total <= 16 or len(entries) != 16:
            reasons.add("invalid_evidence")
        else:
            reasons.add("references_limited")
    refs = {}
    for entry in entries:
        mb = entry.get("mb") if isinstance(entry, dict) else None
        if type(mb) is not int or not 0 <= mb < trained:
            reasons.add("invalid_evidence")
            continue
        if mb in refs:
            reasons.add("invalid_evidence")
            refs[mb] = None
        else:
            refs[mb] = _sample_reference(entry["ref"], reasons) if "ref" in entry else None
    return [{"mb": mb, "ref": ref} for mb, ref in sorted(refs.items()) if ref is not None]


def _batch_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """Direct detector calls may include scalar observations. They never identify an update."""
    return {} if is_scalar_record(record) else {"batch": _incident_batch(record)}


def _incident_batch(record: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the facts of the affected record alone. A hash spans *all* data notes,
    so even equal counts on an older record cannot exclude an evaluation."""
    unread = record.get(COLUMNS_NOT_READ)
    columns = unread if isinstance(unread, ColumnsNotRead) else {}
    data = {} if "data_json" in columns else _object(record, "data")
    extra = {} if "extra_json" in columns else record
    reasons = set()
    if "data_json" in columns or "extra_json" in columns:
        reasons.add("unreadable_evidence")

    def count(source, key):
        if key in source:
            value = source[key]
            if type(value) is int and 0 <= value < 2**63:
                return value
            reasons.add("invalid_evidence")
        return None

    total = count(extra, "microbatches")
    noted = count(extra, "microbatches_noted")
    batches = count(data, "batches")
    trained = count(data, "train_batches")
    if "train_batches" not in data:
        trained = noted if noted else 0 if batches == 0 else None
    # A planned update with an unknown count can explicitly retain zero training notes.
    groups = _object(extra, "batch_units").get("groups")
    unknown = "microbatches" not in extra and isinstance(groups, list) and not groups
    if ("data" in record and "data_json" not in columns and batches is None
            or noted is not None and (trained != noted or noted == 0 and not unknown)
            or trained is not None and "data_json" not in columns and (batches is None or trained > batches)):
        reasons.add("invalid_evidence")
        trained = None
    if batches == 0 or "data" not in record and "data_json" not in columns:
        reasons.add("no_batch_notes")
    phase = record.get("phase", "train")
    if type(phase) is not str:
        reasons.add("invalid_evidence")
    if (type(phase) is str and phase != "train") or (trained is not None and batches is not None and trained < batches):
        reasons.add("non_training_notes")
    elif batches and trained is None and not reasons.intersection({"invalid_evidence", "unreadable_evidence"}):
        reasons.add("phase_unknown")
    digest, refs = None, []
    if (trained and trained == batches and (total is None or trained <= total)
            and not reasons.intersection({"invalid_evidence", "unreadable_evidence", "non_training_notes"})):
        value = data.get("batch_hash")
        if _batch_digest(value):
            digest = value
        elif value is not None:
            reasons.add("invalid_evidence")
        refs = _batch_references(data, trained, reasons)
    skip = record.get("step_skipped")
    return {"rank": record.get("rank", 0), "attempt": record.get("attempt", 0), "step": record["step"],
            "step_skipped": skip if type(skip) is bool else None, "microbatches": total,
            "train_batches": trained, "batch_hash": digest, "references": refs,
            "incomplete": _batch_coverage(total, trained, digest, refs, reasons)}


def _object(record: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    """`record[field]` when it is an object, else an empty one. A field outside the identity fields
    that is not what its column holds is absent to the rules that read it, and never raised on
    (WAVE_AF_CONTRACT.md section 1; BUG-12): Rust's column is null for it."""
    value = record.get(field)
    return value if isinstance(value, Mapping) else {}


def _unchanged_names(record: Mapping[str, Any]) -> list[str] | None:
    """A record's `weights_unchanged` as its column holds it, a list of names, or None: a value that
    is not a list of strings (`true`, `[1]`) is no weight check, as Rust reads it (BUG-12)."""
    names = record.get("weights_unchanged")
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names
    return None


def _weight_check(record: Mapping[str, Any]) -> bool:
    """Whether a record is a weight check as both engines count one: `weight_norms` with at least
    one norm the column carries (a null counts, as Rust counts the entry)."""
    norms = record.get("weight_norms")
    return isinstance(norms, Mapping) and any(_wire_float(v) is not _UNCARRIED for v in norms.values())


def _held_update_sizes(record: Mapping[str, Any]) -> bool:
    """Whether a record carries `update_rms` as both engines count it: a map with at least one entry
    its column holds (`_wire_float`; a null counts, as Rust's map column keeps the entry). A map whose
    every entry is refused (a text that is not the sink's spelling, a bool, an integer too large for
    a float) is an absent key (WAVE_AJ_CONTRACT.md section 2; AQ5-D1): the column is null in Rust."""
    sizes = record.get("update_rms")
    return isinstance(sizes, Mapping) and any(_wire_float(v) is not _UNCARRIED for v in sizes.values())


SCORE_MIN_HISTORY = 10
SCORE_SCALE = 1.4826
_SCORE_WORDS = {
    "short_history": f"no score: fewer than {SCORE_MIN_HISTORY} earlier values",
    "no_dispersion": "no score: the earlier values had zero median absolute deviation",
}


def robust_score(value: float, window: Iterable[Any]) -> dict[str, Any]:
    """`{"score": number}`, or `{"score": None, "score_note": why}`: `(value - median) / (1.4826 *
    MAD)` over the finite values of `window`, which never holds `value` itself. With fewer than
    SCORE_MIN_HISTORY finite values the note is `short_history`; with a MAD of 0 (more than half the
    window one value) nothing is divided and the note is `no_dispersion`."""
    earlier = [v for v in (_ev_system._number(x) for x in window) if v is not None]
    if len(earlier) < SCORE_MIN_HISTORY:
        return {"score": None, "score_note": "short_history"}
    centre = _ev_system._median(earlier)
    spread = _ev_system._median([abs(v - centre) for v in earlier])
    if spread == 0:
        return {"score": None, "score_note": "no_dispersion"}
    return {"score": (value - centre) / (SCORE_SCALE * spread)}


def score_words(entry: Mapping[str, Any]) -> str | None:
    """What a reader shows for an entry's score: "score 31.2", or why there is none. None only
    when the entry has no `score` key at all (evidence written before it): a null score is
    never shown as 0, and its words are never left out."""
    if not isinstance(entry, Mapping) or "score" not in entry:
        return None
    score = _ev_system._number(entry.get("score"))
    if score is not None:
        return f"score {score:.1f}"
    return _SCORE_WORDS.get(entry.get("score_note"), "no score")  # type: ignore[arg-type]


def _with_score(entry: Mapping[str, Any]) -> str:
    """" (score 31.2)" after a printed ratio, or "" for an entry without the key."""
    words = score_words(entry)
    return f" ({words})" if words else ""


def scalar_context(records: list[dict[str, Any]], step: int) -> dict[str, dict[str, Any]]:
    """Values logged with `session.log` at `step`, each with the median of its finite
    values over the previous `SPIKE_WINDOW` records, so an incident shows what the loss did.
    A bool logged as a scalar is left out (DET-16): it is not a measurement, and the row sent
    to the Rust detectors, whose scalars are numbers, cannot carry it either. So is every other
    entry the `scalars` column cannot hold (`_wire_float`: a text other than the sink's "nan",
    "inf" and "-inf", an integer too large for a float, a list, an object) and a name Arrow cannot
    encode, and its siblings are kept, as Rust reads them (AQ5-D7, the author, Nov 26, 2026;
    `WAVE_AJ_CONTRACT.md` section 3). Before, such an entry was shown with its raw value. A null is
    no value, as in the median before it, and is left out too, as Rust's context skips the column's
    null (seed 3569, filed under AQ5-D7; before, it was shown as a value of None)."""
    return _ScalarContext().feed(records).context(step)


class _ScalarContext:
    """`scalar_context`'s state, fed the records that count in step order: each record's step, and
    the entries of its `scalars` (the values logged with `session.log`) that a context can name (a
    name Arrow can encode, a value the column carries: `scalar_context`'s own test), copied, so that
    an incident dated at any step, as some rules date one at the first step of what they found, gets
    the context `scalar_context` gives it. The record and its map are not kept.

    Kept per record: its step and two numbers (where its entries start, and the names it logged, each
    set of names once), 24 bytes; per entry: the value as a float, NaN when it is not a finite number
    (8 bytes), and one byte saying whether the value logged was that float, an integer (an exact one,
    up to 2**53) or another value (then kept itself, beside). With 50 scalars a step that is about
    0.5 kB a step (measured, Nov 30, 2026: see `RankJudge`)."""

    __slots__ = ("steps", "ordered", "layouts", "layout_of", "row_layout", "row_start", "numbers",
                 "kinds", "extras")

    def __init__(self) -> None:
        self.steps: Any = array("q")
        self.ordered = True
        self.layouts: list[tuple[tuple[str, ...], dict[str, int]]] = []
        self.layout_of: dict[tuple[str, ...], int] = {}
        self.row_layout = array("q")
        self.row_start = array("q")
        self.numbers = array("d")
        self.kinds = bytearray()
        self.extras: dict[int, Any] = {}

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_ScalarContext":
        steps, numbers, kinds = self.steps, self.numbers, self.kinds
        for record in records:
            step = record.get("step")
            if self.ordered and (type(step) is not int or (steps and step < steps[-1])):
                self.ordered = False
            if type(step) is not int and isinstance(steps, array):
                steps = self.steps = list(steps)
            steps.append(step)
            scalars = record.get("scalars")
            names: list[str] = []
            if isinstance(scalars, Mapping) and scalars:
                start = len(numbers)
                for name, value in scalars.items():
                    if value is None or _wire_float(value) is _UNCARRIED or not _encodable(name):
                        continue
                    names.append(name)
                    if type(value) is float and math.isfinite(value):
                        numbers.append(value)
                        kinds.append(0)
                    elif type(value) is int and -(2**53) <= value <= 2**53:
                        numbers.append(float(value))
                        kinds.append(1)
                    else:
                        finite = _ev_system._number(value)
                        numbers.append(math.nan if finite is None else finite)
                        kinds.append(2)
                        self.extras[len(numbers) - 1] = value
            if names:
                key = tuple(names)
                layout = self.layout_of.get(key)
                if layout is None:
                    layout = self.layout_of[key] = len(self.layouts)
                    self.layouts.append((key, {name: place for place, name in enumerate(key)}))
                self.row_layout.append(layout)
                self.row_start.append(start)
            else:
                self.row_layout.append(-1)
                self.row_start.append(0)
        return self

    def _index(self, step: Any) -> int | None:
        """The place of the first record at `step`, as `scalar_context` finds it."""
        steps = self.steps
        if self.ordered and type(step) is int:
            at = bisect.bisect_left(steps, step)
            return at if at < len(steps) and steps[at] == step else None
        return next((i for i, kept in enumerate(steps) if kept == step), None)

    def _value(self, place: int) -> Any:
        kind = self.kinds[place]
        if kind == 0:
            return self.numbers[place]
        return int(self.numbers[place]) if kind == 1 else self.extras[place]

    def context(self, step: Any) -> dict[str, dict[str, Any]]:
        index = self._index(step)
        if index is None or self.row_layout[index] < 0:
            return {}
        names, _ = self.layouts[self.row_layout[index]]
        start, numbers = self.row_start[index], self.numbers
        earlier = range(max(0, index - SPIKE_WINDOW), index)
        context = {}
        for offset, name in enumerate(names):
            before = []
            for row in earlier:
                layout = self.row_layout[row]
                if layout < 0:
                    continue
                place = self.layouts[layout][1].get(name)
                if place is not None:
                    number = numbers[self.row_start[row] + place]
                    if number == number:
                        before.append(number)
            context[name] = {"value": self._value(start + offset), "median_before": _ev_system._median(before) if before else None}
        return context


def _lr_list(record: Mapping[str, Any]) -> list[float] | None:
    """A record's `lr` list (one rate a parameter group), or None when it carries none, or one
    that is not a list of finite numbers."""
    lr = record.get("lr")
    if not isinstance(lr, list) or not lr:
        return None
    values = [_ev_system._number(v) for v in lr]
    return None if any(v is None for v in values) else values  # type: ignore[return-value]


ALL_RANKS = "all"
ALL_RANKS_VIEW = "all_ranks"


def _rank_key(look: Mapping[str, Any]) -> tuple[Any, ...]:
    """What a look of one rank says that a reader of the file would want to know changed:
    the rank's state and which report it is looking at, not how far the store has grown
    beside a report that is not current. A report is told by its `revision` (`read_server_report`:
    the SHA-256 of its text) as well as by its attempt, last step, steps and rebuilds, so one whose
    thresholds or incidents changed with none of those is news too (Dec 11, 2026)."""
    report = look.get("report") or {}
    return (look["state"], report.get("attempt"), report.get("last_step"), report.get("steps"), report.get("rebuilds"),
            look.get("revision"), report.get("evaluation_gap"), report.get("scalar_parts"), "gradient_boundary" in report)


def _rank_ranges(ranks: Iterable[int], limit: int | None = None) -> str:
    """Ranks as ranges: `0-63`, `0-3, 5, 7-9`; with `limit`, the first that many ranges and a count. A rank that is
    not a whole number (a status's malformed entry) is shown as it is, after the numbers, once."""
    listed = list(ranks)
    whole = [r for r in listed if isinstance(r, int) and not isinstance(r, bool)]
    others = [r for r in listed if not (isinstance(r, int) and not isinstance(r, bool))]
    spans: list[list[int]] = []
    for number in sorted(set(whole)):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    named = [(str(a) if a == b else f"{a}-{b}", b - a + 1) for a, b in spans]
    named += [(text, 1) for text in dict.fromkeys(str(r) for r in others)]
    shown = named if limit is None else named[:limit]
    text = ", ".join(said for said, _ in shown)
    hidden = sum(count for _, count in named[len(shown):])
    return text + (f", and {hidden} more" if hidden else "")


def _rank_order(rank: Any) -> tuple[int, int, str]:
    """A sort key for a status's rank: the whole numbers in order, then anything else by its text, never compared with
    a number."""
    return (0, rank, "") if isinstance(rank, int) and not isinstance(rank, bool) else (1, 0, repr(rank))


NO_PEER_WORDS = "one rank observed, zero peers compared"

UNREAD_SPREAD_STEPS_KEPT = 20


def _spread_table(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    found = record.get("replica_spread")
    return found if isinstance(found, Mapping) else None


AT_RISK = "at risk"
AT_RISK_UNIT = "rank-hours, one device a rank"
FROM_A_STORES_REPORT = "not available from a store's report"
_TS_NUMBER, _TS_MISSING, _TS_NOT_A_NUMBER = 0, 1, 2


class _Stamps:
    """The `ts` of each record that counts, fed in step order (`RankJudge._feed_rules`), for `compute_at_risk`: the
    record's step, its `ts` as a float, and one byte saying whether the record had a `ts` that is a finite number (a
    bool is not), had none, or had one that is not. 17 bytes a record; no record is kept."""

    __slots__ = ("steps", "stamps", "kinds", "ordered")

    def __init__(self) -> None:
        self.steps: Any = array("q")
        self.stamps: Any = array("d")
        self.kinds = bytearray()
        self.ordered = True

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "_Stamps":
        for record in records:
            step = int(record["step"])
            if self.ordered and self.steps and step < self.steps[-1]:
                self.ordered = False
            self.steps.append(step)
            value = _ev_system._number(record["ts"]) if "ts" in record else None
            self.stamps.append(math.nan if value is None else value)
            self.kinds.append(_TS_MISSING if "ts" not in record else _TS_NUMBER if value is not None else _TS_NOT_A_NUMBER)
        return self

    def place(self, step: int) -> int | None:
        """The place of the first record at `step`, or None."""
        steps = self.steps
        if self.ordered:
            at = bisect.bisect_left(steps, step)
            return at if at < len(steps) and steps[at] == step else None
        return next((i for i, kept in enumerate(steps) if kept == step), None)

    def last(self) -> int | None:
        """The place of the rank's last record: the last fed at its greatest step, or None."""
        if not self.steps:
            return None
        if self.ordered:
            return len(self.steps) - 1
        top = max(self.steps)
        return max(i for i, kept in enumerate(self.steps) if kept == top)

    def why_not(self, place: int) -> str | None:
        """Why the `ts` at `place` cannot start or end a span, or None: none, not a number, or below the `ts` of the
        record fed before it (a clock that went backwards there)."""
        step, kind = self.steps[place], self.kinds[place]
        if kind == _TS_MISSING:
            return f"the record at step {step} has no ts"
        if kind == _TS_NOT_A_NUMBER:
            return f"the record at step {step} has a ts that is not a number"
        if place > 0 and self.kinds[place - 1] == _TS_NUMBER and self.stamps[place] < self.stamps[place - 1]:
            return f"the ts at step {step} is before the ts of the record before it (step {self.steps[place - 1]})"
        return None


def first_of_incidents(incidents: Iterable[Any]) -> Mapping[str, Any] | None:
    """The run's or rank's first incident, as the runs list picks it (`runs_rows._first`): of the incidents that are
    objects, the one with the smallest whole `step` (a step that is not one counts as after every step), the first
    listed on a tie. A `moe_imbalance` is dated by its `step`, the start of a router collapsed since its start, not its
    `reportable_step`. None when there is none. `evidence_summary.first_incident` is another thing: the MoE sample
    the `moe_imbalance` incident reports."""
    stepped = [i for i in incidents if isinstance(i, Mapping)]
    if not stepped:
        return None

    def step(incident: Mapping[str, Any]) -> float:
        value = incident.get("step")
        return value if isinstance(value, int) and not isinstance(value, bool) else math.inf

    return min(stepped, key=step)


def compute_at_risk(incidents: Iterable[Any], stamps: _Stamps,
                    observations: Container[str] = ()) -> dict[str, Any] | None:
    """The evidence's `compute_at_risk` for one rank (Dec 10, 2026): the
    hours from the `ts` of the record at the first incident's step (`first_of_incidents`, over the evidence's final
    incidents but those whose kind is in `observations`) to the `ts` of the rank's last record (the one at its greatest step, not the greatest `ts`, so that a
    clock gone backwards is seen), as one device's hours, labelled `at risk`. Compute since an incident is at risk:
    it counts as wasted only once the run is abandoned or rolled back past it, which nothing in the records says, so
    the word is never used here.

    `observations` are the kinds of the class `observation` but a stalled job and a silent rank
    (`evidence_kinds.no_compute_at_risk_kinds`, given by the caller, since this module imports no later one): an
    observation claims no failure, so no compute is at risk since one, and a rank whose only incidents are such has none (Dec 13, 2026, when `grad_spike` became an observation;
    docs/adr/sdk-evidence/grad-spike-an-observation.md). Until then the first incident of any class started the span.

    None with no incident. `hours` is None, with `reason`, where the first incident has no whole step, no record of the
    rank is at it, either end's `ts` is missing, not a finite number or below the `ts` of the record before it, or the
    last record's `ts` is before the first's: never a number made from such a `ts`. A record's `ts` is Unix seconds
    from its own host's clock."""
    first = first_of_incidents(i for i in incidents if not (isinstance(i, Mapping) and i.get("kind") in observations))
    if first is None:
        return None
    since = first.get("step")
    whole = isinstance(since, int) and not isinstance(since, bool)
    found: dict[str, Any] = {"label": AT_RISK, "hours": None, "since_step": since if whole else None,
                             "since_ts": None, "until_step": None, "until_ts": None, "incident": first.get("kind")}
    if not whole:
        found["reason"] = "the first incident has no step"
        return found
    at, end = stamps.place(since), stamps.last()
    if at is None or end is None:
        found["reason"] = f"no record of this rank is at step {since}, where the first incident is dated"
        return found
    found["until_step"] = stamps.steps[end]
    for place, key in ((at, "since_ts"), (end, "until_ts")):
        if stamps.kinds[place] == _TS_NUMBER:
            found[key] = stamps.stamps[place]
    why = stamps.why_not(at) or stamps.why_not(end)
    if why is None and found["until_ts"] < found["since_ts"]:
        why = (f"the ts of the last record (step {found['until_step']}) is before the ts at step {since}: the clock"
               " went backwards")
    if why is not None:
        found["reason"] = why
        return found
    found["hours"] = (found["until_ts"] - found["since_ts"]) / 3600.0
    return found


def run_compute_at_risk(per_rank: Mapping[int, Mapping[str, Any]], unknown: Iterable[int] = (),
                        observations: Container[str] = ()) -> dict[str, Any] | None:
    """The run's `compute_at_risk` from one evidence per rank: the ranks' hours summed as rank-hours, one device a
    rank, with the run's first incident (`since_step`, `since_rank`: the smallest `since_step` of the ranks, the lowest
    rank on a tie). Each rank counts from its own first incident: its `ts` are its own host's clock, and two hosts'
    clocks are not compared. A rank whose evidence holds no incident is listed as `ranks_without_incident` and not
    counted. It does not read the run's hardware from the manifest, so a rank is one device. None when no rank has an
    incident. `unknown` are the run's ranks with no evidence (`combine_rank_evidence`'s unknown ranks): listed as
    `ranks_unknown`, since nothing is known of their incidents or their hours, and not counted.

    `rank_hours` is None, with `reason` naming each rank, where a rank with an incident has no number: its `hours` is
    None, or its evidence has no `compute_at_risk` (read from a store's report, `detection.source` `server`, which
    carries none; or another evidence without the key). Never a partial total. A rank whose only incidents are of a
    kind in `observations` (as `compute_at_risk` takes them) counts as one without an incident."""
    counted: dict[str, float] = {}
    without: list[int] = []
    store: list[int] = []
    other: list[str] = []
    first: tuple[int, int] | None = None
    for number in sorted(per_rank):
        evidence = per_rank[number]
        if "compute_at_risk" not in evidence:
            if not any(not (isinstance(i, Mapping) and i.get("kind") in observations)
                       for i in evidence.get("incidents") or ()):
                without.append(number)
            elif (evidence.get("detection") or {}).get("source") == "server":
                store.append(number)
            else:
                other.append(f"rank {number}: its evidence has no compute_at_risk")
            continue
        found = evidence["compute_at_risk"]
        if not isinstance(found, Mapping):
            without.append(number)
            continue
        since = found.get("since_step")
        if isinstance(since, int) and not isinstance(since, bool) and (first is None or (since, number) < first):
            first = (since, number)
        hours = found.get("hours")
        if isinstance(hours, (int, float)) and not isinstance(hours, bool):
            counted[str(number)] = float(hours)
        else:
            other.append(f"rank {number}: {found.get('reason') or 'no hours'}")
    if not counted and not store and not other:
        return None
    reasons = ([f"rank{'s' if len(store) != 1 else ''} {_rank_ranges(store, 8)}: {FROM_A_STORES_REPORT}"]
               if store else []) + other
    out: dict[str, Any] = {"label": AT_RISK, "unit": AT_RISK_UNIT,
                           "rank_hours": None if reasons else sum(counted.values()),
                           "since_step": first[0] if first is not None else None,
                           "since_rank": first[1] if first is not None else None,
                           "ranks": counted, "ranks_without_incident": without}
    unknown = sorted(n for n in unknown if isinstance(n, int) and not isinstance(n, bool))
    if unknown:
        out["ranks_unknown"] = unknown
    if reasons:
        out["reason"] = "; ".join(reasons)
    return out
