"""What every guidance form is built with: the limits, the one place where a string from the run becomes guidance text
(`_Look.text`), and the builders of the parts all kinds share (the batch tiers, the location, the coverage limits, the
timing and the notes on gaps that the evidence shows).

A family module imports this module and no other guidance module. Every name is private.

Imports the standard library and `evidence_common`, `evidence_kinds`, `evidence_thresholds` and `kind_support`.
"""

from __future__ import annotations

import itertools
import json
import math
from typing import Any, Callable, Mapping, Sequence

from . import evidence_common as _ev_common
from . import evidence_kinds as _ev_kinds
from . import evidence_thresholds as _ev_thresholds
from . import kind_support as _kind_support


_TEXT_LIMIT = 200

_LIST_LIMIT = 10



_DEPTH_LIMIT = 3



_COUNTED = {("repeated_steps", "steps"): "repeated"}
"""The list fields whose detector cuts them, each under its kind, with the field of the same incident that counts the
whole list."""



_REFERENCE_GAPS = frozenset({"references_unavailable", "references_partial", "references_limited"})



def _whole(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None



def _wholes(values: Any) -> list[int]:
    return [n for n in values if _whole(n) is not None] if isinstance(values, list) else []



def _brief(raw: Any) -> str:
    """`str(raw)`, cut: of each list, tuple and object at most `_LIST_LIMIT` entries and `_DEPTH_LIMIT` levels, and no
    further entry once `_TEXT_LIMIT` characters are written. `…` stands where anything was left out, so a value too
    deep or too wide is never written as if whole, and the work does not grow with its depth or width. A string it
    writes is written whole, never cut in the middle, so that a sanitizer reads all of it; a string in an entry past
    the cut is not written at all."""
    parts: list[str] = []
    size = 0

    def add(text: str) -> None:
        nonlocal size
        parts.append(text)
        size += len(text)

    def put(item: Any, depth: int) -> None:
        if not isinstance(item, (list, tuple, Mapping)):
            add(repr(item) if depth else str(item))
            return
        mapping = isinstance(item, Mapping)
        ends = "{}" if mapping else "()" if isinstance(item, tuple) else "[]"
        if depth == _DEPTH_LIMIT:
            add(ends[0] + "…" + ends[1])
            return
        add(ends[0])
        for index, entry in enumerate(itertools.islice(item.items() if mapping else item, _LIST_LIMIT + 1)):
            if index:
                add(", ")
            if index == _LIST_LIMIT or size > _TEXT_LIMIT:
                add("…")
                break
            if mapping:
                put(entry[0], depth + 1)
                add(": ")
                put(entry[1], depth + 1)
            else:
                put(entry, depth + 1)
        add("," + ends[1] if isinstance(item, tuple) and len(item) == 1 else ends[1])

    put(raw, 0)
    return "".join(parts)



def _at(source: Any, path: str) -> tuple[bool, Any]:
    """Whether `source` holds `path`, and what is there: a key of an object at each dot, or the index of a list's
    entry."""
    for key in path.split("."):
        if isinstance(source, list) and key.isdigit() and int(key) < len(source):
            source = source[int(key)]
        elif isinstance(source, Mapping) and key in source:
            source = source[key]
        else:
            return False, None
    return True, source



class _Look:
    """One incident with what its evidence document says beside it. `text` is the one place where a string from the
    run becomes guidance text.

    `across` is the ranks of an incident judged across ranks and None for one rank's incident: the incident's own
    `ranks`, or, for a kind judged across ranks whose incident lists none, the ranks its form sets here before it
    reads a block. The blocks, the `not_checked` entries and the location all follow it. `scope` is the location's
    scope where such an incident is not a comparison of ranks: `run_liveness` for what a server says of the streams
    it receives, `external` for another tool's report; its form sets it, and None leaves `cross_rank`."""

    def __init__(self, incident: Mapping[str, Any], evidence: Mapping[str, Any], sanitize: Callable[[str], str], *,
                 rank: int | None, ranks: Sequence[int], freshness: str, numbers_differ: bool = False,
                 repeats: Sequence[Mapping[str, Any]] = ()) -> None:
        self.incident, self.evidence, self.sanitize = incident, evidence, sanitize
        self.rank, self.ranks, self.freshness, self.numbers_differ = rank, list(ranks), freshness, numbers_differ
        self.repeats = repeats
        self.kind = incident.get("kind")
        self.all_ranks = isinstance(evidence.get("incident_groups"), list)
        self.across = _wholes(incident["ranks"]) if isinstance(incident.get("ranks"), list) else None
        self.step = _whole(incident.get("step"))
        self.scope: str | None = None

    def text(self, value: Any) -> str:
        """`value` as text from the run: a string whole, anything else as `_brief` writes it, through the sanitizer,
        then `one_line`, then cut to `_TEXT_LIMIT` characters, the last one `…` where it was cut."""
        text = _ev_common.one_line(str(self.sanitize(value if isinstance(value, str) else _brief(value))))
        return text if len(text) <= _TEXT_LIMIT else text[:_TEXT_LIMIT - 1] + "…"

    def value(self, raw: Any, depth: int = 0) -> Any:
        """`raw` as a bounded JSON value: strings as `text`, a float that is not finite by its name, at most
        `_LIST_LIMIT` entries of a list or an object, and below `_DEPTH_LIMIT` levels a list or an object as `text`
        gives it."""
        if raw is None or isinstance(raw, (bool, int)):
            return raw
        if isinstance(raw, float):
            return raw if math.isfinite(raw) else str(raw)
        if isinstance(raw, Mapping) and depth < _DEPTH_LIMIT:
            return {self.text(key): self.value(item, depth + 1) for key, item in list(raw.items())[:_LIST_LIMIT]}
        if isinstance(raw, (list, tuple)) and depth < _DEPTH_LIMIT:
            return [self.value(item, depth + 1) for item in raw[:_LIST_LIMIT]]
        return self.text(raw)

    def show(self, raw: Any) -> str:
        """`raw` as words of a sentence: a list's first `_LIST_LIMIT` entries, through `_DEPTH_LIMIT` levels of lists,
        and a list below them, like an object or a string, as `text` gives it."""
        return self._show(raw, 0)

    def _show(self, raw: Any, depth: int) -> str:
        if isinstance(raw, bool) or raw is None:
            return {True: "yes", False: "no", None: "not recorded"}[raw]
        if isinstance(raw, int):
            return str(raw)
        if isinstance(raw, float):
            return format(raw, ".6g")
        if isinstance(raw, (list, tuple)) and depth < _DEPTH_LIMIT:
            shown = ", ".join(self._show(item, depth + 1) for item in raw[:_LIST_LIMIT]) or "none"
            return shown if len(raw) <= _LIST_LIMIT else f"{shown} and {len(raw) - _LIST_LIMIT} more"
        return self.text(raw)

    def say(self, words: str, /, **fields: Any) -> str:
        return words.format(**{name: self.show(raw) for name, raw in fields.items()})

    def facts(self, *named: tuple[str, str]) -> list[dict[str, Any]]:
        """One fact for each `(label, field)` the incident carries; a field it does not carry gives none. A list or an
        object longer than `_LIST_LIMIT` is labelled with the count of the whole: the incident's own where `_COUNTED`
        names it and it covers what is listed, else at least as many as are listed, since a detector may have cut
        it."""
        out = []
        for label, path in named:
            found, raw = _at(self.incident, path)
            if not found:
                continue
            if isinstance(raw, (list, tuple, Mapping)) and len(raw) > _LIST_LIMIT:
                counted = _COUNTED.get((self.kind, path))
                total = _whole(self.incident.get(counted)) if counted is not None else None
                whole = total if total is not None and total >= len(raw) else f"at least {len(raw)}"
                label = f"{label} (first {_LIST_LIMIT} of {whole})"
            out.append({"label": label, "value": self.value(raw), "source_field": path})
        return out

    def measured(self, name: str, raw: Any = None, *, status: str = "present", step: int | None = None,
                 note: str | None = None) -> dict[str, Any]:
        return {"name": name, "status": status, "value": self.value(raw), "step": step, "note": note}

    def block(self, name: str) -> Mapping[str, Any] | None:
        """A block of this incident's own scope: the document's in one rank's evidence and for an incident across
        ranks, and for one rank's incident in an all-ranks document that rank's entry of `<name>_by_rank`, never the
        run's block."""
        if self.across is not None or not self.all_ranks:
            own = self.evidence.get(name)
            return own if isinstance(own, Mapping) else None
        listed = self.evidence.get(f"{name}_by_rank")
        for entry in listed if isinstance(listed, list) else ():
            if isinstance(entry, Mapping) and entry.get("rank") == self.rank and isinstance(entry.get(name), Mapping):
                return entry[name]
        return None

    def scalars(self) -> list[dict[str, Any]]:
        logged = self.incident.get("scalars")
        if not isinstance(logged, Mapping) or not logged:
            return [self.measured("scalars", status="missing", note="No logged scalar is attached to this incident.")]
        out = [self.measured("scalars." + self.text(name), reading) for name, reading in list(logged.items())[:_LIST_LIMIT]]
        if len(logged) > _LIST_LIMIT:
            out.append(self.measured("scalars", status="omitted_for_size",
                                     note=f"{len(logged) - _LIST_LIMIT} more logged scalars are not listed here."))
        return out

    def batch(self) -> Mapping[str, Any] | None:
        return _ev_common._saved_batch(self.incident.get("batch"), self.rank, self.incident.get("step"))

    def attempt(self) -> int | None:
        batch = self.batch()
        return batch["attempt"] if batch is not None else _whole(self.incident.get("attempt"))



def _text_cut(look: _Look, value: Any) -> bool:
    """Whether `_Look.text` cuts `value`, a string, at `_TEXT_LIMIT` characters."""
    return isinstance(value, str) and len(_ev_common.one_line(str(look.sanitize(value)))) > _TEXT_LIMIT



def _marks(look: _Look, raw: Any, shown: Any, name: str, top: bool = True) -> str:
    """The cut marks of one shown value: `shown`, what `_Look.value` made of `raw`, is walked beside `raw`, and at each
    place `shown` has, a list or object shown with fewer entries than `raw` holds there is said to be cut, with both
    lengths, under its path from `name`; nothing is said of a place `shown` does not have, nor of `raw`'s own place
    where `top` is false or `name` is empty."""
    if isinstance(shown, Mapping) and isinstance(raw, Mapping):
        held: dict[str, Any] = {}
        for key, item in list(raw.items())[:_LIST_LIMIT]:
            held[look.text(key)] = item
        inner = [(key, held[key], item) for key, item in shown.items() if key in held]
    elif isinstance(shown, list) and isinstance(raw, (list, tuple)):
        inner = [(str(index), raw[index], item) for index, item in enumerate(shown)]
    else:
        return ""
    words = (look.say(" Only {shown} of {count} are listed under ", shown=len(shown), count=len(raw)) + name + "."
             if top and name and len(shown) < len(raw) else "")
    return words + "".join(_marks(look, item, below, ".".join(part for part in (name, key) if part))
                           for key, item, below in inner)



def _cut(look: _Look, raw: Any, name: str = "") -> str:
    """The cut marks of `raw` as a measurement shows it (`_marks` of `raw` beside `_Look.value(raw)`), `raw`'s own
    place named `name`."""
    return _marks(look, raw, look.value(raw), name)



def _facts(look: _Look, notes: list[str], *named: tuple[str, str]) -> list[dict[str, Any]]:
    """`look.facts`, with a note of the cut marks inside each fact's shown value (`_marks`); the fact's own label
    says where its value itself is cut."""
    found = look.facts(*named)
    for fact in found:
        words = _marks(look, _at(look.incident, fact["source_field"])[1], fact["value"], fact["source_field"],
                       top=False)
        if words:
            notes.append(words.strip())
    return found



def _microbatch(look: _Look) -> dict[str, Any]:
    """The whole-update batch of the incident in three tiers: `verified` with no gap, `partial` when the hash covers
    the whole update and only references are missing or cut, `unavailable` otherwise, also for a batch kind whose
    incident carries no batch a reader may show; `not_applicable` for a kind that carries none."""
    empty = {"batch_hash": None, "microbatches": None, "train_batches": None, "step_skipped": None, "references": [],
             "incomplete_reasons": []}
    if "batch" not in look.incident and look.kind not in _ev_common._BATCH_KINDS:
        return {"status": "not_applicable", **empty}
    batch = look.batch()
    if batch is None:
        return {"status": "unavailable", **empty}
    reasons = list(batch["incomplete"])
    whole = batch["batch_hash"] is not None and batch["microbatches"] == batch["train_batches"]
    status = "verified" if not reasons else "partial" if whole and _REFERENCE_GAPS.issuperset(reasons) else "unavailable"
    return {"status": status, "batch_hash": batch["batch_hash"], "microbatches": batch["microbatches"],
            "train_batches": batch["train_batches"], "step_skipped": batch["step_skipped"],
            "references": [{"mb": ref.get("mb"), "ref": look.value(ref.get("ref"))} for ref in batch["references"]],
            "incomplete_reasons": [look.text(reason) for reason in reasons]}



def _rank_not_checked(look: _Look) -> list[tuple[Mapping[str, Any], list[int]]]:
    """The `not_checked` entries the ranks of an all-ranks document list for themselves, on each rank's entry of
    `ranks` (a store's reports) or of `not_checked_by_rank` (ranks' evidence combined): those of the incident's rank,
    or for an incident across ranks those of every rank. Each distinct entry is given once, with the ranks that list
    it, in the order first listed; entries that differ, also only in their count of records, stay apart, and so does an
    entry nested too deep to be written out whole. None in one rank's evidence."""
    held: dict[str, tuple[Mapping[str, Any], list[int]]] = {}
    for name in ("ranks", "not_checked_by_rank") if look.all_ranks else ():
        listed = look.evidence.get(name)
        for row in listed if isinstance(listed, list) else ():
            items = row.get("not_checked") if isinstance(row, Mapping) else None
            rank = _whole(row.get("rank")) if isinstance(row, Mapping) else None
            if not isinstance(items, list) or rank is None or not (look.across is not None or rank == look.rank):
                continue
            for item in items:
                if isinstance(item, Mapping):
                    try:
                        key = json.dumps(item, sort_keys=True, default=str)
                    except RecursionError:
                        key = str(id(item))
                    ranks = held.setdefault(key, (item, []))[1]
                    if rank not in ranks:
                        ranks.append(rank)
    return [(item, sorted(ranks)) for item, ranks in held.values()]


def _bearing(look: _Look, checks: Sequence[str]) -> list[tuple[Mapping[str, Any], list[int]]]:
    """The `not_checked` entries that name this incident's kind, or one of the form's own `checks`, each with the
    ranks whose own list holds it: no rank for an entry of the document itself, and in an all-ranks document the ranks
    of `_rank_not_checked`. The incident's own rank comes first; for an incident across ranks the document's own do.
    An entry that names a category bears only on an incident of that category."""
    found = []
    listed = look.evidence.get("not_checked")
    own: list[tuple[Any, list[int]]] = [(entry, []) for entry in listed] if isinstance(listed, list) else []
    for entry, ranks in ([*own, *_rank_not_checked(look)] if look.across is not None
                         else [*_rank_not_checked(look), *own]):
        if not isinstance(entry, Mapping):
            continue
        if isinstance(entry.get("category"), str) and entry["category"] != look.incident.get("category"):
            continue
        kinds = entry.get("kinds")
        if not isinstance(kinds, (list, tuple)):
            kinds = _ev_kinds._CHECK_KINDS.get(_brief(entry.get("check")), ())
        if look.kind in kinds or entry.get("check") in checks:
            found.append((entry, ranks))
    return found


def _coverage(look: _Look, known: bool, scope_limit: str, cadence: str | None,
              entries: Sequence[tuple[Mapping[str, Any], list[int]]]) -> dict[str, Any]:
    evidence = look.evidence
    check = _at(evidence, f"kind_checks.{look.kind}.value")[1] if known else None
    stopped = _wholes(evidence.get("capture_stopped_ranks"))
    end = evidence.get("run_end")
    if isinstance(end, Mapping) and end.get("state") == "capture_stopped" and look.rank is not None:
        stopped.append(look.rank)
    reasons = []
    for entry, ranks in entries:
        names = entry.get("parameters")
        reasons.append({
            "check": look.text(entry.get("check")), "reason": look.text(entry.get("reason")),
            "records": _whole(entry.get("records")),
            "first_step": _whole(entry.get("step")) if "step" in entry else _whole(entry.get("first_step")),
            "parameters": [look.text(name) for name in (names if isinstance(names, list) else [])[:_LIST_LIMIT]],
            "ranks": list(ranks) if ranks else sorted(set(_wholes(entry.get("ranks")))),
        })
    return {
        "proven_tier": (_kind_support._incident_proven(look.incident) if known else None) or "unknown",
        "kind_check_state": check if check in ("checked", "not_configured", "unavailable") else "unknown",
        "not_checked_reasons": reasons,
        "missing_ranks": [n for n in _wholes(evidence.get("unknown_ranks")) if n not in stopped],
        "stopped_ranks": sorted(set(stopped)),
        "sampling_cadence_note": cadence,
        "scope_limit": _attempt_scoped(look, scope_limit),
        "report_freshness": look.freshness,
    }


def _attempt_scoped(look: _Look, scope_limit: str) -> str:
    """`scope_limit` without `_NO_ATTEMPT` where the location names the incident's attempt (`_location`), as a judge's
    report does for a rank incident; a cross-rank finding names none and keeps its own words."""
    if look.across is not None or look.attempt() is None:
        return scope_limit
    return scope_limit.replace(" " + _NO_ATTEMPT, "").replace(_NO_ATTEMPT, "")



def _shared_notes(look: _Look, known: bool, microbatch: Mapping[str, Any], coverage: Mapping[str, Any],
                  entries: Sequence[tuple[Mapping[str, Any], list[int]]]) -> list[str]:
    """The notes every form gives for a gap its evidence shows: the batch, the kind's check, refused records, ranks
    without evidence, a stale report, and step numbers that `repeated_steps` found written more than once."""
    notes = []
    step, rank = look.step, look.rank
    batch = look.batch()
    if microbatch["status"] == "partial":
        notes.append(look.say("The batch hash covers the whole update, but references are shown for {shown} of {total}"
                              " microbatches ({codes}); the listed ones are not all of them.",
                              shown=len(batch["references"]), total=batch["microbatches"], codes=batch["incomplete"]))
    elif microbatch["status"] == "unavailable":
        notes.append(look.say("Batch attribution unavailable ({codes}); no other step's or attempt's batch stands in"
                              " for it.", codes=batch["incomplete"]) if batch is not None and batch["incomplete"] else
                     "Batch attribution unavailable: the incident carries no batch that this reader can show.")
    if known and coverage["kind_check_state"] != "checked":
        why = _at(look.evidence, f"kind_checks.{look.kind}.reason")[1]
        notes.append(look.say("The check of this kind reads {state} in ", state=coverage["kind_check_state"])
                     + ("the run's kind_checks" if look.all_ranks else "kind_checks")
                     + (look.say(" ({why})", why=why) if why else "")
                     + "; steps that were not checked are not covered by this incident.")
    for index, ((entry, reporting), reason) in enumerate(zip(entries, coverage["not_checked_reasons"])):
        ranks = reason["ranks"]
        scope = (" on each" if reporting else " in total") if len(ranks) > 1 else ""
        counted = (", no count of records given" if reason["records"] is None else
                   look.say(", {records} record(s)", records=reason["records"]) + scope)
        since = (", no first step given" if reason["first_step"] is None else
                 ("," if reason["records"] is None else "") + look.say(" from step {first}", first=reason["first_step"]))
        notes.append((look.say("Not checked on rank(s) {ranks} (", ranks=ranks) if ranks else "Not checked (")
                     + look.say("{check})", check=entry.get("check")) + counted + since
                     + look.say(": {reason}", reason=entry.get("reason"))
                     + (" (cut here; the not_checked entry it comes from holds the whole text)"
                        if _text_cut(look, entry.get("reason")) else ""))
        names = entry.get("parameters")
        if isinstance(names, list) and len(reason["parameters"]) < len(names):
            notes.append(look.say("Only {shown} of {count} are listed under ", shown=len(reason["parameters"]),
                                  count=len(names)) + f"coverage_limits.not_checked_reasons.{index}.parameters.")
    if len(look.ranks) > 1 and look.scope in ("external", "run_liveness"):
        notes.append(look.say("The evidence of ranks {ranks} each carries this ", ranks=look.ranks)
                     + ("report." if look.scope == "external" else "reading of the server's status."))
    elif len(look.ranks) > 1:
        named = [reason["ranks"] for reason in coverage["not_checked_reasons"] if reason["ranks"]]
        notes.append(look.say("Ranks {ranks} show this incident; the values and the batch shown are rank {rank}'s",
                              ranks=look.ranks, rank=rank)
                     + (", and so are the not_checked entries that name a rank" if named and all(ns == [rank] for ns in named)
                        else "")
                     + (", and the other ranks' numbers differ." if look.numbers_differ else "."))
    if coverage["missing_ranks"]:
        notes.append(look.say("Rank(s) {ranks} have no evidence in this document; this guidance covers the judged ranks"
                              " only.", ranks=coverage["missing_ranks"]))
    if coverage["stopped_ranks"]:
        notes.append(look.say("Capture stopped on rank(s) {ranks}: what followed the stop is unknown, and a stopped"
                              " capture does not show that training stopped.", ranks=coverage["stopped_ranks"]))
    if look.freshness in ("stale_behind_stored", "pending_judge"):
        notes.append("The report is behind the stored records; steps stored after it was written are not judged here.")
    for other in look.repeats if look.kind != "repeated_steps" else ():
        steps = other.get("steps")
        if step is None or not isinstance(steps, list):
            continue
        if step in steps:
            notes.append(look.say("repeated_steps lists step {step} on rank {rank}: batch attribution and measurements"
                                  " at that step may belong to more than one record.", step=step, rank=rank))
        elif _whole(other.get("repeated")) is None or other["repeated"] > len(steps):
            notes.append(look.say("repeated_steps on rank {rank} lists only the first {shown} of its steps; step {step}"
                                  " may be among those not listed.", rank=rank, shown=len(steps), step=step))
    return notes



def _repeated_by_rank(evidence: Mapping[str, Any]) -> dict[int | None, list[Mapping[str, Any]]]:
    """The `repeated_steps` incidents of an evidence document under each rank that shows one; under the document's own
    rank for one rank's evidence."""
    found: dict[int | None, list[Mapping[str, Any]]] = {}
    groups = evidence.get("incident_groups")
    if isinstance(groups, list):
        for group in groups:
            hit = group.get("incident") if isinstance(group, Mapping) else None
            if isinstance(hit, Mapping) and hit.get("kind") == "repeated_steps":
                for rank in _wholes(group.get("ranks")):
                    found.setdefault(rank, []).append(hit)
        return found
    own = evidence.get("incidents")
    own = own if isinstance(own, list) else []
    hits = [hit for hit in own if isinstance(hit, Mapping) and hit.get("kind") == "repeated_steps"]
    return {_whole(evidence.get("rank")): hits} if hits else {}



def _threshold(look: _Look, name: str) -> Any:
    """The threshold `name`, one of `evidence_thresholds.THRESHOLD_NAMES`, that the incident's rank was judged with:
    from its own set where an all-ranks document lists the ranks' thresholds apart, else from the document's; the
    default where the set read does not hold it."""
    apart = look.evidence.get("thresholds_by_rank")
    for entry in apart if isinstance(apart, list) else ():
        own = entry.get("thresholds") if isinstance(entry, Mapping) else None
        if isinstance(own, Mapping) and look.rank in _wholes(entry.get("ranks")):
            return {**_ev_thresholds.THRESHOLD_DEFAULTS, **own}.get(name)
    return _ev_thresholds._judged_thresholds(look.evidence).get(name)



def _update_window(look: _Look) -> int:
    """The baseline length the incident's rank was judged with."""
    return _whole(_threshold(look, "update_window")) or _ev_common.UPDATE_WINDOW



def _proof_words(look: _Look) -> list[str]:
    """The words `kind_support` has for how far the incident's rule has been tried, for a rule not yet tried on a
    planted failure and for one tried on CPU only; none for a rule tried on a GPU, whose tier the coverage gives."""
    tier = _kind_support._incident_proven(look.incident)
    return [_kind_support.PROVEN_WORDS[tier]] if tier in ("untested", "cpu") else []



def _no_block(look: _Look, name: str, alone: str) -> dict[str, Any]:
    """The measurement of the block `name` where the document holds none for this incident: an all-ranks document
    carries no such block, and in one rank's evidence `alone` says what is absent."""
    return look.measured(f"evidence.{name}", status="missing", note=(
        f"An all-ranks document carries no {name} block, so the incident's own fields are all it shows of it."
        if look.all_ranks else alone))



def _entities(look: _Look, **named: Any) -> dict[str, Any]:
    empty = {"category": None, "layers": [], "modules": [], "parameters": [], "routers": [], "experts": [],
             "replica_group": []}
    return {**empty, **{key: [look.text(name) for name in names[:_LIST_LIMIT]] for key, names in named.items()}}



def _names(incident: Mapping[str, Any], field: str) -> list[Any]:
    listed = incident.get(field)
    listed = listed if isinstance(listed, list) else []
    return [item.get("name") if isinstance(item, Mapping) else item for item in listed]



def _timing(first: int | None, detected: int | None, lag_kind: str, basis: str, note: str) -> dict[str, Any]:
    return {"first_affected_step": first, "detected_at_step": detected, "through_step": None, "lag_kind": lag_kind,
            "lag_basis": basis, "interval_note": note}



_NO_SINGLE_EXAMPLE = "A batch hash and its references name whole microbatches; they do not single out one example."



_NO_ATTEMPT = ("The incident names no attempt, so this guidance does not scope it to one attempt; where a run wrote"
               " the same step in more than one attempt, the step number alone does not say which.")



def _location(look: _Look, microbatch: Mapping[str, Any], entities: Mapping[str, Any]) -> dict[str, Any]:
    if look.across is not None:
        ranks, scope, rank = look.across, look.scope or "cross_rank", None
    else:
        ranks, rank = look.ranks, look.rank
        scope = "rank" if rank is not None else "unknown"
    attempt = None if look.across is not None else look.attempt()
    return {"scope": scope, "rank": rank, "ranks": ranks, "attempt": attempt, "attempt_known": attempt is not None,
            "step": look.step, "microbatch": dict(microbatch), "entities": dict(entities)}
