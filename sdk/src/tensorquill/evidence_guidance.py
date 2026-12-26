"""Investigation guidance for a judged incident: what was observed, where and when, what the evidence does not cover,
possible explanations, one next check and what cannot be concluded (version one of the guidance contract).

Guidance is read from an evidence document and never written into it: the document, its incidents, their kinds,
classes, steps and counts stay as they were. Every value shown is taken from a field the incident or its document
carries and is named by that field (`source_field`); a field the detector did not emit is said to be absent and is never
filled in from another step, attempt or rank. Explanations are fixed sentences of a family module, each a hypothesis,
none ranked or scored, and there is exactly one next check, which inspects before anything is changed.

A string that comes from the run (a parameter, layer or loss name, a sample reference, a reason, any field of a kind
this version does not know) passes through the caller's `sanitize`, then `one_line`, then a length limit, at one place
(`evidence_guidance_common._Look.text`). `one_line` alone removes no secret, so the caller must give the sanitizer.

This module holds the catalog (`_FORMS`, `_HYPOTHESES`), the fallback for a kind this version does not know
(`_unknown_kind`) and the reader (`_read_guidance`). `evidence_guidance_common` holds what every form is built with,
and each family of kinds has its own module: `evidence_guidance_numerical` holds the six numerical forms,
`evidence_guidance_model` the nine of activations, attention and weights, `evidence_guidance_routing` the three of
routers, `evidence_guidance_data` the twelve of data, packed sequences, reply endings and the batch plan (one for each
category of `batch_plan_mismatch`, keyed by it), `evidence_guidance_resume` the four of a resume,
`evidence_guidance_distributed` the three of replicas and collectives and `evidence_guidance_system` the ten of memory,
the device, the input wait, a stall the server reports and another tool's report.

A family enters the catalog by being named in `_FAMILIES`: its module gives, for every kind it explains, a form in
`_FORMS` and at least one hypothesis in `_HYPOTHESES` under the same `(kind, category)` key, and it imports
`evidence_guidance_common` and no other guidance module. This module refuses, when it is imported, a family whose two
tables differ or that holds a key of another family, and the catalog's tests refuse a form without a complete and an
incomplete case among their fixtures.

Every built-in kind has a form. Every name of these modules is private. The command line prints guidance through
`evidence_guidance_text`, which `evidence.py` imports when it prints, and the judge's reports carry it on each incident
(`judge.report_from_evidence`), where readers of the evidence leave it out. A built-in kind without a form would read
None from `_read_guidance`.

Findings that one rank recorded on the same update refer to each other by a `co_occurring_at_step` entry among their
supporting measurements (`_add_co_occurring`); each stays its own guidance, and no batch, value or explanation of one
is given to another.

Imports the standard library, `evidence_kinds`, `evidence_guidance_common` and the family modules. `evidence.py` does
not import it when it is imported.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from . import evidence_guidance_common as _guide
from . import evidence_guidance_data as _guide_data
from . import evidence_guidance_distributed as _guide_distributed
from . import evidence_guidance_model as _guide_model
from . import evidence_guidance_numerical as _guide_numerical
from . import evidence_guidance_resume as _guide_resume
from . import evidence_guidance_routing as _guide_routing
from . import evidence_guidance_system as _guide_system
from . import evidence_kinds as _ev_kinds


_VERSION = 1

_DISCLAIMER = "Possible explanations — hypotheses only, not established causes."



_FIELD_LIMIT = 24



_FRESHNESS = ("current", "stale_behind_stored", "pending_judge", "static_snapshot")



_UNKNOWN_OWN = ("kind", "class", "sentence", "step", "rank", "attempt", "batch", "scalars")



_CLASSES = frozenset(_ev_kinds.INCIDENT_CLASSES.values())

_FAMILIES = (_guide_data, _guide_distributed, _guide_model, _guide_numerical, _guide_resume, _guide_routing,
             _guide_system)


def _catalog() -> tuple[dict[Any, Any], dict[Any, Any]]:
    """The forms and the hypotheses of every family of `_FAMILIES`, each under its `(kind, category)` key."""
    forms: dict[Any, Any] = {}
    hypotheses: dict[Any, Any] = {}
    for family in _FAMILIES:
        if set(family._FORMS) != set(family._HYPOTHESES) or not all(family._HYPOTHESES.values()):
            raise ValueError(f"{family.__name__}: every form needs its hypotheses under the same key")
        if forms.keys() & family._FORMS.keys():
            raise ValueError(f"{family.__name__}: another family already holds one of its keys")
        forms.update(family._FORMS)
        hypotheses.update(family._HYPOTHESES)
    return forms, hypotheses


_FORMS, _HYPOTHESES = _catalog()



def _unknown_kind(look: _guide._Look, microbatch: Mapping[str, Any]) -> dict[str, Any]:
    """The fallback for a kind this version has no form for: its own fields as they are, no explanation, and a check of
    the raw record and of the version that wrote it."""
    incident, step = look.incident, look.step
    kind = look.text(incident.get("kind"))
    own = [key for key in incident if key not in _UNKNOWN_OWN]
    sentence = incident.get("sentence")
    notes = [f"Unknown incident kind '{kind}': this version has no built-in guidance for it."]
    if len(own) > _FIELD_LIMIT:
        notes.append(f"{len(own) - _FIELD_LIMIT} more fields of the record are not listed here.")
    facts = [{"label": look.text(key), "value": look.value(incident[key]), "source_field": look.text(key)}
             for key in own[:_FIELD_LIMIT]]
    for key, fact in zip(own, facts):
        words = _guide._marks(look, incident[key], fact["value"], fact["source_field"])
        if words:
            notes.append(words.strip())
    return {
        "summary": look.text(sentence) if isinstance(sentence, str) and sentence else
        look.say("Incident of unrecognized kind '{kind}' recorded at step {step}.", kind=incident.get("kind"), step=step),
        "facts": facts,
        "measured": look.scalars(),
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            _guide._whole(incident.get("first_step")) if _guide._whole(incident.get("first_step")) is not None else step,
            _guide._whole(incident.get("confirmed_step")) if _guide._whole(incident.get("confirmed_step")) is not None
            else step,
            "unknown",
            f"Unrecognized kind '{kind}': the detector's history, window and confirmation lag are unknown"
            " to this version.",
            "The recorded step is shown as written; whether it is the onset or the detection is not known"
            " to this version."),
        "scope_limit": f"This version does not recognize incident kind '{kind}'. Its recorded class, sentence and"
                       " fields are shown as written, without reclassification.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": "Inspect the raw incident record, the logged scalars of the same step and the release notes of"
                      f" the TensorQuill version that wrote '{kind}', before changing training.",
            "inspect": ["the raw incident record", "scalars", "the version of the SDK that wrote the report"],
            "what_it_separates": "It establishes what the newer version's rule measures and when it reports.",
        },
        "cannot_conclude": [
            f"This version cannot interpret thresholds, timing or explanations for unrecognized kind '{kind}'.",
            "The class shown is the one recorded on the incident; this version did not verify it.",
        ],
        "notes": notes,
    }



def _incident_guidance(incident: Mapping[str, Any], evidence: Mapping[str, Any], *, sanitize: Callable[[str], str],
                       rank: int | None = None, ranks: Sequence[int] = (), numbers_differ: bool = False,
                       freshness: str = "static_snapshot",
                       repeats: Mapping[int | None, Sequence[Mapping[str, Any]]] | None = None) -> dict[str, Any] | None:
    """Guidance for one incident of `evidence`, or None for a built-in kind this catalog has no form for yet.

    `rank` is the rank whose incident it is, `ranks` every rank that shows it and `numbers_differ` whether their
    numbers differ from its own. `repeats` is `_repeated_by_rank(evidence)` when the caller already has it. Nothing
    given is changed."""
    if freshness not in _FRESHNESS:
        raise ValueError(f"freshness must be one of {', '.join(_FRESHNESS)}")
    kind = incident.get("kind")
    category = incident.get("category") if kind == "batch_plan_mismatch" else None
    key = (kind, category) if isinstance(kind, str) and isinstance(category, (str, type(None))) else None
    known = key in _FORMS
    if not known and isinstance(kind, str) and kind in _ev_kinds.INCIDENT_CLASSES:
        return None
    if rank is None:
        rank = _guide._whole(incident.get("rank"))
    if repeats is None:
        repeats = _guide._repeated_by_rank(evidence)
    look = _guide._Look(incident, evidence, sanitize, rank=rank, ranks=ranks or ([rank] if rank is not None else []),
                        freshness=freshness, numbers_differ=numbers_differ, repeats=repeats.get(rank, ()))
    microbatch = _guide._microbatch(look)
    form = (_FORMS[key] if known else _unknown_kind)(look, microbatch)
    bearing = _guide._bearing(look, form["checks"])
    entries = bearing[:_guide._LIST_LIMIT]
    coverage = _guide._coverage(look, known, form["scope_limit"], form["cadence"], entries)
    notes = [*form["notes"], *_guide._shared_notes(look, known, microbatch, coverage, entries)]
    if len(bearing) > len(entries):
        notes.append(look.say("Only {shown} of {count} are listed under ", shown=len(entries), count=len(bearing))
                     + "coverage_limits.not_checked_reasons.")
    recorded = incident.get("class")
    if not isinstance(recorded, str) or not recorded:
        recorded = "unknown"
    elif recorded not in _CLASSES:
        recorded = look.text(recorded)
    return {
        "guidance_version": _VERSION,
        "kind": kind if known else look.text(kind),
        "category": category if known else None,
        "class": _ev_kinds.INCIDENT_CLASSES[kind] if known else recorded,
        "guidance_status": "known" if known else "unknown_kind_fallback",
        "observed": {"summary": form["summary"], "facts": form["facts"]},
        "supporting_measurements": form["measured"],
        "location": _guide._location(look, microbatch, form["entities"]),
        "timing": form["timing"],
        "coverage_limits": coverage,
        "hypotheses": {
            "disclaimer": _DISCLAIMER if known else
            f"No hypotheses offered: '{look.text(kind)}' is not in this version's guidance catalog.",
            "items": [{"id": f"{kind}.{slug}", "statement": statement, "provenance_scope": "neutral"}
                      for slug, statement in (_HYPOTHESES[key] if known else ())],
        },
        "next_check": form["next_check"],
        "cannot_conclude": form["cannot_conclude"],
        "incomplete_evidence_notes": notes,
    }



_BATCH_WORDS = {
    "verified_identical": "Verified identical whole-update batch on every member.",
    "verified_different": "Not batch-grouped: verified batch differs across members.",
    "unavailable_on_one_or_more_members": "Not batch-grouped: batch identity unavailable or unverified on one or more"
                                          " members; cannot determine whether they share a batch.",
}


def _listed_incidents(evidence: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], Mapping[str, Any] | None]]:
    """The incidents `_read_guidance` reads, in its order, each with its group in an all-ranks document."""
    def listed(name: str) -> list[Mapping[str, Any]]:
        found = evidence.get(name)
        return [item for item in found if isinstance(item, Mapping)] if isinstance(found, list) else []

    if isinstance(evidence.get("incident_groups"), list):
        return [*((group["incident"], group) for group in listed("incident_groups")
                  if isinstance(group.get("incident"), Mapping)),
                *((incident, None) for incident in listed("run_incidents"))]
    return [(incident, None) for incident in listed("incidents")]


def _add_co_occurring(found: Sequence[dict[str, Any] | None],
                      repeats: Mapping[int | None, Sequence[Mapping[str, Any]]]) -> None:
    """Add to each guidance of `found` one `co_occurring_at_step` entry among its supporting measurements when other
    findings were recorded on the same update.

    Two findings are of the same update when both are one rank's own (location scope `rank`), show the same named rank
    and the same step, and do not name two different attempts; a finding that names no attempt goes with every
    attempt of its rank and step, since which one it belongs to is not known. The entry gives what the members
    share (the rank, the step, and the attempt only where every member names the same one), each other member by its
    kind, category, class and the state of its own batch, and how the members' batches compare:
    `verified_identical` or `verified_different` only when every member carries a verified whole-update batch of one
    named attempt at a step that `repeated_steps` neither lists nor may have left unlisted; otherwise
    `unavailable_on_one_or_more_members`. No member's batch, values or explanations are copied to another.

    Limits. An incident judged across ranks, a stall the server reports and another tool's report get no entry: their
    step is not one rank's update. In an all-ranks document a group stands by the one rank whose incident it shows, so
    two groups that share a rank and are shown by different ranks get no entry."""
    updates: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for guidance in found:
        place = guidance["location"] if guidance is not None else None
        if place is not None and place["scope"] == "rank" and place["rank"] is not None and place["step"] is not None:
            updates.setdefault((place["rank"], place["step"]), []).append(guidance)
    for (rank, step), together in updates.items():
        if len(together) < 2:
            continue
        ambiguous = any(not isinstance(entry.get("steps"), list) or step in entry["steps"]
                        or _guide._whole(entry.get("repeated")) is None or entry["repeated"] > len(entry["steps"])
                        for entry in repeats.get(rank, ()))
        by_attempt: dict[int | None, list[dict[str, Any]]] = {}
        for guidance in together:
            by_attempt.setdefault(guidance["location"]["attempt"], []).append(guidance)
        unnamed = by_attempt.get(None, [])
        states: dict[int, str] = {}
        for attempt, named in by_attempt.items():
            batches = [member["location"]["microbatch"] for member in named]
            if attempt is None or unnamed or ambiguous or any(batch["status"] != "verified" for batch in batches):
                continue
            states[attempt] = ("verified_identical" if all(batch == batches[0] for batch in batches[1:])
                               else "verified_different")
        for guidance in together:
            attempt = guidance["location"]["attempt"]
            members = together if attempt is None else [*by_attempt[attempt], *unnamed]
            others = [other for other in members if other is not guidance]
            if not others:
                continue
            shared = attempt if attempt is not None and not unnamed else None
            state = states.get(shared, "unavailable_on_one_or_more_members")
            guidance["supporting_measurements"].append({
                "name": "co_occurring_at_step", "status": "present", "step": step,
                "value": {"rank": rank, "attempt": shared, "step": step, "batch_comparison": state,
                          "members": [{"kind": other["kind"], "category": other["category"], "class": other["class"],
                                       "microbatch_status": other["location"]["microbatch"]["status"]}
                                      for other in others]},
                "note": _BATCH_WORDS[state]})


def _read_guidance(evidence: Mapping[str, Any], *, sanitize: Callable[[str], str],
                   freshness: str = "static_snapshot", tolerant: bool = False) -> list[dict[str, Any] | None]:
    """Guidance for every incident of one evidence document, in the document's order: one rank's `incidents`, or an
    all-ranks document's `incident_groups` followed by its `run_incidents`. An entry is None for a built-in kind
    without a form yet. `sanitize` is applied to every string that comes from the run; `freshness` is how current the
    caller knows the document to be, `static_snapshot` for one judged once from records or a file. Findings one rank
    recorded on the same update refer to each other (`_add_co_occurring`). With `tolerant`, an incident whose guidance
    raises gets None as well, and the others are made as they would be without it."""
    repeats = _guide._repeated_by_rank(evidence)
    all_ranks = isinstance(evidence.get("incident_groups"), list)
    out = []
    for incident, group in _listed_incidents(evidence):
        try:
            if group is not None:
                made = _incident_guidance(incident, evidence, sanitize=sanitize, freshness=freshness, repeats=repeats,
                                          rank=_guide._whole(group.get("incident_rank")),
                                          ranks=_guide._wholes(group.get("ranks")),
                                          numbers_differ=group.get("numbers_differ") is True)
            else:
                made = _incident_guidance(incident, evidence, sanitize=sanitize, freshness=freshness, repeats=repeats,
                                          rank=None if all_ranks else _guide._whole(evidence.get("rank")))
        except Exception:
            if not tolerant:
                raise
            made = None
        out.append(made)
    _add_co_occurring(out, repeats)
    return out
