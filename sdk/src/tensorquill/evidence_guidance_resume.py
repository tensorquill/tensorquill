"""The guidance forms of the four kinds that read a resume: `resume_lr_change`, `resume_data_mismatch`,
`resume_incomplete` and `resume_config_mismatch`.

Each of these incidents lists the resumes it found under `changes`, every entry with its own step, rank and attempt.
An entry is shown field by field under its own place in the list, so that two attempts that resumed at one step
stay apart and no value of one is read beside the step of the other: its first sixteen fields whose names are
identifiers, with a note of how many others are not shown. An entry is one of two shapes. A resume is an attempt
that begins at the entry's `step`. A load inside an attempt (`inside`) is a checkpoint loaded on a later record of an
attempt: its `step` is the record that carries the load, and what it is compared with stands at the step the load
resumes at (`position`), or the load was recorded after the last step taken (`after_step`). Three more steps are kept
apart: the step a save followed (`saved_after_step`, or a checkpoint's `after_step`), the entry's own `step`, and the
record a save happened to be written with, which the incident does not carry and which is never used in its place. A
save taken before the first step, a checkpoint that names no step, a checkpoint without an identity and a load of
weights alone are said as what they are and never filled in.

Imports `evidence_guidance_common` and the detectors' constants."""

from __future__ import annotations

from typing import Any, Mapping

from . import data_checks as _data_checks
from . import evidence_guidance_common as _guide
from . import evidence_steps as _ev_steps
from . import resume_config_checks as _config_checks


_FIELDS = 16

_LABELS = {
    "step": "step of the entry (the first step of a resumed attempt, or the record of a load inside one)",
    "rank": "rank", "attempt": "attempt that resumed, or that the load was made in",
    "previous_attempt": "attempt whose record it is compared with", "basis": "basis of the comparison",
    "expected_lr": "learning rate the history gives", "resumed_lr": "learning rate at the entry's step",
    "first_lr": "learning rate of the run's first step", "equals_first_lr": "equal to the run's first learning rate",
    "finding": "finding", "resumed_hash": "batch hash at the entry's step",
    "expected_hash": "batch hash the history has at the compared step",
    "matched_step": "recorded step that holds the same batch",
    "batches_apart": "steps between the two", "source": "what the state was read from", "findings": "findings",
    "saved_after_step": "step the save followed", "checkpoint": "checkpoint that was loaded",
    "fields_compared": "fields compared", "differences": "fields that differ", "differences_count": "count of them",
    "allowed": "differences declared as allowed", "only_saved": "fields only the save has",
    "only_current": "fields only the current run has", "effective_batch": "effective batch", "state": "state",
    "overridden": "fields overridden at the load", "inside": "loaded inside an attempt",
    "position": "step the load resumes at, and what gave it", "fresh": "loaded into a fresh run",
    "after_step": "the load was recorded after the last step",
    "also_reported": "also reported as",
}


def _changes(look: "_guide._Look") -> list[Mapping[str, Any]]:
    listed = look.incident.get("changes")
    return [entry for entry in listed if isinstance(entry, Mapping)] if isinstance(listed, list) else []


def _facts(look: "_guide._Look") -> list[dict[str, Any]]:
    """The incident's count of resumes, then every field of every listed resume under the entry's own index."""
    out = look.facts(("resumes found", "resumes"), ("the detector's note", "note"))
    listed = look.incident.get("changes")
    for index, entry in enumerate(listed if isinstance(listed, list) else ()):
        if not isinstance(entry, Mapping):
            continue
        for key in list(entry)[:_FIELDS]:
            if isinstance(key, str) and key.isidentifier():
                for fact in look.facts((f"resume {index + 1}: {_LABELS.get(key, look.text(key))}",
                                        f"changes.{index}.{key}")):
                    out.append({**fact, "source_field": f"changes.{index}.{look.text(key)}"})
    return out


def _cap(look: "_guide._Look", limit: int) -> list[str]:
    resumes, listed = _guide._whole(look.incident.get("resumes")), look.incident.get("changes")
    notes = []
    if resumes is not None and isinstance(listed, list) and resumes > len(listed):
        notes.append(look.say("The incident lists {listed} of {resumes} resumes (at most {limit}); the others are not"
                              " shown.", listed=len(listed), resumes=resumes, limit=limit))
    for index, entry in enumerate(listed if isinstance(listed, list) else ()):
        if isinstance(entry, Mapping):
            shown = sum(isinstance(key, str) and key.isidentifier() for key in list(entry)[:_FIELDS])
            if len(entry) > shown:
                notes.append(look.say("{count} more field(s) of resume {index} are not listed here.",
                                      count=len(entry) - shown, index=index + 1))
    return notes


def _inside(entry: Mapping[str, Any]) -> bool:
    return entry.get("inside") is True


def _placed(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    """The `position` of a load inside an attempt: the step it resumes at and what gave that step, or nothing."""
    position = entry.get("position")
    return position if isinstance(position, Mapping) and _guide._whole(position.get("step")) is not None else {}


def _opening(look: "_guide._Look", entry: Mapping[str, Any]) -> str:
    """How an entry's sentence begins: an attempt that begins at the entry's step, or a load recorded at that step
    inside an attempt."""
    return look.say("A checkpoint load recorded at step {step}, inside attempt {attempt} of rank {rank}: "
                    if _inside(entry) else "Attempt {attempt} of rank {rank}, which begins at step {step}: ",
                    attempt=entry.get("attempt"), rank=entry.get("rank"), step=entry.get("step"))


def _where(look: "_guide._Look") -> str:
    return look.say("{resumes} resume(s) or load(s) are reported, the earliest at step {step}.",
                    resumes=look.incident.get("resumes"), step=look.step)


_JUDGED_AT = ("A resume is judged at the first record of its attempt, and a load inside an attempt at the record that"
              " carries it. ")


_SCOPE = (" The incident's step is that of the earliest entry listed, and each entry carries its own step, rank and"
          " attempt: nothing here is summed across ranks or attempts.")


def _resume_lr_change(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, changes = look.step, _changes(look)
    notes = _cap(look, _data_checks.CHANGES_LISTED)
    if any(entry.get("basis") == "extrapolated" for entry in changes):
        notes.append("A resume with the basis extrapolated had no record of its own step in the earlier attempts: its"
                     " expected learning rate is the history's last values carried on along their recent slope, not a"
                     " recorded value.")
    told = []
    for entry in changes:
        if not _inside(entry):
            words = "its first learning rate is {resumed} where the run's history gives {expected} (basis {basis})."
        elif _placed(entry):
            words = ("the learning rate on that record is {resumed} where the run's history before the load gives"
                     " {expected} for step {placed}, at which the load resumes (basis {basis}).")
        else:
            words = ("the learning rate on that record is {resumed} where the run's history before the load gives"
                     " {expected} for the step at which the load resumes, which the entry does not name (basis"
                     " {basis}).")
        told.append(_opening(look, entry) + look.say(
            words, resumed=entry.get("resumed_lr"), expected=entry.get("expected_lr"), basis=entry.get("basis"),
            placed=_placed(entry).get("step")))
    return {
        "summary": _where(look) + " " + " ".join(told),
        "facts": _facts(look),
        "measured": look.scalars(),
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            step, step, "immediate",
            look.say("The learning rate at the first step of an attempt that resumed is compared with the run's"
                     " history as it stood before that attempt (relative tolerance {tolerance}). With the basis"
                     " same_step the history has that very step and any difference is reported; with the basis"
                     " extrapolated it does not, and only a return to the run's first learning rate is reported. A"
                     " checkpoint loaded on a later record of an attempt is compared in the same way, at the step it"
                     " resumes at (position), with the history before the load.",
                     tolerance=_ev_steps.RESUME_LR_TOLERANCE),
            _JUDGED_AT + "The steps after it are not compared."),
        "scope_limit": "The learning rates of each parameter group as recorded at one step for each entry." + _SCOPE
                       + " A resume whose learning rate, or whose history, was not recorded is listed as not checked.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": "Compare resumed_lr with expected_lr and first_lr for each resume listed, and read the"
                      " scheduler's position in the checkpoint that was loaded and after the load, before changing the"
                      " schedule or the resume.",
            "inspect": ["changes", "resumes", "note"],
            "what_it_separates": "A resumed rate equal to the run's first rate is consistent with a scheduler that"
                                 " started again; another value is consistent with a schedule or a configuration that"
                                 " was changed for the resume.",
        },
        "cannot_conclude": [
            "The incident is an observation: a schedule changed on purpose at a restart reads the same.",
            "One step is compared for each resume: the schedule after it is not shown.",
            "Nothing follows for the optimizer's other state, which resume_incomplete reads.",
        ],
        "notes": notes,
    }


def _resume_data_mismatch(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, changes = look.step, _changes(look)
    notes = _cap(look, _data_checks.CHANGES_LISTED)
    if any(entry.get("basis") == "lookup" for entry in changes):
        notes.append("A resume with the basis lookup had no batch hash at its own step in the earlier attempts: its"
                     " batch was looked for among the steps they did record, and expected_hash is null.")
    told = []
    for entry in changes:
        inside, basis = _inside(entry), entry.get("basis")
        batch = "the batch on that record" if inside else "its first batch"
        if inside and _placed(entry):
            place = look.say("step {placed}, at which the load resumes", placed=_placed(entry)["step"])
        else:
            place = "the step at which the load resumes, which the entry does not name" if inside else "that step"
        if basis == "same_step":
            # `previous_attempt` is here the attempt whose record stands at the compared step.
            said = look.say(batch + " is not the one attempt {previous} drew at " + place,
                            previous=entry.get("previous_attempt"))
        elif basis == "lookup":
            said = "the earlier records hold no batch hash at " + place
        else:
            said = batch + " is not the one the earlier records hold at " + place
        said += look.say(" (finding {finding}, basis {basis})", finding=entry.get("finding"), basis=basis)
        if _guide._whole(entry.get("matched_step")) is None:
            said += "; no recorded step holds that batch"
        elif basis == "lookup":
            # With nothing at the compared step, `previous_attempt` is the attempt that drew the matched batch.
            drawn = batch if inside else "the first batch of attempt {attempt}"
            said += look.say("; attempt {previous} drew " + drawn + " at step {matched}, {apart} step(s) away",
                             previous=entry.get("previous_attempt"), attempt=entry.get("attempt"),
                             matched=entry.get("matched_step"), apart=entry.get("batches_apart"))
        else:
            said += look.say("; the earlier records hold that batch at step {matched}, {apart} step(s) away, and the"
                             " entry does not name the attempt that drew it", matched=entry.get("matched_step"),
                             apart=entry.get("batches_apart"))
        told.append(_opening(look, entry) + said + ".")
    return {
        "summary": _where(look) + " " + " ".join(told),
        "facts": _facts(look),
        "measured": [look.measured("batch hashes around the resume", status="unavailable",
                                   note="The hashes of the other steps are on the step records (data.batch_hash) and"
                                        " not in this evidence.")],
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            step, step, "immediate",
            "The batch hash at the first step of an attempt that resumed is compared with what the earlier attempts"
            " drew: at the same step where they recorded it (basis same_step), else among the steps they did record"
            " (basis lookup). The finding reads repeated where the batch was drawn at an earlier step, skipped where at"
            " a later one, and differs where nowhere. A checkpoint loaded on a later record of an attempt, after which"
            " the loader drew a batch the run drew before, is compared in the same way at the step the load resumes at"
            " (position).",
            _JUDGED_AT + "Later batches are not compared."),
        "scope_limit": "One batch hash for each entry, compared with the hashes the same rank recorded before it." + _SCOPE + " A resume without a batch hash, or whose hashes are of two encodings, is"
                       " listed as not checked.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": "Compare the sampler's position, pass number and seed in the checkpoint with those the loader"
                      " had at the resumed attempt's first step, for each resume listed, before changing the loader or"
                      " the checkpoint.",
            "inspect": ["changes", "resumes", "note"],
            "what_it_separates": "A batch of an earlier step is consistent with a data position that was not"
                                 " restored; a batch of a later step is consistent with a position saved ahead of the"
                                 " model; a batch found nowhere is consistent with another order or seed.",
        },
        "cannot_conclude": [
            "The incident is an observation: a loader that is meant to start a new order at a resume reads the same.",
            "One batch is compared for each resume: the batches after it are not shown.",
            "A batch hash names a whole batch and does not say which samples were repeated or passed over.",
        ],
        "notes": notes,
    }


def _resume_incomplete(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, changes = look.step, _changes(look)
    notes = _cap(look, _data_checks.CHANGES_LISTED)
    told = []
    for entry in changes:
        source, findings = entry.get("source"), entry.get("findings")
        found = [f"{look.text(item.get('component'))} {look.text(item.get('finding'))}"
                 for item in (findings if isinstance(findings, list) else ()) if isinstance(item, Mapping)]
        said = _opening(look, entry) + look.say("{found}", found=found)
        if _inside(entry):
            said += ", judged from the manifest of that load"
            if entry.get("after_step") is True:
                said += ", which was recorded after the last step taken"
            elif _placed(entry):
                said += look.say(", which resumes at step {placed} (placed by {by})", placed=_placed(entry)["step"],
                                 by=_placed(entry).get("from"))
            else:
                said += ", whose place in the run the entry does not name"
        elif source == "save":
            if _guide._whole(entry.get("saved_after_step")) is None:
                said += ", judged from the last save before it, which was taken before the first step of its session"
                notes.append(look.say("The save that attempt {attempt} is judged from was taken before the first step"
                                      " of its session (saved_after_step is null), so no step is named as its place.",
                                      attempt=entry.get("attempt")))
            else:
                said += look.say(", judged from the last save before it, which followed step {saved}",
                                 saved=entry.get("saved_after_step"))
        elif source == "load":
            said += ", judged from the manifest of the checkpoint load recorded at that step"
        else:
            said += ", judged without a recorded load or save"
            notes.append(look.say("No checkpoint load or save was recorded for attempt {attempt}: only the optimizer"
                                  " snapshot at its first step and the loss scale were compared.",
                                  attempt=entry.get("attempt")))
        if any(isinstance(item, Mapping) and item.get("finding") == "not_identified"
               for item in (findings if isinstance(findings, list) else ())):
            notes.append(look.say("The checkpoint of attempt {attempt} carries no identity for its model"
                                  " (not_identified): which weights were loaded is not shown, and none is assumed.",
                                  attempt=entry.get("attempt")))
        told.append(said + ".")
    return {
        "summary": _where(look) + " " + " ".join(told),
        "facts": _facts(look),
        "measured": [look.measured("the checkpoint manifests of the run", status="unavailable",
                                   note="The manifests are on the step records (checkpoint) and not in this"
                                        " evidence.")],
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            step, step, "immediate",
            "An attempt that resumed is judged at its first record: from the manifest of the load recorded there, else"
            " from the last save recorded before that step, else from the optimizer snapshot and the loss scale alone."
            " A component the manifest does not hold reads missing. A checkpoint loaded on a later record of an attempt"
            " is judged at that record from its own manifest.",
            "An entry's step is the first step of a resumed attempt, or the record that carries a load made inside an"
            " attempt; position is the step such a load resumes at. saved_after_step is the last step the save"
            " followed, and it can lie well before the resume and before the record the save was written with; the"
            " steps between the save and the resume are not shown to have been trained again."),
        "scope_limit": "What a checkpoint manifest, an optimizer snapshot or a loss scale says of each resume." + _SCOPE
                       + " A load whose folder was not read, or a resume with nothing recorded, is listed as not"
                       " checked. The contents of the tensors are not compared here.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": "Read what the checkpoint of each resume listed holds and what the loop loads from it, component"
                      " by component as the findings name them, before changing the checkpoint or the resume.",
            "inspect": ["changes", "resumes", "note"],
            "what_it_separates": "A component the checkpoint does not hold is consistent with a save that leaves it"
                                 " out; a component it holds that reads reset after the load is consistent with a loop"
                                 " that does not load it.",
        },
        "cannot_conclude": [
            "The incident is an observation: a component left out or reset on purpose reads the same.",
            "A save that was judged in place of a load does not show which checkpoint the attempt loaded.",
            "A missing component does not show that training went wrong after the resume.",
        ],
        "notes": notes,
    }


def _resume_config_mismatch(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, changes = look.step, _changes(look)
    notes = _cap(look, _config_checks.CHANGES_LISTED)
    told = []
    for entry in changes:
        checkpoint = entry.get("checkpoint") if isinstance(entry.get("checkpoint"), Mapping) else None
        differences = entry.get("differences")
        fields = [item.get("field") for item in (differences if isinstance(differences, list) else ())
                  if isinstance(item, Mapping)]
        counted = _guide._whole(entry.get("differences_count"))
        more = (counted if counted is not None and counted >= len(fields) else len(fields)) - _guide._LIST_LIMIT
        said = look.say("Attempt {attempt} of rank {rank} loaded a checkpoint at step {step} whose saved"
                        " configuration differs from the current one in {count} of {compared} fields compared"
                        " ({fields}", attempt=entry.get("attempt"), rank=entry.get("rank"), step=entry.get("step"),
                        count=entry.get("differences_count"), compared=entry.get("fields_compared"),
                        fields=fields[:_guide._LIST_LIMIT])
        said += (look.say(" and {more} more", more=more) if fields and more > 0 else "") + ")"
        if checkpoint is None:
            said += "; the load names no checkpoint"
            notes.append(look.say("The load of attempt {attempt} at step {step} names no checkpoint: which save its"
                                  " configuration belongs to is not shown, and none is assumed.",
                                  attempt=entry.get("attempt"), step=entry.get("step")))
        elif _guide._whole(checkpoint.get("after_step")) is None:
            said += look.say("; the checkpoint {name} of attempt {saved} names no step that its save followed",
                             name=checkpoint.get("id"), saved=checkpoint.get("attempt"))
            notes.append(look.say("The checkpoint loaded by attempt {attempt} at step {step} carries no after_step: a"
                                  " save taken before the first step and a save that names no step read the same"
                                  " here, so no step is given for it.", attempt=entry.get("attempt"),
                                  step=entry.get("step")))
        else:
            said += look.say("; the checkpoint {name} was saved after step {after} of attempt {saved}",
                             name=checkpoint.get("id"), after=checkpoint.get("after_step"),
                             saved=checkpoint.get("attempt"))
        for key, which in (("only_saved", "only the save has"), ("only_current", "only the current run has")):
            if isinstance(entry.get(key), list) and entry[key]:
                notes.append(look.say("Fields that " + which + " ({fields}) were not compared for attempt {attempt}.",
                                      fields=entry[key], attempt=entry.get("attempt")))
        told.append(said + ".")
    held = look.evidence.get("resume_config") if not look.all_ranks else None
    if isinstance(held, Mapping):
        loads = held.get("loads") if isinstance(held.get("loads"), list) else []
        states = [load.get("state") for load in loads if isinstance(load, Mapping)]
        compared, unread = _guide._whole(held.get("loads_compared")), _guide._whole(held.get("loads_unavailable"))
        judged = compared + unread if compared is not None and unread is not None else None
        cut = ""
        if judged is not None and judged > len(states):
            cut = look.say(" The block lists the last {listed} of the {judged} loads judged", listed=len(states),
                           judged=judged)
        elif len(states) > _guide._LIST_LIMIT:
            cut = look.say(" The block lists {listed} loads", listed=len(states))
        if cut:
            cut += (look.say("; the first {limit} of them are shown", limit=_guide._LIST_LIMIT)
                    if len(states) > _guide._LIST_LIMIT else "") + "."
        block = look.measured("evidence.resume_config",
                              {"saves": held.get("saves"), "loads_compared": held.get("loads_compared"),
                               "loads_unavailable": held.get("loads_unavailable"), "states": states},
                              note=("The state of each load shown" if cut else "Every load's state")
                                   + ": differs is in this incident; weights_only is a load of weights alone, which is"
                                   " compared and never reported; unavailable was not compared." + cut)
        if "unavailable" in states:
            notes.append(look.say("{count} load(s) read unavailable in the resume_config block: their configuration"
                                  " was not compared.", count=states.count("unavailable")))
    else:
        block = look.measured("evidence.resume_config", status="missing",
                              note="An all-ranks document carries no resume_config block, so the loads that were"
                                   " compared and not reported are not listed here." if look.all_ranks else
                                   "The document carries no resume_config block.")
    return {
        "summary": _where(look) + " " + " ".join(told),
        "facts": _facts(look),
        "measured": [block],
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            step, step, "immediate",
            "A checkpoint load recorded with its saved and its current configuration is compared at the load, field"
            " by field over the fields both hold. A difference declared as allowed at the load is listed apart and not"
            " reported, and a load of weights alone is compared and never reported.",
            "Each entry's step is the step at which the load was recorded. The checkpoint's after_step is the last"
            " step its save followed, and it is not the step of the load."),
        "scope_limit": "The configuration fields that both the save and the current run recorded." + _SCOPE
                       + " A field that only one of them holds is listed and not compared. A load without a saved"
                       " configuration is listed as not checked.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": "Read each field listed under differences with its saved and its current value and decide"
                      " whether the change was meant, before changing the configuration or declaring the difference"
                      " as allowed.",
            "inspect": ["changes", "resumes", "note", "evidence.resume_config"],
            "what_it_separates": "A field changed on the command line or in a file for the resume is consistent with"
                                 " an intended change; a field nobody set is consistent with a default that moved"
                                 " between the two runs of the code.",
        },
        "cannot_conclude": [
            "The incident is an observation: a configuration changed on purpose reads the same.",
            "Only fields that both sides recorded are compared: the others are not shown to be equal.",
            "A difference in configuration does not show that the state loaded was wrong.",
        ],
        "notes": notes,
    }


_FORMS = {
    ("resume_lr_change", None): _resume_lr_change,
    ("resume_data_mismatch", None): _resume_data_mismatch,
    ("resume_incomplete", None): _resume_incomplete,
    ("resume_config_mismatch", None): _resume_config_mismatch,
}

_HYPOTHESES = {
    ("resume_lr_change", None): (
        ("scheduler_restarted", "The scheduler's state may not have been loaded, so that it started again."),
        ("schedule_changed", "The schedule or its length may have been set otherwise for the resumed attempt."),
        ("meant_restart", "The restart may be meant to change the learning rate."),
    ),
    ("resume_data_mismatch", None): (
        ("position_not_restored", "The data position may not have been saved or restored."),
        ("seed_or_order", "The seed or the order of the loader may differ between the attempts."),
        ("saved_at_other_step", "The data position in the checkpoint may belong to another step than the model's."),
        ("meant_new_order", "The loader may be meant to start a new order at a resume."),
    ),
    ("resume_incomplete", None): (
        ("not_saved", "The component may never have been written into the checkpoint."),
        ("not_loaded", "The loop may not load a component that the checkpoint holds."),
        ("left_out_on_purpose", "The component may be left out or reset on purpose, as when only weights are kept."),
    ),
    ("resume_config_mismatch", None): (
        ("changed_for_resume", "The configuration may have been changed on purpose for the resumed attempt."),
        ("default_moved", "A default may differ between the code that saved and the code that resumed."),
        ("other_checkpoint", "The checkpoint that was loaded may belong to another run or another configuration."),
    ),
}
