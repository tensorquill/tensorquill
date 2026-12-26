"""The guidance forms of the kinds that read what a run trained on: `data_stalled`, `epoch_order_repeated`,
`loss_mask_empty`, `duplicate_batches`, the three packed-sequence kinds, `reply_terminator_masked`, and
`batch_plan_mismatch`, which has one form for each of its four categories under the key `(kind, category)`.

None of these incidents carries a batch block, so no batch of another step or kind is shown with one. What an incident
counts stays in its own unit: microbatches, rows, examples or updates. Token counts in the `batch_plan` block describe
the run and are never a planned amount. An update that was attempted is not an update that was applied: the block's
`updates` keeps applied, skipped, partly skipped and unknown apart, and it is shown whole. A total that fell short is
said only of the incident the detector raised at a clean end; a run that is open, was interrupted or lost records reads
pending or unavailable and is never called short. Where the count of updates before a session was not taken, the
incident's `observed` is said to be the least there can have been, and no count is filled in.

Imports `evidence_guidance_common` and the detectors' constants."""

from __future__ import annotations

from typing import Any, Mapping

from . import data_checks as _data_checks
from . import evidence_batch as _ev_batch
from . import evidence_guidance_common as _guide
from . import reply_terminator as _reply


_ONE_RANK = "Nothing here is summed or compared across ranks."
_FIRST_ONLY = "The incident is the first one found for this kind on the rank; later ones are not listed."


def _through(timing: dict[str, Any], incident: Mapping[str, Any]) -> dict[str, Any]:
    return {**timing, "through_step": _guide._whole(incident.get("through_step"))}


def _data_stalled(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    reason, through, run = incident.get("reason"), incident.get("through_step"), _data_checks.DATA_STALL_STEPS
    notes = []
    counts = _data_checks._stall_counts(incident)
    mixed = reason in ("no_batch", "same_batch") and counts is not None
    none, again = counts or (0, 0)
    drawn = ("again the batch last drawn before it" if mixed or reason == "same_batch"
             else "the batch of the record before it again")
    if mixed and reason == "no_batch":
        summary = look.say("From step {step} through step {through}, {run} records in a row drew no new batch: {none}"
                           " drew no batch and {again} drew again the batch last drawn before the run.", step=step,
                           through=through, run=none + again, none=none, again=again)
        dated = look.say("Step {step}, the first record of the run, drew no batch.", step=step)
        notes.append(look.say("The incident names no batch hash: its first record drew no batch. The batch that {again}"
                              " of its records drew again is on the step records (data.batch_hash).", again=again))
    elif reason == "same_batch":
        if mixed:
            summary = look.say("From step {step} through step {through}, {run} records in a row drew no new batch:"
                               " {again} drew again the batch last drawn before the run (batch hash {digest}) and {none}"
                               " drew no batch.", step=step, through=through, run=none + again, again=again,
                               digest=incident.get("batch_hash"), none=none)
        else:
            summary = look.say("From step {step} through step {through}, {run} records in a row each drew again the"
                               " batch last drawn before the run (batch hash {digest}).", step=step, through=through,
                               run=run, digest=incident.get("batch_hash"))
        dated = look.say("Step {step}, the first record of the run, drew again the batch last drawn before the run; the"
                         " incident does not name the step that drew it first.", step=step)
    elif reason == "no_batch":
        summary = look.say("From step {step} through step {through}, {run} records in a row drew no batch.", step=step,
                           through=through, run=run)
        dated = look.say("Step {step} is the first record of the run that drew no batch.", step=step)
        notes.append("The incident carries no batch hash: its records drew no batch. It does not show whether the"
                     " records before it carried batch hashes, so whether a batch drawn again could have been seen is"
                     " not known from it.")
    else:
        summary = look.say("A stalled loader was recorded from step {step} through step {through} with the reason"
                           " {reason}, which this version does not describe.", step=step, through=through, reason=reason)
        dated = "The incident's reason is not one this version describes."
    return {
        "summary": summary,
        "facts": _guide._facts(look, notes, ("rule that was met", "reason"),
                               ("record that completed the run", "through_step"),
                            ("hash of the batch drawn again", "batch_hash"),
                            ("records of the run that drew no batch and that drew a batch again", "by_reason")),
        "measured": [look.measured("batch counts and hashes of the steps around the run", status="unavailable",
                                   note="They are on the step records (data.batches, data.batch_hash) and not in this"
                                        " evidence.")],
        "entities": _guide._entities(look),
        "timing": _through(_guide._timing(
            step, _guide._whole(through), "confirmation_streak",
            look.say("A record that drew no batch, or that drew " + drawn + ", counts toward a run, and {run} such"
                     " records in a row are reported (DATA_STALL_STEPS={run}). A record without data notes, or one that"
                     " draws another batch, ends the run, and batch hashes of two encodings are not compared.", run=run),
            dated + look.say(" Step {through} is the record that completed the run; nothing after it was read for this"
                             " kind.", through=through)), incident),
        "scope_limit": "One rank's data notes. A batch drawn again is seen only where the records carry a batch hash;"
                       " without one, only records that drew no batch are judged. " + _FIRST_ONLY + " " + _ONE_RANK
                       + " " + _guide._NO_ATTEMPT,
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Print what the loader yields over five iterations around step {step}, outside the"
                               " model's step, and compare the sample identities of the batches, before changing the"
                               " loader or the loop.", step=step),
            "inspect": ["reason", *(["by_reason"] if mixed else []), "through_step", "batch_hash",
                        "the step records' data.batches and data.batch_hash"],
            "what_it_separates": "A loader that yields the same batch, or none, on its own is consistent with the"
                                 " sampler or the dataset; a loader that advances while the loop trains on one batch"
                                 " is consistent with the loop holding on to a batch.",
        },
        "cannot_conclude": [
            "One rank's stall does not show that the other ranks stalled.",
            "The records do not tell a run that is meant to train on one batch from a loader that stopped advancing.",
            "Nothing is shown of the steps after the run was found.",
        ],
        "notes": notes,
    }


def _epoch_order_repeated(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    epoch, previous, through = incident.get("epoch"), incident.get("previous_epoch"), incident.get("through_step")
    compared = incident.get("batches_compared")
    notes = []
    for field, which in (("sampler_epoch", epoch), ("previous_sampler_epoch", previous)):
        if incident.get(field) is None:
            notes.append(look.say("No sampler epoch was recorded for pass {which} ({field} is null), so the records do"
                                  " not show whether the sampler was told of the new pass.", which=which, field=field))
    if incident.get("shuffle") is None:
        notes.append("The records do not say whether the loader shuffles (shuffle is null); a pass recorded with"
                     " shuffle false would not have been compared.")
    return {
        "summary": look.say("Pass {epoch}, which begins at step {step}, drew its first {compared} batches in the order"
                            " in which pass {previous} drew them.", epoch=epoch, step=step, compared=compared,
                            previous=previous),
        "facts": _guide._facts(look, notes, ("pass that repeats", "epoch"), ("pass it repeats", "previous_epoch"),
                            ("positions compared and equal", "batches_compared"), ("shuffle as recorded", "shuffle"),
                            ("sampler epoch of the pass", "sampler_epoch"),
                            ("sampler epoch of the pass before", "previous_sampler_epoch"),
                            ("step at which the match was complete", "through_step")),
        "measured": [look.measured("batch hashes of the two passes", status="unavailable",
                                   note="They are on the step records (data.batch_hash, data.epoch) and not in this"
                                        " evidence.")],
        "entities": _guide._entities(look),
        "timing": _through(_guide._timing(
            step, _guide._whole(through), "confirmation_streak",
            look.say("A pass is compared with the pass numbered just before it, position by position from its start,"
                     " over at most {most} positions. It is reported once {least} positions, or every position of a"
                     " shorter pass before it, matched with no mismatch and with at least two different batches among"
                     " them (ORDER_MIN_BATCHES={least}, ORDER_COMPARE={most}). A pass recorded with shuffle false is"
                     " not compared.", most=_data_checks.ORDER_COMPARE, least=_data_checks.ORDER_MIN_BATCHES),
            look.say("Step {step} is the first step of pass {epoch}; the match was complete at step {through}, after"
                     " {compared} positions, and no later position was compared.", step=step, epoch=epoch,
                     through=through, compared=compared)), incident),
        "scope_limit": "One rank's batch hashes at the start of two passes numbered one after the other. A pass whose"
                       " records carry no batch hash or no pass number is not compared, and one batch drawn over and"
                       " over is data_stalled's. " + _FIRST_ONLY + " " + _ONE_RANK + " " + _guide._NO_ATTEMPT,
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Compare sampler_epoch with previous_sampler_epoch and read the first sample identities"
                               " of pass {previous} and of pass {epoch} where the loop begins a pass, before changing"
                               " the sampler or its seed.", previous=previous, epoch=epoch),
            "inspect": ["epoch", "previous_epoch", "batches_compared", "shuffle", "sampler_epoch",
                        "previous_sampler_epoch"],
            "what_it_separates": "Equal sampler epochs are consistent with a sampler that was not told of the new"
                                 " pass; sampler epochs that differ with an equal order are consistent with a seed"
                                 " that is set again at each pass.",
        },
        "cannot_conclude": [
            "Only the first positions were compared: the rest of the two passes is not shown to be equal.",
            "A loader that is meant to keep its order, and does not record shuffle as false, reads the same.",
            "Nothing follows for a rank or a pass whose records carry no batch hash.",
        ],
        "notes": notes,
    }


def _loss_mask_empty(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    scope, covered = incident.get("scope"), incident.get("ranks_covered")
    listed = incident.get("microbatches") if isinstance(incident.get("microbatches"), list) else []
    common = scope == "update" and covered is not None
    notes = []
    if scope == "update" and covered is not None:
        summary = look.say("At step {step} every microbatch of the update held no loss target on each of the {covered}"
                           " ranks expected.", step=step, covered=covered)
        limit = ("The update is called empty across ranks: every expected rank reported all of its microbatches empty"
                 " with every microbatch counted. The token counts and microbatches shown are one rank's.")
    elif scope == "update":
        summary = look.say("At step {step} every microbatch of the update ({counted} of {batches} counted) held no"
                           " loss target, on a run whose records give a world size of {world}.", step=step,
                           counted=incident.get("batches_counted"), batches=incident.get("batches"),
                           world=incident.get("world_size"))
        limit = "The update is called empty for a run of one rank, with every microbatch of the step counted."
    elif scope == "rank_step":
        summary = look.say("At step {step} every microbatch of this rank ({counted} of {batches} counted) held no loss"
                           " target.", step=step, counted=incident.get("batches_counted"),
                           batches=incident.get("batches"))
        limit = ("The finding is this rank's step: scope rank_step does not say that the other ranks' microbatches of"
                 " the update held no target.")
    else:
        summary = look.say("At step {step}, {empty} of {batches} microbatch(es) held input tokens that are not padding"
                           " and no loss target (scope {scope}).", step=step, empty=incident.get("zero_loss_batches"),
                           batches=incident.get("batches"), scope=scope)
        limit = ("The finding is of single microbatches: scope microbatch does not say that the rank's step or the"
                 " update held no target.")
    if incident.get("coverage_complete") is False:
        notes.append(look.say("coverage_complete is false: the targets of {counted} of {batches} microbatches of step"
                              " {step} were counted, so the others are shown neither to hold targets nor to hold"
                              " none.", counted=incident.get("batches_counted"), batches=incident.get("batches"),
                              step=step))
    return {
        "summary": summary + look.say(" {affected} step(s) through step {through} had " + (
            "every microbatch of the update empty on every expected rank." if common else "such a microbatch."),
            affected=incident.get("steps_affected"), through=incident.get("through_step")),
        "facts": _guide._facts(look, notes,
            ("how far the finding reaches", "scope"),
            ("last step with every expected rank's update empty" if common else "last step with an empty microbatch",
             "through_step"),
            ("steps with every expected rank's update empty" if common else "steps with an empty microbatch",
             "steps_affected"), ("microbatches of the first step", "batches"),
            ("microbatches whose targets were counted", "batches_counted"),
            ("microbatches without a target at the first step", "zero_loss_batches"),
            ("microbatches without a target over all steps, on the incident's rank alone" if common else
             "microbatches without a target over all steps", "total_empty_microbatches"),
            ("every microbatch of the first step counted", "coverage_complete"),
            ("every microbatch of the first step empty", "all_microbatches_empty"),
            ("whole update empty at the first step", "entire_update_empty"), ("rank", "rank"),
            ("world size as recorded", "world_size"), ("input tokens of the first step", "step_input_tokens"),
            ("padding tokens of the first step", "step_pad_tokens"),
            ("tokens that are not padding", "step_non_pad_tokens"), ("loss targets of the first step", "step_loss_tokens"),
            ("label convention", "label_convention"), ("dataset revision", "dataset_revision"),
            ("dataset revisions", "dataset_revisions"), ("dataset", "dataset"),
            ("the empty microbatches of the first step", "microbatches"), ("steps with every microbatch empty", "all_empty_steps"),
            ("ranges of those steps", "all_empty_step_ranges"),
            ("a later step had every microbatch empty", "any_all_microbatches_empty"),
            ("first such later step", "first_all_empty_step"),
            ("its empty microbatches", "first_all_empty_microbatches"),
            ("a later step had the whole update empty", "any_entire_update_empty"),
            ("first such later step of a whole update", "first_entire_update_empty_step"),
            ("ranks that reported the update empty", "ranks_covered")),
        "measured": look.scalars(),
        "entities": _guide._entities(look),
        "timing": _through(_guide._timing(
            step, step, "immediate",
            "A microbatch with input tokens that are not padding and no loss target is reported at its own step"
            " (records needed: 1); a microbatch of padding alone is not. Later steps with such a microbatch extend the"
            " incident. Across ranks an update is called empty only where every expected rank reports all of its"
            " microbatches empty with every one counted.",
            look.say("The first affected step and the detection step are the same record. The token counts and the"
                     " microbatches listed are those of step {step}; through_step, steps_affected and"
                     " total_empty_microbatches count the later steps too.", step=step)
            + (" Across ranks through_step and steps_affected are those of the steps at which every expected rank's"
               " update was empty" + (", and total_empty_microbatches is the incident's rank's alone"
                                      if "total_empty_microbatches" in incident else "") + "." if common else "")),
            incident),
        "scope_limit": limit + " Counts of tokens and targets as the loop gave them: no token and no text is read. A"
                       " step whose microbatches were not all counted is listed as not checked for the rest. "
                       + _guide._NO_ATTEMPT,
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Read the token ids and the labels of " + ("microbatch(es) {mbs}" if listed else
                               "the microbatches") + " at step {step}, under the label convention {convention}, and see"
                               " where the positions meant as targets were masked or cut off, before changing the"
                               " collator or the sequence length.", step=step,
                               mbs=[mb.get("mb") for mb in listed if isinstance(mb, Mapping)],
                               convention=incident.get("label_convention")),
            "inspect": ["scope", "microbatches", "step_input_tokens", "step_pad_tokens", "step_non_pad_tokens",
                        "step_loss_tokens", "label_convention", "coverage_complete"],
            "what_it_separates": "Targets that end where the sequence was cut are consistent with truncation; targets"
                                 " masked along the whole reply are consistent with the masking rule or its marker.",
        },
        "cannot_conclude": [
            "A scope of microbatch or rank_step does not show that the whole update had no loss target.",
            "The incident does not show a loss that is not finite: that is non_finite's to report.",
            "The counts say how many targets there were, not which text was masked.",
        ],
        "notes": notes,
    }


def _duplicate_batches(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    compared = _guide._wholes(incident.get("ranks_compared"))
    found, check = _guide._at(look.evidence, "kind_checks.duplicate_batches")
    check = check if found and isinstance(check, Mapping) else {}
    outside = [n for n in _guide._wholes(look.evidence.get("unknown_ranks")) if n not in compared]
    held = {key: check[key] for key in ("value", "note", "not_compared_ranks") if key in check}
    notes = []
    if outside:
        notes.append(look.say("Rank(s) {outside} are not among ranks_compared: their batches were not compared, and"
                              " they are not shown to have drawn batches of their own.", outside=outside))
    if isinstance(check.get("not_compared_ranks"), list) and check["not_compared_ranks"]:
        notes.append(look.say("The run's kind_checks lists rank(s) {ranks} as not compared.",
                              ranks=check["not_compared_ranks"]))
    return {
        "summary": look.say("At step {step} each of ranks {ranks} drew a batch that another rank reading a different"
                            " share of the data also drew; the incident does not say which of them drew the same"
                            " batch. {steps} step(s) were duplicated among the ranks compared ({compared}).", step=step,
                            ranks=incident.get("ranks"), steps=incident.get("duplicated_steps"),
                            compared=incident.get("ranks_compared")),
        "facts": _guide._facts(look, notes,
                               ("ranks that drew a batch another rank drew at the first duplicated step", "ranks"),
                            ("steps duplicated", "duplicated_steps"), ("ranks that were compared", "ranks_compared")),
        "measured": [look.measured("kind_checks.duplicate_batches", held, status="present" if check else "missing",
                                   note="The run's reading of what was compared across ranks."
                                        + _guide._cut(look, held, "kind_checks.duplicate_batches"))],
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            step, step, "cross_rank_join",
            look.say("Each rank's last {window} steps with a batch hash are compared at equal step numbers"
                     " (DUPLICATE_WINDOW={window}). Ranks recorded as reading the same share of the data are meant to"
                     " match and are not counted, and batch hashes of two encodings are not compared. The comparison"
                     " is the judge's beside a server and reaches this document through the run's status.",
                     window=_data_checks.DUPLICATE_WINDOW),
            look.say("Step {step} is the first duplicated step of the window compared; the incident counts the others"
                     " and does not list them, nor their ranks.", step=step)),
        "scope_limit": "The ranks listed are every rank of the first duplicated step that shares a batch with a rank"
                       " of another share, in one group or in several, and ranks_compared the ranks that were compared"
                       " at all. Ranks are joined by step number and never by attempt, so the incident"
                       " names no attempt. A rank outside ranks_compared was not compared.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Read how the dataset is divided among the ranks, the number of shares and each rank's"
                               " own share, and compare the first sample identities that ranks {ranks} drew at step"
                               " {step}, before changing the sampler.", ranks=incident.get("ranks"), step=step),
            "inspect": ["ranks", "duplicated_steps", "ranks_compared", "kind_checks.duplicate_batches"],
            "what_it_separates": "Every rank drawing the whole dataset in one order is consistent with a sampler that"
                                 " does not divide it; a match on some steps only is consistent with shares that"
                                 " overlap.",
        },
        "cannot_conclude": [
            "Ranks that were not compared are not shown to have drawn different batches.",
            "Ranks that are meant to read the same samples, and whose records do not say so, read the same as a"
            " duplicate.",
            "A batch hash names a whole batch: which samples the ranks share is not shown.",
        ],
        "notes": notes,
    }


_PACKED = {
    "packed_position_mismatch": (
        "Print the lengths or offsets beside the position ids of training microbatch {train_mb} at step {step} across"
        " its first sequence boundary and compare them with the declared {policy} policy, before changing the"
        " collator.",
        "Positions that run on across a boundary under a reset policy are consistent with a collator that does not"
        " start each sequence anew; positions shifted by one are consistent with a slice or a pad that moved them.",
        "The mismatch does not show that attention crossed a sequence boundary: the attention mask is not compared"
        " here."),
    "packed_first_token_supervised": (
        "Read the labels at each sequence start of training microbatch {train_mb} at step {step}, under the"
        " {alignment} alignment, and see whether the start of a later sequence is a loss target, before changing the"
        " collator or the loss.",
        "A target at the start of every later sequence is consistent with labels shifted across the boundary; a"
        " target at some starts only is consistent with boundaries that the collator and the loop place differently.",
        "The incident does not show by how much the loss changed."),
    "packed_padding_supervised": (
        "Read the token ids, the occupancy mask and the labels in the padded part of training microbatch {train_mb} at"
        " step {step} and see which padded places are loss targets, before changing the collator.",
        "Targets on every padded place are consistent with labels that were never masked there; targets on some are"
        " consistent with a padding token that is also a token of the text.",
        "The incident does not tell padding from a token of the text that shares its id."),
}


def _packed(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    action, separates, limit = _PACKED.get(look.kind, _PACKED["packed_position_mismatch"])
    notes: list[str] = []
    return {
        "summary": look.say("At step {step}, in training microbatch {train_mb} (microbatch {mb} of the step),"
                            " {violations} of the {checked} places compared broke the rule: {reason}."
                            " {affected} microbatch(es) are affected in all, with {total} such places.", step=step,
                            train_mb=incident.get("train_mb"), mb=incident.get("mb"),
                            violations=incident.get("violations"), checked=incident.get("checked"),
                            reason=incident.get("reason"), affected=incident.get("affected_microbatches"),
                            total=incident.get("total_violations")),
        "facts": _guide._facts(look, notes, ("rank", "rank"), ("attempt", "attempt"),
                               ("update skipped", "step_skipped"),
                            ("microbatch of the step", "mb"), ("training microbatch", "train_mb"),
                            ("declared position policy", "position_policy"), ("declared alignment", "alignment"),
                            ("places compared in the first microbatch", "checked"),
                            ("places that broke the rule in it", "violations"), ("the detector's reason", "reason"),
                            ("microbatches affected in all", "affected_microbatches"),
                            ("places that broke the rule in all", "total_violations")),
        "measured": [look.measured("the packed observation of the microbatch", status="unavailable",
                                   note="The lengths, offsets and counts of each microbatch are on the step records"
                                        " (data.packed) and not in this evidence.")],
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            step, step, "immediate",
            "Each training microbatch with a packed observation is compared on its own (records needed: 1). The first"
            " one that breaks the rule is the incident; later ones add to affected_microbatches and total_violations.",
            look.say("The first affected step and the detection step are the same record. checked and violations are"
                     " those of training microbatch {train_mb} at step {step}; the two totals count every affected"
                     " microbatch of the records judged.", train_mb=incident.get("train_mb"), step=step)),
        "scope_limit": "One rank's packed observations, compared with lengths or offsets that the loop gave apart from"
                       " the positions themselves. A microbatch whose layout, policy, positions, targets or padding"
                       " could not be read is listed as not checked and is never read as clean. The incident names the"
                       " first affected microbatch only. " + _ONE_RANK,
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say(action, train_mb=incident.get("train_mb"), step=step,
                               policy=incident.get("position_policy"), alignment=incident.get("alignment")),
            "inspect": ["mb", "train_mb", "position_policy", "alignment", "checked", "violations",
                        "affected_microbatches", "total_violations", "the step record's data.packed"],
            "what_it_separates": separates,
        },
        "cannot_conclude": [
            limit,
            "The incident does not say which places broke the rule, nor which later microbatches are affected.",
            "A microbatch listed as not checked is not shown to be clean.",
        ],
        "notes": notes,
    }


def _reply_terminator_masked(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    first = incident.get("first_microbatch")
    listed = incident.get("microbatches") if isinstance(incident.get("microbatches"), list) else []
    notes = []
    if len(listed) >= _reply.MAX_MICROBATCHES:
        notes.append(look.say("The incident lists at most {most} microbatches of its first step; more may be affected.",
                              most=_reply.MAX_MICROBATCHES))
    if "first_microbatch" not in incident:
        notes.append("The incident names no microbatch: the count of the step did not say which one held the masked"
                     " terminator.")
    return {
        "summary": look.say("At step {step}, {masked} of {eligible} replies whose content was trained ended on a"
                            " declared terminator that was not a loss target, under the declared policy {policy}; over"
                            " {affected} step(s) through step {through} it was {total} of {of}.", step=step,
                            masked=incident.get("masked"), eligible=incident.get("eligible"),
                            policy=incident.get("policy"), affected=incident.get("steps_affected"),
                            through=incident.get("through_step"), total=incident.get("total_masked"),
                            of=incident.get("total_eligible")),
        "facts": _guide._facts(look, notes, ("last step with a masked terminator", "through_step"),
                            ("steps with a masked terminator", "steps_affected"), ("rank", "rank"),
                            ("attempt", "attempt"), ("replies with a masked terminator at the first step", "masked"),
                            ("replies that could be judged at the first step", "eligible"),
                            ("replies whose terminator was a target at the first step", "supervised"),
                            ("first microbatch with a masked terminator", "first_microbatch"),
                            ("microbatches with a masked terminator at the first step", "microbatches"),
                            ("declared policy", "policy"), ("where a reply's end is read", "boundary"),
                            ("mask that marks the reply", "mask_key"), ("who shifts the labels", "shift"),
                            ("ignore index", "ignore_index"), ("declared terminators", "terminators"),
                            ("masked terminators over all steps", "total_masked"),
                            ("replies judged over the affected steps", "total_eligible"),
                            ("where the counts come from", "source")),
        "measured": look.scalars(),
        "entities": _guide._entities(look),
        "timing": _through(_guide._timing(
            step, step, "immediate",
            "Under the declared policy require, the first step with a reply that ends on a declared terminator which is"
            " not a loss target is the incident (records needed: 1); later affected steps extend it. A reply is judged"
            " only where it ends on a declared terminator that has a target position and its content is trained.",
            look.say("The first affected step and the detection step are the same record. masked, eligible and"
                     " supervised are the counts of step {step}; total_masked and total_eligible are summed over the"
                     " affected steps only.", step=step)), incident),
        "scope_limit": "Counts of reply endings that the loop gave for each microbatch; no text of a reply is read. A"
                       " reply that was cut, padded, excluded or in a microbatch without a target is counted apart and"
                       " not judged. Without a declared policy a masked terminator raises no incident and is listed as"
                       " not checked. " + _ONE_RANK,
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Read the last token ids and labels of one reply" + (" in microbatch {first}" if
                               "first_microbatch" in incident else "") + " at step {step}, with the declared"
                               " terminators, the ignore index and the place where the sequence was cut, and see what"
                               " masked the terminator, before changing the collator or the template.", first=first,
                               step=step),
            "inspect": ["masked", "eligible", "supervised", "first_microbatch", "microbatches", "terminators",
                        "ignore_index", "boundary", "shift"],
            "what_it_separates": "A terminator masked wherever the padding token has the same id is consistent with"
                                 " masking by that id; a terminator outside the marked reply is consistent with the"
                                 " template or the mask ending one token early.",
        },
        "cannot_conclude": [
            "The counts do not show that every reply of the data is affected.",
            "The incident does not say which replies, and no text is read.",
            "A masked terminator does not show how the trained model ends its replies.",
        ],
        "notes": notes,
    }


_TOKENS_NOTE = ("Token counts of the updates whose tokens were counted. They describe what was trained on: no plan"
                " declares a number of tokens, and none is compared with rows or examples.")


def _plan_measured(look: "_guide._Look", category: Any, notes: list[str]) -> list[dict[str, Any]]:
    """What the `batch_plan` block of the incident's own scope says beside it: the plan, the state of each category,
    the updates with every count kept apart, what was observed in each unit, and the short updates. For an incident
    across ranks the block is the run's comparison, which holds the launches and no count of updates."""
    block = look.block("batch_plan")
    if block is None:
        return [look.measured("evidence.batch_plan", status="missing",
                              note="The document carries no batch_plan block"
                                   + (" for this rank." if look.all_ranks and look.across is None else "."))]
    states = block.get("categories") if isinstance(block.get("categories"), Mapping) else {}
    out = [look.measured("evidence.batch_plan.categories",
                         {name: found.get("state") if isinstance(found, Mapping) else None
                          for name, found in list(states.items())[:_guide._LIST_LIMIT]},
                         note="The state of each category. They are judged apart, so one that could not be judged"
                              " hides no other.")]
    if look.across is not None:
        launches, name = block.get("launches"), "evidence.batch_plan.launches"
        shown = look.value(launches)
        count = len(launches) + (_guide._whole(block.get("launches_omitted")) or 0) if isinstance(launches, list) else 0
        out.append(look.measured(name, launches, status="present" if isinstance(launches, list) else "missing",
                                 note="The launches compared, each with its ranks, its world size and what its"
                                      " updates add up to."
                                      + (look.say(" Only {shown} of {count} are listed under ", shown=len(shown),
                                                  count=count) + name + "."
                                         if isinstance(shown, list) and len(shown) < count else "")
                                      + _guide._marks(look, launches, shown, name, top=False)))
        return out
    out.insert(0, look.measured("evidence.batch_plan.plan", block.get("plan"),
                                status="present" if isinstance(block.get("plan"), Mapping) else "missing",
                                note="The declared plan as the records hold it."
                                     + _guide._cut(look, block.get("plan"), "evidence.batch_plan.plan")))
    updates = block.get("updates") if isinstance(block.get("updates"), Mapping) else None
    total = states.get("total_updates") if isinstance(states.get("total_updates"), Mapping) else {}
    state = total.get("state")
    said = ("attempted counts every update that was attempted, whatever became of it: applied, skipped, partly_skipped"
            " and unknown are its outcomes among the recorded ones, and before_session the updates counted before the"
            " session.")
    if updates is not None and updates.get("before_session") is None:
        said += (" before_session is null: the count of updates before the session was not taken, so the block gives"
                 " no total.")
    if state in ("pending", "unavailable"):
        said += look.say(" The total reads {state}: it was not judged, and fewer updates than planned are no shortfall"
                         " while it reads so.", state=state)
        if category != "total_updates":
            notes.append(look.say("The plan's total of updates reads {state} in the batch_plan block: it was not"
                                  " judged, and no shortfall is reported.", state=state))
    out.append(look.measured("evidence.batch_plan.updates", updates, status="present" if updates is not None else
                             "missing", note=said + _guide._cut(look, updates, "evidence.batch_plan.updates")))
    observed = block.get("observed") if isinstance(block.get("observed"), Mapping) else None
    units = {key: value for key, value in observed.items() if key != "tokens"} if observed else None
    out.append(look.measured("evidence.batch_plan.observed", units,
                             status="present" if observed is not None else "missing",
                             note="What the recorded updates add up to in each unit; null where some update's count"
                                  " is not known." + _guide._cut(look, units, "evidence.batch_plan.observed")))
    tokens = observed.get("tokens") if observed is not None else None
    out.append(look.measured("evidence.batch_plan.observed.tokens", tokens,
                             status="present" if isinstance(tokens, Mapping) else "missing",
                             note=_TOKENS_NOTE + _guide._cut(look, tokens, "evidence.batch_plan.observed.tokens")))
    out.append(look.measured("evidence.batch_plan.tails", block.get("tails"),
                             status="present" if isinstance(block.get("tails"), Mapping) else "missing",
                             note="Short updates whose pass is known to have ended there (legitimate) and those that"
                                  " nothing settles (unresolved). Neither is a mismatch."
                                  + _guide._cut(look, block.get("tails"), "evidence.batch_plan.tails")))
    return out


def _lower_bounds(look: "_guide._Look", block: Mapping[str, Any] | None, observed: int | None) -> list[str]:
    """Why a total above the plan is only the least there can have been; none where the count is borne out.

    The incident says so itself with `lower_bound`, written where it is made. Without the key, as in a report from a
    judge that did not write it, the count is borne out where two things hold. The incident's `observed` is not below
    its step number, so no step number before it was passed over without a record. And the block's `updates.attempted`
    equals the detector's own count, `categories.total_updates.compared`, in a block that speaks for the incident: one
    session's (its `before_session` and `recorded` add up to `attempted`), or one in which every update counted has a
    record (`recorded` equals `attempted`), as where a later attempt went on from the incident's. The block names no
    attempt and describes the newest, so a block that is neither says nothing of an earlier attempt's count."""
    found = []
    if look.incident.get("lower_bound") is True:
        found.append("lower_bound is true on the incident: a step number before it has no record, or its attempt's"
                     " count before the session was not judged, so observed is the least number of updates there can"
                     " have been, a lower bound.")
    if look.step is not None and observed is not None and observed < look.step:
        found.append(look.say("observed ({observed}) is below what step {step} gives: step numbers before it have no"
                              " record, and each of them can only add to the count, so observed is the least number"
                              " of updates there can have been, a lower bound.", observed=observed, step=look.step))
    updates = block.get("updates") if block is not None and isinstance(block.get("updates"), Mapping) else {}
    states = block.get("categories") if block is not None and isinstance(block.get("categories"), Mapping) else {}
    total = states.get("total_updates") if isinstance(states.get("total_updates"), Mapping) else {}
    before, attempted, recorded, compared = (_guide._whole(held) for held in (
        updates.get("before_session"), updates.get("attempted"), updates.get("recorded"), total.get("compared")))
    if "before_session" in updates and updates["before_session"] is None:
        found.append("before_session is null in the batch_plan block: the count of updates before the session was not"
                     " known, or the step numbers did not bear it out. observed is then the least number of updates"
                     " there can have been, a lower bound, and no earlier count is filled in.")
    elif None in (before, attempted, recorded, compared):
        found.append("The document carries no count of updates for this rank's batch plan, so whether observed is an"
                     " exact count or the least there can have been is not shown.")
    elif attempted != compared:
        found.append(look.say("The batch_plan block shows {before} updates before the session and {attempted} attempted"
                              " in all, where the detector's own count is {compared}: the count before the session was"
                              " shown and not taken, so observed is the least number of updates there can have been, a"
                              " lower bound.", before=before, attempted=attempted, compared=compared))
    elif attempted not in (before + recorded, recorded):
        found.append(look.say("The batch_plan block is the newest attempt's: it counts {attempted} updates attempted,"
                              " {before} of them before its session, against {recorded} recorded. It does not show"
                              " whether the count of the incident's own attempt was whole, so observed is said as the"
                              " least number of updates there can have been, a lower bound.", attempted=attempted,
                              before=before, recorded=recorded))
    return found


def _batch_plan(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    category, across = incident.get("category"), look.across is not None
    planned, observed = _guide._whole(incident.get("planned")), _guide._whole(incident.get("observed"))
    unit = incident.get("unit")
    notes: list[str] = []
    measured = _plan_measured(look, category, notes)
    where = (look.say("At step {step} of launch {launch}, across ranks {ranks},", step=step,
                      launch=incident.get("launch"), ranks=incident.get("ranks")) if across else
             look.say("At step {step} of attempt {attempt},", step=step, attempt=incident.get("attempt")))
    affected = look.say(" {affected} update(s) are counted as affected.", affected=incident.get("affected_updates"))
    more = planned is not None and observed is not None and observed > planned
    timing = _guide._timing(
        step, step if more else None, "immediate" if more else "unknown",
        "An update that holds more than planned is judged at its own record. One that holds less is judged at its"
        " own record where the tail policy allows no short update, and otherwise only once a later record shows that"
        " its pass over the data went on; a short update whose pass ended there is legitimate, and one that nothing"
        " settles is listed as not checked.",
        look.say("The incident is dated at the update itself, step {step}.", step=step)
        + ("" if more else " Where it was judged from a later record, the incident does not name that record."))
    inspect = ["category", "reason", "planned", "observed", "unit", "affected_updates", "evidence.batch_plan"]
    if category == "grouping":
        reason = incident.get("reason")
        if isinstance(reason, str) and reason.startswith("the update holds"):
            words = (" the update held {observed} training microbatch(es) where the plan has {planned} under the tail"
                     " policy {tail}: {reason}.")
        else:
            words = (" the detector reports: {reason}; its observed is {observed} microbatch(es) where the plan has"
                     " {planned} for an update under the tail policy {tail}, and this guidance does not say that an"
                     " update held them.")
        summary = where + look.say(words, observed=incident.get("observed"), planned=incident.get("planned"),
                                   tail=incident.get("tail"), reason=reason) + affected
        limit = ("The training microbatches of each update against the plan, on one rank: grouping is never judged"
                 " across ranks. A short update is legitimate only where its pass is known to have ended there; the"
                 " end of the run alone does not make it so. An update whose count of microbatches is not known is"
                 " listed as not checked. Whether a dropped group's gradients were cleared is not observed.")
        action = look.say("Compare the training microbatches of the updates around step {step} with the plan's"
                          " {planned} and its tail policy {tail}, and with where each pass over the data ended, before"
                          " changing the accumulation or the loader.", step=step, planned=incident.get("planned"),
                          tail=incident.get("tail"))
        separates = ("A short update in the middle of a pass is consistent with the loop stepping at another count"
                     " than planned; a short update where a pass ends is consistent with a tail that the policy does"
                     " not expect.")
        cannot = ["A different grouping does not show that the rows or examples of an update changed.",
                  "Nothing follows for the other ranks: grouping is judged on each rank alone.",
                  "An update listed as not checked is not shown to match the plan."]
        inspect.insert(4, "tail")
    elif category == "units":
        if across:
            shares = incident.get("by_rank") if isinstance(incident.get("by_rank"), Mapping) else {}
            summary = where + look.say(" the {unit} of the update add up to {observed} where the job's plan has"
                                       " {planned} ({by_rank}): {reason}.", unit=unit,
                                       observed=incident.get("observed"), planned=incident.get("planned"),
                                       by_rank=[look.say("rank {rank}: {count}", rank=rank, count=count)
                                                for rank, count in shares.items()],
                                       reason=incident.get("reason")) + affected
            timing = _guide._timing(step, step, "cross_rank_join",
                                    "Under a plan for the whole job, the ranks' rows and examples of an update are"
                                    " added up once every rank of the launch's world size gave that update. Ranks are"
                                    " joined by launch and step, never by attempt.",
                                    look.say("Step {step} is the first update whose sum differs from the plan.",
                                             step=step)
                                    + ("" if more or planned is None or observed is None else
                                       " Where it was judged from a later record, the incident does not name that"
                                       " record, and detected_at_step is the update's own step."))
            limit = ("The sum over the ranks of one launch. An update that lacks a rank is not summed, and ranks that"
                     " read the same samples, or whose samples no hash names, are not added up: each is listed as not"
                     " checked. The incident names no attempt.")
            inspect.insert(4, "by_rank")
        else:
            summary = where + look.say(" the update held {observed} {unit} where the plan has {planned}: {reason}.",
                                       observed=incident.get("observed"), unit=unit, planned=incident.get("planned"),
                                       reason=incident.get("reason")) + affected
            limit = ("One rank's count of its own updates, under a plan for each rank or a job of one rank. An update"
                     " with a microbatch whose count nothing states is listed as not checked.")
        limit += (" Rows and examples are the only units a plan declares and the only ones compared; a row is not an"
                  " example, and token counts are descriptions that are compared with nothing.")
        action = look.say("Compare the {unit} of the updates around step {step} with the plan's {planned}, and with"
                          " the loader's batch size, what it does with a short last batch and how it packs examples"
                          " into rows, before changing the loader or the plan.", unit=unit, step=step,
                          planned=incident.get("planned"))
        separates = ("A count that differs on every update is consistent with a batch size other than planned; one"
                     " that differs where a pass ends is consistent with a short last batch; rows that match while"
                     " examples differ are consistent with packing.")
        cannot = ["No amount of tokens is judged: the block's token counts are descriptions and no plan declares one.",
                  "A count of rows says nothing of the count of examples, and the other way round.",
                  "An update that lacks a rank, or whose samples are shared or unnamed, is not shown to match."]
    elif category == "total_updates":
        bounds = _lower_bounds(look, look.block("batch_plan"), observed)
        basis = ("Every attempted update counts, applied or skipped. The first record at which the count is above the"
                 " plan's total is the incident (records needed: 1). An excess is reported also where the count before"
                 " the session is only a lower bound, since a lower bound above the total is above it.")
        if more and not bounds:
            summary = where + look.say(" {observed} updates were counted as attempted where the plan has {planned} in"
                                       " all.", observed=observed, planned=planned) + affected
            timing = _guide._timing(
                step, step, "immediate", basis,
                look.say("Step {step} is the first update past the plan's total; observed is the count at that"
                         " record.", step=step))
        elif more:
            notes.extend(bounds)
            summary = where + look.say(" at least {observed} updates had been attempted where the plan has {planned}"
                                       " in all.", observed=observed, planned=planned) + affected
            timing = _guide._timing(
                None, step, "immediate", basis,
                look.say("Step {step} is the record at which the count the detector made passed the plan's total. That"
                         " count is the least there can have been, so the total may have been passed at an earlier"
                         " update, and no step is named as the first past it.", step=step))
        elif planned is not None and observed is not None and observed < planned:
            summary = look.say("The run was closed without an exception after step {step} of attempt {attempt} with"
                               " {observed} updates attempted where the plan has {planned}: {affected} fewer.",
                               step=step, attempt=incident.get("attempt"), observed=observed, planned=planned,
                               affected=incident.get("affected_updates"))
            timing = _guide._timing(
                None, step, "end_of_run",
                "A total that fell short is reported only at a verified clean end: the run's end says that this very"
                " attempt was closed without an exception after this very step, every step number up to it has a"
                " record and the count before the session was taken. A run that is open, was interrupted, stopped"
                " capturing or lost records is never reported as short.",
                look.say("Step {step} is the last recorded update, at which the run was closed; no update is named as"
                         " the first affected one.", step=step))
        else:
            summary = where + look.say(" the detector reported: {reason} (planned {planned}, observed {observed}).",
                                       reason=incident.get("reason"), planned=incident.get("planned"),
                                       observed=incident.get("observed")) + affected
        limit = ("One rank's count of the updates it attempted against the plan's total: the total is never judged"
                 " across ranks. Attempted is not applied; the block keeps applied, skipped, partly_skipped and unknown"
                 " apart. The count of a session that was restored is taken only where its step numbers bear it out.")
        action = look.say("Compare planned and observed with the batch_plan block's updates, the run's end and the"
                          " count of completed updates each session was started with, before changing the number of"
                          " steps or the plan.")
        separates = ("A count above the total from a restored session's first records is consistent with a count"
                     " carried over twice; one that passes the total late in a session is consistent with a total"
                     " worked out for another batch size or number of passes; a clean end below it is consistent with"
                     " data that ran out or a stop set earlier.")
        cannot = ["The count does not show how many updates were applied: skipped updates are attempted too.",
                  "A run that is open, was interrupted or lost records is not shown to be short of its plan.",
                  "Where the count before the session was not taken, observed is a lower bound and not the number of"
                  " updates."]
        inspect += ["evidence.batch_plan.updates", "evidence.run_end"]
        if incident.get("lower_bound") is True:
            inspect.insert(4, "lower_bound")
    else:
        if across:
            summary = where + look.say(" the ranks declare different plans, which differ in {keys}: {reason}."
                                       " {affected} launch(es) are counted as affected.", keys=incident.get("keys"),
                                       reason=incident.get("reason"), affected=incident.get("affected_updates"))
            timing = _guide._timing(step, step, "cross_rank_join",
                                    "The plans that the ranks of one launch declared are compared as soon as their"
                                    " first records are read.",
                                    look.say("Step {step} is where the launch's plans were first held side by side.",
                                             step=step))
            limit = ("The declared plans of the ranks of one launch that gave a plan. A rank without records is not"
                     " compared, and while the plans differ the job's rows and examples are not added up. The incident"
                     " names no attempt.")
            action = look.say("Compare the plans listed for ranks {ranks} key by key, starting with {keys}, and find"
                              " where each rank's plan is set, before changing the plan or trusting the other"
                              " categories.", ranks=incident.get("ranks"), keys=incident.get("keys"))
            inspect = ["category", "ranks", "keys", "plans", "launch", "evidence.batch_plan"]
        else:
            least = incident.get("lower_bound") is True
            summary = look.say("The session that begins at step {step} of attempt {attempt} was restored with"
                               + (" at least" if least else "") +
                               " {observed} updates already completed where the plan has {planned} in all.", step=step,
                               attempt=incident.get("attempt"), observed=incident.get("observed"),
                               planned=incident.get("planned"))
            timing = _guide._timing(step, step, "immediate",
                                    "Judged at the first record of a session whose count of completed updates was"
                                    + (" not taken: the least there can have been, above the plan's total," if least
                                       else " taken: a count above the plan's total") +
                                    " contradicts the plan before any update of the session.",
                                    look.say("Step {step} is the first record of the restored session.", step=step))
            if least:
                inspect.insert(4, "lower_bound")
            limit = ("The count of completed updates a session was started with against the plan's total, on one rank."
                     " It says nothing of the microbatches, rows or examples that were trained on.")
            action = look.say("Compare the count of completed updates given to the session at step {step} with the"
                              " plan's total {planned} and with the checkpoint it was restored from, before changing"
                              " the plan or the restore.", step=step, planned=incident.get("planned"))
        separates = ("A plan that differs in one key on some ranks is consistent with a setting that did not reach"
                     " every rank; a completed count above the total is consistent with a plan left as it was for an"
                     " earlier, shorter run.")
        cannot = ["A plan that contradicts itself does not show that the batches trained on were wrong.",
                  "Ranks without records are not shown to declare the same plan.",
                  "The other categories are judged apart and are not settled by this one."]
    return {
        "summary": summary,
        "facts": _guide._facts(look, notes, ("category", "category"), ("rank", "rank"), ("attempt", "attempt"),
                               ("ranks", "ranks"),
                            ("launch", "launch"), ("the detector's reason", "reason"), ("planned", "planned"),
                            ("observed", "observed"), ("unit of planned and observed", "unit"),
                            ("tail policy", "tail"), ("observed on each rank", "by_rank"),
                            ("plan keys that differ", "keys"), ("the plans declared", "plans"),
                            ("launches counted as affected" if across and category == "plan_inconsistent" else
                             "updates counted as affected", "affected_updates")),
        "measured": measured,
        "entities": {**_guide._entities(look), "category": look.text(category) if category is not None else None},
        "timing": timing,
        "scope_limit": limit,
        "cadence": None,
        "checks": (),
        "next_check": {"action": action, "inspect": inspect, "what_it_separates": separates},
        "cannot_conclude": cannot,
        "notes": notes,
    }


_FORMS = {
    ("data_stalled", None): _data_stalled,
    ("epoch_order_repeated", None): _epoch_order_repeated,
    ("loss_mask_empty", None): _loss_mask_empty,
    ("duplicate_batches", None): _duplicate_batches,
    **{(kind, None): _packed for kind in _PACKED},
    ("reply_terminator_masked", None): _reply_terminator_masked,
    **{(_ev_batch.KIND, category): _batch_plan for category in _ev_batch.CATEGORIES},
}

_PACKING = (
    ("collator_boundaries", "The collator may place sequence boundaries otherwise than the lengths or offsets given"
                            " to the check say."),
    ("declared_otherwise", "The declared policy or alignment may differ from what the collator does."),
    ("shift_by_one", "A slice, a shift or a pad may have moved positions or labels by one place."),
)

_HYPOTHESES = {
    ("data_stalled", None): (
        ("loop_holds_batch", "The loop may train on a batch it keeps instead of asking the loader for the next."),
        ("loader_reset", "The sampler or the loader may be started again inside the loop."),
        ("tiny_dataset", "The dataset may hold a single batch, as in a run meant to fit one batch."),
    ),
    ("epoch_order_repeated", None): (
        ("sampler_not_told", "The sampler may not have been told that a new pass began."),
        ("seed_set_again", "The seed of the shuffle may be set to the same value at each pass."),
        ("replay_after_resume", "A resume may have started the order of an earlier pass again."),
        ("order_kept_on_purpose", "The loader may be meant to keep its order without recording that it does."),
    ),
    ("loss_mask_empty", None): (
        ("truncated_before_targets", "The sequence may have been cut before the part that carries the targets."),
        ("masking_rule", "The masking rule or its marker may have masked every position of the microbatch."),
        ("label_convention", "The label convention recorded may differ from the one the collator uses."),
    ),
    ("duplicate_batches", None): (
        ("not_divided", "The dataset may not be divided among the ranks, so that each reads all of it."),
        ("share_wrong", "A rank's own share or the number of shares may have reached the loader wrong."),
        ("same_seed", "Ranks that sample at random may share a seed."),
        ("meant_to_match", "The ranks may be meant to read the same samples without their records saying so."),
    ),
    **{(kind, None): _PACKING for kind in _PACKED},
    ("reply_terminator_masked", None): (
        ("padding_id_shared", "The padding token may share its id with the terminator, so that masking padding masks"
                              " the terminator too."),
        ("template_cut", "The template or the reply mask may end before the terminator."),
        ("truncated_reply", "The reply may have been cut before its end, leaving a terminator that is not its own."),
    ),
    (_ev_batch.KIND, "grouping"): (
        ("step_count_off", "The loop may step the optimizer at another count of microbatches than planned."),
        ("tail_policy", "The loop may treat the short last group of a pass otherwise than the declared tail policy."),
        ("other_passes_counted", "Batches that are not for training may be noted as training microbatches."),
    ),
    (_ev_batch.KIND, "units"): (
        ("batch_size", "The loader's batch size may differ from the plan."),
        ("short_last_batch", "The loader may yield a short last batch that the plan does not expect."),
        ("packing", "Examples may be packed into rows, or cut into several, otherwise than the plan assumes."),
        ("rank_count", "The number of ranks may differ from the one the job's plan was worked out for."),
    ),
    (_ev_batch.KIND, "total_updates"): (
        ("total_miscounted", "The plan's total may have been worked out for another batch size, accumulation or number"
                             " of passes."),
        ("carried_over_wrong", "A restored session may have been given a count of completed updates that is off."),
        ("stopped_early", "The run may have been stopped, or may have run out of data, before the planned total."),
    ),
    (_ev_batch.KIND, "plan_inconsistent"): (
        ("stale_total", "The plan's total may have been left as it was for an earlier, shorter run."),
        ("setting_not_everywhere", "A setting of the plan may not have reached every rank."),
        ("restore_count", "The count of completed updates given at the restore may be that of another run."),
    ),
}
