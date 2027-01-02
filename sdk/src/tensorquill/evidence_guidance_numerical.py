"""The guidance forms of the numerical family: `non_finite`, `loss_weighting_mismatch`, `loss_scale_trouble`,
`grad_spike`, `update_spike` and `repeated_steps`.

A form takes the incident (`_Look`) and its batch tiers and gives the parts that are its own: the summary and the
facts, the supporting measurements, the entities, the timing with its lag basis, the scope limit, the one next check
and what cannot be concluded. The windows, factors and floors that a sentence names are read from the detector modules
that define them. `_FORMS` and `_HYPOTHESES` are the family's two tables, under the same keys, which
`evidence_guidance` gathers into the catalog.

Imports the standard library and `evidence_common`, `evidence_gradients`, `evidence_steps` and
`evidence_guidance_common`. Every name is private.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

from . import evidence_common as _ev_common
from . import evidence_gradient_boundary as _ev_boundary
from . import evidence_gradients as _ev_gradients
from . import evidence_guidance_common as _guide
from . import evidence_steps as _ev_steps


def _non_finite(look: _guide._Look, microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    layers, gradients = _guide._names(incident, "layers"), _guide._names(incident, "gradients")
    loss = incident.get("training_loss") if isinstance(incident.get("training_loss"), Mapping) else None
    parts = [look.say("{n} layer output(s)", n=len(layers))] if layers else []
    parts += [look.say("{n} gradient norm(s)", n=len(gradients))] if gradients else []
    if loss is not None:
        parts.append(look.say("the identified training loss {name} ({value})", name=loss.get("name"), value=loss.get("value")))
    attempt = look.attempt()
    boundary = _ev_boundary.read(look.evidence, incident, look.rank, attempt)
    observed = boundary["status"] == "observed"
    inspect_boundary = ""
    if observed:
        left, right = boundary["boundary"]
        last = boundary["finite"][1]
        summary = (f"Recorded forward statistics were finite. Blocks 0–{left} each had a non-finite gradient norm."
                   f" Recorded gradient norms in blocks {right}–{last} were finite.")
        inspect_boundary = f"Inspect the boundary between blocks {left} and {right} first. "
        note = "Norms can reflect overflow, scaling or clipping. The operation and microbatch are unknown."
        if boundary["shared"]:
            note += " Shared blocks cannot identify a single invocation."
    else:
        summary = (look.say("A value that is not finite was recorded at step {step}", step=step)
                   + (look.say(" of attempt {n}", n=attempt) if attempt is not None else "")
                   + " in " + (" and ".join(parts) or "no named field") + ".")
        note = "The recorded evidence cannot establish a gradient boundary."
    measured = [look.measured("evidence.gradient_boundary", boundary, status="present" if observed else "unavailable",
                              step=step, note=note), *look.scalars()]
    block = look.block("training_loss")
    if block is None:
        absent = ("The document carries no count of records with an identified training loss for this rank."
                  if look.all_ranks else "No record of this rank identified a training loss.")
        measured.append(look.measured("evidence.training_loss", status="missing", note=absent))
    else:
        first = block.get("first_non_finite") if isinstance(block.get("first_non_finite"), Mapping) else {}
        at = _guide._whole(first.get("step"))
        measured.append(look.measured(
            "evidence.training_loss", {key: block.get(key) for key in ("known", "missing", "first_non_finite")},
            step=at if at != step else None,
            note="Records with an identified training loss, records without one, and the first one that was not finite."))
    targets = _guide._at(look.evidence, "kind_checks.loss_mask_empty.value")[1]
    run = ", which is the run's reading and not that of one rank"
    measured.append(
        look.measured("kind_checks.loss_mask_empty", targets,
                      note=("The run's kind_checks reads checked for supervised-target counts" + run if look.all_ranks
                            else "Supervised-target counts were checked on this rank")
                           + "; a step with none is an incident of kind loss_mask_empty.")
        if targets == "checked" else
        look.measured("kind_checks.loss_mask_empty", targets, status="unavailable",
                      note=("The run's kind_checks does not read checked for supervised-target counts" + run
                            if look.all_ranks else "Supervised-target counts were not checked on this rank")
                           + ", so an empty loss mask at this step is neither shown nor ruled out."))
    if microbatch["status"] == "verified":
        replay, inspect = look.say("Replay the recorded microbatches of step {step} on the weights of the checkpoint"
                                   " before it, in one forward and backward pass", step=step), ["batch.batch_hash", "batch.references"]
    elif microbatch["status"] == "partial":
        replay, inspect = look.say("Find every microbatch of step {step} from the data order (references are listed for"
                                   " only some of them), then replay them on the weights of the checkpoint before it,"
                                   " in one forward and backward pass", step=step), ["batch.batch_hash", "batch.incomplete"]
    else:
        replay, inspect = look.say("Check how this run records its microbatch count and batch notes so that the inputs"
                                   " of step {step} can be identified, then replay that step's inputs from the data"
                                   " order on the weights of the checkpoint before it", step=step), ["batch.incomplete"]
    return {
        "summary": summary,
        "facts": look.facts(("layer outputs with a value that is not finite", "layers"),
                            ("gradient norms that are not finite", "gradients"),
                            ("identified training loss", "training_loss.name"),
                            ("training loss value", "training_loss.value"),
                            ("loss contributions in the update", "training_loss.contributions"),
                            ("update skipped", "step_skipped")),
        "measured": measured,
        "entities": _guide._entities(look, layers=layers, parameters=[n for n in gradients if not _guide._brief(n).startswith("<")]),
        "timing": _guide._timing(step, step, "immediate",
                                 "The rule reads each step record once (records needed: 1) and reports the first recorded step"
                                 " with a layer output, a gradient norm or an identified training loss that is not finite.",
                                 "The first affected step and the detection step are the same recorded step. A value that is"
                                 " not recorded on every step can have been non-finite on an earlier step that was not recorded."),
        "scope_limit": "One rank's recorded layer statistics, gradient norms and identified training loss. Rows that hold"
                       " only logged scalars are never read by this rule, and a logged loss is not the identified"
                       " training loss. On a skipped update the gradient norms are not judged.",
        "cadence": "The evidence does not state how often layer statistics were recorded; a step without them was not"
                   " judged on its layers.",
        "checks": (_ev_steps.LAYER_OVERFLOW_CHECK,),
        "next_check": {
            "action": inspect_boundary + replay + ", and read each microbatch's raw loss, its count of supervised targets and the first"
                               " tensor that is not finite, before changing the learning rate or the precision.",
            "inspect": [*inspect, "training_loss", "layers", "gradients", "scalars"],
            "what_it_separates": "A raw loss that is not finite in one microbatch with a normal target count is consistent"
                                 " with an input or an operation outside its stable range; one with no supervised target"
                                 " is consistent with the mask; a replay that stays finite is consistent with state the"
                                 " checkpoint does not hold, such as the loss scale.",
        },
        "cannot_conclude": [
            _guide._NO_SINGLE_EXAMPLE,
            "One non-finite value does not show that the whole batch is unusable: one microbatch or one operation can"
            " be the only place it appears.",
            "A finite logged loss at this step does not show that the update was clean.",
        ],
        "notes": [],
    }



def _loss_weighting_mismatch(look: _guide._Look, microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    across = isinstance(incident.get("ranks"), list)
    block = look.block("loss_weighting")
    measured = [look.measured("evidence.loss_weighting", {key: block.get(key) for key in ("compared", "missing")},
                              note="Records whose declared objective was compared, and records that were not.")
                if block is not None else
                look.measured("evidence.loss_weighting", status="missing",
                              note="The document carries no count of compared records"
                                   + (" for this rank." if look.all_ranks and not across else "."))]
    measured.append(look.measured(
        "loss_weighting.terms", status="unavailable",
        note="The incident carries the totals (loss_sum, target_count); the sum and target count of each microbatch"
             " are on the step record and not in this evidence."))
    eps = "2^-23 for float32 and 2^-52 for float64"
    return {
        "summary": look.say("At step {step} the reported training loss {name} was {observed} and the loss summed"
                            " independently under the declared objective {objective} was {expected} ({loss_sum} over"
                            " {target_count} targets", step=step, name=incident.get("name"),
                            observed=incident.get("observed"), objective=incident.get("objective"),
                            expected=incident.get("expected"), loss_sum=incident.get("loss_sum"),
                            target_count=incident.get("target_count"))
                   + (look.say(", ranks {ranks}", ranks=incident.get("ranks")) if across else "")
                   + look.say("); the two differ by more than the tolerance {tolerance}.", tolerance=incident.get("tolerance")),
        "facts": look.facts(("identified training loss", "name"), ("reported loss", "observed"),
                            ("independently summed loss", "expected"), ("tolerance", "tolerance"),
                            ("sum of losses", "loss_sum"), ("target count", "target_count"),
                            ("loss contributions", "contributions"), ("declared objective", "objective"),
                            ("declared precision", "precision"), ("declared rank reduction", "rank_reduction"),
                            ("update skipped", "step_skipped"), ("declared world size", "world_size"),
                            ("window", "window_id"), ("ranks compared", "ranks"), ("attempt of each rank", "attempts")),
        "measured": measured,
        "entities": _guide._entities(look),
        "timing": _guide._timing(step, step, "cross_rank_join" if across else "immediate",
                                 "The reported loss is compared with the declared objective's value worked out from the"
                                 " independent sums and target counts of the same update (records needed: 1). The tolerance is"
                                 " (8 + 2 x contributions) x eps x max(1, |expected|), eps " + eps + "."
                                 + (" Across ranks the comparison is made once every declared rank's record of the window"
                                    " has been read." if across else ""),
                                 "The first affected step and the detection step are the same update."
                                 + (" A window with a declared rank still absent stays not checked until that rank's record"
                                    " arrives." if across else "")),
        "scope_limit": "The verdict says only that the reported value disagrees with the declared objective on this"
                       " update. It needs a declared objective, rank reduction and precision with independent loss sums"
                       " and target counts; a record or a window without them is listed as not checked and is not"
                       " compared." + ("" if across else " " + _guide._NO_ATTEMPT),
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("List the loss sum and the target count of each microbatch and each rank at step {step}"
                               " and work the loss out both ways, the summed loss over all targets and the mean of the"
                               " per-part means, before changing the training loop.", step=step),
            "inspect": ["observed", "expected", "loss_sum", "target_count", "objective", "rank_reduction",
                        "the step record's loss_weighting terms"],
            "what_it_separates": "A reported value equal to one of the two while the declared objective is the other"
                                 " shows which averaging the loop uses; a value equal to neither is consistent with"
                                 " another denominator or a scale factor.",
        },
        "cannot_conclude": [
            "The mismatch does not show that training diverged, nor that one way of averaging is wrong in general:"
            " only that the reported value disagrees with the declared objective.",
            "Nothing follows for a step or a rank whose record was not compared.",
        ],
        "notes": [],
    }



def _loss_scale_trouble(look: _guide._Look, microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    run, floor = _ev_common.SCALE_SKIP_RUN, _ev_common.SCALE_FLOOR
    streak = incident.get("reason") == "skips"
    scale = incident.get("grad_scale")
    skips = look.block("skipped_updates")
    notes = []
    if scale is None:
        notes.append("No loss scale was recorded at this step: the skip flags are shown, the scale is not.")
    if streak:
        summary = look.say("The loss scaler skipped {skips} updates in a row up to step {step}; {skipped} of {recorded}"
                           " recorded updates were skipped by it.", skips=incident.get("consecutive_skips"), step=step,
                           skipped=incident.get("skipped_steps"), recorded=incident.get("recorded_steps"))
        timing = _guide._timing(None, step, "confirmation_streak",
                                look.say("Reported at the first step where {run} consecutive updates had been skipped by the"
                                         " scaler (SCALE_SKIP_RUN={run}). A skip the caller reported does not count, and an"
                                         " update that was applied in part or in full ends the streak.", run=run),
                                look.say("The incident names the step that completed the streak and not its first skipped"
                                         " update, which lies at least {before} scaler-judged updates before step {step}.",
                                         before=run - 1, step=step))
    else:
        summary = look.say("The loss scale recorded at step {step} was {scale}, ", step=step, scale=scale) + (
            "which is not above zero." if isinstance(scale, (int, float)) and scale <= 0
            else look.say("below {floor} after a higher recorded scale.", floor=floor))
        timing = _guide._timing(step, step, "immediate",
                                look.say("Reported at the first step whose recorded loss scale is zero or less, or is below"
                                         " {floor} (SCALE_FLOOR) after a higher scale was recorded.", floor=floor),
                                "The first affected step and the detection step are the same record; a scale at or below zero"
                                " needs one record, a fall below the floor needs an earlier record with a higher scale.")
    return {
        "summary": summary,
        "facts": look.facts(("rule that fired", "reason"), ("consecutive skipped updates", "consecutive_skips"),
                            ("recorded loss scale", "grad_scale"), ("updates skipped by the scaler", "skipped_steps"),
                            ("updates recorded with a skip flag", "recorded_steps"),
                            ("updates applied in part", "partial_steps")),
        "measured": [*look.scalars(),
                     look.measured("evidence.skipped_updates", skips, note="Skipped updates by who reported them.")
                     if skips is not None else
                     look.measured("evidence.skipped_updates", status="missing",
                                   note="The document carries no count of skipped updates by reporter"
                                        + (" for this rank." if look.all_ranks else ".")),
                     look.measured("grad_scale history", status="unavailable",
                                   note="The loss scale of the steps before this one is on the step records and not in"
                                        " this evidence.")],
        "entities": _guide._entities(look),
        "timing": timing,
        "scope_limit": "Reads the recorded skip flag and loss scale of one rank only. It does not locate the tensor that"
                       " overflowed, and it is not configured for a run that records no skip flag. " + _guide._NO_ATTEMPT,
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Read the recorded loss scale and skip flags back to the first skip before step {step},"
                               " then run one backward pass that logs the loss scale beside each module's largest"
                               " gradient magnitude to find the first tensor that overflows, before changing the"
                               " precision or the scaler's settings.", step=step),
            "inspect": ["grad_scale", "consecutive_skips", "skipped_steps", "recorded_steps", "partial_steps",
                        "the step records' skip flags and loss scale"],
            "what_it_separates": "One module that overflows on every input is consistent with a weight or a layer"
                                 " outside the range of the precision; an overflow that follows particular inputs is"
                                 " consistent with those inputs; neither is consistent with the scaler's own settings.",
        },
        "cannot_conclude": [
            "The incident does not show that reduced precision cannot train this model: that needs the overflowing"
            " layer or input to be isolated first.",
            "A skipped update changed no weight, so the steps counted here are not steps of training progress.",
        ],
        "notes": notes,
    }



# A parameter-rule spike lists at most ten parameters and gives no total: the cut is a literal where
# `evidence_gradients` builds the incident, so ten listed is a lower bound.
_PARAMETERS_LISTED = 10


def _grad_spike(look: _guide._Look, microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    factor, window = _ev_common.SPIKE_FACTOR, _ev_common.SPIKE_WINDOW
    history, sustain = _ev_common.SPIKE_MIN_HISTORY, _ev_common.SPIKE_SUSTAIN
    names = _guide._names(incident, "parameters")
    sustained = incident.get("trigger") == "parameter"
    rule = look.say(" at least {factor} times the median of the previous {window} readings, once {history} readings"
                    " are held (SPIKE_FACTOR={factor}, SPIKE_WINDOW={window}, SPIKE_MIN_HISTORY={history})",
                    factor=factor, window=window, history=history)
    notes = []
    if "score_note" in incident:
        note = incident["score_note"]
        words = _ev_common._SCORE_WORDS.get(note) if isinstance(note, str) else None
        notes.append(look.say("No robust score is given ({note}): {words}.", note=note,
                              words=words if isinstance(words, str) else "the reason is not one this reader knows"))
    if not names:
        notes.append("No parameter is listed: only the total gradient norm is shown for this step.")
    if sustained:
        held = _guide._whole(incident.get("sustained")) or sustain
        if incident.get("baseline") is None:
            notes.append("The total gradient norm had no baseline yet at this step, so no ratio is given for the total.")
        counted = look.say("{n} parameter(s)", n=len(names)) if len(names) < _PARAMETERS_LISTED else look.say(
            "at least {n} parameters (the incident lists at most {most})", n=len(names), most=_PARAMETERS_LISTED)
        summary = "The gradient norm of " + counted + look.say(
            ", first {name}, stayed at least {factor} times its own median for {held} consecutive judged readings"
            " beginning at step {step}; the total at that step was {total}.", name=names[0] if names else None,
            factor=factor, held=held, step=step, total=incident.get("grad_norm"))
        timing = _guide._timing(step, None, "confirmation_streak",
                                "Single-parameter rule: one parameter's gradient norm" + rule
                                + look.say(", on {held} consecutive judged readings (SPIKE_SUSTAIN={sustain}). Skipped and"
                                           " unjudged steps are passed over without ending the run of readings.",
                                           held=held, sustain=sustain),
                                look.say("The incident is dated at the onset, step {step}. The rule was met at reading {held}"
                                         " of that run, no earlier than step {earliest}; the incident does not name that"
                                         " step, and it is later where skipped or unjudged steps lie between.",
                                         step=step, held=held, earliest=step + held - 1 if step is not None else None))
    else:
        summary = look.say("The total gradient norm at step {step} was {total}, {ratio} times the median {baseline} of"
                           " the totals before it.", step=step, total=incident.get("grad_norm"),
                           ratio=incident.get("ratio"), baseline=incident.get("baseline"))
        timing = _guide._timing(step, step, "immediate",
                                "Total-norm rule: one reading of the total gradient norm" + rule
                                + ". One reading is enough; no run of readings is required.",
                                "The first affected step and the detection step are the same step. The spike is one reading;"
                                " spike_steps lists the later steps that met the rule again.")
    return {
        "summary": summary,
        "facts": look.facts(("rule that fired", "trigger"), ("consecutive readings required", "sustained"),
                            ("total gradient norm", "grad_norm"), ("median of earlier totals", "baseline"),
                            ("ratio to the median", "ratio"), ("robust score", "score"),
                            ("why no robust score", "score_note"), ("parameters that rose", "parameters"),
                            ("total-norm spikes counted", "spike_count"), ("steps of total-norm spikes", "spike_steps")),
        "measured": look.scalars(),
        "entities": _guide._entities(look, parameters=names),
        "timing": timing,
        "scope_limit": "An observation on one rank's recorded gradient norms, left out of compute at risk. Where"
                       " gradients are held in shards across ranks, one rank's norm can differ from the global norm."
                       " When a total before clipping is recorded on any step the rule reads it, and the incident"
                       " still names the field grad_norm. spike_count and spike_steps count total-norm spikes only.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Compare the gradient norm, the learning rate, the logged loss and the listed parameters"
                               " over the five steps on each side of step {step}, and see whether the rise passed after"
                               " one step and whether an update_spike is reported at the same step, before changing the"
                               " learning rate or the clipping.", step=step),
            "inspect": ["trigger", "grad_norm", "baseline", "ratio", "parameters", "spike_steps", "scalars", "batch"],
            "what_it_separates": "A rise of one step that the update size does not follow is consistent with one hard"
                                 " update that clipping absorbed; a rise that lasts, or that the update size follows,"
                                 " is consistent with a change in the layer named or in the schedule.",
        },
        "cannot_conclude": [
            "This is an observation: by itself it reports no failure.",
            "A gradient spike alone does not show divergence, an unusable batch or a learning rate that is too high.",
            _guide._NO_SINGLE_EXAMPLE,
            "A total-norm spike is one reading; it does not show that the rise lasted.",
        ],
        "notes": notes,
    }



def _update_spike(look: _guide._Look, microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    window = _guide._update_window(look)
    times = 1 / _ev_common.UPDATE_ALPHA
    names = _guide._names(incident, "parameters")
    flat = incident.get("flat_history") is True
    notes = []
    if "lr" not in incident or "lr_before" not in incident:
        notes.append("The learning rate was not recorded on both updates, so whether it changed between them is not"
                     " shown.")
    basis = look.say("The change in the largest update size from the record before is compared with {times} times the"
                     " mean of the {window} changes before it (UPDATE_ALPHA={alpha}, UPDATE_WINDOW={window}); a change"
                     " that was itself reported is left out of that mean. The first {unjudged} compared records are"
                     " not judged, and records of different attempts, or with no shared parameter, are not compared.",
                     times=times, window=window, alpha=_ev_common.UPDATE_ALPHA, unjudged=window + 1)
    if flat:
        basis += look.say(" Here the history was flat (the mean change was at most 2^{power} of the previous size), so"
                          " the change was compared with {times} times the previous size.",
                          power=int(math.log2(_ev_gradients.FLAT_TOLERANCE)), times=times)
    return {
        "summary": look.say("The largest update size among the parameters compared rose from {previous} to {now} at"
                            " step {step}, a change of {change} against a threshold of {threshold}.",
                            previous=incident.get("previous"), now=incident.get("update_rms"), step=step,
                            change=incident.get("change"), threshold=incident.get("threshold")),
        "facts": look.facts(("largest update size", "update_rms"), ("largest update size before", "previous"),
                            ("change", "change"), ("mean of earlier changes", "baseline"), ("threshold", "threshold"),
                            ("flat history", "flat_history"), ("gradient norm", "grad_norm"),
                            ("gradient norm before", "grad_norm_before"), ("rise in gradient norm", "grad_rise"),
                            ("learning rate", "lr"), ("learning rate before", "lr_before"),
                            ("parameters by change", "parameters"), ("update spikes counted", "spike_count"),
                            ("steps of update spikes", "spike_steps")),
        "measured": look.scalars(),
        "entities": _guide._entities(look, parameters=names),
        "timing": _guide._timing(step, step, "sliding_window", basis,
                                 "The first affected step and the detection step are the same update. An update before the"
                                 " baseline was full was not judged, so an earlier rise there is not excluded."),
        "scope_limit": "One rank's recorded update sizes with its gradient total. Only consecutive records of one"
                       " attempt that share a parameter are compared; an optimizer whose update sizes could not be"
                       " read is listed as not checked.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Compare lr with lr_before and grad_norm with grad_norm_before (grad_rise), read"
                               " flat_history and the first entries of parameters at step {step}, and look for a"
                               " grad_spike, a resume incident or a skipped update at or just before that step, before"
                               " changing the learning rate or the optimizer.", step=step),
            "inspect": ["lr", "lr_before", "grad_norm", "grad_norm_before", "grad_rise", "flat_history", "parameters",
                        "batch"],
            "what_it_separates": "A learning rate that differs between the two updates is consistent with a schedule"
                                 " or resume change; a gradient rise of the same step is consistent with an unclipped"
                                 " gradient; neither is consistent with a change inside the optimizer's own state.",
        },
        "cannot_conclude": [
            "One large update does not show lasting harm to the model while later loss and activations stay stable.",
            "The change is not attributed to one example, nor to the learning rate, without lr, lr_before and"
            " grad_rise.",
            _guide._NO_SINGLE_EXAMPLE,
        ],
        "notes": notes,
    }



def _repeated_steps(look: _guide._Look, microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    steps = incident.get("steps") if isinstance(incident.get("steps"), list) else []
    count = _guide._whole(incident.get("repeated"))
    position = look.block("resume_position")
    notes = []
    if count is None or count > len(steps):
        notes.append(look.say("Only the first {shown} of {count} repeated steps are listed.", shown=len(steps),
                              count=incident.get("repeated")))
    return {
        "summary": look.say("{count} step number(s) were recorded more than once, the lowest being step {step}.",
                            count=incident.get("repeated"), step=step),
        "facts": look.facts(("lowest repeated step", "step"), ("repeated steps counted", "repeated"),
                            ("repeated steps", "steps")),
        "measured": [look.measured("evidence.resume_position", position, note="The recorded resume position.")
                     if position is not None else
                     look.measured("evidence.resume_position", status="missing",
                                   note="The document carries no recorded resume position."),
                     look.measured("attempts of the repeated steps", status="unavailable",
                                   note="The incident names the attempt that first wrote its lowest repeated step again"
                                        " (attempt), not the attempts of its other repeated steps, nor which of its two"
                                        " conditions was met; the step records do.")],
        "entities": _guide._entities(look),
        "timing": _guide._timing(step, step, "immediate",
                                 "Reported as soon as a step number is written again (records needed: 1) under either of two"
                                 " conditions: the same step written more than once within one attempt, or a later attempt"
                                 " that begins at or below the run's first step and shares step numbers with an earlier"
                                 " attempt. A later attempt that begins above the run's first step resumed from a checkpoint,"
                                 " and the steps it writes again are expected and not reported.",
                                 "The step named is the lowest repeated step number, not the time of the second writing; the"
                                 " incident does not say which of the two conditions was met."),
        "scope_limit": "One rank's step records. On the steps listed, a step number does not identify one update, so"
                       " batch attribution and measurements there can belong to more than one record. " + _guide._NO_ATTEMPT,
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": look.say("Read the raw step records around step {step} and see whether the rows that share a step"
                               " number belong to one attempt or to a later attempt whose first step is at or below"
                               " the run's first step, together with the recorded resume position and the places"
                               " where the training code records a step, before changing how the run resumes.",
                               step=step),
            "inspect": ["steps", "repeated", "each step record's attempt and step", "evidence.resume_position"],
            "what_it_separates": "Rows of one attempt with the same step number are consistent with a step recorded"
                                 " twice; rows of a later attempt that starts at or below the run's first step are"
                                 " consistent with numbering that began again.",
        },
        "cannot_conclude": [
            "Measurements, batch attribution and incidents at a repeated step number are not merged: they can belong"
            " to different records.",
            "A resume from a checkpoint above the run's first step does not raise this incident, so the incident is"
            " not a report of such a resume.",
        ],
        "notes": notes,
    }



_FORMS: dict[tuple[str, str | None], Callable[[_guide._Look, Mapping[str, Any]], dict[str, Any]]] = {
    ("non_finite", None): _non_finite,
    ("loss_weighting_mismatch", None): _loss_weighting_mismatch,
    ("loss_scale_trouble", None): _loss_scale_trouble,
    ("grad_spike", None): _grad_spike,
    ("update_spike", None): _update_spike,
    ("repeated_steps", None): _repeated_steps,
}



_HYPOTHESES: dict[tuple[str, str | None], tuple[tuple[str, str], ...]] = {
    ("non_finite", None): (
        ("degenerate_microbatch_input", "One microbatch may hold an input, a label or a mask that the loss cannot"
                                        " evaluate, such as a microbatch with no supervised target."),
        ("reduced_precision_overflow", "A value may have overflowed in reduced-precision arithmetic in the forward or"
                                       " backward pass, or under a high dynamic loss scale."),
        ("unstable_operation", "An operation may have been evaluated outside its stable range, such as a logarithm of"
                               " zero, a square root of a negative value or an exponential that overflowed."),
        ("filtered_logged_loss", "The logged loss may be a filtered or averaged value that stayed finite while the loss"
                                 " passed to the backward pass was not."),
    ),
    ("loss_weighting_mismatch", None): (
        ("mean_of_means", "The reported loss may average the means of microbatches or ranks equally while they hold"
                          " unequal target counts."),
        ("other_denominator", "The reported loss may divide by a count other than the declared one, such as a count"
                              " that includes ignored or padded positions, or the number of accumulated microbatches."),
        ("scaled_twice_or_never", "The reported loss may have been scaled twice, or not at all, across accumulated"
                                  " microbatches."),
    ),
    ("loss_scale_trouble", None): (
        ("repeated_overflow", "Gradients may overflow in reduced precision on the same or on repeated inputs, so that"
                              " the scaler keeps skipping the update."),
        ("scaler_settings", "The scaler's starting scale, growth or backoff settings may not suit the size of the"
                            " gradients or the learning rate."),
        ("extreme_loss_or_gradient", "An extreme loss value or an unclipped gradient may be feeding the backward pass."),
        ("large_or_non_finite_weight", "A weight that is already very large or not finite may make every step"
                                       " overflow."),
    ),
    ("grad_spike", None): (
        ("ordinary_training_phase", "The rise may be an ordinary feature of this phase of training, such as steep"
                                    " curvature, the peak of a warm-up or a change of phase."),
        ("hard_microbatches", "The microbatches of this update may be unusually long, hard or noisy."),
        ("saturating_layer", "One layer or embedding may have begun to saturate, or may lie outside any clipping."),
        ("schedule_or_resume_change", "A resume or a change in the learning-rate schedule may have raised the"
                                      " gradients of this step."),
    ),
    ("update_spike", None): (
        ("learning_rate_jump", "The learning rate may have jumped between the two updates."),
        ("adaptive_step_growth", "An adaptive optimizer's step for a parameter may have grown after its estimate of"
                                 " the gradient magnitude shrank, or a parameter that had been nearly still may have"
                                 " taken a large normalized step."),
        ("unclipped_gradient_rise", "A rise in the gradient may have passed into the parameter step without being"
                                    " clipped."),
        ("update_rule_discontinuity", "A change in weight decay or in another term of the update rule may have made"
                                      " the step discontinuous."),
    ),
    ("repeated_steps", None): (
        ("numbering_restarted", "A restart may have begun numbering steps again at or below the run's first step in"
                                " place of continuing from its checkpoint."),
        ("step_recorded_twice", "The step may have been recorded more than once in one attempt, such as once for each"
                                " microbatch or from two places in the training code."),
        ("counter_not_advanced", "The step counter may not have advanced on an update that was skipped while a record"
                                 " was still written."),
    ),
}
