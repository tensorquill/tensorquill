"""The guidance forms of the nine kinds that read a model's activations, attention and weights: `activation_spike`,
`activation_drift`, `dead_activations`, the three attention kinds, `stalled_weights`, `frozen_weights_changed` and
`replica_activation_mismatch`.

Each form reads one incident with its evidence document (`_Look`) and gives the parts the catalog assembles. A value
is shown only from a field the detector emitted. What the incident does not carry is said to be absent: the record at
which a drift or a rise of zeros began, the probe before the first one that met an attention rule, the step inside a
frozen-weight interval, how often anything was recorded. A probe's reading is shown at the probe's own step and never
as the current one. Wherever a measurement this module builds, a fact or the location's entities show a list or
object with fewer entries than the value they are made from holds there, that place is said to be cut, with both
lengths and its path (`_marks`).

Imports `evidence_guidance_common` and the detectors' constants."""

from __future__ import annotations

from typing import Any, Mapping

from . import activation_compare as _compare
from . import evidence_common as _ev_common
from . import evidence_frozen as _ev_frozen
from . import evidence_guidance_common as _guide
from . import evidence_weights as _ev_weights


_MODULES_LISTED = 20
_NO_BATCH = "The incident carries no batch, so nothing is said about the inputs of any one step."
_LAYER_CADENCE = ("The evidence does not state how often layer statistics were recorded; the rule counts the records"
                  " that carry a module, not training steps.")


def _listed(look: "_guide._Look", field: str, key: str, total: str, notes: list[str]) -> tuple[list[Any], Mapping[str, Any]]:
    """The names under `key` of the incident's list `field` and its first entry; a note when `total` counts more than
    the list holds."""
    entries = [e for e in look.incident.get(field) or () if isinstance(e, Mapping)] \
        if isinstance(look.incident.get(field), list) else []
    count = _guide._whole(look.incident.get(total))
    if count is not None and count > len(entries):
        notes.append(look.say("Only {shown} of {count} are listed under {field}.", shown=len(entries), count=count,
                              field=field))
    return [e.get(key) for e in entries], (entries[0] if entries else {})


def _run_s(look: "_guide._Look") -> str:
    """What a note on `kind_checks` adds for one rank's incident in an all-ranks document, whose `kind_checks` is the
    run's."""
    return ", which is the run's reading and not that of one rank" if look.all_ranks and look.across is None else ""


def _score_note(look: "_guide._Look", entry: Mapping[str, Any], notes: list[str]) -> None:
    if "score_note" in entry:
        words = _ev_common._SCORE_WORDS.get(entry["score_note"]) if isinstance(entry["score_note"], str) else None
        notes.append(look.say("No robust score is given ({note}): {words}.", note=entry["score_note"],
                              words=words if isinstance(words, str) else "the reason is not one this reader knows"))


def _marks(look: "_guide._Look", raw: Any, shown: Any, name: str, top: bool = True) -> str:
    """The cut marks of one shown value: `shown`, what `_Look.value` made of `raw`, is walked beside `raw`, and at each
    place `shown` has, a list or object shown with fewer entries than `raw` holds there is said to be cut, with both
    lengths, under its path from `name`; nothing is said of a place `shown` does not have, nor of `raw`'s own place
    where `top` is false or `name` is empty."""
    if isinstance(shown, Mapping) and isinstance(raw, Mapping):
        held: dict[str, Any] = {}
        for key, item in list(raw.items())[:_guide._LIST_LIMIT]:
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


def _cut(look: "_guide._Look", raw: Any, name: str = "") -> str:
    """The cut marks of `raw` as a measurement shows it (`_marks` of `raw` beside `_Look.value(raw)`), `raw`'s own
    place named `name`."""
    return _marks(look, raw, look.value(raw), name)


def _facts(look: "_guide._Look", notes: list[str], *named: tuple[str, str]) -> list[dict[str, Any]]:
    """`look.facts`, with a note of the cut marks inside each fact's shown value (`_marks`); the fact's own label
    says where its value itself is cut."""
    found = look.facts(*named)
    for fact in found:
        words = _marks(look, _guide._at(look.incident, fact["source_field"])[1], fact["value"], fact["source_field"],
                       top=False)
        if words:
            notes.append(words.strip())
    return found


def _entities(look: "_guide._Look", notes: list[str], **named: list[Any]) -> dict[str, Any]:
    """`_guide._entities`, with a note for each list of names it shows shorter than it is given."""
    shown = _guide._entities(look, **named)
    for key, names in named.items():
        if len(shown[key]) < len(names):
            notes.append(look.say("Only {shown} of {count} are listed under ", shown=len(shown[key]), count=len(names))
                         + f"location.entities.{key}.")
    return shown


def _kind_check(look: "_guide._Look", *keys: str) -> dict[str, Any]:
    """The kind's own entry of `kind_checks` as a supporting measurement, with the named keys it carries."""
    found, check = _guide._at(look.evidence, f"kind_checks.{look.kind}")
    if not found or not isinstance(check, Mapping):
        return look.measured(f"kind_checks.{look.kind}", status="missing",
                             note="The document carries no entry for this kind's check.")
    held = {key: check[key] for key in ("records", "records_needed", *keys) if key in check}
    return look.measured(f"kind_checks.{look.kind}", held,
                         note="How many records the check read, how many it needs, and what it names as not judged"
                              + _run_s(look) + "." + _cut(look, held))


def _activation_spike(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step = look.step
    notes: list[str] = []
    names, first = _listed(look, "modules", "module", "affected", notes)
    _score_note(look, first, notes)
    factor, window, history = _ev_common.ACT_SPIKE_FACTOR, _ev_common.ACT_WINDOW, _ev_common.ACT_MIN_HISTORY
    replay = (look.say(", and replay the recorded microbatches of step {step} to see at which module the rise begins",
                       step=step) if microbatch["status"] == "verified" else "")
    return {
        "summary": look.say("At step {step} the {stat} of {module}, the first module listed, was {value}, {ratio} times"
                            " its median {baseline} over its earlier records; {affected} module(s) met the rule at that"
                            " step.", step=step, stat=first.get("stat"), module=first.get("module"),
                            value=first.get("value"), ratio=first.get("ratio"), baseline=first.get("baseline"),
                            affected=look.incident.get("affected")),
        "facts": _facts(look, notes, ("modules that met the rule", "modules"), ("modules that met it at this step", "affected"),
                            ("steps on which the rule was met", "affected_steps")),
        "measured": [*look.scalars(), _kind_check(look, "modules_not_judged")],
        "entities": _entities(look, notes, modules=names),
        "timing": _guide._timing(
            step, step, "immediate",
            look.say("A module's largest absolute output (abs_max), or else its spread (std), is compared with {factor}"
                     " times its median over the module's previous {window} records, once it has {history} records"
                     " (ACT_SPIKE_FACTOR={factor}, ACT_WINDOW={window}, ACT_MIN_HISTORY={history}). One record is"
                     " enough; no run of records is required.", factor=factor, window=window, history=history),
            "The first affected step and the detection step are the same recorded step. A module whose statistics are"
            " not recorded on every step can have risen on a step that was not recorded."),
        "scope_limit": look.say("One rank's recorded statistics of the modules the capture watched. The first module"
                                " listed is the first in the capture's order that met the rule and the others follow by"
                                " ratio; what runs between two watched modules is not seen. At most {shown} modules are"
                                " listed.", shown=_MODULES_LISTED),
        "cadence": _LAYER_CADENCE,
        "checks": ("layers",),
        "next_check": {
            "action": look.say("Compare abs_max and std of {module} over the five recorded steps on each side of step"
                               " {step} with the same statistics of the other modules listed", module=first.get("module"),
                               step=step) + replay + ", before changing the learning rate or the model.",
            "inspect": ["modules", "affected", "affected_steps", "batch", "scalars"],
            "what_it_separates": "A rise that begins at the first watched module is consistent with the inputs of that"
                                 " step; one that begins further into the model is consistent with a change in that"
                                 " block's weights or normalization.",
        },
        "cannot_conclude": [
            "The first module listed is the first watched module that showed the rise; an operation before it that is"
            " not watched is not excluded.",
            "A batch hash and its references name whole microbatches; they do not single out one example.",
            "One step's rise does not show that later outputs stayed high: affected_steps counts the steps that met the"
            " rule.",
        ],
        "notes": notes,
    }


def _activation_drift(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step = look.step
    notes: list[str] = []
    names, first = _listed(look, "modules", "module", "affected", notes)
    _score_note(look, first, notes)
    factor, window, recent = _ev_common.ACT_DRIFT_FACTOR, _ev_common.ACT_WINDOW, _ev_common.ACT_RECENT
    return {
        "summary": look.say("By step {step} the median {stat} of {module} over its last {recent} records was {now},"
                            " {ratio} times its median {baseline} over the {window} records before those;"
                            " {affected} module(s) met the rule at that step.", step=step, stat=first.get("stat"),
                            module=first.get("module"), recent=recent, now=first.get("recent"),
                            ratio=first.get("ratio"), baseline=first.get("baseline"), window=window,
                            affected=look.incident.get("affected")),
        "facts": _facts(look, notes, ("modules that met the rule", "modules"), ("modules that met it at this step", "affected"),
                            ("steps on which the rule was met", "affected_steps")),
        "measured": [_kind_check(look, "modules_not_judged")],
        "entities": _entities(look, notes, modules=names),
        "timing": _guide._timing(
            None, step, "sliding_window",
            look.say("The median of a module's last {recent} records of std, or else of abs_max over std, is compared"
                     " with its median over the {window} records before those; a ratio of {factor} either way meets the"
                     " rule (ACT_DRIFT_FACTOR={factor}, ACT_RECENT={recent}, ACT_WINDOW={window}). A module is judged"
                     " from record {needs} on (ACT_DRIFT_NEEDS), so the baseline holds none of its first {window}"
                     " records.", recent=recent, window=window, factor=factor, needs=_ev_common.ACT_DRIFT_NEEDS),
            look.say("Step {step} is the first record at which the two medians lay that far apart. The statistic began"
                     " to move before it, at a record the incident does not name: within the last {recent} records for"
                     " one shift, earlier for a gradual one.", step=step, recent=recent)),
        "scope_limit": "One rank's recorded statistics of the modules the capture watched. A slow drift is not seen:"
                       " after a shift the new level becomes the baseline within the window. " + _NO_BATCH + " "
                       + _guide._NO_ATTEMPT,
        "cadence": _LAYER_CADENCE,
        "checks": ("layers",),
        "next_check": {
            "action": look.say("Plot {stat} of {module} from its first record to step {step} beside the learning rate"
                               " and the points where the data or the schedule changed, and read whether the ratio"
                               " {ratio} is a rise or a fall, before changing the learning rate or the weight decay.",
                               stat=first.get("stat"), module=first.get("module"), step=step, ratio=first.get("ratio")),
            "inspect": ["modules", "affected", "affected_steps", "the step records' layers"],
            "what_it_separates": "A level that shifts at one step is consistent with an event at that step, such as a"
                                 " resume or a change of data; a level that moves steadily is consistent with weights"
                                 " that grow or shrink over training.",
        },
        "cannot_conclude": [
            "The drift is not attributed to the inputs of the step named: the rule compares medians over many records.",
            "A ratio below one is a fall and a ratio above one a rise; neither alone shows divergence.",
            "Modules that are not listed were not shown to be steady where the capture did not read them.",
        ],
        "notes": notes,
    }


def _dead_activations(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step = look.step
    notes: list[str] = []
    names, first = _listed(look, "modules", "module", "affected", notes)
    rise, window, recent = _ev_common.ACT_DEAD_RISE, _ev_common.ACT_WINDOW, _ev_common.ACT_RECENT
    tokens = _guide._at(look.block("batch_plan"), "observed.tokens")[1]
    counted = _guide._whole(tokens.get("updates_counted")) if isinstance(tokens, Mapping) else None
    padding = _guide._whole(tokens.get("padding")) if isinstance(tokens, Mapping) and counted else None
    return {
        "summary": look.say("By step {step} the median share of zeros (zero_frac) in the output of {module} over its"
                            " last {recent} records was {now}, against {baseline} over its first {window} records;"
                            " {affected} module(s) met the rule at that step.", step=step, module=first.get("module"),
                            recent=recent, now=first.get("recent"), baseline=first.get("baseline"), window=window,
                            affected=look.incident.get("affected")),
        "facts": _facts(look, notes, ("modules that met the rule", "modules"), ("modules that met it at this step", "affected"),
                            ("steps on which the rule was met", "affected_steps")),
        "measured": [_kind_check(look, "modules_not_judged"),
                     look.measured("counts of padded or masked positions", status="unavailable",
                                   note="The incident and this evidence carry no count of padded or masked positions"
                                        " for the module's inputs." if padding is None else
                                        look.say("The incident carries no count of padded or masked positions for the"
                                                 " module's inputs; the batch plan's count of padded positions,"
                                                 " {padding}, is a total over the updates it counted"
                                                 " (batch_plan.observed.tokens.padding), not a count at the records"
                                                 " the rule compared.", padding=padding))],
        "entities": _entities(look, notes, modules=names),
        "timing": _guide._timing(
            None, step, "sliding_window",
            look.say("The median zero_frac of a module's last {recent} records is compared with its median over the"
                     " module's first {window} records, a reference that is fixed once and does not move with the run;"
                     " a rise of {rise} meets the rule (ACT_DEAD_RISE={rise}, ACT_RECENT={recent},"
                     " ACT_WINDOW={window}). A module is judged from record {needs} on.", recent=recent, window=window,
                     rise=rise, needs=window + recent),
            look.say("Step {step} is the first record at which the rise was met. The share began to rise before it, at"
                     " a record the incident does not name: the reference is the module's first {window} records, so a"
                     " share that has risen slowly since then is reported at the first record where the last {recent}"
                     " lie {rise} above it.", step=step, window=window, recent=recent, rise=rise)),
        "scope_limit": "One rank's recorded share of exact zeros in the outputs of the modules the capture watched. For"
                       " an activation that is seldom exactly zero the share says little, and the incident does not name"
                       " the activation. " + _NO_BATCH + " " + _guide._NO_ATTEMPT,
        "cadence": _LAYER_CADENCE,
        "checks": ("layers",),
        "next_check": {
            "action": look.say("Read zero_frac of {module} from its first record to step {step} beside the count of"
                               " padded or masked positions of the same steps and the gradient norms of the parameters"
                               " that feed it, before changing the learning rate or the initialization.",
                               module=first.get("module"), step=step),
            "inspect": ["modules", "affected", "affected_steps", "the step records' layers and grad_norms"],
            "what_it_separates": "A share that rises with the count of padded positions is consistent with the inputs;"
                                 " one that rises on inputs without padding while the gradients into the module shrink"
                                 " is consistent with units that stopped firing.",
        },
        "cannot_conclude": [
            "A higher share of zeros does not show that units have stopped for good: that needs the share on inputs"
            " without padding and the gradients that reach the module.",
            "The rise is not attributed to the step named, which is only where the last records first lay that far"
            " above the first ones.",
            "Padding is not excluded: no count of padded or masked positions is in this evidence." if padding is None
            else "Padding is not excluded: the batch plan's count of padded positions is a total over the updates it"
                 " counted, not a count at the records the rule compared.",
        ],
        "notes": notes,
    }


_ATTENTION_RULES = {
    "attention_collapse": (
        "the mean entropy share of {module}", "{ratio} times its baseline {baseline}", "ratio",
        "the mean entropy share of the module's heads is at most {limit} times its baseline (ATTN_COLLAPSE_RATIO)",
        _ev_common.ATTN_COLLAPSE_RATIO,
        "Read the entropy share and the largest logit of {module} at every probe up to step {confirmed}, with the"
        " probe's mask and positions at step {step}, and see whether attention_logit_growth names the same module,"
        " before changing the learning rate or the attention.",
        "A share that falls while the largest logit grows is consistent with sharper scores; a share that falls with a"
        " steady logit is consistent with a change in the mask or the positions of the probe.",
        "A low entropy share on the probe does not show that the loss suffered: the incident carries no loss."),
    "attention_uniform": (
        "the mean entropy share of {module}", "{rise} above its baseline {baseline}", "rise",
        "the mean entropy share is at least {limit} and at least {rise} above its baseline (ATTN_UNIFORM,"
        " ATTN_UNIFORM_RISE)", _ev_common.ATTN_UNIFORM,
        "Read the entropy share of {module} at every probe up to step {confirmed} beside the weight norms and gradient"
        " norms of its query and key projections and the probe's mask at step {step}, before changing the weight"
        " decay or the attention.",
        "Projections whose norms shrink toward zero are consistent with scores that flatten; steady norms with a"
        " changed mask are consistent with the probe's inputs.",
        "A module that was near uniform from its first probes is never reported, so its absence here says nothing"
        " about it."),
    "attention_logit_growth": (
        "the largest pre-softmax logit of {module}", "{ratio} times its baseline {baseline}", "ratio",
        "the largest pre-softmax logit is at least {limit} times its baseline (ATTN_LOGIT_FACTOR)",
        _ev_common.ATTN_LOGIT_FACTOR,
        "Read the largest logit and the entropy share of {module} at every probe up to step {confirmed} beside the"
        " weight norms of its query and key projections, and see whether attention_collapse or non_finite is reported"
        " after it, before changing the learning rate or the attention.",
        "A logit that keeps growing with the projections' norms is consistent with unbounded scores; one that grows and"
        " then levels off is consistent with a model that settled.",
        "Growth of the largest logit does not show that training will diverge: it can level off."),
}


def _attention(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    """The three attention kinds: one probe-sampled rule each, dated at the first probe that met it and reported at
    the probe that met it again."""
    step, incident = look.step, look.incident
    what, against, third, rule, limit, action, separates, last_limit = _ATTENTION_RULES[str(look.kind)]
    confirmed = _guide._whole(incident.get("confirmed_step"))
    notes: list[str] = []
    names, first = _listed(look, "modules", "module", "affected", notes)
    window, history, sustain = _ev_common.ATTN_WINDOW, _ev_common.ATTN_MIN_HISTORY, _ev_common.ATTN_SUSTAIN
    measured = [_kind_check(look, "modules_not_judged")]
    trends = look.block("attention_trends")
    listed = trends.get("listed") if trends is not None and isinstance(trends.get("listed"), list) else []
    trend = next((t for t in listed if isinstance(t, Mapping) and t.get("module") == first.get("module")), None)
    last_probe = _guide._whole(trend.get("last_step")) if trend is not None else None
    if trend is None:
        measured.append(look.measured("evidence.attention_trends", status="missing",
                                      note=("The document carries no probe series of this module for this rank"
                                            if look.all_ranks else "The document lists no probe series for this module")
                                           + ", so its last probe step is not shown."))
    else:
        shown = {key: trend.get(key) for key in ("points", "first_step", "last_step", "first", "last")}
        measured.append(look.measured(
            "evidence.attention_trends", shown,
            step=last_probe, note="The module's largest logit at its first and its last probe; the step given is that"
                                  " of its last probe, not of the run's last record." + _cut(look, shown)))
    run_last = _guide._whole((look.block("gradient_trend") or {}).get("last_step"))
    if run_last is not None:
        measured.append(look.measured("evidence.gradient_trend.last_step", run_last, step=run_last,
                                      note="The last step of this rank's gradient series, to set beside the last probe."))
    records_last = _guide._whole(look.evidence.get("last_step"))
    if records_last is None:
        records_last = _guide._whole((look.block("compute_at_risk") or {}).get("until_step"))
    shown_last = records_last if records_last is not None else run_last
    if last_probe is not None and shown_last is not None and shown_last > last_probe:
        notes.append(look.say("The last probe that read {module} was at step {last}, and this rank's ",
                              module=first.get("module"), last=last_probe)
                     + ("records" if records_last is not None else "gradient norms")
                     + look.say(" run to step {run_last}: the values shown are those of the probe at step {step}, not a"
                                " current reading, and attention after step {last} is not shown.", run_last=shown_last,
                                step=step, last=last_probe))
    return {
        "summary": look.say("At the probe of step {step} " + what + " was {value}, " + against + ", and the rule was met"
                            " again at the next probe, step {confirmed}; {affected} module(s) met it at both probes.",
                            step=step, module=first.get("module"), value=first.get("value"),
                            baseline=first.get("baseline"), confirmed=incident.get("confirmed_step"),
                            affected=incident.get("affected"), **{third: first.get(third)}),
        "facts": _facts(look, notes, ("probe that met the rule again", "confirmed_step"), ("modules that met the rule", "modules"),
                            ("modules whose run began at this probe", "affected"),
                            ("probes inside a run that met the rule", "affected_probes"),
                            ("probes that recorded attention", "probes")),
        "measured": measured,
        "entities": _entities(look, notes, modules=names),
        "timing": _guide._timing(
            step, confirmed, "periodic_sample",
            look.say("Read at probes only: " + rule + ". A module is judged against the median of its last {window}"
                     " probes that met no rule, once it has {history} of them, and the rule must hold on {sustain}"
                     " probes in a row (ATTN_WINDOW={window}, ATTN_MIN_HISTORY={history}, ATTN_SUSTAIN={sustain}); a"
                     " probe without the module ends the run. That baseline never holds the values a robust score"
                     " needs, so none is given.", limit=limit, rise=_ev_common.ATTN_UNIFORM_RISE, window=window,
                     history=history, sustain=sustain),
            look.say("Step {step} is the first probe that met the rule and step {confirmed} the probe that met it"
                     " again; the values shown are those of the probe at step {step}. When the change began is not in"
                     " the evidence: the rule can be met some probes after a change began, an earlier probe need not"
                     " have read the module, and the training steps between probes were not read.",
                     step=step, confirmed=incident.get("confirmed_step"))),
        "scope_limit": "One rank's probe on the same fixed inputs each time, not on the training batches. Only modules"
                       " whose attention the probe could read are judged; a module it could not read is listed as not"
                       " checked. " + _NO_BATCH + " " + _guide._NO_ATTEMPT,
        "cadence": "Probes are counted, not training steps: the incident gives how many probes recorded attention"
                   " (probes) and not their spacing.",
        "checks": ("probe", "attention", "attention_not_read"),
        "next_check": {
            "action": look.say(action, module=first.get("module"), confirmed=incident.get("confirmed_step"), step=step),
            "inspect": ["modules", "confirmed_step", "affected_probes", "probes", "evidence.attention_trends",
                        "the step records' probe"],
            "what_it_separates": separates,
        },
        "cannot_conclude": [
            "The training step at which the change began is not known: the incident names the first probe that met the"
            " rule and the probe that met it again, and nothing earlier.",
            "The probe uses fixed inputs, so nothing follows for a particular training batch.",
            last_limit,
        ],
        "notes": notes,
    }


def _stalled_weights(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    names = [n for n in incident.get("parameters") or ()] if isinstance(incident.get("parameters"), list) else []
    held = incident.get("optimizer") if isinstance(incident.get("optimizer"), Mapping) else {}
    needed = _ev_common.STALL_STEPS
    notes: list[str] = []
    count = _guide._whole(incident.get("stalled"))
    if count is not None and count > len(names):
        notes.append(look.say("Only {shown} of {count} stalled parameters are listed.", shown=len(names), count=count))
    if held.get("state") != "known":
        notes.append(look.say("Which optimizer holds the listed parameters is not shown ({why}), so a parameter left"
                              " out of every optimizer is neither shown nor ruled out.", why=held.get("reason")))
    if "weight_dtypes" not in incident:
        notes.append("The weights' dtypes are not on this incident, so an update below the precision of a reduced"
                     " dtype is neither shown nor ruled out.")
    if incident.get("dtype_not_read"):
        notes.append(look.say("The dtype of {names} could not be read at their onset.", names=incident["dtype_not_read"]))
    if _guide._whole(incident.get("onsets_omitted")):
        notes.append(look.say("{n} later onset(s) are not listed.", n=incident["onsets_omitted"]))
    onsets = [o for o in incident.get("onsets") or () if isinstance(o, Mapping)] \
        if isinstance(incident.get("onsets"), list) else []
    listed = [{key: o.get(key) for key in ("step", "stalled", "trained_before")} for o in onsets]
    return {
        "summary": look.say("At step {step}, {count} parameter(s), first {name}, had a gradient and had not changed for"
                            " {run} weight checks in a row; {graded} parameters had a gradient at that check.",
                            step=step, count=incident.get("stalled"), name=names[0] if names else None,
                            run=incident.get("consecutive"), graded=incident.get("with_gradients")),
        "facts": _facts(look, notes, ("stalled parameters", "parameters"), ("parameters stalled at this check", "stalled"),
                            ("parameters with a gradient at this check", "with_gradients"),
                            ("unchanged checks in a row required", "consecutive"),
                            ("optimizer record", "optimizer.state"), ("stalled parameters no optimizer holds", "optimizer.not_held"),
                            ("how many no optimizer holds", "optimizer.not_held_count"),
                            ("how many an optimizer holds", "optimizer.held_count"),
                            ("why the optimizer record is absent", "optimizer.reason"),
                            ("weights by dtype", "weight_dtypes"), ("weight checks with a stalled parameter", "stalled_steps"),
                            ("parameters that stalled in all", "stalled_total"),
                            ("later onsets the incident does not hold", "onsets_omitted"),
                            ("stalls below a reduced dtype's precision", "below_precision_count"),
                            ("parameters whose dtype was not read", "dtype_not_read")),
        "measured": [
            _kind_check(look, "below_precision", "parameters_not_judged"),
            look.measured("onsets", listed, status="present" if onsets else "missing",
                          note="Each check at which a parameter first read as stalled, how many did, and how many of"
                               " them had changed before." + _cut(look, listed, "onsets")),
            look.measured("learning rate of the group that holds each parameter", status="unavailable",
                          note="The incident carries no learning rate; a span in which every learning rate was zero is"
                               " listed as not checked (zero_lr) and not judged."),
        ],
        "entities": _entities(look, notes, parameters=names),
        "timing": _guide._timing(
            None, step, "confirmation_streak",
            look.say("A parameter is reported when its gradient was not zero and its values were unchanged on {needed}"
                     " weight checks in a row (STALL_STEPS={needed}); the incident is dated at the check that completed"
                     " that run. A parameter without a gradient is not judged.", needed=needed),
            look.say("The first unchanged check lies at least {before} weight checks before step {step}; the incident"
                     " does not name it, and where weights are not checked on every step it lies further back in"
                     " steps.", before=needed - 1, step=step)),
        "scope_limit": "One rank's weight checks: whether each parameter's values changed since the check before, for"
                       " parameters with a gradient. It does not measure how small an update was, and a stall below the"
                       " precision of a reduced dtype is shown apart under kind_checks. " + _guide._NO_ATTEMPT,
        "cadence": "The evidence does not state how often weights were checked; the rule counts weight checks, not"
                   " training steps.",
        "checks": (_ev_weights.ZERO_LR_CHECK, "weight_norms"),
        "next_check": {
            "action": look.say("Read optimizer.not_held and weight_dtypes for {name} at step {step}, and see whether the"
                               " parameter is in a group of an optimizer that stepped with a learning rate above zero,"
                               " before changing the optimizer or the learning rate.",
                               name=names[0] if names else None, step=step),
            "inspect": ["optimizer", "parameters", "weight_dtypes", "onsets", "kind_checks.stalled_weights"],
            "what_it_separates": "A parameter no optimizer holds is consistent with one left out of the optimizer; one"
                                 " that is held in a reduced dtype is consistent with updates below the weight's"
                                 " precision; one held in full precision is consistent with a learning rate of zero"
                                 " or a step that was not applied.",
        },
        "cannot_conclude": [
            "The incident does not show a fault where updates are smaller than the spacing of a reduced dtype.",
            "A parameter without a gradient is not judged, so a parameter that is meant to be frozen is not reported"
            " here.",
            "Nothing follows for the steps between two weight checks.",
        ],
        "notes": notes,
    }


def _frozen_weights_changed(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    names = list(incident.get("parameters") or ()) if isinstance(incident.get("parameters"), list) else []
    since = _guide._whole(incident.get("since_step"))
    notes: list[str] = []
    if since is None:
        notes.append("The incident does not name the step of the earlier check, so the interval of the change has no"
                     " known start.")
    if _guide._whole(incident.get("unnamed")):
        notes.append(look.say("{n} changed tensor(s) are counted and not named.", n=incident["unnamed"]))
    if isinstance(incident.get("limits"), str):
        notes.append(look.say("The check states a limit: {limits}", limits=incident["limits"]))
    coverage = _guide._at(look.evidence, f"kind_checks.{look.kind}.coverage")[1]
    return {
        "summary": look.say("{changed} tensor(s) declared frozen, first {name}, held other values at the check of step"
                            " {step} than at the check of step {since}.", changed=incident.get("changed"),
                            name=names[0] if names else None, step=step, since=incident.get("since_step")),
        "facts": _facts(look, notes, ("step of the earlier check", "since_step"), ("frozen tensors that changed", "parameters"),
                            ("tensors changed at this check", "changed"), ("what differed for each", "evidence"),
                            ("how tensors are compared", "method"), ("positions sampled a tensor", "samples"),
                            ("positions compared at this check", "positions_compared"),
                            ("elements watched", "elements_watched"), ("changed tensors not named", "unnamed"),
                            ("limit the check states", "limits"), ("frozen tensors seen changed in all", "parameters_total"),
                            ("later checks at which other tensors first differed", "later")),
        "measured": [look.measured(f"kind_checks.{look.kind}.coverage", coverage,
                                   note="What the checks covered: the method, the tensors watched, the checks made and"
                                        " compared, and any tensor refused" + _run_s(look) + "."
                                        + _cut(look, coverage, f"kind_checks.{look.kind}.coverage"))
                     if isinstance(coverage, Mapping) else
                     look.measured(f"kind_checks.{look.kind}.coverage", status="missing",
                                   note="The document does not say what the frozen-parameter checks covered"
                                        + (" on this rank." if look.all_ranks else "."))],
        "entities": _entities(look, notes, parameters=names),
        "timing": _guide._timing(
            None, step, "periodic_sample",
            look.say("Each check compares the sampled positions and the norm of every watched frozen tensor with their"
                     " values at the tensor's check before (records needed: {needed}). A tensor is reported once, at"
                     " the first check where it differs; later lists up to {later} further checks at which other"
                     " tensors first differed.", needed=_ev_frozen.FROZEN_RECORDS_NEEDED, later=_ev_frozen.FROZEN_LATER),
            look.say("The change lies after step {since} and at or before step {step}; the check does not say at which"
                     " step inside that interval, and a tensor that changed again later is not reported again.",
                     since=incident.get("since_step"), step=step)),
        "scope_limit": look.say("The tensors declared frozen and watched on this rank, compared at sampled positions and"
                                " by norm (method {method}, {samples} positions a tensor): a change at a position that"
                                " was not sampled, which leaves the norm as it was, is not seen.",
                                method=incident.get("method"), samples=incident.get("samples"))
                       + " " + _guide._NO_ATTEMPT,
        "cadence": "The evidence does not state how often the check ran; the interval of a change is the one between"
                   " two checks of the tensor.",
        "checks": (_ev_frozen.FROZEN_CHECK,),
        "next_check": {
            "action": look.say("List the optimizer's parameter groups and every tensor that shares storage with {name},"
                               " and look for a checkpoint load, an in-place write or a weight-decay step after step"
                               " {since} and up to step {step}, before changing which parameters are frozen.",
                               name=names[0] if names else None, since=incident.get("since_step"), step=step),
            "inspect": ["parameters", "evidence", "since_step", "later", f"kind_checks.{look.kind}.coverage"],
            "what_it_separates": "A frozen tensor found in a parameter group is consistent with an optimizer term that"
                                 " moves it without a gradient; one that shares storage with a trained tensor is"
                                 " consistent with tying; neither is consistent with a write or a load inside the"
                                 " interval.",
        },
        "cannot_conclude": [
            "The check does not name the line of code or the single step that changed the tensor.",
            "A frozen tensor that is not listed was not shown to be unchanged at positions that were not sampled.",
            "Nothing follows for a frozen tensor the check did not watch or could not read.",
        ],
        "notes": notes,
    }


def _replica_activation_mismatch(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    """Judged across the ranks of a replica group. The incident lists no `ranks`, so the form sets the look's own to
    the ranks the document shows as compared for the incident's launch, group and step, else those of the group the
    incident gives numbers for, else the declared group."""
    step, incident = look.step, look.incident
    blocks = [b for b in incident["blocks"] if isinstance(b, str)] if isinstance(incident.get("blocks"), list) else []
    group = _guide._wholes(incident.get("group"))
    numbers = incident.get("numbers") if isinstance(incident.get("numbers"), Mapping) else {}
    shown = numbers.get(blocks[0]) if blocks and isinstance(numbers.get(blocks[0]), Mapping) else {}
    with_numbers = [rank for rank in group if str(rank) in shown]
    across = look.evidence.get("activation_across_ranks")
    across = across if isinstance(across, Mapping) else None
    differ = across.get("differ") if across is not None and isinstance(across.get("differ"), Mapping) else {}
    counted = ({key: across.get(key) for key in ("steps", "compared", "agree")}
               | {"differ": {key: differ.get(key) for key in ("count", "first", "last")}} if across is not None else None)
    entries = differ.get("entries") if isinstance(differ.get("entries"), list) else []
    entry = next((e for e in entries if isinstance(e, Mapping)
                  and all(e.get(key) == incident.get(key) for key in ("step", "launch", "group"))), None)
    absent = _guide._wholes(entry.get("missing")) if entry is not None else []
    compared = (_guide._wholes(entry.get("compared")) if entry is not None else []) or with_numbers
    look.across = compared or group
    notes: list[str] = []
    if entry is None and compared:
        notes.append(look.say("The document does not list the comparison of this incident's launch and group at step"
                              " {step}, so the ranks compared are those the incident gives numbers for, and a rank of"
                              " the group without a probe is not named.", step=step))
    why = entry.get("missing_why") if entry is not None and isinstance(entry.get("missing_why"), Mapping) else {}
    failed = [rank for rank in absent if str(rank) in why]
    if absent and not failed:
        notes.append(look.say("Rank(s) {absent} of the group have no probe at step {step} and were not compared; the"
                              " comparison is among rank(s) {compared}.", absent=absent, step=step, compared=compared))
    elif absent:
        notes.append(look.say("Rank(s) {absent} of the group have no probe reading at step {step} and were not"
                              " compared, the probe of rank(s) {failed} having failed there; the comparison is among"
                              " rank(s) {compared}.", absent=absent, step=step, failed=failed, compared=compared))
    if not compared and not group:
        notes.append("The incident's group is not a list of ranks and the document lists no entry for this step, so no"
                     " rank is shown as compared.")
    elif not compared:
        notes.append("The incident's numbers were cut for size and the document lists no entry for this step, so the"
                     " ranks compared are shown as the declared group." if "numbers" not in incident else
                     "The incident gives no numbers for the ranks of its group and the document lists no entry for this"
                     " step, so the ranks compared are shown as the declared group.")
    total = _guide._whole(incident.get("blocks_total"))
    if total is not None and total > len(blocks):
        notes.append(look.say("Only {shown} of {total} differing blocks are listed.", shown=len(blocks), total=total))
    timing = _guide._timing(
        step, step, "cross_rank_join",
        "At a probe step where the ranks of the group ran the probe on an input that was read and equal, their block"
        " outputs are compared by signature. A difference raises this incident only where the probe ran on CPU; on a"
        " GPU the same difference is kept as evidence only (" + _compare.NOT_MEASURED + ") and raises none. Probe steps"
        " in a row with the same difference are one incident (last_step, steps).",
        look.say("Step {step} is the first probe step at which the outputs differed. The difference arose after the"
                 " last probe step at which they agreed, which the incident does not name, and training steps between"
                 " probes were not compared.", step=step))
    timing["through_step"] = _guide._whole(incident.get("last_step"))
    return {
        "summary": look.say("At the probe of step {step} the ranks compared gave different outputs for {total}"
                            " block(s), first {block}, on the same probe input (launch {launch}, group {group}).",
                            step=step, total=incident.get("blocks_total"), block=blocks[0] if blocks else None,
                            launch=incident.get("launch"), group=incident.get("group")),
        "facts": _facts(look, notes, ("launch", "launch"), ("replica group declared", "group"), ("blocks that differ", "blocks"),
                            ("blocks that differ in all", "blocks_total"), ("which rank stands apart", "attribution"),
                            ("each rank's numbers for a block", "numbers"), ("numerical settings", "numerical_settings"),
                            ("source", "source"), ("last probe step with this difference", "last_step"),
                            ("probe steps with this difference", "steps")),
        "measured": [
            look.measured("evidence.activation_across_ranks", counted,
                          note="Probe steps compared across ranks: how many could raise an incident, how many were kept"
                               " as evidence only, how many agreed and how many differed." + _cut(look, counted))
            if across is not None else
            look.measured("evidence.activation_across_ranks", status="missing",
                          note="The document carries no count of the probe steps compared."),
            _kind_check(look, "coverage"),
            look.measured("evidence.replica", status="present" if isinstance(look.evidence.get("replica"), Mapping)
                          else "missing", note="The comparison of the same ranks' weights in this document, to read"
                                               " beside this incident."),
        ],
        "entities": _entities(look, notes, modules=blocks, replica_group=group),
        "timing": timing,
        "scope_limit": "A comparison across the ranks of one replica group at probe steps, for ranks that ran the probe"
                       " on CPU with equal inputs. It does not say which rank is right: where attribution names"
                       " outliers, they are the ranks that stand apart from the others, which need not be the wrong"
                       " ones, and it says nothing for a rank without a probe reading at that step. The numbers are"
                       " each rank's spread, largest value and count of values that are not finite for a block.",
        "cadence": "Compared at probe steps only: the document gives their count and their first and last step"
                   " (activation_across_ranks.steps), not their spacing.",
        "checks": ("replica_probe",),
        "next_check": {
            "action": look.say("Compare numbers of {block} across the ranks at step {step} with the comparison of the"
                               " same ranks' weights at or before that step and with numerical_settings, and see"
                               " whether every rank ran the probe in evaluation mode with the same buffers, before"
                               " changing the model or the data.", block=blocks[0] if blocks else None, step=step),
            "inspect": ["numbers", "blocks", "attribution", "numerical_settings", "evidence.replica",
                        "evidence.activation_across_ranks"],
            "what_it_separates": "Weights that already differ across the ranks are consistent with replicas that"
                                 " drifted; equal weights with differing buffers or a stochastic layer left active are"
                                 " consistent with the probe's own conditions; neither is consistent with differing"
                                 " numerical settings.",
        },
        "cannot_conclude": [
            "Differing outputs do not show that the weights differ: buffers, a stochastic layer or the probe's mode can"
            " differ with equal weights.",
            "The absence of this incident on GPU ranks does not show that their outputs agree: there a difference is"
            " kept as evidence only.",
            "Nothing follows for a rank of the group that has no probe reading at this step.",
        ],
        "notes": notes,
    }


_FORMS = {
    ("activation_spike", None): _activation_spike,
    ("activation_drift", None): _activation_drift,
    ("dead_activations", None): _dead_activations,
    **{(kind, None): _attention for kind in _ATTENTION_RULES},
    ("stalled_weights", None): _stalled_weights,
    ("frozen_weights_changed", None): _frozen_weights_changed,
    ("replica_activation_mismatch", None): _replica_activation_mismatch,
}

_HYPOTHESES = {
    ("activation_spike", None): (
        ("unusual_inputs", "The microbatches of this step may hold unusually long sequences or extreme input values."),
        ("growing_block_output", "The output of one block may have been growing and passed the threshold at this step."),
        ("large_weight_update", "A large update just before this step may have raised one block's output."),
        ("normalization_or_positions", "A normalization layer or the position inputs may have behaved differently on"
                                       " this step."),
    ),
    ("activation_drift", None): (
        ("weights_growing_or_shrinking", "The weights that feed the module may be growing or shrinking steadily, as"
                                         " under too little or too much weight decay."),
        ("data_or_schedule_stage", "The data or the schedule may have moved to another stage."),
        ("normalization_scale", "The scale of a normalization layer before the module may have moved."),
    ),
    ("dead_activations", None): (
        ("units_stopped_firing", "Units of the module may have been pushed to where their output stays at zero, as"
                                 " after a large update."),
        ("more_padding", "More padded or masked positions may be passing through the module than in its first"
                         " records."),
        ("bias_below_threshold", "A bias or a decay term may have moved the inputs of the activation below its"
                                 " threshold."),
    ),
    ("attention_collapse", None): (
        ("sink_position", "The heads may have come to attend to one position, such as a first or a delimiter token."),
        ("sharper_scores", "The query and key scores may have grown, which sharpens the attention weights."),
        ("mask_or_positions", "The mask or the position inputs of the probe may have changed."),
    ),
    ("attention_uniform", None): (
        ("projections_shrinking", "The query and key projections may have shrunk toward zero, which flattens the"
                                  " scores."),
        ("mask_off", "The attention mask may have been turned off or inverted on the probe."),
        ("score_scaling", "A scaling of the scores before the softmax may have flattened them."),
    ),
    ("attention_logit_growth", None): (
        ("projection_norm_growth", "The norms of the query and key projections, or of the activations they read, may"
                                   " be growing without a bound."),
        ("rate_or_decay", "The learning rate or the weight decay on those projections may not hold their growth."),
        ("early_instability", "The growth may be an early stage of the numerical instability that other kinds report"
                              " later."),
    ),
    ("stalled_weights", None): (
        ("left_out_of_optimizer", "The parameter may not be in any parameter group of an optimizer that steps."),
        ("zero_learning_rate", "The parameter's group may have a learning rate of zero, or may hold a detached copy."),
        ("below_precision", "The updates may be smaller than the spacing of the dtype the weight is held in."),
        ("step_not_applied", "The optimizer's step may have been skipped or not called for that group."),
    ),
    ("frozen_weights_changed", None): (
        ("still_in_optimizer", "The frozen tensor may still be in a parameter group, where weight decay or momentum"
                               " moves it without a gradient."),
        ("shared_or_written", "The tensor may share storage with a trained one, or may have been written in place, as"
                              " by an average of weights or a merge."),
        ("overwritten_by_load", "A checkpoint load or a broadcast may have written over the tensor inside the"
                                " interval."),
    ),
    ("replica_activation_mismatch", None): (
        ("weights_drifted", "The ranks' weights may already differ."),
        ("buffers_not_synchronized", "The ranks' buffers may differ, such as running statistics that are not"
                                     " synchronized."),
        ("stochastic_layer_active", "A stochastic layer may have been active while the probe ran."),
        ("numerical_settings", "The ranks may differ in numerical settings or thread count."),
    ),
}
