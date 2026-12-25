"""The guidance forms of the three kinds that read a router's choices among experts: `moe_imbalance`,
`starved_experts` and `routing_entropy_collapse`.

A router's counts are assignments: a token sent to k experts is counted k times, and the field the samples call
`routed_tokens` is the sum of the expert counts. A sample marked missing says that the record held no counts for the
router or counts that sum to zero, and not which; it was not judged and no expert is read as unused from it. A router
the capture refused is listed as not checked. The incident's values are those of the sample it
names, not of the router's last sample; where the document holds the samples, the last one is shown beside it at its
own step.

Imports `evidence_guidance_common` and the detectors' constants."""

from __future__ import annotations

from typing import Any, Mapping

from . import evidence_common as _ev_common
from . import evidence_guidance_common as _guide
from . import evidence_moe as _ev_moe


_RANK_ONLY = "The counts are those of this rank's tokens only; they are not summed over ranks."
_CADENCE = ("The evidence does not state how often router counts were recorded; each sample is one recorded step, and"
            " a window counts samples, not training steps.")


def _router_samples(look: "_guide._Look", router: Any) -> list[Mapping[str, Any]] | None:
    """The samples of one router in step order from one rank's evidence, or None when the document holds none: a
    report without samples, and every all-ranks document, which carries no rank's samples."""
    listed = look.evidence.get("samples")
    if look.all_ranks or not isinstance(listed, list):
        return None
    return [s for s in listed if isinstance(s, Mapping) and s.get("router") == router]


def _top_k(look: "_guide._Look", router: Any) -> int | None:
    named = None if look.all_ranks else look.evidence.get("top_k")
    return _guide._whole(named.get(router)) if isinstance(named, Mapping) and isinstance(router, str) else None


def _number(value: Any, default: float) -> Any:
    """A threshold as it was given, a whole number or a float, else `default`."""
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _thresholds_path(look: "_guide._Look", name: str) -> list[str]:
    """Where the document holds the thresholds the incident's rank was judged with, for a next check to read."""
    for path in ("thresholds_by_rank", "detection.thresholds", "thresholds", name):
        found, held = _guide._at(look.evidence, path)
        if found and held is not None:
            return ["evidence." + path]
    return []


def _own_sample(look: "_guide._Look", counted: list[Mapping[str, Any]], at: Any) -> Mapping[str, Any] | None:
    """The incident's own sample among a router's samples with counts: the one at step `at`, or, where the step was
    written more than once, the one whose layer, diversity and overloaded and dead experts equal those the incident
    carries; None where no single sample is, so that no other writing's counts stand in for the incident's."""
    here = [s for s in counted if s.get("step") == at]
    if len(here) > 1:
        keys = [key for key in ("layer", "diversity", "overloaded", "dead") if key in look.incident]
        here = [s for s in here if keys and all(s.get(key) == look.incident[key] for key in keys)]
    return here[0] if len(here) == 1 else None


def _counts(look: "_guide._Look", router: Any, at: Any, notes: list[str], *keys: str) -> list[dict[str, Any]]:
    """What the document's samples say beside an incident on `router` at step `at`: the counts of the incident's own
    sample (`_own_sample`) as assignments, or no count where the step holds several and none is told to be its own, the
    router's last sample with counts at its own step, and how many samples are marked missing."""
    samples = _router_samples(look, router)
    if samples is None:
        return [look.measured("evidence.samples", status="missing",
                              note=("The document carries no router samples for this rank" if look.all_ranks else
                                    "The document holds no router samples")
                                   + ", so the counts behind this incident and the router's later samples are not"
                                     " shown.")]
    k = _top_k(look, router)
    counted = [s for s in samples if not s.get("missing")]
    absent = [s for s in samples if s.get("missing")]
    out = []
    here = _own_sample(look, counted, at)
    if here is not None:
        out.append(look.measured(
            "evidence.samples at the incident's step",
            {"counts": here.get("counts"), "assignments": here.get("routed_tokens"), "experts_per_token": k,
             **{key: here[key] for key in keys if key in here}}, step=_guide._whole(here.get("step")),
            note="The router's expert counts at this step. routed_tokens in the samples is their sum, the assignments:"
                 " a token sent to several experts is counted once for each."))
    elif any(s.get("step") == at for s in counted):
        out.append(look.measured(
            "evidence.samples at the incident's step", status="unavailable",
            note=look.say("Step {step} holds {n} samples of this router with counts, as a step written more than once"
                          " does, and the incident's fields do not tell which one is its own, so no counts are shown"
                          " for it.", step=at, n=sum(1 for s in counted if s.get("step") == at))))
    last = counted[-1] if counted else None
    if last is not None and last is not here:
        out.append(look.measured(
            "evidence.samples, the router's last sample",
            {"counts": last.get("counts"), "overloaded": last.get("overloaded"), "dead": last.get("dead")},
            step=_guide._whole(last.get("step")),
            note="The last recorded sample of this router, at its own step; the incident's values are those of the"
                 " step it names."))
    out.append(look.measured(
        "evidence.samples marked missing", len(absent),
        note="Records whose sample of this router is marked missing: the record held no counts for the router, or"
             " counts that sum to zero. They were not judged."))
    if absent:
        notes.append(look.say("{n} record(s) are marked missing for router {router}, the first at step {first}: each"
                              " held no counts for the router, or counts that sum to zero; they were not judged, and"
                              " no expert is read as unused from them.", n=len(absent), router=router,
                              first=absent[0].get("step")))
    return out


def _moe_imbalance(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    router = incident.get("router")
    over = incident.get("overloaded") if isinstance(incident.get("overloaded"), list) else []
    dead = incident.get("dead") if isinstance(incident.get("dead"), list) else []
    notes: list[str] = []
    measured = _counts(look, router, incident.get("step"), notes, "overload_rule")
    base = _number(_guide._threshold(look, "overload_threshold"), _ev_common.OVERLOAD_THRESHOLD)
    counted = [s for s in _router_samples(look, router) or () if not s.get("missing")]
    here = _own_sample(look, counted, incident.get("step")) or {}
    fired = here["overload_rule"].get("rule") if isinstance(here.get("overload_rule"), Mapping) else None
    parts = ([look.say("expert(s) {over} listed as overloaded", over=over)
              + (look.say(" (overload_rule {fired})", fired=fired) if isinstance(fired, str) else "")] if over else []) \
        + ([look.say("no assignment to expert(s) {dead}", dead=dead)] if dead else [])
    rule = look.say("A router that sends each token to one or two experts is judged on each step's shares of the"
                    " assignments: an expert is overloaded above a threshold that is the largest of {base}, one and a"
                    " half even shares and an even share plus three standard deviations (OVERLOAD_THRESHOLD={base})."
                    " A router that sends each token to three or more is judged against its own earlier samples, once"
                    " it has {history} (DIVERSITY_DROP={drop}, OVERLOAD_JUMP={jump}, OVERLOAD_MIN_HISTORY={history});"
                    " before that, a sample with experts listed as dead is judged on its shares against a threshold"
                    " the sample gives (overload_rule collapse)."
                    " An expert with no assignment at the step is listed as dead where an expert is overloaded or where"
                    " that many empty experts are not expected under even routing.", base=base,
                    history=_ev_common.OVERLOAD_MIN_HISTORY, drop=_ev_common.DIVERSITY_DROP, jump=_ev_common.OVERLOAD_JUMP)
    if incident.get("since_start") is True:
        timing = _guide._timing(
            step, _guide._whole(incident.get("reportable_step")), "confirmation_streak",
            rule + look.say(" A router flagged from its first sample at step 0 is reported only once {grace} samples in"
                            " a row were flagged (MOE_START_GRACE={grace}).", grace=_ev_moe.MOE_START_GRACE),
            look.say("The router was flagged on every sample from step {step}; the incident is dated there and became"
                     " reportable at step {reportable}. Its values are those of the sample at step {step}.",
                     step=step, reportable=incident.get("reportable_step")))
    else:
        timing = _guide._timing(
            step, step, "immediate", rule + " One judged sample is enough.",
            look.say("The first affected step and the detection step are the same sample, the first one flagged; the"
                     " incident's values are those of step {step}, not of the router's last sample.", step=step))
    return {
        "summary": look.say("At step {step} router {router} had ", step=step, router=router)
                   + (" and ".join(parts) or "no expert listed as overloaded or dead")
                   + look.say("; the diversity of its counts was {diversity}.", diversity=incident.get("diversity")),
        "facts": look.facts(("position of the router", "layer"), ("router", "router"),
                            ("diversity of the counts", "diversity"), ("experts listed as overloaded", "overloaded"),
                            ("experts with no assignment", "dead"), ("flagged since the first sample", "since_start"),
                            ("step at which it became reportable", "reportable_step")),
        "measured": measured,
        "entities": _guide._entities(look, routers=[router], experts=[*over, *dead]),
        "timing": timing,
        "scope_limit": "One router's expert counts on one rank. " + _RANK_ONLY + " A step with too few assignments to"
                       " tell an expert's share from even routing is not judged, and a router the capture could not"
                       " count is listed as not checked and never counted as zero. Experts are named by position; the"
                       " incident does not say what an expert does. " + _guide._NO_ATTEMPT,
        "cadence": _CADENCE,
        "checks": ("router", _ev_moe.IMBALANCE_TRAFFIC_CHECK, _ev_moe.MOE_ROUTING_CHECK),
        "next_check": {
            "action": look.say("Read the counts of router {router} in the samples from twenty steps before step {step}"
                               " to its last sample, with the balance term of the loss where the run logs one and any"
                               " routing_entropy_collapse of the same router, before changing the balance term or the"
                               " router.", router=router, step=step),
            "inspect": ["router", "overloaded", "dead", "diversity", "since_start", "evidence.samples", "evidence.top_k"],
            "what_it_separates": "Counts that tilt step by step toward the same expert are consistent with a feedback"
                                 " in the router; counts that are uneven from the first sample are consistent with its"
                                 " starting state; counts that follow the kind of input are consistent with the data"
                                 " of this rank.",
        },
        "cannot_conclude": [
            "One rank's counts do not show how the router routes on the other ranks.",
            "An expert listed as dead had no assignment at this step; that does not show it is unused at other steps.",
            "A record without counts for the router is not a record of zero counts.",
        ],
        "notes": notes,
    }


def _starved_experts(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    experts = [e for e in incident.get("experts") or () if isinstance(e, Mapping)] \
        if isinstance(incident.get("experts"), list) else []
    first = next((e for e in experts if e.get("step") == incident.get("step")), experts[0] if experts else {})
    router = first.get("router")
    window = _guide._whole(_guide._threshold(look, "starve_window")) or _ev_common.STARVE_WINDOW
    ratio = _number(_guide._threshold(look, "starve_ratio"), _ev_common.STARVE_RATIO)
    notes: list[str] = []
    measured = _counts(look, router, incident.get("step"), notes, "starved_shares")
    return {
        "summary": look.say("{n} expert(s) received less than {ratio} of an even share of the assignments over a window"
                            " of {window} samples, the first being expert {expert} of router {router} at step {step}"
                            " with a share of {share}.", n=len(experts), ratio=ratio, window=window,
                            expert=first.get("expert"), router=router, step=step, share=first.get("window_share")),
        "facts": look.facts(("starved experts, each with the first step its window met the rule", "experts")),
        "measured": measured,
        "entities": _guide._entities(look, routers=list(dict.fromkeys(_guide._brief(e.get("router")) for e in experts)),
                                      experts=[e.get("expert") for e in experts]),
        "timing": _guide._timing(
            None, step, "sliding_window",
            look.say("Over a router's last {window} samples with counts, an expert is starved when its share of the"
                     " window's assignments is below {ratio} of an even share, provided even routing would give each"
                     " expert at least {least} assignments in the window (STARVE_WINDOW, STARVE_RATIO,"
                     " STARVE_MIN_EXPECTED={least}). An expert listed as dead at the window's last sample is left out.",
                     window=window, ratio=ratio, least=_ev_common.STARVE_MIN_EXPECTED),
            look.say("Step {step} is the last sample of the first window that met the rule, so the shortfall began up"
                     " to {before} samples earlier, at a sample the incident does not name. window_share is the share"
                     " over that window, not a current reading.", step=step, before=window - 1)),
        "scope_limit": "Expert counts of one rank, summed over a window. window_share is a share of assignments, not of"
                       " tokens: a token sent to several experts is counted once for each. " + _RANK_ONLY + " A router"
                       " whose windows held too few assignments is not judged, and a record without counts for a router"
                       " is left out of its window and never counted as zero. " + _guide._NO_ATTEMPT,
        "cadence": _CADENCE,
        "checks": ("router", "starve_traffic", _ev_moe.MOE_ROUTING_CHECK),
        "next_check": {
            "action": look.say("Read the counts of expert {expert} of router {router} in the {window} samples that end"
                               " at step {step}, with the gradient norms of that expert's parameters and any"
                               " stalled_weights that names them, before changing the router or the balance term.",
                               expert=first.get("expert"), router=router, window=window, step=step),
            "inspect": ["experts", "evidence.samples", "evidence.top_k", *_thresholds_path(look, "starve_window")],
            "what_it_separates": "Counts that fall across the window while the expert's parameters still get gradients"
                                 " are consistent with the router moving away from it; counts near zero from the first"
                                 " sample are consistent with its starting state.",
        },
        "cannot_conclude": [
            "The shortfall is not attributed to the inputs of the step named: it is a sum over the window.",
            "An expert starved on this rank is not shown to be starved on the other ranks.",
            "An expert listed as dead at the window's last sample is left out, so the list is not every expert with few"
            " assignments.",
        ],
        "notes": notes,
    }


def _routing_entropy_collapse(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    step, incident = look.step, look.incident
    router = incident.get("router")
    routers = [r for r in incident.get("routers") or () if isinstance(r, Mapping)] \
        if isinstance(incident.get("routers"), list) else []
    notes: list[str] = []
    total = _guide._whole(incident.get("routers_total"))
    if total is not None and total > len(routers):
        notes.append(look.say("Only {shown} of {total} routers that met the rule are listed.", shown=len(routers),
                              total=total))
    if "score_note" in incident:
        words = _ev_common._SCORE_WORDS.get(incident["score_note"]) if isinstance(incident["score_note"], str) else None
        notes.append(look.say("No robust score is given ({note}): {words}.", note=incident["score_note"],
                              words=words if isinstance(words, str) else "the reason is not one this reader knows"))
    measured = _counts(look, router, incident.get("step"), notes)
    window, history = _ev_common.ENTROPY_WINDOW, _ev_common.ENTROPY_MIN_HISTORY
    sustain, limit = _ev_common.ENTROPY_SUSTAIN, _ev_common.ENTROPY_COLLAPSE_RATIO
    return {
        "summary": look.say("At step {step} the mean entropy of router {router}'s choice for a token was {share} of its"
                            " largest value for {experts} experts, {ratio} times its baseline {baseline}, and the rule"
                            " held for {run} readings in a row through step {confirmed}; {total} router(s) met it.",
                            step=step, router=router, share=incident.get("share"), experts=incident.get("n_experts"),
                            ratio=incident.get("ratio"), baseline=incident.get("baseline"),
                            run=incident.get("consecutive"), confirmed=incident.get("confirmed_step"),
                            total=incident.get("routers_total")),
        "facts": look.facts(("reading that completed the run", "confirmed_step"), ("router", "router"),
                            ("share of the largest entropy", "share"), ("baseline share", "baseline"),
                            ("ratio to the baseline", "ratio"), ("experts of the router", "n_experts"),
                            ("readings in the baseline", "baseline_records"), ("robust score", "score"),
                            ("why no robust score", "score_note"), ("readings in a row required", "consecutive"),
                            ("routers that met the rule", "routers"), ("routers that met it in all", "routers_total")),
        "measured": measured,
        "entities": _guide._entities(look, routers=[r.get("router") for r in routers] or [router]),
        "timing": _guide._timing(
            step, _guide._whole(incident.get("confirmed_step")), "confirmation_streak",
            look.say("A router's share is the mean entropy of its choice for a token over the logarithm of its expert"
                     " count. It is compared with the median of the router's last {window} readings that met no rule, once"
                     " it has {history}; a share at most {limit} times that median on {sustain} readings in a row meets"
                     " the rule (ENTROPY_COLLAPSE_RATIO={limit}, ENTROPY_MIN_HISTORY={history},"
                     " ENTROPY_SUSTAIN={sustain}, ENTROPY_WINDOW={window}). The run of readings starts again in a new"
                     " attempt and after more than {gap} records that were not judged (ENTROPY_GAP={gap}).",
                     history=history, limit=limit, sustain=sustain, window=window, gap=_ev_common.ENTROPY_GAP),
            look.say("Step {step} is the first reading that met the rule and step {confirmed} the reading that"
                     " completed the run; share, baseline and ratio are those of step {step}, not of a later reading.",
                     step=step, confirmed=incident.get("confirmed_step"))),
        "scope_limit": "One rank's readings of routers whose logits the capture could read; a router whose output could"
                       " not be read as logits, or that was not read, is listed as not checked. The share is the entropy of"
                       " one token's choice, averaged over tokens: it is not the spread of the expert counts. "
                       + _guide._NO_ATTEMPT,
        "cadence": "The evidence does not state how often the entropy was recorded; the rule counts readings, not"
                   " training steps.",
        "checks": (_ev_moe.ENTROPY_CHECK,),
        "next_check": {
            "action": look.say("Compare share and ratio of router {router} with its expert counts in the samples from"
                               " step {step} to step {confirmed} and with any moe_imbalance of the same router, before"
                               " changing the router or its regularization.", router=router, step=step,
                               confirmed=incident.get("confirmed_step")),
            "inspect": ["router", "share", "baseline", "ratio", "routers", "evidence.samples"],
            "what_it_separates": "A low entropy for a token with counts that stay even is consistent with each token"
                                 " choosing firmly among experts that all stay in use; a low entropy with counts on"
                                 " few experts is consistent with the router settling on those experts.",
        },
        "cannot_conclude": [
            "A low entropy for a token does not show that the router sends everything to one expert: the counts can"
            " stay even.",
            "Nothing follows for a router whose logits were not read.",
            "The readings are this rank's only.",
        ],
        "notes": notes,
    }


_FORMS = {
    ("moe_imbalance", None): _moe_imbalance,
    ("starved_experts", None): _starved_experts,
    ("routing_entropy_collapse", None): _routing_entropy_collapse,
}

_HYPOTHESES = {
    ("moe_imbalance", None): (
        ("balance_term_weak", "The balance term of the loss may be too small, or may not reach the backward pass."),
        ("router_feedback", "The router's scores may be growing so that the expert it already favors is favored"
                            " more."),
        ("inputs_of_this_rank", "The inputs of this rank may favor one expert, as with one kind of data or many"
                                " padded positions."),
        ("starting_state", "The router may still be in an uneven starting state."),
    ),
    ("starved_experts", None): (
        ("router_moved_away", "The router may have come to send nearly all tokens to other experts."),
        ("expert_drifted", "The starved expert's weights may have moved without a gradient, as under weight decay,"
                           " so that the router selects it less."),
        ("assignments_dropped", "A limit on how many tokens an expert accepts may be dropping assignments, or the"
                                " router's starting bias may disfavor the expert."),
    ),
    ("routing_entropy_collapse", None): (
        ("scores_growing", "The router's scores may be growing in size, which sharpens each token's choice."),
        ("regularization_weak", "A term that keeps the router's choice spread may be missing or too small."),
        ("specialization", "The experts may have specialized, so that each token has one clear choice while the"
                           " counts stay even."),
    ),
}
