"""The guidance forms of the three kinds that read a router's choices among experts: `moe_imbalance`,
`starved_experts` and `routing_entropy_collapse`.

A router's counts are assignments: a token sent to k experts is counted k times, and the field the samples call
`routed_tokens` is the sum of the expert counts. A sample marked missing says that the record held no counts for the
router or counts that sum to zero, and not which, or, from the step a router is listed as not counted (`not_checked`,
check `router`), nothing of what it held; it was not judged and no expert is read as unused from it. A router the
capture refused is listed as not checked. The incident's values are those of the sample it names, not of the router's
last sample; where the document holds the samples, the last one is shown beside it at its own step. Wherever a
measurement this module builds, a fact or the location's entities show a list or object with fewer entries than
the value they are made from holds there, that place is said to be cut, with both lengths and its path (`_marks`).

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
    """Where the document holds the thresholds the incident's rank was judged with, for a next check to read:
    `thresholds_by_rank` where it holds an entry of the rank with an object of thresholds, `detection.thresholds` or
    `thresholds` where it is an object, which is what `_guide._threshold` reads there; else `name` at the top of the
    document where it is a number, where `build_evidence` writes `starve_window`, `starve_ratio` and
    `overload_threshold` (`_guide._threshold` does not read it there); else none."""
    apart = look.evidence.get("thresholds_by_rank")
    if isinstance(apart, list) and any(isinstance(entry, Mapping) and isinstance(entry.get("thresholds"), Mapping)
                                       and look.rank in _guide._wholes(entry.get("ranks")) for entry in apart):
        return ["evidence.thresholds_by_rank"]
    for path in ("detection.thresholds", "thresholds"):
        if isinstance(_guide._at(look.evidence, path)[1], Mapping):
            return ["evidence." + path]
    held = look.evidence.get(name)
    return ["evidence." + name] if isinstance(held, (int, float)) and not isinstance(held, bool) else []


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


def _refused_at(look: "_guide._Look", router: Any) -> int | None:
    """The step from which the document lists `router` as not counted (`not_checked`, check `router`), else None."""
    listed = look.evidence.get("not_checked")
    for entry in listed if isinstance(listed, list) else ():
        steps = entry.get("steps") if isinstance(entry, Mapping) and entry.get("check") == "router" else None
        if isinstance(steps, Mapping) and isinstance(router, str) and _guide._whole(steps.get(router)) is not None:
            return steps[router]
    return None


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
        held = {"counts": here.get("counts"), "assignments": here.get("routed_tokens"), "experts_per_token": k,
                **{key: here[key] for key in keys if key in here}}
        out.append(look.measured(
            "evidence.samples at the incident's step", held, step=_guide._whole(here.get("step")),
            note="The router's expert counts at this step. routed_tokens in the samples is their sum, the assignments:"
                 " a token sent to several experts is counted once for each." + _cut(look, held)))
    elif any(s.get("step") == at for s in counted):
        out.append(look.measured(
            "evidence.samples at the incident's step", status="unavailable",
            note=look.say("Step {step} holds {n} samples of this router with counts, as a step written more than once"
                          " does, and the incident's fields do not tell which one is its own, so no counts are shown"
                          " for it.", step=at, n=sum(1 for s in counted if s.get("step") == at))))
    last = counted[-1] if counted else None
    if last is not None and last is not here:
        held = {"counts": last.get("counts"), "overloaded": last.get("overloaded"), "dead": last.get("dead")}
        out.append(look.measured(
            "evidence.samples, the router's last sample", held, step=_guide._whole(last.get("step")),
            note="The last recorded sample of this router, at its own step; the incident's values are those of the"
                 " step it names." + _cut(look, held)))
    refused = _refused_at(look, router)
    since = [refused is not None and _guide._whole(s.get("step")) is not None and s["step"] >= refused for s in absent]
    after = [s for s, later in zip(absent, since) if later]
    before = [s for s, later in zip(absent, since) if not later]
    out.append(look.measured(
        "evidence.samples marked missing", len(absent),
        note="Records whose sample of this router is marked missing: the record held no counts for the router, or"
             " counts that sum to zero. They were not judged."
             + (look.say(" From step {step} on the router is not counted (not_checked: router), so its records from"
                         " then on are marked missing whatever they held.", step=refused) if after else "")))
    if before:
        notes.append(look.say("{n} record(s) are marked missing for router {router}, the first at step {first}: each"
                              " held no counts for the router, or counts that sum to zero; they were not judged, and"
                              " no expert is read as unused from them.", n=len(before), router=router,
                              first=before[0].get("step")))
    if after:
        notes.append(look.say("{n} record(s) of router {router} from step {first} on are marked missing, whatever they"
                              " held: the router is not counted from step {refused} (not_checked: router); they were"
                              " not judged, and no expert is read as unused from them.", n=len(after),
                              router=router, first=after[0].get("step"), refused=refused))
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
        held = _router_samples(look, router)
        earlier = None if held is None else [
            s for s in held if not s.get("missing") and _ev_moe._flagged_sample(s)
            and _guide._whole(s.get("step")) is not None and step is not None and s["step"] < step]
        grace = _ev_moe.MOE_START_GRACE
        which = (look.say("the router's first flagged sample after {n} flagged sample(s) from step {first}, fewer than"
                          " the {grace} flagged samples in a row from step 0 the rule needs to report a router flagged"
                          " from its start (MOE_START_GRACE={grace}), so those are not reported", n=len(earlier),
                          first=earlier[0].get("step"), grace=grace) if earlier else
                 "the router's first flagged sample" if earlier is not None else
                 look.say("the router's first flagged sample, or, if the router was flagged from step 0 for fewer than"
                          " {grace} flagged samples in a row (MOE_START_GRACE={grace}), which the rule does not report,"
                          " the first flagged sample after them; the document holds no samples of the router to tell"
                          " which", grace=grace))
        timing = _guide._timing(
            step, step, "immediate", rule + " One judged sample is enough.",
            "The first affected step and the detection step are the same sample: " + which
            + look.say("; the incident's values are those of step {step}, not of the router's last sample.", step=step))
    return {
        "summary": look.say("At step {step} router {router} had ", step=step, router=router)
                   + (" and ".join(parts) or "no expert listed as overloaded or dead")
                   + look.say("; the diversity of its counts was {diversity}.", diversity=incident.get("diversity")),
        "facts": _facts(look, notes, ("position of the router", "layer"), ("router", "router"),
                            ("diversity of the counts", "diversity"), ("experts listed as overloaded", "overloaded"),
                            ("experts with no assignment", "dead"), ("flagged since the first sample", "since_start"),
                            ("step at which it became reportable", "reportable_step")),
        "measured": measured,
        "entities": _entities(look, notes, routers=[router], experts=[*over, *dead]),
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
    routers = list(dict.fromkeys(_guide._brief(e["router"]) for e in experts if e.get("router") is not None))
    own = [e.get("expert") for e in experts if e.get("router") == router]
    if len(own) < len(experts):
        notes.append(look.say("Of the {n} starved expert(s) the incident lists, {other} are not of router {router}, so"
                              " location.entities.experts leaves them out.", n=len(experts),
                              other=len(experts) - len(own), router=router))
    return {
        "summary": look.say("{n} expert(s) received less than {ratio} of an even share of the assignments over a window"
                            " of {window} samples, the first being expert {expert} of router {router} at step {step}"
                            " with a share of {share}.", n=len(experts), ratio=ratio, window=window,
                            expert=first.get("expert"), router=router, step=step, share=first.get("window_share")),
        "facts": _facts(look, notes, ("starved experts, each with the first step its window met the rule", "experts")),
        "measured": measured,
        "entities": _entities(look, notes, routers=routers, experts=own),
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
        "facts": _facts(look, notes, ("reading that completed the run", "confirmed_step"), ("router", "router"),
                            ("share of the largest entropy", "share"), ("baseline share", "baseline"),
                            ("ratio to the baseline", "ratio"), ("experts of the router", "n_experts"),
                            ("readings in the baseline", "baseline_records"), ("robust score", "score"),
                            ("why no robust score", "score_note"), ("readings in a row required", "consecutive"),
                            ("routers that met the rule", "routers"), ("routers that met it in all", "routers_total")),
        "measured": measured,
        "entities": _entities(look, notes, routers=[r.get("router") for r in routers] or [router]),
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
