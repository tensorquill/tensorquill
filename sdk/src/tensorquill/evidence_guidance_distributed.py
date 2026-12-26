"""The guidance forms of the three kinds read from what the ranks of a distributed job report of each other:
`replica_drift`, `collective_hang` and `collective_desync`.

`replica_drift` has two shapes and the form tells them apart by the incident's `source`. Without it the incident is
one rank's: spreads that rank gathered across its replica group, with no group, no launch and no rank's own value on
it. With `source: "replica"` it is the run's comparison of the fingerprints the ranks of one group of one launch
recorded at one step, and the step, the launch and the group are read together as its key. A parameter that is not
listed was within the tolerance or could not be read, and the incident does not say which.

A collective incident is what PyTorch's Flight Recorder analyzer says of the dumps it was given. It names no rank of
the evidence document and no attempt, its step is the last step TensorQuill had recorded and not when the collective
stuck, and a rank without a dump is kept apart from a rank that dumped and had not entered the collective.

Imports `evidence_guidance_common`."""

from __future__ import annotations

from typing import Any, Mapping

from . import evidence_guidance_common as _guide


_DUMPED = "dumped_ranks"
_NUMBER = "collective_seq_id"
_BUFFER = "buffer_start"
_IGNORED = "ignored_before_buffer_start"

_UNLISTED = ("A parameter that is not listed was within the tolerance or its entry could not be read: the incident"
             " does not tell the two apart.")

_SPREADS = ("norm_spread", "sum_spread", "projection_spread")


def _parameters(look: "_guide._Look") -> tuple[list[Any], list[Any], list[Any]]:
    """The names of the incident's parameters, those among them with a spread that is not a finite number, and those
    with no spread at all."""
    held = look.incident.get("parameters")
    held = held if isinstance(held, Mapping) else {}
    names = list(held)
    odd = [name for name in names if isinstance(held[name], Mapping) and held[name].get("non_finite") is True]
    bare = [name for name in names if not (isinstance(held[name], Mapping) and any(k in held[name] for k in _SPREADS))
            and name not in odd]
    return names, odd, bare


def _replica_drift(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    return (_observed_drift if look.incident.get("source") == "replica" else _gathered_drift)(look, microbatch)


def _gathered_drift(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    names, odd, bare = _parameters(look)
    notes = []
    if len(names) > _guide._LIST_LIMIT:
        notes.append(look.say("The incident lists {count} parameters; the first {limit} are shown.", count=len(names),
                              limit=_guide._LIST_LIMIT))
    if bare:
        notes.append(look.say("No spread is carried for parameter(s) {names}: only their names are given.", names=bare))
    summary = look.say("With the record of step {step}, the spreads gathered across the replicas are above the"
                       " tolerance {tolerance} for parameter(s) {names}.", step=step,
                       tolerance=incident.get("tolerance"), names=names)
    if odd:
        summary += look.say(" For {names} a spread is not a finite number.", names=odd)
    return {
        "summary": summary,
        "facts": look.facts(("tolerance the rank was judged with", "tolerance"),
                            ("spreads of each listed parameter: of the norm, of the sum and of the projection",
                             "parameters")),
        "measured": look.scalars(),
        "entities": _guide._entities(look, parameters=names),
        "timing": _guide._timing(
            None, step, "periodic_sample",
            "A record carries, for each parameter, how far the replicas' norm, sum and projection are apart; the first"
            " record of the rank with a spread above the tolerance it was judged with is reported.",
            look.say("The spreads are those of the record of step {step}. When the replicas parted is not carried: the"
                     " incident holds no earlier reading.", step=step)),
        "scope_limit": "Spreads one rank gathered across its replica group, as its record carried them; the group, the"
                       " launch and the other ranks' values are not on the incident. " + _guide._NO_ATTEMPT,
        "cadence": "Spreads are gathered at the records that carry them; steps between two such records are not"
                   " compared.",
        "checks": (),
        "next_check": {
            "action": look.say("Compare the listed parameters rank by rank at step {step}, from a save of each rank or"
                               " from the ranks' own observations, before changing the synchronization of the"
                               " gradients.", step=step),
            "inspect": ["parameters", "tolerance", "kind_checks.replica_drift"],
            "what_it_separates": "One rank apart from the others is consistent with a fault of that rank's update or"
                                 " input; every rank apart from every other is consistent with updates that are not"
                                 " synchronized.",
        },
        "cannot_conclude": [
            "The incident names no group, no launch and no rank's own value: which replica differs is not shown.",
            _UNLISTED,
            "A spread above the tolerance does not say when the replicas parted or which of them holds the intended"
            " values.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


def _observed_drift(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    """The incident lists no `ranks`, so the form sets the look's ranks to the group compared."""
    incident, step = look.incident, look.step
    group = incident.get("group") if isinstance(incident.get("group"), list) else []
    look.across = _guide._wholes(group)
    names, odd, bare = _parameters(look)
    notes = []
    if len(names) > _guide._LIST_LIMIT:
        notes.append(look.say("The incident lists {count} parameters; the first {limit} are shown.", count=len(names),
                              limit=_guide._LIST_LIMIT))
    if bare:
        notes.append(look.say("No spread is carried for parameter(s) {names}: only their names are given.", names=bare))
    coverage = _guide._at(look.evidence, "kind_checks.replica_drift.coverage")[1]
    coverage = coverage if isinstance(coverage, Mapping) else None
    gaps = coverage.get("not_compared") if coverage is not None else None
    gaps = [gap for gap in (gaps if isinstance(gaps, list) else ())
            if isinstance(gap, Mapping) and gap.get("launch") == incident.get("launch") and gap.get("group") == group]
    for gap in gaps[:_guide._LIST_LIMIT]:
        why = look.say("{coverage}", coverage=gap.get("coverage"))
        if "missing" in gap:
            why += look.say(", missing rank(s) {missing}", missing=gap["missing"])
        if "why" in gap:
            why += look.say(", why {why}", why=gap["why"])
        notes.append(look.say("Step {step} of launch {launch}, group {group} was not compared (", step=gap.get("step"),
                              launch=gap.get("launch"), group=group) + why + ").")
    if len(gaps) > _guide._LIST_LIMIT:
        notes.append(look.say("{count} more step(s) of this launch and group that were not compared are not listed"
                              " here.", count=len(gaps) - _guide._LIST_LIMIT))
    omitted = _guide._whole(coverage.get("not_compared_omitted")) if coverage is not None else None
    if omitted:
        notes.append(look.say("The document leaves out {count} more step(s) that were not compared, whose launch and"
                              " group it does not give.", count=omitted))
    settings = incident.get("numerical_settings")
    if isinstance(settings, Mapping) and settings.get("not_recorded"):
        notes.append(look.say("The numerical settings of rank(s) {ranks} were not recorded: whether these replicas are"
                              " expected to match bit for bit is not known.", ranks=settings["not_recorded"]))
    summary = look.say("At step {step} of launch {launch}, the fingerprints the ranks of group {group} recorded differ"
                       " by more than the tolerance {tolerance} for parameter(s) {names}.", step=step,
                       launch=incident.get("launch"), group=group, tolerance=incident.get("tolerance"), names=names)
    if odd:
        summary += look.say(" For {names} a spread is not a finite number.", names=odd)
    attribution = incident.get("attribution")
    attribution = [entry for entry in (attribution if isinstance(attribution, list) else ()) if isinstance(entry, Mapping)]
    for entry in attribution[:_guide._LIST_LIMIT]:
        if entry.get("verdict") == "attributed":
            summary += look.say(" For {parameter} the comparison sets rank(s) {outliers} apart from the larger part of"
                                " the group.", parameter=entry.get("parameter"), outliers=entry.get("outliers"))
        else:
            summary += look.say(" For {parameter} the comparison sets no rank apart (verdict {verdict}, why {why}).",
                                parameter=entry.get("parameter"), verdict=entry.get("verdict"), why=entry.get("why"))
    if len(attribution) > _guide._LIST_LIMIT:
        summary += look.say(" The comparison lists {count} more parameter(s) that are not shown here.",
                            count=len(attribution) - _guide._LIST_LIMIT)
    return {
        "summary": summary,
        "facts": look.facts(("where the comparison came from", "source"), ("launch", "launch"),
                            ("ranks of the group compared", "group"), ("tolerance of the comparison", "tolerance"),
                            ("spreads of each listed parameter: of the norm, of the sum and of the projection",
                             "parameters"),
                            ("what the comparison says of single ranks, for this step, launch and group", "attribution"),
                            ("gathered spreads that also show drift at this step", "also"),
                            ("numerical settings the ranks recorded", "numerical_settings"),
                            ("whether the settings let the replicas match bit for bit", "bitwise_expected")),
        "measured": [look.measured("kind_checks.replica_drift.coverage",
                                   {key: coverage.get(key) for key in ("steps", "compared", "missing_ranks")},
                                   note="The run's count of the steps with observations and of those compared." + (
                                       look.say(" missing_ranks lists {count} ranks; the first {limit} are shown.",
                                                count=len(coverage["missing_ranks"]), limit=_guide._LIST_LIMIT)
                                       if isinstance(coverage.get("missing_ranks"), list)
                                       and len(coverage["missing_ranks"]) > _guide._LIST_LIMIT else ""))
                     if coverage is not None else
                     look.measured("kind_checks.replica_drift.coverage", status="missing",
                                   note="The document does not say how many steps were compared.")],
        "entities": _guide._entities(look, parameters=names, replica_group=group),
        "timing": _guide._timing(
            None, step, "cross_rank_join",
            "The ranks' observations of one step are compared when the ranks are read together; the first step of the"
            " run's observations whose fingerprints are further apart than the tolerance is reported.",
            look.say("The observations compared are those of step {step}. When the replicas parted is not carried: a"
                     " step that was not observed by every rank of the group is not compared.", step=step)),
        "scope_limit": "A comparison of the fingerprints the ranks of one group of one launch recorded at one step; a"
                       " rank outside the group is not compared, and a fingerprint is a short summary of a parameter,"
                       " not its values.",
        "cadence": "Only steps at which every rank of the group recorded an observation are compared.",
        "checks": (),
        "next_check": {
            "action": look.say("Compare the listed parameters rank by rank at step {step} from a save of each rank of"
                               " the group, before changing the synchronization of the gradients.", step=step),
            "inspect": ["parameters", "attribution", "group", "launch", "kind_checks.replica_drift.coverage"],
            "what_it_separates": "One rank apart from the others is consistent with a fault of that rank's update or"
                                 " input; every rank apart from every other is consistent with updates that are not"
                                 " synchronized.",
        },
        "cannot_conclude": [
            "A fingerprint is a short summary of a parameter: which of its entries differ is not shown.",
            "A rank set apart differs from the larger part of the group; that does not say which side holds the"
            " intended values.",
            _UNLISTED,
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


def _collective(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    """`collective_hang` and `collective_desync`. The incident lists no `ranks`, so the form sets the look's ranks to
    the ranks the analyzer expected in the collective."""
    incident = look.incident
    expected = _guide._wholes(incident.get("expected_ranks"))
    dumped = _guide._wholes(incident.get(_DUMPED))
    number = incident.get(_NUMBER)
    absent = _guide._wholes(incident.get("missing_ranks"))
    look.across, look.scope = expected, "external"
    group = incident.get("group") if isinstance(incident.get("group"), Mapping) else {}
    notes = []
    if incident.get("incomplete_dumps") is not False:
        notes.append("The analyzer did not have a dump of every rank of every group (incomplete_dumps): it read the"
                     " dumps as far as they go.")
    without = [rank for rank in expected if rank not in dumped]
    if without:
        notes.append(look.say("Rank(s) {ranks} of the expected ranks have no dump: whether they entered the collective"
                              " is not known, and nothing else is known of them.", ranks=without))
    if incident.get("all_ranks_entered") is None and not without:
        notes.append("The incident does not say whether every expected rank entered the collective.")
    problems = _guide._whole(incident.get("problems"))
    if problems is None or problems > 1:
        notes.append(look.say("The analyzer counted {problems} problems; this incident is the first of them, and the"
                              " others are not in the evidence.", problems=incident.get("problems")))
    if group.get("size") is None:
        notes.append("The size of the group is not recorded.")
    block = look.block("flight_recorder")
    ignored = _guide._whole(block.get(_IGNORED)) if block is not None else None
    held = block.get(_DUMPED) if block is not None else None
    if ignored:
        notes.append(look.say("{count} collective(s) from before the start of a rank's buffer were left out of the"
                              " analysis.", count=ignored))
    if look.kind == "collective_desync" and incident.get("mismatch") is None:
        notes.append("The analyzer's own words on the mismatch were not found in its output.")
    summary = look.say("PyTorch's Flight Recorder analyzer, over the dumps of ranks {dumped}, reports collective"
                       " {collective}, number {number} of group {group}, in state {state}", dumped=dumped,
                       collective=incident.get("collective"), number=number, group=group.get("desc"),
                       state=incident.get("state"))
    summary += (", which it lists as a desync: the ranks' entries for it did not match"
                if look.kind == "collective_desync" else
                ", which it lists as a hang: its state is not completed, or a rank it expected is not in it")
    if absent:
        summary += look.say("; of the expected ranks {expected}, rank(s) {absent} dumped and did not enter it.",
                            expected=expected, absent=absent)
    else:
        summary += look.say("; the expected ranks are {expected}.", expected=expected)
    if incident.get("mismatch") is not None:
        summary += look.say(" The analyzer's own words on the mismatch: {mismatch}", mismatch=incident["mismatch"])
    return {
        "summary": summary,
        "facts": look.facts(
            ("what the analyzer reports", "type"), ("collective", "collective"),
            ("its number in the group's sequence", _NUMBER), ("its state", "state"), ("group id", "group.id"),
            ("group description", "group.desc"), ("ranks in the group", "group.size"),
            ("ranks whose dump was read", _DUMPED), ("ranks the analyzer expected in the collective", "expected_ranks"),
            ("ranks that dumped and had not entered it", "missing_ranks"),
            ("whether every expected rank entered it", "all_ranks_entered"),
            ("whether a dump of some rank of some group was not there", "incomplete_dumps"),
            ("first number of the sequence that every dump of the group still holds", _BUFFER),
            ("the analyzer's own words on the mismatch", "mismatch"), ("problems the analyzer counted", "problems")),
        "measured": [look.measured("evidence.flight_recorder",
                                   {key: block.get(key) for key in (_DUMPED, "collectives", "problem_count",
                                                                    "incomplete_dumps", _IGNORED)},
                                   note="The analysis as this document keeps it." + (
                                       look.say(" The block lists {count} dumped ranks; the first {limit} are shown.",
                                                count=len(held), limit=_guide._LIST_LIMIT)
                                       if isinstance(held, list) and len(held) > _guide._LIST_LIMIT else ""))
                     if block is not None else
                     _guide._no_block(look, "flight_recorder", "The document keeps no block of the analysis beside the"
                                                               " incident.")],
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, None, "external_snapshot",
            "PyTorch's analyzer reads the dumps the ranks wrote and reports the first collective that did not match or"
            " was not completed; nothing of it is judged again here.",
            look.say("step {step} is the last step TensorQuill had recorded when the dumps were read. A dump holds a"
                     " rank's last collectives up to the moment it was written and carries no step number.",
                     step=look.step)),
        "scope_limit": "A report of PyTorch's Flight Recorder analyzer over the dumps it was given: it names ranks of a"
                       " process group, no rank of this document and no attempt, and a rank without a dump is in none"
                       " of its values.",
        "cadence": "A dump is one snapshot of a rank's buffer of collectives; collectives older than the buffer are"
                   " not in it.",
        "checks": (),
        "next_check": {
            "action": "Read where each expected rank's process is at this collective, from its stack or its log, and"
                      " get a dump from each rank that has none, before changing the order of the collectives in the"
                      " code.",
            "inspect": ["collective", "state", "expected_ranks", "missing_ranks", "incomplete_dumps", "mismatch"],
            "what_it_separates": "A rank that never reached the call is consistent with a different path through the"
                                 " code on that rank; every rank inside the call is consistent with a wait in the"
                                 " transport.",
        },
        "cannot_conclude": [
            "No step record of this run was read for this incident; its step is not when the collective stuck.",
            "The dumps are snapshots the ranks wrote at different moments: a collective that was still running when a"
            " rank dumped reads the same as one that never returned.",
            "The analyzer reports the first collective that differs; what the ranks did before or after it is not"
            " shown.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


_FORMS = {
    ("replica_drift", None): _replica_drift,
    ("collective_hang", None): _collective,
    ("collective_desync", None): _collective,
}

_HYPOTHESES = {
    ("replica_drift", None): (
        ("unsynchronized_update", "The ranks may have applied different updates, as when a gradient is not reduced"
                                  " across them."),
        ("different_start", "The ranks may have started from different values, as after loading different files or"
                            " seeds."),
        ("local_state", "A parameter or buffer may be updated outside the synchronized step, as a normalization"
                        " statistic is."),
        ("nondeterminism", "Arithmetic that is not deterministic may have left small differences that grew."),
    ),
    ("collective_hang", None): (
        ("left_the_loop", "A rank may have left the training loop or ended before it reached the collective."),
        ("different_path", "The ranks may take different paths through the code, so that one calls a collective the"
                           " others do not."),
        ("still_running", "The collective may still have been running when the dumps were written."),
    ),
    ("collective_desync", None): (
        ("different_path", "The ranks may run different code paths, as with a condition on a rank's own data."),
        ("different_tensors", "The ranks may hold tensors of different shape or type for the same call."),
        ("different_settings", "The ranks may have been started with different settings or versions."),
    ),
}
