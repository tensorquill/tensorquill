"""The guidance forms of the ten kinds read from a rank's system readings, from a server's status and from another
tool's report: `memory_growth`, `memory_pressure`, `allocator_retries`, `memory_imbalance`, `hardware_errors`,
`gpu_throttled`, `input_starvation`, `job_stalled`, `rank_silent` and `traincheck_violation`.

Whose fact a value is decides how it is shown. A memory, device or input reading is one rank's, taken with a record
of that rank; `memory_imbalance` is the run's, and each peak in it is the rank's it is listed under. A stall is what a
server says of the streams it receives, on its own clock: every rank's entry is shown under its own place in the
list, the ranks the server expected and never saw are kept apart from the ranks a document has no evidence of, and
the incident carries no identity of a stall episode. A TrainCheck violation is another tool's report read from its
file: it names no rank, its step is that tool's own count, and no step record of the run was read for it.

A reading that was not taken is said as not read and never as zero or as none. No form says what a device, a process
or a rank did wrong.

Imports `evidence_guidance_common`; from `evidence_system` the detectors' constants and `_count`; from
`evidence_liveness` `rank_is_stopped`; and from the TrainCheck reader, `invariants`, its `SHOWN`, the helpers that read
its incident (`_from_several`, `_lists_every_violation`, `_names`) and the clause `_STEPS_KEPT`."""

from __future__ import annotations

from typing import Any, Mapping

from . import evidence_guidance_common as _guide
from . import evidence_liveness as _ev_liveness
from . import evidence_system as _ev_system
from . import invariants as _invariants


_VIOLATED = "distinct_invariants_violated"
_FIRST_VIOLATION = "first_violation_step"

_OBSERVATION = "The incident is an observation: it reports a reading and claims no failure."

_READINGS = ("Readings are taken with the records that carry them; what the device did between two readings is not"
             " seen.")


def _listed(value: Any) -> list[tuple[int, Mapping[str, Any]]]:
    """The objects of a list with their places in it."""
    return [(index, entry) for index, entry in enumerate(value) if isinstance(entry, Mapping)] if isinstance(
        value, list) else []


def _each(look: "_guide._Look", field: str, index: int, labels: tuple[tuple[str, str], ...]) -> list[dict[str, Any]]:
    """The facts of entry `index` of the incident's list `field`, each under the entry's own place."""
    return look.facts(*((f"entry {index + 1} of {field}: {label}", f"{field}.{index}.{key}") for key, label in labels))


def _who(look: "_guide._Look") -> str:
    return look.say("rank {rank}", rank=look.rank) if look.rank is not None else "this rank"


def _latest_memory(look: "_guide._Look") -> list[dict[str, Any]]:
    block = look.block("memory")
    if block is None:
        return [_guide._no_block(look, "memory", "The document holds no latest memory reading for this rank.")]
    return [look.measured("evidence.memory", {key: block.get(key) for key in ("allocated", "reserved", "peak_allocated", "total")},
                          step=_guide._whole(block.get("step")),
                          note="The rank's latest reading, at its own step, which is not the incident's.")]


def _unread(look: "_guide._Look", metric: str) -> Any:
    """The reason of the `not_checked` entry that says NVML could not give `metric` for this incident's rank, or None."""
    for entry, _ in _guide._bearing(look, ()):
        if entry.get("check") == "nvml" and entry.get("metric") == metric:
            return entry.get("reason")
    return None


def _memory_growth(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    notes = []
    if incident.get("bytes_per_step") is None:
        notes.append("The first and the last reading carry one step number, so no rate a step is given.")
    if incident.get("total") is None:
        notes.append("The device's total memory was not read with these readings, so no count of steps to it is given.")
    return {
        "summary": look.say("Allocated memory rose at each of {readings} readings in a row, from {first} bytes at step"
                            " {first_step} to {last} bytes at step {step}.", readings=incident.get("readings"),
                            first=incident.get("allocated_first"), first_step=incident.get("first_step"),
                            last=incident.get("allocated"), step=step),
        "facts": look.facts(("step of the oldest reading of the window", "first_step"),
                            ("allocated bytes at that reading", "allocated_first"),
                            ("allocated bytes at the newest reading", "allocated"), ("readings in the window", "readings"),
                            ("rise in bytes a step between the two", "bytes_per_step"),
                            ("total bytes of the device", "total"),
                            ("steps to the total at that rate", "steps_to_total")),
        "measured": _latest_memory(look),
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, step, "sliding_window",
            look.say("The last {readings} readings of allocated memory of one attempt, each higher than the one before;"
                     " reported when the rise over them is at least {bytes} bytes and at least {fraction} of the oldest.",
                     readings=_ev_system.MEMORY_GROWTH_READINGS, bytes=_ev_system.MEMORY_GROWTH_BYTES,
                     fraction=_ev_system.MEMORY_GROWTH_FRACTION),
            look.say("The readings span steps {first_step} to {step}; step {first_step} is the oldest reading of the"
                     " window and not an onset, and the rise can have begun before it.",
                     first_step=incident.get("first_step"), step=step)),
        "scope_limit": "The allocated memory of one rank's device as its records carried it; the readings between the"
                       " first and the last of the window are not on the incident. " + _guide._NO_ATTEMPT,
        "cadence": _READINGS,
        "checks": (),
        "next_check": {
            "action": look.say("Read allocated at the records after step {step} beside the lengths of the inputs and the"
                               " saves and evaluations of those steps, before changing the model or the batch size.",
                               step=step),
            "inspect": ["allocated_first", "allocated", "bytes_per_step", "evidence.memory"],
            "what_it_separates": "A count that levels off is consistent with memory taken once; one that keeps rising"
                                 " at fixed input shapes is consistent with objects kept from step to step.",
        },
        "cannot_conclude": [
            _OBSERVATION,
            "Rising readings do not show a leak: memory that is taken once reads the same over a short window.",
            "steps_to_total carries the rate of two readings on in a straight line; it does not say that the device"
            " will run out of memory.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


def _memory_pressure(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    notes = []
    if incident.get("allocated") is None:
        notes.append("allocated was not read with this reading: what part of the reserved memory held tensors is not"
                     " shown.")
    return {
        "summary": look.say("At step {step} {reserved} bytes were reserved of the device's {total}, which is {fraction}"
                            " of it; the rule reports {limit} or more.", step=step, reserved=incident.get("reserved"),
                            total=incident.get("total"), fraction=incident.get("fraction"),
                            limit=_ev_system.MEMORY_RESERVED_FRACTION),
        "facts": look.facts(("reserved bytes", "reserved"), ("total bytes of the device", "total"),
                            ("reserved share of the total", "fraction"), ("allocated bytes", "allocated")),
        "measured": _latest_memory(look),
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            step, step, "immediate",
            look.say("The first record whose reserved memory is at least {limit} of the device's total.",
                     limit=_ev_system.MEMORY_RESERVED_FRACTION),
            "The first record that carried such a reading; what was reserved between two readings is not seen."),
        "scope_limit": "The memory one rank's allocator had reserved at one record. Reserved memory holds the"
                       " allocator's cache as well as tensors. " + _guide._NO_ATTEMPT,
        "cadence": _READINGS,
        "checks": (),
        "next_check": {
            "action": look.say("Set allocated beside reserved at step {step} and at the records after it, and read"
                               " whether allocator_retries is also reported, before changing the batch size or the"
                               " allocator's settings.", step=step),
            "inspect": ["reserved", "allocated", "total", "evidence.memory"],
            "what_it_separates": "Reserved memory far above a steady allocated count is consistent with the"
                                 " allocator's cache; an allocated count near the total is consistent with little room.",
        },
        "cannot_conclude": [
            _OBSERVATION,
            "A high reserved share does not show fragmentation, a leak or that the device will run out of memory.",
            "How long the share stayed there is not carried.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


def _allocator_retries(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    notes = [f"{name} was not read: that is not a count of zero." for name in ("alloc_retries", "ooms")
             if incident.get(name) is None]
    return {
        "summary": look.say("With the record of step {step} the allocator's counters read {retries} retries and {ooms}"
                            " out-of-memory errors; the rule reports the first record where either is above zero.",
                            step=step, retries=incident.get("alloc_retries"), ooms=incident.get("ooms")),
        "facts": look.facts(("allocation retries, as the counter read", "alloc_retries"),
                            ("out-of-memory errors, as the counter read", "ooms")),
        "measured": _latest_memory(look),
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, step, "periodic_sample",
            "The first record whose counter of retries or of out-of-memory errors is above zero.",
            look.say("The counters are shown as the record of step {step} carried them; the step at which the allocator"
                     " retried is not carried, and lies at or before that record.", step=step)),
        "scope_limit": "Two counters of one rank's allocator as one record carried them. What they count from is not"
                       " on the incident. " + _guide._NO_ATTEMPT,
        "cadence": _READINGS,
        "checks": (),
        "next_check": {
            "action": look.say("Read the counters at the records around step {step} beside the lengths of the inputs,"
                               " the saves and the evaluations of those steps, before changing the batch size or the"
                               " allocator's settings.", step=step),
            "inspect": ["alloc_retries", "ooms", "evidence.memory"],
            "what_it_separates": "A counter that stops rising is consistent with one passing peak; one that rises at"
                                 " every record is consistent with lasting pressure.",
        },
        "cannot_conclude": [
            _OBSERVATION,
            "A retry does not show a leak: the allocator also retries when its cache is split into small pieces.",
            "A counter that was not read is not a count of zero.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


def _rank_of(key: Any) -> int | None:
    """The rank a key of an object names: a string of one to nine ASCII digits without a leading zero. Any other key
    names none."""
    if isinstance(key, str) and key.isascii() and key.isdigit() and len(key) <= 9 and (key == "0" or key[0] != "0"):
        return int(key)
    return None


def _memory_imbalance(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, evidence = look.incident, look.evidence
    if look.across is None:
        look.across = []
    peaks = incident.get("peak_allocated") if isinstance(incident.get("peak_allocated"), Mapping) else {}
    compared = sorted(rank for rank in map(_rank_of, peaks) if rank is not None)
    over = look.across or []
    shown = [rank for rank in over if rank in compared][:_guide._LIST_LIMIT]
    shown += [rank for rank in compared if rank not in shown][:_guide._LIST_LIMIT - len(shown)]
    notes = []
    if len(peaks) > len(compared):
        notes.append(look.say("{count} key(s) of peak_allocated name no rank and are left out.",
                              count=len(peaks) - len(compared)))
    check = _guide._at(evidence, "kind_checks.memory_imbalance.ranks.unavailable")[1]
    if _guide._wholes(check):
        notes.append(look.say("Rank(s) {ranks} had no reading: they are in neither the median nor the list.",
                              ranks=_guide._wholes(check)))
    unknown = _guide._wholes(evidence.get("unknown_ranks"))
    if unknown:
        notes.append(look.say("The median is of the ranks compared; it can move when rank(s) {ranks} are read.",
                              ranks=unknown))
    if len(compared) > _guide._LIST_LIMIT:
        named = [rank for rank in shown if rank in over]
        unshown = len([rank for rank in over if rank in compared]) - len(named)
        notes.append(look.say("peak_allocated holds {count} ranks; the peaks of rank(s) {named}, which the incident"
                              " names, " + ("and of the first {others} others " if len(shown) > len(named) else "")
                              + "are listed" + ("; the peaks of {unshown} more rank(s) the incident names are not shown"
                                                if unshown > 0 else "") + ".",
                              count=len(compared), named=named, others=len(shown) - len(named), unshown=unshown))
    ranks = _guide._at(evidence, "kind_checks.memory_imbalance.ranks")
    return {
        "summary": look.say("Across the compared ranks {compared}, the peak allocated memory of rank(s) {over} is at"
                            " least {factor} times the median of {median} bytes and at least {bytes} bytes above it.",
                            compared=compared, over=over, factor=_ev_system.MEMORY_IMBALANCE_FACTOR,
                            median=incident.get("median_peak_allocated"), bytes=_ev_system.MEMORY_IMBALANCE_BYTES),
        "facts": look.facts(("ranks over the median by both limits", "ranks"),
                            ("median of the compared ranks' peaks, bytes", "median_peak_allocated"),
                            *((f"peak allocated bytes of rank {rank}", f"peak_allocated.{rank}") for rank in shown)),
        "measured": [look.measured("kind_checks.memory_imbalance.ranks", ranks[1],
                                   note="The run's reading of which ranks had a memory reading to compare." + "".join(
                                       look.say(" {key} lists {count} ranks; the first {limit} are shown.", key=key,
                                                count=len(held), limit=_guide._LIST_LIMIT)
                                       for key, held in list(ranks[1].items())[:_guide._LIST_LIMIT]
                                       if isinstance(held, list) and len(held) > _guide._LIST_LIMIT))
                     if ranks[0] and isinstance(ranks[1], Mapping) else
                     look.measured("kind_checks.memory_imbalance.ranks", status="missing",
                                   note="The document does not list ranks left out for want of a reading.")],
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, None, "cross_rank_join",
            "Each rank's latest reading of its peak allocated memory is compared when the ranks are read together.",
            look.say("step {step} is the highest step among the readings compared. A peak is the highest value a rank's"
                     " record carried, not the value at that step, and the step of each rank's reading is not carried.",
                     step=look.step)),
        "scope_limit": "A comparison of the ranks that had a memory reading; each peak is the rank's it is listed"
                       " under. A rank without a reading, or without evidence, is in neither the median nor the list.",
        "cadence": _READINGS,
        "checks": (),
        "next_check": {
            "action": "Set peak_allocated of each rank beside what that rank holds and does (its part of the model,"
                      " its saves, its evaluation, the lengths of its inputs), before changing the batch size or the"
                      " placement.",
            "inspect": ["peak_allocated", "ranks", "median_peak_allocated", "kind_checks.memory_imbalance"],
            "what_it_separates": "A rank that holds more by its role is consistent with the layout of the job; a rank"
                                 " of the same role that holds more is consistent with uneven inputs or kept objects.",
        },
        "cannot_conclude": [
            _OBSERVATION,
            "Ranks that hold different parts of a model or do extra work hold different amounts by design.",
            "Nothing follows for a rank that is not among those compared.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


def _hardware_errors(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    events = incident.get("xid") if isinstance(incident.get("xid"), list) else []
    count, start = _ev_system._count(incident.get("ecc_uncorrected")), _ev_system._count(incident.get("ecc_uncorrected_at_start"))
    no_events, no_count = _unread(look, "xid"), _unread(look, "ecc_uncorrected")
    said, notes = [], []
    if events:
        said.append(look.say("The record of step {step} lists Xid event(s) {events}.", step=step, events=events))
    elif no_events is None:
        said.append("The incident lists no Xid event.")
    else:
        notes.append(look.say("The Xid events could not be read ({why}): the empty list is not a reading of none.",
                              why=no_events))
    if count is not None and start is not None and count > start:
        said.append(look.say("With the record of step {step} the count of uncorrected ECC errors rose to {count} from"
                             " {start}, its first reading of the attempt.", step=step, count=count, start=start))
    elif count is None:
        if no_count is not None:
            notes.append(look.say("The count of uncorrected ECC errors could not be read ({why}): no count is given.",
                                  why=no_count))
        else:
            notes.append("The incident carries no count of uncorrected ECC errors: none is given.")
    return {
        "summary": " ".join(said) or look.say("The record of step {step} carries a reading of the device that the rule"
                                              " reports; the incident's fields do not show which.", step=step),
        "facts": look.facts(("Xid events listed with the record", "xid"),
                            ("uncorrected ECC errors, as the counter read", "ecc_uncorrected"),
                            ("the attempt's first reading of that counter", "ecc_uncorrected_at_start")),
        "measured": look.scalars(),
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, step, "periodic_sample",
            "The device is read with the records that carry its readings. An Xid event is reported with the first"
            " record that lists one; the count of uncorrected ECC errors is compared with the attempt's first reading"
            " of it.",
            look.say("An event lies between the reading before step {step} and this one; the incident carries no time"
                     " of it.", step=step)),
        "scope_limit": "What the device's management interface gave for one rank's device with one record. The device"
                       " and its host are not named on the incident. " + _guide._NO_ATTEMPT,
        "cadence": _READINGS,
        "checks": (),
        "next_check": {
            "action": "Read the kernel log and the device's own error report on the host of " + _who(look) + " for the"
                      " listed Xid codes and the ECC counters, before changing the model code or taking the node out of"
                      " the job.",
            "inspect": ["xid", "ecc_uncorrected", "ecc_uncorrected_at_start", "not_checked"],
            "what_it_separates": "The host's own report says which component wrote the event, which the reading here"
                                 " does not.",
        },
        "cannot_conclude": [
            "The readings do not show a hardware fault: an Xid event is also written for a fault of the software that"
            " uses the device.",
            "Nothing follows for the values computed after the reading.",
            "A reading that could not be taken is not a reading of no error.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


def _gpu_throttled(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    reasons = [r for r in incident["reasons"] if isinstance(r, str)] if isinstance(incident.get("reasons"), list) else []
    reported = [r for r in reasons if r in _ev_system.THROTTLE_REPORTED]
    readings = ("temperature_c", "sm_clock_mhz", "power_w", "power_limit_w")
    unread = [name for name in readings if incident.get(name) is None]
    notes = [", ".join(unread) + " were not read with this record: no value is given for them."] if unread else []
    read = [name + " " + look.show(incident[name]) for name in readings if name not in unread]
    return {
        "summary": look.say("With the record of step {step} the device gave the clock reasons {reasons}; of them"
                            " {reported} are among those the rule reports.", step=step, reasons=reasons,
                            reported=reported) + (" Read with it: " + ", ".join(read) + "." if read else ""),
        "facts": look.facts(("clock reasons of the record", "reasons"), ("temperature, C", "temperature_c"),
                            ("clock, MHz", "sm_clock_mhz"), ("power drawn, W", "power_w"),
                            ("power limit, W", "power_limit_w")),
        "measured": look.scalars(),
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, step, "periodic_sample",
            look.say("The first record whose clock reasons hold one of {reported}.",
                     reported=list(_ev_system.THROTTLE_REPORTED)),
            look.say("The reasons are those of the record of step {step}; when the clock was first slowed, and for how"
                     " long, is not carried.", step=step)),
        "scope_limit": "What the device's management interface gave for one rank's device with one record. "
                       + _guide._NO_ATTEMPT,
        "cadence": _READINGS,
        "checks": (),
        "next_check": {
            "action": "Read temperature_c, power_w against power_limit_w and sm_clock_mhz of " + _who(look) + " beside"
                      " the device's own report on its host, before changing the job's placement or its power limit.",
            "inspect": ["reasons", "temperature_c", "sm_clock_mhz", "power_w", "power_limit_w"],
            "what_it_separates": "A reading at the device's limits is consistent with cooling or power on that host;"
                                 " a reason without such a reading is consistent with a limit set from outside.",
        },
        "cannot_conclude": [
            _OBSERVATION,
            "A slowed clock does not show that any computed value is wrong.",
            "Nothing follows for the speed of the whole job from one rank's reading.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


def _input_starvation(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    rule, notes = incident.get("rule"), []
    start = look.say("Over the last {window} records with a wait and a step time, to step {step}, the median share of"
                     " the step spent waiting for input was {share}", window=incident.get("window"), step=step,
                     share=incident.get("median_share"))
    if rule == "share":
        how = look.say(", at or over the limit of {limit} (rule share).", limit=_ev_system.INPUT_SHARE)
    elif rule == "rise":
        how = look.say(", which is {rise} or more above {baseline}, the median of the attempt's first full window"
                       " (rule rise).", rise=_ev_system.INPUT_RISE, baseline=incident.get("baseline_share"))
    else:
        how = look.say("; the rule is given as {rule}, which this version does not know.", rule=rule)
        notes.append(look.say("The rule {rule} is not one this version knows; it is shown as written.", rule=rule))
    return {
        "summary": start + how,
        "facts": look.facts(("rule that was met", "rule"), ("median share of the step spent waiting", "median_share"),
                            ("median share of the attempt's first full window", "baseline_share"),
                            ("median wait, seconds", "median_data_wait"), ("median step time, seconds", "median_step_time"),
                            ("records in the window", "window")),
        "measured": look.scalars(),
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, step, "sliding_window",
            look.say("Medians over the last {window} records of one attempt that carry a wait and a step time above"
                     " zero; reported at the first record whose window has a median share of {share} or more, or one"
                     " {rise} or more above the median of the attempt's first full window.",
                     window=_ev_system.INPUT_WINDOW, share=_ev_system.INPUT_SHARE, rise=_ev_system.INPUT_RISE),
            look.say("The window ends at step {step}. Its records are not listed, and the wait can have grown at any"
                     " record inside it.", step=step)),
        "scope_limit": "The wait for input and the step time one rank measured itself, as medians of a window. A share"
                       " is a ratio: it also rises when the step gets shorter at the same wait. " + _guide._NO_ATTEMPT,
        "cadence": "Only records that carry both a wait and a step time above zero are in the window.",
        "checks": (),
        "next_check": {
            "action": look.say("Time the loader alone on the batches around step {step} and set the result beside"
                               " median_data_wait and median_step_time, before changing the loader or the storage.",
                               step=step),
            "inspect": ["rule", "median_share", "baseline_share", "median_data_wait", "median_step_time"],
            "what_it_separates": "A loader that is slow alone is consistent with the input path; one that is fast"
                                 " alone is consistent with a shorter step or with contention on the host.",
        },
        "cannot_conclude": [
            _OBSERVATION,
            "The wait does not show whether storage, preparation of the batch or the host is slow.",
            "Nothing is compared across ranks: one rank's wait does not show which rank or which storage is slow.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


_RANK_LABELS = (
    ("rank", "rank"), ("state", "state"), ("severity", "severity the server gave it"), ("attempt", "attempt"),
    ("last_step", "last step the server stored"),
    ("seconds_since_progress", "seconds without progress, on the server's clock"),
    ("heartbeat_age_seconds", "seconds since its last heartbeat, on the server's clock"),
    ("phase", "phase it last reported"), ("stream", "stream"), ("stopped_as", "what it was when its stream dropped"),
    ("attempt_without_steps", "a new attempt that stored no step"),
    ("capture_stopped", "its capture stopped"), ("capture_last_step", "last step its attempt stored"),
)
_OTHER_LABELS = (("rank", "rank"), ("state", "state"), ("last_step", "last step the server stored"), ("attempt", "attempt"))
_STACK_LABELS = (
    ("rank", "rank"), ("function", "innermost function"), ("file", "its file"), ("line", "its line"),
    ("caller", "nearest frame of the job's own code"), ("in_tensorquill", "frame of this package on the way"),
    ("unchanged_seconds", "seconds the stack had not changed, from the rank's heartbeat"),
    ("still_seconds", "seconds the rank had been still, from the rank's heartbeat"),
)
_ASSESSMENTS = {
    "suspected_hang": "a stopped rank is still connected and no lost rank stands for the stop; a long pause for an"
                      " evaluation, a save or a compilation reads the same.",
    "lost_connection": "the stream of every stopped rank dropped and did not return, or the whole job stopped and at"
                       " least one stream did.",
    "ranks_never_connected": "no connected rank is stopped: ranks the server expected never opened a stream.",
    "confirmed_hang": "the reader found a stuck collective in complete Flight Recorder dumps that are not older than"
                      " the last record, and put this label in place of the status's own.",
}
_EPISODE = ("Nothing in the incident says which stall episode it belongs to: this reading is identified by its kind,"
            " its step, each stopped rank's rank, attempt and last_step, and written_at_ms; a later reading with another"
            " kind or step can be of the same stall.")
_STALL_HYPOTHESES = (
    ("waiting", "The processes may be waiting in a collective or on a lock that does not return."),
    ("long_pause", "The job may be in a long evaluation, save or compilation that sends no step."),
    ("process_ended", "A process may have ended or been stopped from outside without closing its stream."),
    ("sending_stopped", "Training may go on while the capture or the connection to the server has stopped."),
)


def _stall_step(look: "_guide._Look", stopped: list[Mapping[str, Any]],
                peers: list[Mapping[str, Any]]) -> tuple[str, str | None]:
    """What the incident's step is, by the entries the incident lists, and a note where it is no stopped rank's.

    The reader dates a stalled job at the highest last step of any rank and a silent rank at the lowest among the
    stopped ranks; where no stopped rank has a stored step it falls back to the highest of the other ranks, and to 0
    where no rank has one. The step is called a stopped rank's only when a stopped rank's entry carries it. With the
    note, the form gives no step for the incident's location."""
    step = look.step
    if step is None:
        return "The incident carries no step that can be read.", None
    own = [entry.get("last_step") for entry in stopped]
    wanted = (max if look.kind == "job_stalled" else min)([n for n in own if _guide._whole(n) is not None], default=None)
    if step == wanted:
        return look.say("step {step} is the " + ("highest" if look.kind == "job_stalled" else "lowest")
                        + " last step the server had stored for a stopped rank when the status was written.",
                        step=step), None
    if step == max([n for n in (entry.get("last_step") for entry in peers) if _guide._whole(n) is not None], default=None):
        if not stopped:
            return look.say("No rank is stopped: step {step} is the highest last step the server had stored for a rank"
                            " that is not stopped, and a rank that never connected has no step.", step=step), None
        if wanted is None:
            return (look.say("No stopped rank has a stored step: the incident's step {step} is the last step of a rank"
                             " that is not stopped, and it is given for no stopped rank.", step=step),
                    look.say("The incident's step {step} is the last step of a rank that is not stopped: this guidance"
                             " gives no step for the incident's location.", step=step))
        lower = max(n for n in own if _guide._whole(n) is not None) < step
        return (look.say("The incident's step {step} is the highest last step of a listed rank that is not stopped; "
                         + ("the stopped ranks' own last steps are lower, and " if lower else "")
                         + "it is given for no stopped rank.", step=step),
                look.say("The incident's step {step} is the last step of a rank that is not stopped: this guidance"
                         " gives no step for the incident's location.", step=step))
    return (look.say("No listed rank's entry carries the incident's step {step} (a rank that finished is not listed,"
                     " and where no rank has a stored step the reader writes 0): it is given for no listed rank.",
                     step=step),
            look.say("The incident's step {step} is no stored step of a listed rank: this guidance gives no step for"
                     " the incident's location.", step=step))


def _stall(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    """`job_stalled` and `rank_silent`. The incident's `ranks` are status entries, not rank numbers, so the form sets
    the look's ranks to those of the stopped entries."""
    incident, evidence = look.incident, look.evidence
    held = _listed(incident.get("ranks"))
    stopped = [(index, entry) for index, entry in held if _ev_liveness.rank_is_stopped(entry)]
    others = _listed(incident.get("other_ranks"))
    places = _listed(incident.get("stuck_at"))
    look.across = [rank for rank in (_guide._whole(entry.get("rank")) for _, entry in stopped) if rank is not None]
    look.scope = "run_liveness"
    assessment = incident.get("assessment")
    known = isinstance(assessment, str) and assessment in _ASSESSMENTS
    notes = []
    if not known:
        notes.append(look.say("The assessment {assessment} is not one this version knows; it is shown as written.",
                              assessment=assessment))
    apart = [entry.get("rank") for _, entry in held if not _ev_liveness.rank_is_stopped(entry)]
    if apart:
        notes.append(look.say("Rank(s) {ranks} are listed with a state that is not a stopped one; their entries are"
                              " shown as written.", ranks=apart))
    missing = _guide._wholes(incident.get("missing_ranks"))
    omitted = _guide._whole(incident.get("missing_ranks_omitted")) or 0
    if missing or omitted:
        notes.append(look.say("The server expected rank(s) {missing}", missing=missing)
                     + (look.say(" and {omitted} more that the status counts and does not list", omitted=omitted)
                        if omitted else "")
                     + look.say(" (world_size {world}) and received no stream from them: they are in no value here.",
                                world=incident.get("world_size")))
    with_stack = [entry.get("rank") for _, entry in places]
    bare = [entry.get("rank") for _, entry in stopped if entry.get("rank") not in with_stack]
    if bare:
        notes.append(look.say("Rank(s) {ranks} are stopped and the incident holds no stack of theirs: where they were"
                              " is not shown.", ranks=bare))
    unsent = [entry for _, entry in stopped if isinstance(entry.get("capture_stopped"), Mapping)]
    for entry in unsent[:_guide._LIST_LIMIT]:
        said = entry["capture_stopped"]
        where = (look.say("capture_stopped.step {step}", step=said.get("step")) if "step" in said else
                 look.say("capture_last_step {step}", step=entry.get("capture_last_step")))
        notes.append(look.say("Rank {rank}'s capture had stopped (reason {reason}, ", rank=entry.get("rank"),
                              reason=said.get("reason")) + where
                     + "): its silence does not show that its training stopped.")
    if len(unsent) > _guide._LIST_LIMIT:
        notes.append(look.say("{count} more stopped rank(s) had a stopped capture and are not listed here.",
                              count=len(unsent) - _guide._LIST_LIMIT))
    anew = [entry for _, entry in stopped if entry.get("attempt_without_steps") is True]
    for entry in anew[:_guide._LIST_LIMIT]:
        notes.append(look.say("Rank {rank} began a new attempt and stored no step of it: its last_step is an earlier"
                              " attempt's.", rank=entry.get("rank")))
    if len(anew) > _guide._LIST_LIMIT:
        notes.append(look.say("{count} more stopped rank(s) began a new attempt without a stored step and are not"
                              " listed here.", count=len(anew) - _guide._LIST_LIMIT))
    dated, unplaced = _stall_step(look, [entry for _, entry in stopped],
                                  [entry for _, entry in [*held, *others] if not _ev_liveness.rank_is_stopped(entry)])
    if unplaced is not None:
        notes.append(unplaced)
        look.step = None
    reasons = _guide._at(evidence, "run_state.reasons")[1]
    if any(isinstance(reason, Mapping) and reason.get("code") == "status_old"
           for reason in (reasons if isinstance(reasons, list) else ())):
        notes.append("The status was old when this document was made (run_state reason status_old): the ranks may have"
                     " moved on since.")
    for field, listed in (("ranks", held), ("other_ranks", others), ("stuck_at", places)):
        if len(listed) > _guide._LIST_LIMIT:
            notes.append(field + look.say(" holds {count} entries; the first {limit} are shown.", count=len(listed),
                                          limit=_guide._LIST_LIMIT))

    def rank_words(entry: Mapping[str, Any], quiet: bool) -> str:
        said = look.say("rank {rank} ({state}, last step {last}, attempt {attempt}", rank=entry.get("rank"),
                        state=entry.get("state"), last=entry.get("last_step"), attempt=entry.get("attempt"))
        return said + (look.say(", quiet for {quiet} s)", quiet=entry.get("seconds_since_progress")) if quiet else ")")

    def each(listed: list[tuple[int, Mapping[str, Any]]], quiet: bool) -> str:
        said = "; ".join(rank_words(entry, quiet) for _, entry in listed[:_guide._LIST_LIMIT])
        more = len(listed) - _guide._LIST_LIMIT
        return said + (look.say(" and {more} more", more=more) if more > 0 else "") + "."

    start = look.say("The server's status, written at {written} on its own clock (Unix milliseconds), ",
                     written=incident.get("written_at_ms"))
    if look.kind == "job_stalled":
        start += "reads that no rank is making progress."
    elif stopped:
        start += look.say("reads that rank(s) {ranks} stopped while other ranks did not.", ranks=look.across)
    else:
        start += "lists no stopped rank among those connected."
    if stopped:
        start += " Stopped: " + each(stopped, True)
    if others:
        start += " Not stopped: " + each(others, False)
    summary = start + look.say(" The assessment is {assessment}: ", assessment=assessment) + (
        _ASSESSMENTS[assessment] if known else "this version has no sentence for it.")
    facts = look.facts(
        ("assessment", "assessment"), ("severity", "severity"),
        ("time the status was written, the server's clock in Unix milliseconds", "written_at_ms"),
        ("shortest silence the server counts, seconds", "silent_floor_seconds"),
        ("time after which a stopped rank is critical, as set, seconds", "critical_seconds"),
        ("ranks the job declared", "world_size"), ("ranks the server expected and never saw", "missing_ranks"),
        ("more such ranks, counted and not listed", "missing_ranks_omitted"),
        ("ranks whose stream dropped", "lost_ranks"), ("highest last step of any rank", "newest_step"),
        ("other source the assessment rests on", "corroborated_by"))
    for field, listed, labels in (("ranks", held, _RANK_LABELS), ("other_ranks", others, _OTHER_LABELS),
                                  ("stuck_at", places, _STACK_LABELS)):
        for index, _ in listed[:_guide._LIST_LIMIT]:
            facts += _each(look, field, index, labels)
    measured = []
    for name, keys, note in (
            ("watchdog", ("summary", "written_at_ms", "silent_floor_seconds", "critical_seconds", "world_size"),
             "The status as this document keeps it."),
            ("stopped_stacks", ("verdict", "ranks_with_stack", "ranks_without_stack"),
             "The stopped ranks grouped by where each one's main thread was at its own last heartbeat.")):
        block = look.block(name)
        if block is not None:
            measured.append(look.measured(f"evidence.{name}", {key: block.get(key) for key in keys}, note=note))
    if look.block("watchdog") is None:
        measured.append(_guide._no_block(look, "watchdog", "The document keeps no block of the status beside the"
                                                           " incident."))
    return {
        "summary": summary,
        "facts": facts,
        "measured": measured,
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, None, "watchdog_timeout",
            look.say("The server reports a rank as stopped once it has been quiet for longer than that rank's silence"
                     " threshold; silent_floor_seconds reads {floor} and critical_seconds reads {critical}, both in"
                     " seconds as the status carries them; a rank's own thresholds can be longer and are not carried.",
                     floor=incident.get("silent_floor_seconds"), critical=incident.get("critical_seconds")),
            dated + " The status is dated by the server's clock in written_at_ms, and a stop by no step. The quiet"
                    " times are intervals the server measured on its own clock up to that writing, and a stack's"
                    " unchanged_seconds comes from the rank's own heartbeat."),
        "scope_limit": "What a server says of the streams it receives, on its own clock: it sees no process, no device"
                       " and no step that was not sent to it. The values of a rank's entry are that rank's alone.",
        "cadence": "The server writes its status at its own interval; a rank's entry is what the server held when it"
                   " wrote.",
        "checks": (),
        "next_check": {
            "action": "Read the state and the log of each stopped rank's process on its host, and where its stack is"
                      " listed the frame it names, before taking any rank's silence as a hang of training.",
            "inspect": ["ranks", "stuck_at", "missing_ranks", "assessment", "capture_stopped"],
            "what_it_separates": "A process that is gone is consistent with a lost connection; one that runs and waits"
                                 " is consistent with a hang; one that runs and steps is consistent with capture or"
                                 " sending that stopped.",
        },
        "cannot_conclude": [
            "The server sees the streams it receives and nothing of the processes: a hang, a long pause, an ended"
            " process and a sender that stopped read alike.",
            _EPISODE,
            "The stacks and the quiet times are each rank's own last report, taken at different moments: they do not"
            " order the ranks in time.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


_VIOLATION_LABELS = (
    ("display_name", "invariant, as TrainCheck names it"), ("relation_type", "relation"),
    ("first_step", "first step, TrainCheck's count"), ("last_step", "last step, TrainCheck's count"),
    ("occurrences", "occurrences"),
)


def _traincheck_violation(look: "_guide._Look", microbatch: Mapping[str, Any]) -> dict[str, Any]:
    incident, step = look.incident, look.step
    look.across, look.scope = [], "external"
    listed = _listed(incident.get("violations"))
    first = listed[0][1] if listed else {}
    notes = []
    block = look.block("traincheck")
    if block is None or _FIRST_VIOLATION not in block:
        notes.append("The document holds no block of TrainCheck's summary, so it does not say whether the incident's"
                     " step is TrainCheck's first violation step or the last step TensorQuill recorded.")
    elif block[_FIRST_VIOLATION] is None:
        notes.append(look.say("TrainCheck gave no step for any violation: step {step} is the last step TensorQuill"
                              " recorded, not a step of TrainCheck's.", step=step))
    if isinstance(incident.get("violations"), list) and len(incident["violations"]) >= _invariants.SHOWN:
        notes.append(look.say("The incident lists at most {shown} violations and lists {count}: it does not say whether"
                              " more were found.", shown=_invariants.SHOWN, count=len(incident["violations"])))
    if block is None or _FIRST_VIOLATION not in block:
        counted = look.say("The document holds no block of TrainCheck's summary: whether step {step} is a count of"
                           " TrainCheck's or the last step TensorQuill had recorded when the report was read is not"
                           " shown.", step=step)
    elif block[_FIRST_VIOLATION] is None:
        counted = look.say("TrainCheck gave no step for any violation: step {step} is the last step TensorQuill had"
                           " recorded when the report was read, and no count of TrainCheck's.", step=step)
    else:
        counted = look.say("The reader's note: {note}. The incident does not say how TrainCheck's count lines up with"
                           " the steps of this run's records, and no step of those records is given for the"
                           " violation.", note=incident.get("note"))
    own_count = counted.startswith("The reader's note")
    violated = incident.get(_VIOLATED)
    several = _invariants._from_several(incident)
    whole = several and _invariants._lists_every_violation(incident)
    if several:
        first = next(iter(_invariants._names(incident)), {})
    facts = look.facts(("distinct invariants violated, over every file read" + (", at least" if several else ""),
                        _VIOLATED),
                       ("files the summary was read from", "source"),
                       *([("the reader's note", "note")] if own_count else []))
    for index, _ in listed[:_guide._LIST_LIMIT]:
        facts += _each(look, "violations", index, _VIOLATION_LABELS)
    exact = not several or (whole and first.get("every_count", True)) or first.get("occurrences") is None
    times, relation = first.get("occurrences"), first.get("relation_type")
    if not several:
        times = times if _guide._whole(times) is not None else None
        relation = relation if isinstance(relation, str) else None
    summary = look.say("TrainCheck's summaries at {source} list at least {count} violated invariant(s) (an invariant"
                       " named in several traces is counted once); the first listed is {name} ({relation}), "
                       + ("{times}" if exact else "at least {times}") + " time(s)" if several else
                       "TrainCheck's results at {source} report {count} violated invariant(s); the first listed is"
                       " {name} ({relation}), {times} time(s)", source=incident.get("source"),
                       count=violated, name=first.get("display_name"), relation=relation, times=times)
    if first.get("first_step") is None:
        summary += ", with no step given."
    else:
        summary += look.say(", from its step {first} to its step {last}", first=first.get("first_step"),
                            last=first.get("last_step"))
        summary += "; one or more of its violations give no first or last step." if not first.get(
            "every_step", True) else "."
    if several and not whole:
        summary += " " + _invariants._STEPS_KEPT + "."
    return {
        "summary": summary,
        "facts": facts,
        "measured": [look.measured("evidence.traincheck", block, note="The summary as this document keeps it.")
                     if block is not None else
                     _guide._no_block(look, "traincheck", "The document keeps no block of TrainCheck's summary.")],
        "entities": _guide._entities(look),
        "timing": _guide._timing(
            None, None, "external_snapshot",
            "TrainCheck checks a trace of a run against invariants inferred from other runs; its summary file is read"
            " here and nothing of it is judged again.",
            counted),
        "scope_limit": "A report of another tool, read from its summary file: it names no rank and no attempt, and the"
                       " reference run its invariants were inferred from is not in the evidence.",
        "cadence": None,
        "checks": (),
        "next_check": {
            "action": "Open the summary named under source and read the first listed violation's relation and steps"
                      " against the loop's own order of calls, before changing the training code.",
            "inspect": ["source", "violations", "note"],
            "what_it_separates": "A call order the loop does not mean to have is consistent with a violation of the"
                                 " loop; one it means to have is consistent with a difference from the reference run.",
        },
        "cannot_conclude": [
            "No step record of this run was read for this incident.",
            "TrainCheck's step is not TensorQuill's step: nothing here places the violation at an update of this run's"
            " records.",
            "An invariant inferred from another run can be violated by a loop that is meant to differ from that run.",
            *_guide._proof_words(look),
        ],
        "notes": notes,
    }


_FORMS = {
    ("memory_growth", None): _memory_growth,
    ("memory_pressure", None): _memory_pressure,
    ("allocator_retries", None): _allocator_retries,
    ("memory_imbalance", None): _memory_imbalance,
    ("hardware_errors", None): _hardware_errors,
    ("gpu_throttled", None): _gpu_throttled,
    ("input_starvation", None): _input_starvation,
    ("job_stalled", None): _stall,
    ("rank_silent", None): _stall,
    ("traincheck_violation", None): _traincheck_violation,
}

_HYPOTHESES = {
    ("memory_growth", None): (
        ("kept_objects", "Tensors or graphs may be kept from step to step, as in a list that only grows."),
        ("taken_once", "The memory may be taken once, as an optimizer's state or a compiler's cache is."),
        ("longer_inputs", "The inputs may be getting longer over these steps."),
    ),
    ("memory_pressure", None): (
        ("little_room", "The job may run with little room left on the device."),
        ("allocator_cache", "The allocator may hold freed memory in its cache, which counts as reserved."),
        ("meant_sizing", "The batch may be sized on purpose to use the device nearly in full."),
    ),
    ("allocator_retries", None): (
        ("split_cache", "Inputs of changing length may have split the allocator's cache into small pieces."),
        ("passing_peak", "A save, an evaluation or one long input may have needed more memory for a moment."),
        ("lasting_pressure", "The job may need more memory than the device has for most of its steps."),
    ),
    ("memory_imbalance", None): (
        ("extra_state", "One rank may hold state the others do not, as for saving, logging or evaluation."),
        ("uneven_parts", "The ranks may hold parts of the model of different size."),
        ("uneven_inputs", "The ranks may get inputs of different length."),
    ),
    ("hardware_errors", None): (
        ("device_memory", "A memory cell of the device may have returned an error that could not be corrected."),
        ("software_access", "The event may have been written for the software that uses the device, as for an access"
                            " outside its memory."),
        ("link_or_power", "The device's link, power or cooling may have been disturbed."),
    ),
    ("gpu_throttled", None): (
        ("cooling", "The device may be warmer than its cooling allows at full clock."),
        ("power_limit", "A power limit of the device, the host or the rack may hold the clock down."),
        ("host_policy", "The host's firmware may slow the device for a reason outside the job."),
    ),
    ("input_starvation", None): (
        ("slow_storage", "The storage the data is read from may be slow or cold."),
        ("slow_preparation", "Preparing a batch on the processor may take longer than a step."),
        ("shorter_step", "The step may have become shorter while the wait stayed the same."),
        ("host_contention", "Other work on the host may compete with the loader."),
    ),
    ("job_stalled", None): _STALL_HYPOTHESES,
    ("rank_silent", None): _STALL_HYPOTHESES,
    ("traincheck_violation", None): (
        ("call_order", "The loop may call the training interface in an order it does not mean to."),
        ("meant_difference", "The loop may differ on purpose from the run the invariants were inferred from."),
        ("other_trace", "The trace that was checked may belong to another configuration than this run's."),
    ),
}
