"""The declared batch plan against what one rank trained (`batch_plan_mismatch`).

One kind, four categories judged apart, each with its own state, so that one that cannot be made hides no other:

- `grouping`: the training microbatches of each update against `microbatches` and the `tail` policy;
- `units`: the rows and examples of each update against `rows` and `examples`;
- `total_updates`: the updates attempted against `updates`. Attempted, never applied: a skipped update counts, and
  `updates` in the block keeps applied, skipped, partly skipped and unknown apart;
- `plan_inconsistent`: a plan that what was restored already contradicts.

A state is `matched`, `mismatch`, `pending`, `unavailable` or `not_declared`. `pending` is a comparison a later record
or the run's end can still settle: it degrades nothing, and its kind never reads as having enough history.
`unavailable` is one that can no longer be made, listed under `not_checked` by its code.

**A short group** is legitimate only when the policy permits it and its pass is known to have been exhausted there. It
is a mismatch once a later microbatch of the same pass is trained. Otherwise it is unresolved, and the end of the run
does not make it legitimate: a loop can stop anywhere in a pass. A stream's workers each end on at most one short
batch: rows known to be missing for that are accounted for, and where they are not known, one short update a worker in
each pass is unresolved and one more is a mismatch.

**The end of the run** is no record. `result(end)` takes it from the reader (`verified_end`), so evidence made of bare
records alone is the same however they are fed, and a shortfall there is `pending` with `batch_plan_incomplete_trace`.

Whether a dropped group's gradients were cleared before the next group is not observed."""
from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any

from . import _batch_plan as _plan
from .flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

KIND = "batch_plan_mismatch"
CATEGORIES = ("grouping", "units", "total_updates", "plan_inconsistent")
STATES = ("matched", "mismatch", "pending", "unavailable", "not_declared")
OUTCOMES = ("applied", "skipped", "partly_skipped", "unknown")
TOKENS = {"input": "input_tokens", "padding": "pad_tokens", "supervised": "loss_tokens"}

COUNT_UNKNOWN = "batch_count_unknown"
COUNTS_DISAGREE = "batch_counts_disagree"
PASS_UNKNOWN = "batch_pass_unknown"
UNITS_UNKNOWN = "batch_units_unknown"
STEPS_MISSING = "batch_plan_steps_missing"
INCOMPLETE = "batch_plan_incomplete_trace"
INVALID = "batch_plan_invalid"
MISSING = "batch_plan_missing"
RANKS_MISSING = "batch_ranks_missing"
CODES = (COUNT_UNKNOWN, COUNTS_DISAGREE, PASS_UNKNOWN, UNITS_UNKNOWN, STEPS_MISSING, INCOMPLETE, INVALID, MISSING,
         RANKS_MISSING)
REASONS = {
    COUNT_UNKNOWN: "nothing says how many training microbatches the update held",
    COUNTS_DISAGREE: "the stated microbatch count differs from the training batches noted",
    PASS_UNKNOWN: "nothing shows that the pass over the data ended at this short update",
    UNITS_UNKNOWN: "the update has a training microbatch whose {units} nothing states",
    STEPS_MISSING: "the records do not hold every update up to the newest",
    INCOMPLETE: "no clean end confirms the total at the last recorded update",
    INVALID: "the stored batch plan cannot be read",
    MISSING: "the record that holds the batch plan of these updates is not there",
    RANKS_MISSING: "the plan is the whole job's, which one rank's records cannot show, or its world size changed",
}


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= _plan.MAX_COUNT else None


def read_plan(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """A record's `batch_plan` when it is whole (`plan`, `digest`, `world_size`, `completed`, and `known`: its
    `completed_known`, None where it has none), else None."""
    note = record.get("batch_plan")
    if not isinstance(note, Mapping) or note.get("v") != 1:
        return None
    try:
        plan = _plan.checked_plan(note.get("plan"))
    except ValueError:
        return None
    completed, world = _count(note.get("completed")), note.get("world_size")
    if plan is None or note.get("digest") != _plan.digest(plan) or completed is None:
        return None
    if world is not None and not (type(world) is int and world >= 1):
        return None
    if type(note.get("completed_known", True)) is not bool:
        return None
    return {"plan": plan, "digest": note["digest"], "world_size": world, "completed": completed,
            "known": note.get("completed_known")}


def read_units(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """A record's `batch_units` when it is whole (`plan`, `groups`, `ended`, `launch`), else None."""
    note = record.get("batch_units")
    if not isinstance(note, Mapping) or not isinstance(note.get("plan"), str) or not isinstance(note.get("groups"), list):
        return None
    groups = []
    for group in note["groups"]:
        if not isinstance(group, Mapping) or not _count(group.get("n")):
            return None
        key = group.get("pass")
        groups.append({"pass": key if isinstance(key, str) else None, "n": group["n"], "end": group.get("end") is True,
                       "stream": _read_stream(group.get("stream")),
                       **{unit: _count(group.get(unit)) for unit in (*_plan.UNITS, "indices")}})
    ended, launch = note.get("ended"), note.get("launch")
    return {"plan": note["plan"], "groups": groups,
            "ended": [key for key in ended if isinstance(key, str)] if isinstance(ended, list) else [],
            "launch": launch if isinstance(launch, str) else None}


def _read_stream(held: Any) -> tuple[int, int | None] | None:
    """A group's `stream` when it is whole: its loader's workers, each of which may end on one short batch, and the rows
    its batches lack because a worker's share ended (None: not known). A group that lacks none says nothing."""
    if not isinstance(held, list) or len(held) != 2 or not _count(held[0]):
        return None
    return held[0], _count(held[1])


class Update:
    """Which training notes belong to one update, shared by the rank and job comparisons."""

    def __init__(self, plan: Mapping[str, Any], groups: list[dict[str, Any]], record: Mapping[str, Any],
                 previous: set[str | None]) -> None:
        self.groups = groups
        self.stated = _count(record.get("microbatches"))
        # A number of notes with no count beside it is no count, and no empty update: the loop said that it cannot tell
        # (`Session.record_microbatches("unknown")`), or another thread drew the batches.
        self.known = self.stated is not None or ("microbatches_noted" not in record and bool(groups or previous))
        self.disagree = "microbatches_noted" in record or (
            bool(groups) and self.stated is not None and self.stated != sum(g["n"] for g in groups))
        # A pass that comes back or was already running beside another is not a dropped tail.
        keys = [g["pass"] for g in groups if g["pass"] is not None]
        self.together = len(set(keys)) < len(keys) or any(
            g["pass"] is not None and g["pass"] in previous for g in groups[1:])
        drop = plan.get("tail") == "drop" and bool(groups) and not self.together
        self.own = groups[-1:] if drop else groups
        planned = plan.get("microbatches", 1)
        self.unnamed_tail = drop and groups[-1]["pass"] is None and planned < groups[-1]["n"] < 2 * planned
        self.unproven_tail = drop and any(not g["end"] for g in groups[:-1])
        self.count = sum(g["n"] for g in self.own) if groups else self.stated or 0
        # Rows stated alone (`Session.record_batch_rows`) are no data note. After them, an update for which nothing is
        # said is unknown, not empty. What earlier data notes say still holds. Their calls are no count either: with
        # none stated beside them, the update trained on a number of microbatches that is not known. An older record's
        # `data` without `train_batches` is of data notes, unless its `batches` is 0.
        data, mark = record.get("data"), record.get(COLUMNS_NOT_READ)
        noted = isinstance(data, Mapping) and _count(data.get("train_batches", data.get("batches"))) != 0
        rows_alone = (len(groups) == 1 and not noted
                      and all(groups[0][key] is None for key in ("pass", "examples", "indices")))
        if rows_alone and self.stated is None:
            self.known = False
        # A count beside rows stated alone is the loop's own, of what the update trained on: it holds no dropped tail.
        # Where the `data` column could not be read, the count may be of data notes, which can hold one.
        if rows_alone and not (isinstance(mark, ColumnsNotRead) and "data_json" in mark):
            self.unnamed_tail = False
        if groups and not rows_alone:
            previous.clear()
            previous.update(g["pass"] for g in groups)

    def total(self, unit: str) -> int | None:
        return None if not self.own and self.stated else unit_total(self.own, unit)


def unit_total(groups: Iterable[Mapping[str, Any]], unit: str) -> int | None:
    total = 0
    for group in groups:
        if group[unit] is None:
            return None
        total += group[unit]
    return total


def outcome(record: Mapping[str, Any]) -> str:
    """What became of an attempted update: `applied` only where the record says it was not skipped."""
    said = record.get("step_skipped")
    if "diagnostic_context" in record and "step_skipped" not in record:
        from . import capture_context

        return capture_context.observed_application(record)
    if type(said) is not bool or record.get("step_skipped_not_read") is not None:
        return "unknown"
    if not said:
        return "applied"
    part = record.get("step_skipped_part")
    if isinstance(part, Mapping):
        skipped, of = _count(part.get("skipped")), _count(part.get("of"))
        if skipped is not None and of is not None and 0 < skipped < of:
            return "partly_skipped"
    return "skipped"


def verified_end(end: Mapping[str, Any] | None, attempt: Any, last_step: int | None,
                 attempts: Iterable[Any] = ()) -> str | None:
    """`clean` when `end` (a records file's end marker, or a status entry's `ended` with its `attempt` and `last_step`)
    says this very attempt was closed without an exception after this very step; `incomplete` when the run ended in any
    other way; None while it is not known to have ended, also where only an earlier attempt is."""
    if not isinstance(end, Mapping) or end.get("state") not in ("closed", "capture_stopped", "without_notice"):
        return None
    if type(end.get("attempt")) is int and end["attempt"] != attempt and end["attempt"] in attempts:
        return None
    if (end.get("state") == "closed" and end.get("outcome") == "closed" and end.get("attempt") == attempt
            and type(end.get("last_step")) is int and end["last_step"] == last_step):
        return "clean"
    return "incomplete"


def ended_entry(status: Mapping[str, Any] | None, rank: int) -> dict[str, Any] | None:
    """How the run's status says a rank ended, as `verified_end` reads it: its `ended` with the attempt and last step of
    its entry, or its stopped capture. A rank that is `finished` with no `ended` (a sender older than the end message)
    gives no more records and never says how it closed: a closed end with no outcome."""
    ranks = status.get("ranks") if isinstance(status, Mapping) else None
    for entry in ranks if isinstance(ranks, list) else ():
        if not isinstance(entry, Mapping) or entry.get("rank") != rank:
            continue
        ended = entry.get("ended")
        if not isinstance(ended, Mapping):
            if isinstance(entry.get("capture_stopped"), Mapping):
                ended = {"state": "capture_stopped"}
            elif entry.get("state") == "finished":
                ended = {"state": "closed"}
            else:
                return None
        return {**ended, "attempt": entry.get("attempt"), "last_step": ended.get("last_step", entry.get("last_step"))}
    return None


STILL_OPEN = {"state": "not_closed"}
"""What a reader passes on for a rank its status did not say had ended, so that no later look at it is taken."""


def end_stamp(end: Mapping[str, Any]) -> tuple[Any, ...]:
    """End fields that can change a comparison while the records stay the same."""
    return tuple(end.get(key) for key in ("state", "outcome", "attempt", "last_step", "batch_pass_end"))


def pass_ended_at(end: Mapping[str, Any] | None, attempt: Any, step: int) -> bool:
    """The loader ran out after this update was handed to the writer."""
    return (isinstance(end, Mapping) and end.get("state") == "closed" and end.get("attempt") == attempt
            and type(end.get("batch_pass_end")) is int and end["batch_pass_end"] == end.get("last_step") == step)


def waits_for_end(report: Mapping[str, Any], *, verify_total: bool = False) -> bool:
    """A later tail can still need proof after a mismatch or an earlier gap in the same category."""
    block = report.get("batch_plan")
    categories = block.get("categories") if isinstance(block, Mapping) else None
    if not isinstance(categories, Mapping):
        return False
    total = categories.get("total_updates")
    if verify_total and isinstance(total, Mapping) and total.get("state") == "matched":
        return True
    return any(isinstance(found, Mapping) and found.get("waits_for") in (INCOMPLETE, PASS_UNKNOWN)
               for found in categories.values())


class BatchPlan:
    """The rule's state, fed the records that count in step order."""

    def __init__(self) -> None:
        self.seen = False
        self.records = 0
        self.compared = dict.fromkeys(CATEGORIES, 0)
        self.hits: dict[str, dict[str, Any]] = {}
        self.gaps: dict[tuple[str, str], dict[str, Any]] = {}
        self.declared: set[str] = set()
        self.plans: list[dict[str, Any]] = []
        self.outcomes = dict.fromkeys(OUTCOMES, 0)
        self.observed: dict[str, int | None] = {"microbatches": 0, "rows": 0, "examples": 0, "indices": 0}
        self.tokens = dict.fromkeys(TOKENS, 0)
        self.token_steps = {"counted": 0, "not_counted": 0}
        self.tails = {"legitimate": 0, "unresolved": 0}
        self.last_step: int | None = None
        self.launch: str | None = None
        self.attempt: Any = None
        self.rank = 0
        self.hole: dict[str, Any] | None = None
        self.waits_for_ranks = False
        self.based = 0
        self.prior: int | None = None
        # For a session that says whether it knows its count: the updates counted so far, the least there were (the last
        # count taken and the records since, or the records alone), the step numbers so far that no update can have
        # (None: no count was taken; below 0: there were more updates than numbers), why the newest attempt's count is
        # not judged, and whether `done` is that count or only the least it can be.
        self.floor = self.least = 0
        self.spare: int | None = None
        self.unsure: tuple[int, str] | None = None
        self.counted = True
        # The updates recorded without a plan, which `floor` and `least` hold and the reported `recorded` does not, and
        # the first step numbers passed over among them: a hole only once a count given later is taken.
        self.bare = 0
        self.passed: tuple[int, int] | None = None
        self.worlds: set[int | None] = set()
        self.newest: Mapping[str, Any] | None = None
        self._start(None)

    def _start(self, attempt: Any) -> None:
        self.attempt = attempt
        self.held: dict[str, Any] | None = None
        self.done = 0
        # The count given to the attempt, which its step numbers cannot bear out: shown, and never judged.
        self.shown: int | None = None
        self.sure = True
        self.passes: set[str | None] = set()
        self.worker_ends: dict[str, int] = {}
        self.steps = 0
        self.first: int | None = None
        self.open: dict[str, Any] | None = None
        self.proven: dict[str, Any] | None = None
        self.lost: tuple[str, int, int] | None = None

    def feed(self, records: Iterable[Mapping[str, Any]]) -> "BatchPlan":
        """Records in step order. A step done again inside an attempt counts once, as the last record written for it
        says, so the newest record waits for the next one."""
        for record in records:
            newest = self.newest
            if newest is not None and (newest["step"], newest.get("attempt", 0)) != (record["step"], record.get("attempt", 0)):
                self._record(newest)
            # A feed may reuse or clear its dictionaries as soon as it returns. Keep only the fields this rule reads.
            held = {k: record[k] for k in ("step", "attempt", "rank", COLUMNS_NOT_READ) if k in record}
            held["outcome"] = outcome(record)
            if "batch_plan" in record or "batch_units" in record:
                held.update((k, record[k]) for k in ("batch_plan", "batch_units", "microbatches", "microbatches_noted")
                            if k in record)
                data = record.get("data")
                if isinstance(data, Mapping):
                    held["data"] = {k: data[k] for k in ("coverage_complete", "train_batches", "batches", *TOKENS.values())
                                    if k in data}
            self.newest = copy.deepcopy(held)
        return self

    def _gap(self, category: str, code: str, step: int, *, units: Iterable[str] = ()) -> None:
        entry = self.gaps.setdefault((category, code), {
            "check": code, "kinds": [KIND], "category": category, "reason": REASONS[code], "rank": self.rank,
            "attempt": self.attempt, "step": step, "records": 0})
        if units:
            entry["units"] = sorted({*entry.get("units", ()), *units}, key=_plan.UNITS.index)
            entry["reason"] = REASONS[code].format(units=" and ".join(entry["units"]))
        entry["records"] += 1

    def _without_plan(self, code: str, step: int) -> None:
        """A record whose plan is not known. The total is the newest attempt's alone, so there the loss is held for the
        attempt (`lost`); what the other categories did not judge stays unjudged."""
        for category in CATEGORIES:
            if category != "total_updates":
                self._gap(category, code, step)
        first = self.lost or (code, step, 0)
        self.lost = (first[0], first[1], first[2] + 1)

    def _hit(self, category: str, step: int, reason: str, planned: Any, observed: Any, **more: Any) -> None:
        held = self.hits.get(category)
        if held is None or (held["attempt"] == self.attempt and step < held["step"]):
            self.hits[category] = {"kind": KIND, "category": category, "step": step, "rank": self.rank,
                                   "attempt": self.attempt, "reason": reason, "planned": planned, "observed": observed,
                                   **more, "affected_updates": held["affected_updates"] if held is not None else 0}
        self.hits[category]["affected_updates"] += 1

    def _record(self, record: Mapping[str, Any]) -> None:
        step, attempt = int(record["step"]), record.get("attempt", 0)
        self.rank = record.get("rank", 0)
        before = self.last_step
        if attempt != self.attempt:
            self._leave_open()
            # What the attempts before this one come to, known only while no number was passed over.
            self.prior = self.attempted() if self.hole is None and self.unsure is None else None
            self._start(attempt)
        mark = record.get(COLUMNS_NOT_READ)
        unread = isinstance(mark, ColumnsNotRead) and "extra_json" in mark
        if "batch_plan" in record and not unread:
            self._take_plan(record, step)
        units = None if unread else read_units(record)
        if not unread and ("batch_units" in record or self.held is not None):
            self.seen = True
            if units is None:
                for category in ("grouping", "units"):
                    if self.held is None or self._declares(category):
                        self._gap(category, INVALID, step)
            elif self.held is None or self.held["digest"] != units["plan"]:
                self._without_plan(MISSING, step)
                units = None
        self.last_step = step
        if not self.seen or (self.held is None and units is None and not unread):
            # None of the plan's updates, and still one that a count given later must hold.
            self.bare += 1
            self.floor += 1
            self.least += 1
            if self.passed is None and before is not None and step > before + 1:
                self.passed = (before + 1, step)
            return
        self.records += 1
        self._count_attempt(step, before, unread)
        self.outcomes["unknown" if unread else record["outcome"]] += 1
        if unread or self.held is None or units is None:
            self.observed = dict.fromkeys(self.observed)
            self.token_steps["not_counted"] += 1
            return
        self.launch = units["launch"] or self.launch
        self._tokens(record)
        self._judge(record, step, units)

    def _take_plan(self, record: Mapping[str, Any], step: int) -> None:
        self.seen = True
        found = read_plan(record)
        if found is None:
            self._without_plan(INVALID, step)
            return
        self.worlds.add(found["world_size"])
        if self.held is not None and self.held["digest"] == found["digest"]:
            return
        if self.held is None:
            self.done = found["completed"]
        self.held = found
        plan = found["plan"]
        self.declared.add("plan_inconsistent")
        self.declared.update(category for category, keys in (("grouping", ("microbatches",)), ("units", _plan.UNITS))
                             if any(key in plan for key in keys))
        if not self.plans or self.plans[-1]["digest"] != found["digest"]:
            self.plans.append({"attempt": self.attempt, "step": step, "digest": found["digest"], "plan": dict(plan)})
        self.compared["plan_inconsistent"] += 1

    def _count_attempt(self, step: int, before: int | None, unread: bool) -> None:
        """One more attempted update. A number passed over is a hole, inside the attempt or since the one before it: it
        can only add to the count. The first record's own number is the session's starting count, or one more in a loop
        that counts from 1, which the run's first attempt shows. Records that go on from the attempt before without a gap
        say it themselves, whatever count the session was given, also where it went back below its start. After a number
        that was passed over they do not, and a lower count given to the session stands, with a hole. 0 does not: a
        session told nothing has it too. A number below the start that nothing explains leaves the count unknown. A
        session that says whether it knows its count is read by `_told`, and so is one that says nothing of it and goes
        on from an attempt whose count is not judged. An incident whose count is only the least there can have been
        says so (`lower_bound`) where it is made, so no later attempt changes it: a count not judged, and for the total
        also one past a step number without a record."""
        missing = None
        if self.first is None:
            self.first = step
            completed, known = (self.held["completed"], self.held["known"]) if self.held is not None else (None, None)
            if known is not None or (self.unsure is not None and before is not None and step == before + 1):
                missing = self._told(step, completed, known)
            else:
                self.unsure, self.counted = None, True
                if before is not None and step == before + 1 and self.prior == step - self.based:
                    self.done = self.prior
                elif completed is not None and step == completed + 1 and (before is None or step == before + 1):
                    self.based = 1
                elif before is not None and step == before + 1:
                    if completed and completed < step - self.based:
                        missing = (completed + self.based, step)
                    else:
                        self.done = step - self.based
                elif completed is not None and step in (completed, completed + 1):
                    self.done = step - self.based if self.based else completed
                elif completed is not None:
                    missing = (completed, step)
                    self.sure = step > completed
                if completed is not None and self.sure and missing is None:
                    self.spare = step - self.done
            if missing is None and before is not None and step > before + 1:
                missing = (before + 1, step)
        elif before is not None and step > before + 1:
            missing = (before + 1, step)
        if missing is not None and self.hole is None:
            self.hole = {"expected": missing[0], "step": missing[1]}
        self.steps += 1
        self.floor += 1
        self.least += 1
        updates =self.held["plan"].get("updates") if self.held is not None else None
        if updates is not None and self.steps == 1 and self.sure and self.done > updates:
            self._hit("plan_inconsistent", step, "more updates were already completed before the session than the plan "
                      "has in all", updates, self.done, unit="updates",
                      **({"lower_bound": True} if self.unsure is not None else {}))
        if updates is not None and self.sure and self.attempted() > updates:
            self._hit("total_updates", step, "more updates were attempted than the plan has", updates, self.attempted(),
                      unit="updates",
                      **({"lower_bound": True} if self.unsure is not None or self.hole is not None else {}))

    def _told(self, step: int, completed: int | None, known: bool | None) -> tuple[int, int] | None:
        """The updates before an attempt whose session gave their count (`known`), or said that it does not know it; None
        goes on from an attempt whose count is not judged. Each update has a step number of its own, so a count is taken
        only where it is no less than those counted so far and leaves each of them a number. Any other leaves the total
        not judged, and `done` is then the least there were, which can still be more than the plan has: the last count
        taken and the records since. A count that is given and not taken leaves the records alone, as two counts that
        disagree prove nothing. One with too few numbers before it that nothing earlier in the file contradicts is still
        shown: a loop that resumes in a new file may number its steps from 0 again. Records without a plan hold updates
        too, which only this counts. Gives as a hole the step numbers that a count taken leaves without an update, or
        the first that those records pass over."""
        recorded, room = self.records - 1 + self.bare, step - (self.spare or 0)
        if known and self.floor <= completed and (self.spare is None or completed <= room):
            self.floor, self.spare = completed, step - completed
            if self.spare >= 0:
                self.unsure, self.counted = None, True
                self.done = self.least = completed
                self.based = min(self.spare, 1)
                return self.passed or ((completed, step) if self.spare > 1 else None)
            self.shown = completed
        if known is not None:
            # A count below what the records alone hold is wrong whatever came before them, so theirs is shown.
            self.counted = known and completed < recorded == self.floor
            given = f"the count of updates given at step {step} ({completed}) is"
            self.unsure = (step, f"how many updates were attempted before step {step} is not known" if not known else
                           f"{given} less than the {self.floor} counted before it" if completed < self.floor else
                           f"{given} more than the {min(room, step)} that can come before it")
        if known:
            self.least = recorded
        self.done = self.least
        return None

    def attempted(self) -> int:
        return self.done + self.steps

    def _tokens(self, record: Mapping[str, Any]) -> None:
        data = record.get("data")
        data = data if isinstance(data, Mapping) else {}
        counts = {name: _count(data.get(key)) for name, key in TOKENS.items()}
        if (data.get("coverage_complete") is True and data.get("train_batches") == data.get("batches")
                and None not in counts.values()):
            self.token_steps["counted"] += 1
            for name, value in counts.items():
                self.tokens[name] += value
        else:
            self.token_steps["not_counted"] += 1

    def _judge(self, record: Mapping[str, Any], step: int, units: dict[str, Any]) -> None:
        plan, groups = self.held["plan"], units["groups"]
        update = Update(plan, groups, record, self.passes)
        self._settle(units, step, update.known)
        self.waits_for_ranks |= self.job_wide() and any(unit in plan for unit in _plan.UNITS)
        stated = update.stated
        for unit in ("microbatches", *_plan.UNITS, "indices"):
            total = (stated if stated is not None else sum(g["n"] for g in groups)) if unit == "microbatches" else (
                unit_total(groups, unit) if groups or stated in (None, 0) else None)
            held = self.observed[unit]
            self.observed[unit] = held + total if held is not None and total is not None and update.known else None
        if not update.known:
            for category in ("grouping", "units"):
                if category in self._declared_now():
                    self._gap(category, COUNT_UNKNOWN, step)
            return
        if update.disagree:
            for category in ("grouping", "units"):
                if category in self._declared_now():
                    self._gap(category, COUNTS_DISAGREE, step)
            return
        short: dict[str, tuple[str, Any, Any, dict[str, Any]]] = {}
        if "microbatches" in plan:
            found = self._grouping(plan, update, step)
            if found is not None:
                short["grouping"] = found
        if any(unit in plan for unit in _plan.UNITS) and not self.job_wide():
            resized = plan["scope"] == "job" and len(self.worlds) > 1
            found = self._gap("units", RANKS_MISSING, step) if resized else self._units(plan, update, step)
            if found is not None:
                short["units"] = found
        if short:
            self._short(short, update.own, step)

    def _declares(self, category: str) -> bool:
        plan = self.held["plan"]
        return "microbatches" in plan if category == "grouping" else any(unit in plan for unit in _plan.UNITS)

    def _declared_now(self) -> set[str]:
        return {category for category in ("grouping", "units") if self._declares(category)
                and (category != "units" or not self.job_wide())}

    def job_wide(self) -> bool:
        """Whether the plan's rows and examples are the whole job's, and the job has other ranks."""
        return (self.held is not None and self.held["plan"]["scope"] == "job" and self.held["world_size"] != 1)

    def _grouping(self, plan, update, step):
        """Judge an update's microbatches; what a short one is, when only its pass can say whether it may be."""
        planned, tail = plan["microbatches"], plan.get("tail", "flush")
        groups, count = update.groups, update.count
        self.compared["grouping"] += 1
        facts = {"unit": "microbatches", "tail": tail}
        together = update.together
        if tail == "drop" and groups and not together:
            left = groups[:-1]
            if update.unnamed_tail:
                self.compared["grouping"] -= 1
                return self._gap("grouping", PASS_UNKNOWN, step)
            if count > planned:
                return self._hit("grouping", step, "the update holds more microbatches than planned", planned, count, **facts)
            if any(g["n"] >= planned for g in left):
                return self._hit("grouping", step, "a whole group of microbatches passed without an update", planned,
                                 max(g["n"] for g in left), **facts)
            if update.unproven_tail:
                self.compared["grouping"] -= 1
                return self._gap("grouping", PASS_UNKNOWN, step)
        if count > planned:
            return self._hit("grouping", step, "the update holds more microbatches than planned", planned, count, **facts)
        if count == 0:
            return self._hit("grouping", step, "the update holds no training microbatch", planned, 0, **facts)
        if tail == "flush" and planned > 1 and len(groups) > 1 and not together:
            if all(g["end"] for g in groups[:-1]):
                return self._hit("grouping", step, "a short last group was carried into the next pass, not stepped on",
                                 planned, count, **facts)
            self.compared["grouping"] -= 1
            return self._gap("grouping", PASS_UNKNOWN, step)
        if count == planned:
            return None
        if tail != "flush":
            return self._hit("grouping", step, "the update holds fewer microbatches than planned", planned, count, **facts)
        return ("the update holds fewer microbatches than planned, and its pass went on", planned, count, facts)

    def _units(self, plan, update, step):
        own = update.own
        if update.unnamed_tail:
            return self._gap("units", PASS_UNKNOWN, step)
        unknown = [unit for unit in _plan.UNITS if unit in plan and update.total(unit) is None]
        if unknown:
            self._gap("units", UNITS_UNKNOWN, step, units=unknown)
        short = None
        judged = [unit for unit in _plan.UNITS if unit in plan and unit not in unknown]
        self.compared["units"] += bool(judged)
        for unit in judged:
            count = update.total(unit)
            if count > plan[unit] or not own:
                return self._hit("units", step, f"the update holds {'more' if own else 'no'} {unit}"
                                 f"{' than planned' if own else ''}", plan[unit], count, unit=unit)
            if update.unproven_tail:
                self.compared["units"] -= 1
                return self._gap("units", PASS_UNKNOWN, step)
            if unit == "rows" and count < plan[unit] == count + sum((g["stream"] or (0, 0))[1] or 0 for g in own):
                self.tails["legitimate"] += 1
                continue
            if count < plan[unit]:
                candidate = (f"the update holds fewer {unit} than planned, and its pass went on", plan[unit], count,
                             {"unit": unit})
                if short is None or self._last_is_short({"units": candidate}, own):
                    short = candidate
        return short

    def _short(self, short, groups, step) -> None:
        """An update smaller than planned: whether its pass ended there decides."""
        workers, missing = groups[-1]["stream"] or (0, 0) if groups else (0, 0)
        entry = {"step": step, "pass": groups[-1]["pass"] if groups else None, "short": short, "upto": step,
                 "workers": workers if missing is None else 0}
        if entry["workers"] and self.worker_ends.get(entry["pass"], 0) >= workers and "units" in short:
            _, planned, observed, facts = short.pop("units")
            self._hit("units", step, "the pass has more short updates than workers", planned, observed, **facts)
            if not short:
                return
        if any(g["end"] for g in groups) and not self._last_is_short(short, groups):
            self.tails["legitimate"] += 1
            self.proven = entry if groups[-1]["end"] else None
        elif entry["pass"] is None:
            self._unresolved(entry)
        else:
            self.open = entry

    def _last_is_short(self, short, groups) -> bool:
        """Whether an update that spans passes is short of units in its newest pass too, which did not end there: the
        end of the earlier pass does not explain that."""
        plan, last = self.held["plan"], groups[-1]
        if last["end"] or len(groups) < 2 or "units" not in short or "microbatches" not in plan:
            return False
        unit = short["units"][3]["unit"]
        return last[unit] * plan["microbatches"] < last["n"] * plan[unit]

    def _unresolved(self, entry: dict[str, Any]) -> None:
        self.tails["unresolved"] += 1
        for category in entry["short"]:
            self.compared[category] -= 1
            self._gap(category, PASS_UNKNOWN, entry["step"])

    def _settle(self, units: dict[str, Any], step: int, known: bool) -> None:
        """What this record says of the short update before it: its pass went on, ended, or nothing certain. That the pass
        ended is said by the very next record alone: in a step that was lost, or whose count is not `known`, it may have
        gone on."""
        passes = [g["pass"] for g in units["groups"] if g["pass"] is not None]
        going = bool(units["groups"])
        if self.proven is not None and going:
            if self.proven["pass"] in passes:
                self.tails["legitimate"] -= 1
                self._went_on(self.proven)
            self.proven = None
        if self.open is None:
            return
        unbroken = self.open["upto"] == step - 1
        if self.open["pass"] in passes:
            self._went_on(self.open)
        elif self.open["pass"] in units["ended"] and unbroken:
            self.tails["legitimate"] += 1
        elif going or units["ended"]:
            self._unresolved(self.open)
        else:
            self.open["upto"] = step if unbroken and known else None
            return
        self.open = None

    def _went_on(self, entry: dict[str, Any]) -> None:
        for category, (reason, planned, observed, facts) in entry["short"].items():
            if category == "units" and self.worker_ends.get(entry["pass"], 0) < entry["workers"]:
                self.worker_ends[entry["pass"]] = self.worker_ends.get(entry["pass"], 0) + 1
                if len(self.worker_ends) > 16:
                    del self.worker_ends[next(iter(self.worker_ends))]
                self._unresolved({**entry, "short": {category: ()}})
                continue
            self._hit(category, entry["step"], reason, planned, observed, **facts)

    def _leave_open(self) -> None:
        if self.open is not None:
            self._unresolved(self.open)
            self.open = None

    def result(self, end: Mapping[str, Any] | None = None, attempts: Iterable[Any] = ()) -> dict[str, Any] | None:
        """The rule's incidents, gaps, evidence block and the state of each category, or None with no plan at all."""
        if self.newest is not None:
            newest, self.newest = self.newest, None
            try:
                whole = copy.deepcopy(self)
            finally:
                self.newest = newest
            whole._record(newest)
            return whole.result(end, attempts)
        if not self.seen:
            return None
        ended = verified_end(end, self.attempt, self.last_step, attempts)
        hits = {category: copy.deepcopy(hit) for category, hit in self.hits.items()}
        gaps = {key: copy.deepcopy(gap) for key, gap in self.gaps.items()}
        tails = dict(self.tails)
        pending: dict[str, str] = {}
        plan = self.held["plan"] if self.held is not None else {}
        step = self.last_step

        def gap(category: str, code: str, at: int | None = step, records: int = 1) -> None:
            gaps[category, code] = {"check": code, "kinds": [KIND], "category": category, "reason": REASONS[code],
                                    "rank": self.rank, "attempt": self.attempt, "step": at, "records": records}

        if self.open is not None and self.open["step"] == step and pass_ended_at(end, self.attempt, step):
            tails["legitimate"] += 1
        elif self.open is not None:
            for category in self.open["short"]:
                if ended is None:
                    pending[category] = PASS_UNKNOWN
                elif (category, PASS_UNKNOWN) in gaps:
                    gaps[category, PASS_UNKNOWN]["records"] += 1
                else:
                    gap(category, PASS_UNKNOWN, self.open["step"])
            tails["unresolved"] += ended is not None
        if self.waits_for_ranks:
            pending["units"] = RANKS_MISSING
        planned, attempted = plan.get("updates"), self.attempted()
        if self.lost is not None:
            gap("total_updates", *self.lost)
        elif planned is not None and "total_updates" not in hits:
            if self.unsure is not None:
                gap("total_updates", STEPS_MISSING, self.unsure[0])
                gaps["total_updates", STEPS_MISSING]["reason"] = self.unsure[1]
            elif self.hole is not None:
                gap("total_updates", STEPS_MISSING, self.hole["step"])
                gaps["total_updates", STEPS_MISSING]["reason"] += f" (none from step {self.hole['expected']} up to step {self.hole['step']})"
            elif ended == "incomplete":
                gap("total_updates", INCOMPLETE)
            elif attempted < planned:
                if ended == "clean":
                    hits["total_updates"] = {
                        "kind": KIND, "category": "total_updates", "step": step, "rank": self.rank,
                        "attempt": self.attempt, "reason": "the run was closed with fewer updates attempted than the plan has",
                        "planned": planned, "observed": attempted, "unit": "updates", "affected_updates": planned - attempted}
                else:
                    pending["total_updates"] = INCOMPLETE
        states: dict[str, dict[str, Any]] = {}
        declared = self.declared | ({"total_updates"} if planned is not None else set())
        for category in CATEGORIES:
            codes = [code for held, code in gaps if held == category]
            state = ("mismatch" if category in hits else "unavailable" if codes else "pending" if category in pending
                     else "matched" if category in declared else "not_declared")
            states[category] = {"state": state, "compared": attempted if category == "total_updates" and state in (
                "matched", "mismatch") else self.compared[category]}
            if codes:
                states[category]["not_checked"] = codes
            if category in pending:
                states[category]["waits_for"] = pending[category]
        needed = 1
        if pending:
            needed = self.records + max(planned - attempted if pending.get("total_updates") else 0, 1)
        before = self.shown if self.shown is not None else self.done if self.held is not None and self.counted else None
        block = {
            **({"plan": dict(plan), "world_size": self.held["world_size"]} if self.held is not None else {}),
            **({"launch": self.launch} if self.launch is not None else {}),
            **({"plans": copy.deepcopy(self.plans)} if len(self.plans) > 1 else {}),
            "categories": states,
            "updates": {"planned": planned, "attempted": before + self.steps if before is not None else None,
                        "before_session": before, "recorded": self.records, **self.outcomes},
            "observed": {**self.observed, "tokens": {**self.tokens, "updates_counted": self.token_steps["counted"],
                                                     "updates_not_counted": self.token_steps["not_counted"]}},
            "tails": tails,
        }
        return {
            "incidents": [hits[category] for category in CATEGORIES if category in hits],
            "not_checked": list(gaps.values()),
            "block": block,
            "records": self.records, "records_needed": needed,
            "categories": {category: found["state"] for category, found in states.items()},
            "pending": [category for category in CATEGORIES if states[category]["state"] == "pending"],
        }
