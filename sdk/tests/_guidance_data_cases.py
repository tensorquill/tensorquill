"""Step records for the data, batch-plan and resume forms of the guidance catalog, as a plain training loop writes
them, judged by the detectors. The planted numbers are the module's constants, so a test works its expected values out
from them."""

import copy
import json
import tempfile
from pathlib import Path

import _guidance_cases as base
from tensorquill import _batch_plan as plans
from tensorquill import build_evidence, detect_duplicate_batches
from tensorquill.evidence_all_ranks import combine_rank_evidence
from tensorquill.sink import END_MARKER, end_marker_path

STALL_FROM = 10
ORDER_PASS = 5
EMPTY_STEP = 4
DUPLICATE_FROM = 6
PACKED_STEP, PACKED_MB = 3, 1
MASKED_STEP = 2
PASS_A, PASS_B = "loader:1", "loader:2"
SHORT_STEP = 1
ROWS_PLANNED, ROWS_SEEN, ROWS_STEP = 8, 12, 2
UPDATES_PLANNED = 3
RESUME_AT, RESUME_LAST = 5, 9
SAVED_AFTER, SAVE_LOGGED_AT = 3, 6


def drew(step, digest=None, *, attempt=1, rank=0, batches=1, **data):
    """One step that drew `batches` batches; with no `digest`, the hash of its own step."""
    held = {"batches": batches, **data}
    if batches and digest is not False:
        held["batch_hash"] = base.digest(step) if digest is None else digest
    return base.row(step, attempt=attempt, rank=rank, batch=False, grad_norm=1.0, data=held)


def same_batch_records():
    """Each step draws its own batch to step 9; from `STALL_FROM` on every step draws the batch of step 9 again."""
    return [drew(s, base.digest(min(s, STALL_FROM - 1)), epoch=0) for s in range(16)]


def no_batch_records():
    """A loop that notes its batches without their identity: steps `STALL_FROM` on drew none."""
    return [drew(s, False, batches=0 if s >= STALL_FROM else 1) for s in range(16)]


def order_records(sampler=True, passes=2, shuffle=True):
    """`passes` passes of `ORDER_PASS` batches, each in the order of the first."""
    more = {"shuffle": shuffle, **({"sampler_epoch": 0} if sampler else {})} if shuffle is not None else {}
    return [drew(s, base.digest(s % ORDER_PASS), epoch=s // ORDER_PASS, **more) for s in range(passes * ORDER_PASS)]


def mask_microbatch(mb, tokens=32, pad=8, loss=12):
    return {"mb": mb, "input_tokens": tokens, "pad_tokens": pad, "non_pad_tokens": tokens - pad, "loss_tokens": loss,
            "convention": "labels_ignore_-100"}


def mask_records(counted=2, all_empty=False, world=1, rank=0):
    """Two microbatches a step with 12 targets each; at `EMPTY_STEP` microbatch 1 (or both) has none. With `counted`
    1, the targets of one microbatch of every step were not counted."""
    rows = []
    for s in range(8):
        empty = s == EMPTY_STEP
        mbs = [mask_microbatch(0, loss=0 if empty and all_empty else 12), mask_microbatch(1, loss=0 if empty else 12)]
        mbs = mbs[2 - counted:]
        rows.append(drew(s, rank=rank, batches=2, batches_counted=counted, world_size=world, label_convention="labels_ignore_-100",
                         input_tokens=32 * counted, pad_tokens=8 * counted, non_pad_tokens=24 * counted,
                         loss_tokens=sum(mb["loss_tokens"] for mb in mbs), zero_loss_batches=sum(
                             mb["loss_tokens"] == 0 for mb in mbs), microbatches=mbs))
    return rows


def duplicate_records(ranks=(0, 1)):
    """Each rank draws its own batches to step 5; from `DUPLICATE_FROM` on, ranks 0 and 1 draw one batch a step and
    ranks 2 and 3 another."""
    return [drew(s, base.digest(5000 * (rank // 2) + s if s >= DUPLICATE_FROM else 100 * rank + s), rank=rank)
            for rank in ranks for s in range(10)]


def duplicate_evidence(ranks=(0, 1), unknown=None):
    """The all-ranks document of `duplicate_records`, with the comparison as the judge beside a server writes it into
    the run's status."""
    rows = duplicate_records(ranks)
    found = detect_duplicate_batches(rows)
    status = {"schema_version": 1, "run_id": "guide", "summary": "active", "world_size": len(ranks) + len(unknown or ()),
              "missing_ranks": [], "ranks": [{"rank": r, "state": "active", "attempt": 1, "last_step": 9} for r in ranks],
              **({"duplicate_batches": {k: v for k, v in found.items() if k != "kind"}} if found else {})}
    return combine_rank_evidence({r: build_evidence([x for x in rows if x["rank"] == r]) for r in ranks},
                                 status=status, status_expected=True, unknown_ranks=unknown)


def comparison(checked=5, violations=0, reasons=()):
    return {"checked": checked, "violations": violations, "reasons": list(reasons)}


def packed_note(mb, **fields):
    return {"mb": mb, "train_mb": mb, "source": "lengths", "padding_side": "right", "position_policy": "reset",
            "alignment": "model", "position": comparison(), "first_token": comparison(2), "padding": comparison(3),
            **fields}


PACKED_FIELDS = {"packed_position_mismatch": "position", "packed_first_token_supervised": "first_token",
                 "packed_padding_supervised": "padding"}
PACKED_GAPS = {"packed_position_mismatch": "packed_positions_missing",
               "packed_first_token_supervised": "packed_targets_missing",
               "packed_padding_supervised": "packed_padding_unknown"}


def packed_records(kind, gap=False):
    """Two packed microbatches a step; at `PACKED_STEP` microbatch `PACKED_MB` breaks the rule of `kind` in two
    places. With `gap`, microbatch 0 of step 5 could not be compared for that rule."""
    field = PACKED_FIELDS[kind]
    rows = []
    for s in range(8):
        notes = [packed_note(0), packed_note(1)]
        if s == PACKED_STEP:
            notes[PACKED_MB][field] = comparison(notes[PACKED_MB][field]["checked"], 2)
        if gap and s == 5:
            notes[0][field] = comparison(0, 0, [PACKED_GAPS[kind]])
        record = drew(s, batches=2, train_batches=2, packed=notes)
        record["microbatches"] = 2
        rows.append(record)
    return rows


COUNTS = ("replies", "eligible", "supervised", "masked", "excluded", "empty_batch", "truncated", "missing", "pad_only",
          "unknown", "rows_without_reply")


def endings(masked=0, counted=2, **more):
    """A step's count of reply endings: four replies whose content was trained, `masked` of them ending on a
    terminator that is no loss target."""
    block = {"policy": "require", "boundary": "reply_mask", "mask_key": "assistant_masks", "shift": "model",
             "terminators": [2], "ignore_index": -100, "counted": counted, "unread": 0,
             **dict.fromkeys(COUNTS, 0), "replies": 4, "eligible": 4, "supervised": 4 - masked, "masked": masked}
    if masked:
        block.update(first_masked_mb=1, masked_mbs=[1])
    return {**block, **more}


def reply_records(unread=False):
    """Two microbatches a step; at `MASKED_STEP` and the step after it one reply of four ends on a masked terminator.
    With `unread`, one microbatch of step 6 gave no count."""
    rows = [drew(s, batches=2, reply_endings=endings(1 if s in (MASKED_STEP, MASKED_STEP + 1) else 0)) for s in range(8)]
    if unread:
        rows[6]["data"]["reply_endings"] = endings(counted=1, unread=1, unread_reason="the batch holds no assistant mask")
    return rows


def group(key=PASS_A, n=2, rows=8, end=False, examples=None):
    return {"pass": key, "n": n, "rows": rows, "examples": examples, "indices": rows, **({"end": True} if end else {})}


def planned(plan, *updates, attempt=1, completed=0, start=None, rank=0, world=1, known=None, launch=None):
    """One attempt's records under `plan`: an update is its groups, or `(groups, more fields of the record)`."""
    kept = plans.checked_plan(plan)
    start = completed if start is None else start
    made = []
    for at, update in enumerate(updates):
        groups, more = update if isinstance(update, tuple) else (update, {})
        more = dict(more)
        units = {"plan": more.pop("digest", plans.digest(kept)), "groups": groups,
                 **({"launch": launch} if launch else {})}
        record = base.row(more.pop("step", start + at), attempt=attempt, rank=rank, batch=False, grad_norm=1.0,
                          step_skipped=False, batch_units=units)
        if groups and more.pop("stated", True):
            record["microbatches"] = sum(g["n"] for g in groups)
        if at == 0:
            record["batch_plan"] = {"v": 1, "digest": plans.digest(kept), "plan": kept, "world_size": world,
                                    "completed": completed, **({} if known is None else {"completed_known": known})}
        made.append({**record, **more})
    return made


FLUSH = {"microbatches": 2, "tail": "flush"}


def grouping_records(unknown=False):
    """Two microbatches planned for an update, the short last group stepped on: the update at `SHORT_STEP` holds one
    and its pass goes on. With `unknown`, the loop said of step 3 that it cannot tell its microbatches."""
    updates = [[group()], [group(n=1, rows=4)], [group()], [group()], [group()]]
    if unknown:
        updates[3] = ([group()], {"stated": False, "microbatches_noted": 2})
    return planned(FLUSH, *updates)


def units_records(unknown=False):
    """`ROWS_PLANNED` rows planned for an update; the update at `ROWS_STEP` holds `ROWS_SEEN`. With `unknown`, nothing
    states the rows of the update at step 3."""
    updates = [[group(n=1)], [group(n=1)], [group(n=1, rows=ROWS_SEEN)], [group(n=1)], [group(n=1)]]
    if unknown:
        updates[3] = [{**group(n=1), "rows": None}]
    rows = planned({"rows": ROWS_PLANNED}, *updates)
    for record in rows:
        record["data"] = {"batches": 1, "train_batches": 1, "coverage_complete": True, "input_tokens": 4096,
                          "pad_tokens": 96, "loss_tokens": 1024}
    return rows


def total_records(completed=0, known=None, steps=5, start=None, outcomes=(), attempt=1, plan=UPDATES_PLANNED):
    """`plan` updates planned and `steps` recorded after `completed` earlier ones. `outcomes` gives the records, in
    order, that say they were skipped."""
    rows = planned({"updates": plan}, *([[group(n=1)]] * steps), completed=completed, known=known, start=start,
                   attempt=attempt)
    for record, skipped in zip(rows, outcomes):
        record["step_skipped"] = skipped
    return rows


def closed_evidence(records, outcome="closed"):
    """One rank's evidence of a records file whose end marker says the run was closed after its last record."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "guide.rank0.jsonl"
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        end_marker_path(path).write_text(json.dumps({
            "marker": END_MARKER, "records_bytes": path.stat().st_size, "state": "closed", "outcome": outcome,
            "attempt": records[-1]["attempt"], "last_step": records[-1]["step"]}), encoding="utf-8")
        return build_evidence(path)


def job_records(rows_each=12, plan_of_rank_1=None):
    """Two ranks of one launch under a plan of 16 rows an update for the whole job; each rank's update holds
    `rows_each` rows of samples of its own. With `plan_of_rank_1`, rank 1 declares that plan."""
    made = []
    for rank in (0, 1):
        plan = plan_of_rank_1 if rank and plan_of_rank_1 else {"rows": 16, "scope": "job"}
        rows = planned(plan, *([[group(n=1, rows=rows_each)]] * 4), rank=rank, world=2, launch="L1")
        for record in rows:
            record["data"] = {"batches": 1, "train_batches": 1, "batch_hash": base.digest(100 * rank + record["step"])}
        made += rows
    return made


def two_launch_records():
    """`job_records` whose ranks declare different plans, in a launch L1 and again, as attempt 2, in a launch L2."""
    first = job_records(8, plan_of_rank_1={"rows": 4, "scope": "job"})
    second = copy.deepcopy(first)
    for record in second:
        record.update(attempt=2, step=record["step"] + 4)
        record["batch_units"]["launch"] = "L2"
    return first + second


def job_evidence(records, ranks=(0, 1), unknown=None):
    return combine_rank_evidence({r: build_evidence([x for x in records if x["rank"] == r]) for r in ranks},
                                 replica_records=[x for x in records if x["rank"] in ranks], unknown_ranks=unknown)


DROP = {"microbatches": 2, "tail": "drop"}


def dropped_group_records():
    """Two microbatches planned for an update, a short last group dropped: the record of step 1 holds a whole group of
    pass A that was not stepped on, then the group of pass B that was."""
    return planned(DROP, [group()], [group(end=True), group(PASS_B)], [group(PASS_B)])


def restored_records(other_plan=False):
    """A session restored with five updates completed under a plan of `UPDATES_PLANNED`. With `other_plan`, the
    record of step 7 names a plan the records do not hold."""
    updates = [[group(n=1)], [group(n=1)], [group(n=1)]]
    if other_plan:
        updates[2] = ([group(n=1)], {"digest": "00000000"})
    return planned({"updates": UPDATES_PLANNED}, *updates, completed=5, known=True)


def lr_at(step):
    return [1e-3 * (1 - step / 100)]


def resumed(first, second, *, at=RESUME_AT, third=None):
    """Attempt 1 runs steps 0 to `RESUME_LAST`, attempt 2 resumes at `at` and runs to `RESUME_LAST`; with `third`, an
    attempt 3 resumes at `at` once more. Each of `first`, `second` and `third` gives a step's fields."""
    rows = []
    for attempt, fields, start in ((1, first, 0), (2, second, at), (3, third, at)):
        if fields is not None:
            rows += [base.row(s, attempt=attempt, batch=False, grad_norm=1.0, **{"lr": [1e-3], **fields(s)})
                     for s in range(start, RESUME_LAST + 1)]
    return rows


def lr_records(unrecorded=False):
    """The rate falls a hundredth of its first value a step; attempt 2 resumes at `RESUME_AT` with the first rate.
    With `unrecorded`, an attempt 3 resumes there and records no rate."""
    return resumed(lambda s: {"lr": lr_at(s)}, lambda s: {"lr": lr_at(s - RESUME_AT)},
                   third=(lambda s: {"lr": None}) if unrecorded else None)


def hashed(step):
    return {"data": {"batches": 1, "batch_hash": base.digest(step)}}


def data_records(unhashed=False):
    """Attempt 2 resumes at `RESUME_AT` and draws the batches of steps 2 on again. With `unhashed`, an attempt 3
    resumes there and records no batch hash at its first step."""
    return resumed(hashed, lambda s: hashed(s - 3),
                   third=(lambda s: {"data": {"batches": 1}} if s == RESUME_AT else hashed(s)) if unhashed else None)


def manifest(*components, **more):
    held = {"model": {"entries": 4}, "optimizer": {"entries": 8, "step": float(RESUME_AT)}, "rng": {}, "data": {}}
    return {"components": {name: held[name] for name in components}, **more}


def load_records(unread=False):
    """Attempt 2 resumes at `RESUME_AT` from a checkpoint that holds the model alone. With `unread`, an attempt 3
    resumes there from a folder whose contents were not read."""
    def loaded(found):
        return lambda s: {"checkpoint": {"load": found}} if s == RESUME_AT else {}
    return resumed(lambda s: {}, loaded(manifest("model")),
                   third=loaded(manifest(contents={"state": "unavailable", "why": "remote"})) if unread else None)


LOAD_AT, PLACED = 7, 3


def inside_records(load, **fields):
    """One attempt of ten steps whose record of step `LOAD_AT` carries a checkpoint load; each of `fields` gives a
    step's value of that field."""
    return [base.row(s, batch=False, grad_norm=1.0, **{
        "lr": [1e-3], **({"checkpoint": {"load": load}} if s == LOAD_AT else {}),
        **{name: value(s) for name, value in fields.items()}}) for s in range(RESUME_LAST + 1)]


def placed_load(*components, **more):
    """The manifest of a checkpoint that says it was written after `PLACED` steps."""
    return {**manifest(*components), "layout": {"steps_completed": PLACED}, **more}


MISSING_TENSOR = {"state": "compared", "missing": {"count": 1, "names": ["2.weight"]}}
INSIDE = {
    # The schedule starts again at the load, where the history has the rate of step `PLACED`.
    "resume_lr_change": lambda: inside_records(
        {"components": {**manifest("model", "optimizer", "rng", "data")["components"], "scheduler": {}},
         "layout": {"steps_completed": PLACED}}, lr=lambda s: lr_at(s if s < LOAD_AT else s - LOAD_AT)),
    # The loader starts again at the load: the record of the load draws the batch of step 0.
    "resume_data_mismatch": lambda: inside_records(
        placed_load("model", "optimizer", "rng", "data"),
        data=lambda s: {"batches": 1, "batch_hash": base.digest(s if s < LOAD_AT else s - LOAD_AT)}),
    # The load leaves one tensor of the model out.
    "resume_incomplete": lambda: inside_records(
        placed_load("model", "optimizer", "rng", "data", tensors=MISSING_TENSOR)),
}


def after_last_step_records():
    """A load recorded after the last step taken (it names the step it followed), which leaves one tensor out."""
    return inside_records({**manifest("model", "optimizer", "rng", "data"), "after_step": LOAD_AT - 1,
                           "tensors": MISSING_TENSOR})


def early_save(step):
    """A save taken before the first step, as a session writes it: `after_step` is there and null."""
    save = {**manifest("model", "optimizer", "rng"), "after_step": None}
    return {"checkpoint": {"save": save}} if step == 0 else {}


def late_save_records():
    """A save that followed step `SAVED_AFTER` is written on the record of step `SAVE_LOGGED_AT`; attempt 2 resumes
    at step 8 with no load recorded, so the newest save before it is what the resume is compared with."""
    def first(step):
        save = {**manifest("model", "optimizer", "rng"), "after_step": SAVED_AFTER}
        return {"checkpoint": {"save": save}} if step == SAVE_LOGGED_AT else {}
    return resumed(first, lambda s: {}, at=8)


def config(saved, current, *components, state="read", after_step=RESUME_AT - 1, **more):
    """A load with its saved and current configuration. With `after_step` None the checkpoint names no step, as the
    reader of a sidecar gives a save taken before the first step: it leaves a null out."""
    entry = {"v": 1, "state": state, **({"saved": saved, "current": current} if state == "read" else {}),
             "checkpoint": {"id": "ckpt-5", **({} if after_step is None else {"after_step": after_step}),
                            "attempt": 1, "rank": 0}, **more}
    return {"checkpoint": {"load": {**manifest(*components), "resume_config": entry}}}


SAVED = {"learning_rate": 1e-3, "weight_decay": 0.01, "global_batch_size": 64}
CURRENT = {"learning_rate": 5e-4, "weight_decay": 0.01, "global_batch_size": 64}


def config_records(no_sidecar=False, weights_only=False):
    """Attempt 2 resumes at `RESUME_AT` from a checkpoint saved with a learning rate of 0.001 and runs with 0.0005.
    With `weights_only`, the checkpoint holds the model alone. With `no_sidecar`, an attempt 3 resumes there from a
    checkpoint with no saved configuration beside it."""
    held = ("model",) if weights_only else ("model", "optimizer", "rng", "data")
    def loaded(entry):
        return lambda s: entry if s == RESUME_AT else {}
    return resumed(lambda s: {}, loaded(config(SAVED, CURRENT, *held)),
                   third=loaded(config(None, None, *held, state="unavailable", why="no_sidecar")) if no_sidecar else None)


COMPLETE = {
    "data_stalled": lambda: build_evidence(same_batch_records()),
    "epoch_order_repeated": lambda: build_evidence(order_records()),
    "loss_mask_empty": lambda: build_evidence(mask_records()),
    "duplicate_batches": duplicate_evidence,
    **{kind: (lambda kind=kind: build_evidence(packed_records(kind))) for kind in PACKED_FIELDS},
    "reply_terminator_masked": lambda: build_evidence(reply_records()),
    "batch_plan_mismatch grouping": lambda: build_evidence(grouping_records()),
    "batch_plan_mismatch units": lambda: build_evidence(units_records()),
    "batch_plan_mismatch total_updates": lambda: build_evidence(total_records()),
    "batch_plan_mismatch plan_inconsistent": lambda: build_evidence(restored_records()),
    "resume_lr_change": lambda: build_evidence(lr_records()),
    "resume_data_mismatch": lambda: build_evidence(data_records()),
    "resume_incomplete": lambda: build_evidence(load_records()),
    "resume_config_mismatch": lambda: build_evidence(config_records()),
}
INCOMPLETE = {
    "data_stalled": lambda: build_evidence(no_batch_records()),
    "epoch_order_repeated": lambda: build_evidence(order_records(sampler=False)),
    "loss_mask_empty": lambda: build_evidence(mask_records(counted=1)),
    "duplicate_batches": lambda: duplicate_evidence(unknown={2: "no records were found for this rank"}),
    **{kind: (lambda kind=kind: build_evidence(packed_records(kind, gap=True))) for kind in PACKED_FIELDS},
    "reply_terminator_masked": lambda: build_evidence(reply_records(unread=True)),
    "batch_plan_mismatch grouping": lambda: build_evidence(grouping_records(unknown=True)),
    "batch_plan_mismatch units": lambda: build_evidence(units_records(unknown=True)),
    "batch_plan_mismatch total_updates": lambda: build_evidence(total_records(completed=0, known=False, start=10)),
    "batch_plan_mismatch plan_inconsistent": lambda: build_evidence(restored_records(other_plan=True)),
    "resume_lr_change": lambda: build_evidence(lr_records(unrecorded=True)),
    "resume_data_mismatch": lambda: build_evidence(data_records(unhashed=True)),
    "resume_incomplete": lambda: build_evidence(load_records(unread=True)),
    "resume_config_mismatch": lambda: build_evidence(config_records(no_sidecar=True)),
}
VARIANTS = {
    "loss_mask_empty of a whole update on one rank": lambda: build_evidence(mask_records(all_empty=True)),
    "loss_mask_empty of one rank's step": lambda: build_evidence(mask_records(all_empty=True, world=2)),
    "loss_mask_empty of an update on every rank": lambda: combine_rank_evidence(
        {rank: build_evidence(mask_records(all_empty=True, world=2, rank=rank)) for rank in (0, 1)}),
    "batch plan shortfall at a clean end": lambda: closed_evidence(total_records(steps=2)),
    "batch plan count that the step numbers contradict": lambda: build_evidence(
        total_records(completed=20, known=True, start=2)),
    "batch plan units across ranks": lambda: job_evidence(job_records()),
    "batch plan declared differently by two ranks": lambda: job_evidence(
        job_records(8, plan_of_rank_1={"rows": 4, "scope": "job"})),
    "resume_lr_change of two attempts at one step": lambda: build_evidence(resumed(
        lambda s: {"lr": lr_at(s)}, lambda s: {"lr": lr_at(s - RESUME_AT)}, third=lambda s: {"lr": [5e-4]})),
    "resume_incomplete judged from a late save": lambda: build_evidence(late_save_records()),
    **{kind + " of a load inside an attempt": (lambda make=make: build_evidence(make())) for kind, make in INSIDE.items()},
    "resume_incomplete of a load after the last step": lambda: build_evidence(after_last_step_records()),
    "batch plan group that passed without an update": lambda: build_evidence(dropped_group_records()),
    "batch plan count given to a session whose steps start again": lambda: build_evidence(
        total_records(completed=2, known=True, start=0)),
    # A first attempt of six steps passes the plan; a second goes on at step 6, saying nothing or giving its count.
    "batch plan passed in a first attempt that a second goes on from": lambda: build_evidence(
        total_records(steps=6) + total_records(steps=3, start=6, attempt=2)),
    "batch plan passed in a first attempt whose count a second gives": lambda: build_evidence(
        total_records(steps=6) + total_records(steps=3, completed=6, known=True, start=6, attempt=2)),
    "batch plan passed in records that begin at step 10": lambda: build_evidence(total_records(start=10)),
    "batch plan passed after step numbers without a record": lambda: build_evidence(
        [record for record in total_records(steps=9) if record["step"] not in (2, 3, 4)]),
    # Ten updates done before the session, which says so and goes on from step 10 under a plan of eleven.
    "batch plan passed in a resumed session whose count was taken": lambda: build_evidence(
        total_records(completed=10, known=True, start=10, plan=11)),
    "batch plan count not taken, then an attempt that gives none": lambda: build_evidence(
        total_records(completed=2, known=True, start=0) + total_records(steps=2, start=5, attempt=2)),
    "batch plan count not taken, then an attempt whose count is taken": lambda: build_evidence(
        total_records(completed=2, known=True, start=0)
        + total_records(steps=2, completed=5, known=True, start=5, attempt=2)),
    "batch plan count not taken, then an attempt whose larger count is taken": lambda: build_evidence(
        total_records(completed=2, known=True, start=0)
        + total_records(steps=3, completed=7, known=True, start=7, attempt=2)),
    "duplicate_batches in two groups of ranks": lambda: duplicate_evidence(ranks=(0, 1, 2, 3)),
    "batch plan declared differently in two launches": lambda: job_evidence(two_launch_records()),
    "resume_data_mismatch of a third attempt at one step": lambda: build_evidence(resumed(
        hashed, hashed, third=lambda s: hashed(s - RESUME_AT))),
    "resume_incomplete judged from a save before the first step": lambda: build_evidence(
        resumed(early_save, lambda s: {}, at=8)),
    "resume_config_mismatch of a checkpoint that names no step": lambda: build_evidence(resumed(
        lambda s: {}, lambda s: config(SAVED, CURRENT, "model", "optimizer", "rng", "data", after_step=None)
        if s == RESUME_AT else {})),
}
