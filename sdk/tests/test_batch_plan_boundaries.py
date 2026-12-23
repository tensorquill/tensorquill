"""A batch plan in plain CPU loops that can say less than `Session.data` takes, or that number their steps their own way:
the rows of a loop that knows its count of microbatches and notes no data (`Session.record_batch_rows`), and the updates
done before a session whose first step has another number (`init(completed_updates=...)`). Each loop keeps its own trace,
and the evidence must agree with that trace, not with the plan."""
import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import tensorquill as tq
from tensorquill.evidence import incident_summary
from test_batch_plan import KIND, codes, found, states
from test_batch_plan_ranks import everywhere, note, rank_rows, view

CATEGORIES = ("grouping", "units", "total_updates", "plan_inconsistent")
PAIRS = {"microbatches": 2, "tail": "flush", "rows": 8}
SINGLE = {"microbatches": 1, "rows": 4}
EMPTY = {("grouping", 1): (2, 0), ("units", 1): (8, 0)}
NO_COUNT = {("grouping", "batch_count_unknown"), ("units", "batch_count_unknown")}
NO_ROWS = {("units", "batch_units_unknown")}
DISAGREE = {("grouping", "batch_counts_disagree"), ("units", "batch_counts_disagree")}

ENDS = pytest.mark.parametrize("auto", [False, True], ids=["step", "optimizer"])


class Tokens(Dataset):
    """Rows of two token ids."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return {"input_ids": torch.tensor([index % 7, 1])}


class Unread(dict):
    """A batch that must not be looked into."""

    def __getitem__(self, key):
        pytest.fail("a batch was read that nothing asked for")


class Loop:
    """A plain loop that accumulates gradients. `trained` is its own trace: the rows of each update's microbatches."""

    def __init__(self, path, plan, *, auto=False, scaler=None, run_id="edges", **options):
        self.path, self.auto, self.scaler, self.trained, self.held = path, auto, scaler, [], []
        self.model = torch.nn.Linear(2, 1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.session = tq.init(self.model, sink=path and tq.JsonlSink(path), run_id=run_id, batch_plan=plan,
                               auto_step=auto, scaler=scaler, every=2, quiet=True, heartbeat_seconds=None,
                               stack_seconds=None, **options)

    def backward(self, batch, scale=1.0):
        """Train on one microbatch, a batch or a number of rows, and give the batch."""
        if isinstance(batch, int):
            batch = {"input_ids": torch.ones(batch, 2, dtype=torch.long)}
        loss = self.model(batch["input_ids"].float() * scale).pow(2).mean()
        (self.scaler.scale(loss) if self.scaler else loss).backward()
        self.held.append(len(batch["input_ids"]))
        return batch

    def update(self, count=None, step=None):
        """End the update and say that it held `count` microbatches, or say nothing of that (None)."""
        if self.auto and count is not None:
            self.session.record_microbatches(count)
        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        if not self.auto:
            self.session.step(step=step, microbatches=count)
        self.trained.append(self.held)
        self.clear()

    def clear(self):
        self.optimizer.zero_grad()
        self.held = []

    def close(self):
        self.session.close()
        return tq.build_evidence(self.path)


def unlaunched(held):
    """What two sessions can have the same: each has a launch of its own."""
    return {key: value for key, value in (held or {}).items() if key != "launch"}


def recorded(path):
    return [{**{key: record.get(key) for key in ("step", "data", "microbatches", "microbatches_noted")},
             "batch_units": unlaunched(record.get("batch_units"))} for record in tq.load_records(path)]


def groups(path):
    return [[(g["n"], g["rows"]) for g in record["batch_units"]["groups"]] for record in tq.load_records(path)]


# --- rows without a data note ----------------------------------------------------------------------


@ENDS
@pytest.mark.parametrize("given", ["batch", "rows"])
def test_rows_stated_beside_an_independent_count_are_compared(tmp_path, given, auto):
    def run(name, last):
        loop = Loop(tmp_path / f"{name}.jsonl", {**PAIRS, "updates": 3}, auto=auto)
        for sizes in ((4, 4), (3, 5), (4, last)):
            for rows in sizes:
                ids = loop.backward(rows)["input_ids"]
                # A meta tensor has a shape and no values: rows come of the shape alone.
                loop.session.record_batch_rows(**({"batch": {"input_ids": ids.to("meta")}} if given == "batch"
                                                  else {"rows": rows}))
            loop.update(2)
        return loop, loop.close()

    loop, clean = run("clean", 4)
    records = tq.load_records(loop.path)
    assert groups(loop.path) == [[(len(update), sum(update))] for update in loop.trained]
    assert [r["microbatches"] for r in records] == [2, 2, 2]
    assert not any({"data", "microbatches_noted"} & r.keys() for r in records), "no data note and no count of its own"
    assert found(clean) == {} and codes(clean) == set() and set(states(clean).values()) == {"matched"}
    assert clean["kind_checks"][KIND]["value"] == "checked"
    observed = clean["batch_plan"]["observed"]
    assert [observed[unit] for unit in ("microbatches", "rows", "examples", "indices")] == [6, 24, None, None]
    _, excess = run("excess", 6)
    assert found(excess) == {("units", 2): (8, 10)} and codes(excess) == set()


def test_rows_stated_inside_an_optimizer_s_closure_belong_to_the_update_it_makes(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", PAIRS, auto=True)

    def last():
        loop.session.record_batch_rows(batch=loop.backward(4))
        loop.session.record_microbatches(2)

    for _ in range(2):
        loop.session.record_batch_rows(batch=loop.backward(4))
        loop.optimizer.step(last)
        loop.clear()
    evidence = loop.close()
    assert groups(loop.path) == [[(2, 8)], [(2, 8)]]
    assert states(evidence)["grouping"] == states(evidence)["units"] == "matched"


@pytest.mark.parametrize("twice", [False, True], ids=["its only note", "a second note"])
def test_a_data_note_states_rows_only_where_no_one_else_notes_the_microbatch(tmp_path, twice):
    """What a loop that owns its data does with `data()` alone. Beside a note that is already there it counts the
    microbatch again, so whoever cannot know of the other note needs `record_batch_rows`."""
    loop = Loop(tmp_path / "r.jsonl", PAIRS)
    for _ in range(2):
        for _ in range(2):
            batch = loop.backward(4)
            if twice:
                loop.session.data([0, 1, 2, 3], batch=batch)
            loop.session.data(batch_units={"rows": 4})
        loop.update(2)
    evidence = loop.close()
    assert [r["data"]["batches"] for r in tq.load_records(loop.path)] == [4 if twice else 2] * 2
    assert found(evidence) == {} and codes(evidence) == (DISAGREE if twice else set())
    assert states(evidence)["units"] == ("unavailable" if twice else "matched")


@ENDS
@pytest.mark.parametrize("notes, wanted", [
    ("watch_loader", set()), ("units", set()), ("indices", NO_ROWS), ("half", DISAGREE),
], ids=["watch_loader", "units", "indices", "half"])
def test_batch_rows_never_duplicate_explicit_training_data(tmp_path, notes, wanted, auto):
    """Rows are also stated for a loop that notes its own batches. What the loop noted stands as it is, also where it
    noted no rows (`indices`) or one microbatch of two (`half`)."""
    def run(name, stated):
        loop = Loop(tmp_path / f"{name}.jsonl", PAIRS, auto=auto)
        loader = DataLoader(Tokens(16), batch_size=4)
        for number, batch in enumerate(loop.session.watch_loader(loader) if notes == "watch_loader" else loader):
            loop.backward(batch)
            if notes == "units":
                loop.session.data([number], batch=batch, batch_units={"rows": 4, "examples": 4})
            elif notes == "indices":
                loop.session.data([number])
            elif notes == "half" and number % 2:
                loop.session.data([number], batch=batch)
            if stated:
                loop.session.record_batch_rows(rows=99)
            if len(loop.held) == 2:
                loop.update(2)
        return loop.close()

    alone, beside = run("alone", False), run("beside", True)
    assert recorded(tmp_path / "beside.jsonl") == recorded(tmp_path / "alone.jsonl")
    assert unlaunched(beside["batch_plan"]) == unlaunched(alone["batch_plan"])
    assert found(beside) == found(alone) == {} and codes(beside) == codes(alone) == wanted


@ENDS
@pytest.mark.parametrize("calls, count, wanted", [(2, None, NO_COUNT), (1, 2, NO_ROWS), (3, 2, NO_ROWS)],
                         ids=["no count", "one too few", "one too many"])
def test_rows_are_kept_only_beside_a_count_they_agree_with(tmp_path, calls, count, wanted, auto):
    """One too many is what a microbatch leaves whose gradients were dropped before the update. The update after it holds
    its own rows alone."""
    loop = Loop(tmp_path / "r.jsonl", PAIRS, auto=auto)
    for stated, said in ((calls, count), (2, 2)):
        for _ in range(2):
            loop.backward(4)
        for _ in range(stated):
            loop.session.record_batch_rows(rows=4)
        loop.update(said)
    evidence = loop.close()
    first, second = recorded(loop.path)
    assert first["batch_units"]["groups"] == [] and groups(loop.path)[1] == [(2, 8)]
    assert (first["microbatches"], first["microbatches_noted"]) == (count, None), "a call is no count of its own"
    assert first["data"] is second["data"] is None
    assert found(evidence) == {} and codes(evidence) == wanted


@ENDS
@pytest.mark.parametrize("noted, count, faults, gaps", [
    (False, None, {}, NO_COUNT), (False, 0, EMPTY, set()), (True, None, EMPTY, set()),
], ids=["not counted", "stated empty", "data notes"])
def test_an_update_nobody_counted_is_not_an_empty_one(tmp_path, noted, count, faults, gaps, auto):
    """Rows stated for one update do not say that the next one, for which nothing is stated, held none. A loop's data
    notes do: it would have noted a microbatch there too."""
    loop = Loop(tmp_path / "r.jsonl", {**PAIRS, "updates": 3}, auto=auto)

    def train():
        for _ in range(2):
            loop.backward(4)
            if noted:
                loop.session.data(batch_units={"rows": 4})
            else:
                loop.session.record_batch_rows(rows=4)
        loop.update(2)

    train()
    loop.update(count)
    train()
    evidence = loop.close()
    assert groups(loop.path) == [[(2, 8)], [], [(2, 8)]]
    assert found(evidence) == faults and codes(evidence) == gaps
    assert evidence["batch_plan"]["observed"]["rows"] == (None if gaps else 16), "not known is not 0"
    assert states(evidence)["total_updates"] == "matched", "the update was tried, whatever it held"


@pytest.mark.parametrize("noted", [False, True], ids=["rows alone", "data notes"])
def test_a_job_never_reads_an_update_nobody_counted_as_no_rows(noted):
    """The same across two ranks, by every path that reads their records: the second update of each states nothing."""
    rows = [row for rank in range(2) for row in rank_rows(rank, [note(8, key=None)], [], read=False,
                                                          plan={"rows": 16, "scope": "job"})]
    for row in rows:
        if not row["batch_units"]["groups"]:
            del row["microbatches"]
        elif noted:
            row["data"] = {"batches": 1, "train_batches": 1}
    result = everywhere(rows, (0, 1))
    assert [(i["step"], i["planned"], i["observed"]) for i in result["incidents"]] == ([(1, 16, 0)] if noted else [])
    assert result["categories"]["units"]["state"] == ("mismatch" if noted else "unavailable")


# What a loop says of one update: its microbatch's rows, in a data note or alone, and the count it gives.
SAID = {"data": ("data", 1), "rows": ("rows", 1), "uncounted": ("rows", None), "silent": (None, None), "zero": (None, 0)}
MIXED = pytest.mark.parametrize("updates, empty", [
    (("data", "rows", "uncounted"), False), (("data", "uncounted"), False),
    (("data", "silent"), True), (("data", "rows", "zero"), True), (("data", "zero"), True),
], ids=["uncounted after rows", "uncounted after data", "data notes alone", "zero after rows", "zero after data"])


def mixed(path, plan, updates, auto=False):
    """A loop that notes its data for one update and states only the rows of another."""
    loop = Loop(path, plan, auto=auto)
    for update in updates:
        how, count = SAID[update]
        if how is not None:
            loop.backward(4)
        if how == "data":
            loop.session.data(batch_units={"rows": 4})
        elif how == "rows":
            loop.session.record_batch_rows(rows=4)
        loop.update(count)
    return loop


@ENDS
@MIXED
def test_rows_without_a_count_are_not_an_empty_update_after_a_data_note(tmp_path, updates, empty, auto):
    """A loop that notes its data says by its silence that an update held none. Rows stated for the update are no
    silence: it trained, and on how many microbatches is not known. Silence alone and a count of 0 still say empty."""
    loop = mixed(tmp_path / "r.jsonl", SINGLE, updates, auto)
    evidence, last = loop.close(), len(updates) - 1
    assert loop.trained == [[4]] * last + [[] if empty else [4]]
    assert found(evidence) == ({("grouping", last): (1, 0), ("units", last): (4, 0)} if empty else {})
    gaps = [(g["category"], g["step"], g["records"]) for g in evidence.get("not_checked", ()) if KIND in g.get("kinds", ())]
    assert sorted(gaps) == ([] if empty else [("grouping", last, 1), ("units", last, 1)])
    for category in ("grouping", "units"):
        held = evidence["batch_plan"]["categories"][category]
        assert held["state"] == ("mismatch" if empty else "unavailable")
        assert held["compared"] == last + empty, "the updates before it are compared all the same"
    observed = evidence["batch_plan"]["observed"]
    assert (observed["microbatches"], observed["rows"]) == ((last, 4 * last) if empty else (None, None)), "not known is not 0"


@MIXED
def test_a_job_never_reads_rows_without_a_count_as_no_rows(tmp_path, updates, empty):
    """The same loops, with the records they wrote given to two ranks of one launch. Without sample indices no trained
    update can be added up, so the last one must join those that are not known, and be no fault."""
    loop = mixed(tmp_path / "r.jsonl", {**SINGLE, "rows": 8, "scope": "job"}, updates)
    loop.close()
    records, last = tq.load_records(loop.path), len(updates) - 1
    rows = [{**record, "rank": rank, "attempt": 10 + rank, "batch_units": {**record["batch_units"], "launch": "one"},
             **({"batch_plan": {**record["batch_plan"], "world_size": 2}} if "batch_plan" in record else {})}
            for rank in range(2) for record in records]
    result = everywhere(rows, (0, 1))
    assert [(i["step"], i["planned"], i["observed"]) for i in result["incidents"]] == ([(last, 8, 0)] if empty else [])
    assert result["categories"]["units"]["state"] == ("mismatch" if empty else "unavailable")
    [gap], [launch] = result["not_checked"], result["launches"]
    assert (gap["category"], gap["records"]) == ("units", len(updates) - empty)
    assert launch["sums"]["microbatches"] == (2 * last if empty else None), "not known is not 0"


def test_a_short_update_is_not_excused_by_its_rows(tmp_path):
    """Nothing here says that the pass over the data ended."""
    loop = Loop(tmp_path / "r.jsonl", PAIRS)
    for sizes in ((4, 4), (4,)):
        for rows in sizes:
            loop.backward(rows)
            loop.session.record_batch_rows(rows=rows)
        loop.update(len(sizes))
    evidence = loop.close()
    assert groups(loop.path) == [[(2, 8)], [(1, 4)]] and found(evidence) == {}
    assert codes(evidence) == {("grouping", "batch_pass_unknown"), ("units", "batch_pass_unknown")}


@ENDS
def test_rows_stated_outside_training_join_no_update(tmp_path, auto):
    loop = Loop(tmp_path / "r.jsonl", PAIRS, auto=auto)
    with loop.session.not_a_step():
        loop.session.record_batch_rows(rows=99)
        with loop.session.phase("train"):
            loop.session.record_batch_rows(rows=99)
    for _ in range(2):
        loop.backward(4)
        loop.session.record_batch_rows(rows=4)
        with loop.session.phase("eval"):
            loop.session.record_batch_rows(rows=99)
            loop.session.data([7], batch_units={"rows": 99})
        with loop.session.not_a_step():
            loop.session.record_batch_rows(rows=99)
            loop.session.data([8], batch_units={"rows": 99})
    loop.update(2)
    evidence = loop.close()
    [record] = tq.load_records(loop.path)
    assert record["data"]["train_batches"] == 0, "an evaluation's note is no training note"
    assert groups(loop.path) == [[(2, 8)]] and found(evidence) == {} and codes(evidence) == set()


@ENDS
@pytest.mark.parametrize("cut_in", ["_cadence_probe", "_commit_scalars"], ids=["before", "after"])
def test_rows_of_an_update_cut_short_are_not_the_next_one_s(tmp_path, monkeypatch, cut_in, auto):
    """Cut before the plan's part of the record is made, or after it."""
    loop = Loop(tmp_path / "r.jsonl", PAIRS, auto=auto)
    whole = getattr(loop.session, cut_in)

    def cut(*_, **__):
        monkeypatch.setattr(loop.session, cut_in, whole)
        raise KeyboardInterrupt

    def train(*sizes):
        for rows in sizes:
            loop.backward(rows)
            loop.session.record_batch_rows(rows=rows)
        loop.update(2)

    monkeypatch.setattr(loop.session, cut_in, cut)
    with pytest.raises(KeyboardInterrupt):
        train(4, 4)
    loop.clear()
    train(3, 4)
    loop.session.record_batch_rows(rows=4)  # of an update that never ends
    loop.close()
    assert [r["step"] for r in tq.load_records(loop.path)] == [0] and groups(loop.path) == [[(2, 7)]]
    assert loop.session.record_batch_rows(rows=4) is None, "a closed session takes no more"


UNREADABLE = {
    "negative": {"rows": -1}, "bool": {"rows": True}, "float": {"rows": 4.0}, "text": {"rows": "4"},
    "tensor": {"rows": torch.tensor(4)}, "flat ids": {"batch": {"input_ids": torch.ones(8)}},
    "no ids": {"batch": torch.ones(4, 2)}, "no batch": {"batch": None},
    "refused beside a batch": {"rows": -1, "batch": {"input_ids": torch.ones(4, 2)}},
}


@pytest.mark.parametrize("name", UNREADABLE)
def test_rows_that_cannot_be_read_leave_the_update_s_rows_unknown(tmp_path, name):
    """Never a part of them, and never an exception in training. A number that is refused is said once, and a batch given
    with it is not read in its place, as `data()` does."""
    given = UNREADABLE[name]
    loop = Loop(tmp_path / "r.jsonl", PAIRS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            for one in ({"rows": 4}, given):
                loop.backward(4)
                loop.session.record_batch_rows(**one)
            loop.update(2)
    said = [w for w in caught if issubclass(w.category, RuntimeWarning) and "rows" in str(w.message)]
    assert len(said) == (1 if "rows" in given else 0)
    evidence = loop.close()
    assert found(evidence) == {} and codes(evidence) == NO_ROWS and states(evidence)["grouping"] == "matched"
    assert evidence["batch_plan"]["observed"]["rows"] is None


@pytest.mark.parametrize("plan", [None, {"microbatches": 2, "tail": "flush"}, {"examples": 8}],
                         ids=["no plan", "counts", "examples"])
def test_rows_are_read_only_for_a_plan_that_asks_for_them(tmp_path, plan):
    def run(name, stated):
        loop = Loop(tmp_path / f"{name}.jsonl", plan)
        for _ in range(4):
            loop.backward(4)
            if stated:
                loop.session.record_batch_rows(batch=Unread(input_ids=None))
            if len(loop.held) == 2:
                loop.update(2)
        loop.close()
        return recorded(loop.path)

    assert run("stated", True) == run("bare", False)


# --- updates done before the session, beside the first step's number ------------------------------


def trained(path, plan, labels, completed, how, **options):
    """Train an update of one microbatch of 4 rows for each label. The `reference` needs no new option: it starts the
    session at the loop's count and numbers its steps by hand. The others give the session both numbers, and number a
    step by hand only where the labels jump."""
    given = {"start_step": completed} if how == "reference" else {
        "start_step": labels[0], "completed_updates": completed}
    loop = Loop(path, plan, auto=how == "optimizer", **given, **options)
    for label in labels:
        loop.backward(4)
        loop.session.data(batch_units={"rows": 4})
        loop.update(step=None if label == loop.session.next_step else label)
    return loop


@pytest.mark.parametrize("how", ["reference", "step", "optimizer"])
@pytest.mark.parametrize("first, completed, count, total, faults", [
    (0, 0, 2, 2, {}), (1, 0, 1, 1, {}), (4, 3, 2, 5, {}),
    (3, 2, 2, 3, {("total_updates", 4): (3, 4)}), (3, 2, 2, 5, {("total_updates", 4): (5, 4)}),
    (3, 2, 1, 1, {("plan_inconsistent", 3): (1, 2), ("total_updates", 3): (1, 3)}),
], ids=["from 0", "one of one", "resumed at 4", "one too many", "one too few", "past the total"])
def test_batch_plan_labels_do_not_count_as_completed_updates(tmp_path, how, first, completed, count, total, faults):
    """A loop may call its first update 1 when none was done before it."""
    labels = list(range(first, first + count))
    loop = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": total}, labels, completed, how)
    evidence, records = loop.close(), tq.load_records(loop.path)
    assert [r["step"] for r in records] == labels and records[0]["batch_plan"]["completed"] == completed
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (completed, completed + count, count)
    assert (updates["applied"], updates["skipped"], updates["unknown"]) == (0, 0, count), "nothing says they were applied"
    assert found(evidence) == faults and codes(evidence) == set()
    wrong = {category for category, _ in faults}
    assert states(evidence) == {c: "mismatch" if c in wrong else "matched" for c in CATEGORIES}


@pytest.mark.parametrize("how", ["reference", "step", "optimizer"])
@pytest.mark.parametrize("same_run", [True, False], ids=["same run", "new run"])
@pytest.mark.parametrize("attempts, lost", [
    ([(0, 3), (3, 2)], False), ([(0, 1), (1, 1), (2, 1), (3, 2)], False), ([(0, 4), (2, 3)], False),
    ([(0, 3), (4, 1)], True),
], ids=["goes on", "one at a time", "rolled back", "one lost"])
def test_a_resume_counts_the_updates_done_before_it_once(tmp_path, attempts, lost, same_run, how):
    """`attempts` holds the updates done before each one and those it trains, in a loop that counts from 1."""
    for number, (done, count) in enumerate(attempts):
        run = "edges" if same_run else f"edges{number}"
        loop = trained(tmp_path / f"{run}.jsonl", {**SINGLE, "updates": 5}, range(done + 1, done + count + 1), done, how,
                       run_id=run)
        evidence = loop.close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"]) == (attempts[-1][0], 5) and found(evidence) == {}
    hole = lost and same_run  # a new run holds no record of what came before it
    assert codes(evidence) == ({("total_updates", "batch_plan_steps_missing")} if hole else set())
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": "unavailable" if hole else "matched"}


@pytest.mark.parametrize("how", ["reference", "step"])
def test_a_rollback_inside_an_attempt_keeps_the_prefix(tmp_path, how):
    loop = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": 4}, [1, 2, 3, 2, 1, 2, 3, 4], 0, how)
    evidence = loop.close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"]) == (0, 4)
    assert set(states(evidence).values()) == {"matched"} and found(evidence) == {} and codes(evidence) == set()
    assert {r["batch_plan"]["completed"] for r in tq.load_records(loop.path) if "batch_plan" in r} == {0}


@pytest.mark.parametrize("how", ["reference", "step"])
@pytest.mark.parametrize("labels, completed", [([100, 101], 3), ([1, 3], 0), ([1, 2], 10)],
                         ids=["moved by an offset", "one passed over", "below the count"])
def test_labels_that_do_not_bear_the_prefix_out_leave_the_total_alone_unavailable(tmp_path, labels, completed, how):
    """Passed over is a step the loop numbers and never tries. The records cannot tell it from one that was lost."""
    loop = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": completed + 2}, labels, completed, how)
    evidence = loop.close()
    assert found(evidence) == {} and codes(evidence) == {("total_updates", "batch_plan_steps_missing")}
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": "unavailable"}
    assert evidence["kind_checks"][KIND]["value"] == "unavailable" and evidence["run_state"]["state"] != "healthy"


@pytest.mark.parametrize("how", ["reference", "step"])
@pytest.mark.parametrize("less", [0, 1], ids=["as planned", "one too many"])
@pytest.mark.parametrize("attempts", [
    ([1, 3], [4, 5]), ([1, 3], [4, 6]), ([1, 2], [3, 5]), ([1, 2], [5, 6]), ([2, 3], [4, 5]), ([1, 3], [4], [5, 6]),
], ids=["in the first", "in both", "in the second", "between them", "before the first", "in the first of three"])
def test_a_step_passed_over_is_no_update_to_a_later_attempt(tmp_path, attempts, less, how):
    """The loop gives each attempt the updates it tried before it. That its first label follows the last record does not
    make updates of the numbers passed over before that."""
    total, tried = sum(map(len, attempts)), 0
    for labels in attempts:
        before, tried = tried, tried + len(labels)
        evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": total - less}, labels, before, how).close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (before, total, total)
    assert found(evidence) == ({("total_updates", attempts[-1][-1]): (total - 1, total)} if less else {})
    assert codes(evidence) == (set() if less else {("total_updates", "batch_plan_steps_missing")})
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": "mismatch" if less else "unavailable"}
    assert evidence["run_state"]["state"] != "healthy"


def test_a_trainer_that_skips_steps_keeps_its_other_comparisons_over_a_resume(tmp_path):
    """Each batch moves the step's number, also one it is told not to train on (None). It is saved after step 3."""
    step = tried = 0
    for batches in ((4, None, 4), (4, None, 5)):
        before = tried
        loop = Loop(tmp_path / "r.jsonl", {**SINGLE, "updates": 4}, start_step=step + 1, completed_updates=tried)
        for rows in batches:
            step += 1
            if rows is not None:
                loop.session.record_batch_rows(batch=loop.backward(rows))
                loop.update(1, step=step)
                tried += 1
        evidence = loop.close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"]) == (before, tried) == (2, 4)
    assert found(evidence) == {("units", 6): (4, 5)}, "the one fault there is"
    assert codes(evidence) == {("total_updates", "batch_plan_steps_missing")}
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "units": "mismatch", "total_updates": "unavailable"}


@pytest.mark.parametrize("first, start, second, planned, counted, state", [
    ([1, 3], 3, [4, 5], 5, (3, 5), "unavailable"), ([1, 3], 3, [4, 5], 4, (3, 5), "mismatch"),
    ([1, 3], 4, [4, 5], 5, (3, 5), "unavailable"), ([1, 3, 4, 5], 6, [4, 5, 6], 6, (3, 6), "unavailable"),
    ([1, 2, 3, 4], 5, [3, 4, 5], 5, (2, 5), "matched"),
], ids=["lost", "lost, one too many", "next number", "back after a gap", "back"])
def test_an_update_whose_record_is_lost_still_counts_after_a_resume(tmp_path, first, start, second, planned, counted, state):
    """The count given at the resume holds the update that no record does (`lost`). A session given only its next step's
    number is counted by its labels, also where it goes back below that number."""
    for labels, given in ((first, 0), (second, start)):
        evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": planned}, labels, given, "reference").close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"]) == counted
    assert found(evidence) == ({("total_updates", second[-1]): (planned, counted[1])} if state == "mismatch" else {})
    assert codes(evidence) == ({("total_updates", "batch_plan_steps_missing")} if state == "unavailable" else set())
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": state}


@pytest.mark.parametrize("less", [0, 1], ids=["as planned", "one too many"])
def test_a_session_told_nothing_goes_on_from_the_records_over_the_same_start(tmp_path, less):
    """Both attempts are given the start of the first. The records go on without a gap, so they say the count."""
    for labels in (range(1000, 1005), range(1005, 1007)):
        evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": 1007 - less}, labels, 1000, "reference").close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (1005, 1007, 7)
    assert found(evidence) == ({("total_updates", 1006): (1006, 1007)} if less else {}) and codes(evidence) == set()
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": "mismatch" if less else "matched"}


def test_an_update_a_scaler_skips_is_counted_and_one_never_tried_is_not(tmp_path):
    def run(second):
        loop = Loop(tmp_path / f"{second}.jsonl", {**SINGLE, "updates": 3}, auto=True, start_step=1, completed_updates=0,
                    scaler=torch.amp.GradScaler("cpu", init_scale=2.0))
        for update in ("applied", second, "applied"):
            if update == "untried":
                continue
            loop.backward(4, float("inf") if update == "skipped" else 1.0)
            loop.session.record_batch_rows(rows=4)
            loop.update(1)
        evidence = loop.close()
        updates = evidence["batch_plan"]["updates"]
        return evidence, [updates[key] for key in ("before_session", "attempted", "applied", "skipped", "unknown")]

    skipped, updates = run("skipped")
    assert updates == [0, 3, 2, 1, 0] and set(states(skipped).values()) == {"matched"}
    untried, updates = run("untried")
    assert updates == [0, 2, 2, 0, 0] and found(untried) == {("total_updates", 2): (3, 2)}


def test_completed_updates_changes_the_plan_s_prefix_and_nothing_else(tmp_path):
    def run(name, plan, **given):
        loop = Loop(tmp_path / f"{name}.jsonl", plan, auto=True, start_step=1, probe=torch.zeros(1, 2), probe_every=2,
                    **given)
        numbers = [loop.session.next_step]
        for _ in range(4):
            loop.backward(4)
            loop.session.data([1], batch_units={"rows": 4})
            loop.update()
            numbers.append(loop.session.next_step)
        state = loop.session.state_dict()
        loop.close()
        records = tq.load_records(loop.path)
        plans = [record.get("batch_plan") for record in records]
        return (numbers, state, recorded(loop.path), [sorted(record) for record in records]), plans

    default, before = run("default", SINGLE)
    bare = run("bare", None)
    assert ["probe" in keys for keys in default[3]] == [False, True, False, True]
    assert before[0]["completed"] == 1, "without it start_step stays the prefix"
    for given, known in ((0, True), ("unknown", False)):
        told, after = run(f"told-{given}", SINGLE, completed_updates=given)
        assert told == default and told[0] == [1, 2, 3, 4, 5] and told[1]["next_step"] == 5
        assert after == [{**before[0], "completed": 0, "completed_known": known}, None, None, None]
        assert run(f"bare-{given}", None, completed_updates=given) == bare


@pytest.mark.parametrize("bad", [-1, True, 1.5, "3", torch.tensor(3), 2**63, "unkown"],
                         ids=["negative", "bool", "float", "text", "tensor", "too large", "misspelled unknown"])
def test_completed_updates_that_are_no_count_are_refused_before_anything_is_opened(tmp_path, monkeypatch, bad):
    monkeypatch.chdir(tmp_path)
    off = tq.init(torch.nn.Linear(2, 1), enabled=False, quiet=True, completed_updates=bad)
    assert isinstance(off, tq.DisabledSession), "capture that is off checks no option"
    model = torch.nn.Linear(2, 1)
    with pytest.raises((TypeError, ValueError), match="completed_updates"):
        tq.init(model, run_id="bad", quiet=True, batch_plan={"updates": 3}, completed_updates=bad)
    assert not list(tmp_path.iterdir()) and not model._forward_hooks


# --- a count before the session that is not known -------------------------------------------------


def degraded_by(evidence):
    """The checks that could not be made and so keep the run from reading healthy."""
    return {check for reason in evidence["run_state"]["reasons"] if reason["code"] == "not_checked"
            for check in reason["checks"]}


def no_total(evidence, recorded, counted=(None, None)):
    """No number stands in for a count that is not known: not 0, and not what the steps' numbers say. One that is only
    shown (`counted`: before the session, and with its updates) leaves the total unavailable all the same."""
    updates, held = evidence["batch_plan"]["updates"], states(evidence)
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (*counted, recorded)
    assert found(evidence) == {} and ("total_updates", "batch_plan_steps_missing") in codes(evidence)
    assert (held["grouping"], held["units"], held["total_updates"]) == ("matched", "matched", "unavailable")
    assert evidence["kind_checks"][KIND]["value"] == "unavailable" and evidence["run_state"]["state"] != "healthy"
    assert "batch_plan_steps_missing" in degraded_by(evidence)


def contradicted(evidence, given, bound, step=4):
    """The total is not judged, and its reason names the count given at `step` beside the one it cannot agree with."""
    [gap] = [gap for gap in evidence["not_checked"] if gap.get("check") == "batch_plan_steps_missing"]
    assert (gap["category"], gap["step"]) == ("total_updates", step)
    assert f"({given})" in gap["reason"] and f"the {bound} " in gap["reason"]
    assert evidence["kind_checks"][KIND]["value"] == "unavailable" and evidence["run_state"]["state"] != "healthy"
    assert "batch_plan_steps_missing" in degraded_by(evidence)


@pytest.mark.parametrize("given, said", [
    ({}, {"completed": 1}), ({"completed_updates": None}, {"completed": 1}),
    ({"completed_updates": 0}, {"completed": 0, "completed_known": True}),
    ({"completed_updates": 3}, {"completed": 3, "completed_known": True}),
    ({"completed_updates": "unknown"}, {"completed": 0, "completed_known": False}),
], ids=["left out", "none", "0", "3", "unknown"])
def test_the_record_says_whether_the_prefix_is_known(tmp_path, given, said):
    """A session told nothing writes the record it always wrote. The digest is the plan's alone, and `completed` is a
    number in each, for a reader that does not know the marker."""
    loop = Loop(tmp_path / "r.jsonl", {**SINGLE, "updates": 2}, start_step=1, **given)
    loop.backward(4)
    loop.update(1)
    loop.close()
    plan = {**SINGLE, "updates": 2, "scope": "rank"}
    text = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    digest = hashlib.blake2b(text.encode(), digest_size=4).hexdigest()
    wanted = {"v": 1, "digest": digest, "plan": plan, "world_size": 1, **said}
    [record] = tq.load_records(loop.path)
    assert json.dumps(record["batch_plan"], sort_keys=True) == json.dumps(wanted, sort_keys=True), "0 is not False"


@pytest.mark.parametrize("how", ["step", "optimizer"])
@pytest.mark.parametrize("first, planned", [(0, 2), (0, 3), (1, 2), (1, 3), (4, 2), (4, 5), (4, 6), (4, 7)])
def test_an_unknown_prefix_leaves_the_total_unavailable(tmp_path, first, planned, how):
    """Two updates, whatever number the first has. After steps 4 and 5 a loop that counts from 1 has done 5 and one
    that counts from 0 has done 6: neither is known."""
    loop = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": planned}, [first, first + 1], "unknown", how)
    evidence = loop.close()
    no_total(evidence, recorded=2)
    updates = evidence["batch_plan"]["updates"]
    assert (updates["applied"], updates["skipped"], updates["unknown"]) == (0, 0, 2), "a number passed over is no skip"
    bare = tq.build_evidence(tq.load_records(loop.path))
    assert bare["batch_plan"]["updates"] == updates and states(bare) == states(evidence), "the end tells no more"


@pytest.mark.parametrize("planned, state", [(1, "mismatch"), (2, "matched"), (3, "mismatch")])
def test_a_known_prefix_of_0_is_not_an_unknown_one(tmp_path, planned, state):
    def run(given):
        evidence = trained(tmp_path / f"{given}.jsonl", {**SINGLE, "updates": planned}, [1, 2], given, "step").close()
        return states(evidence)["total_updates"], evidence["batch_plan"]["updates"]["attempted"]

    assert run(0) == (state, 2)
    assert run("unknown") == ("mismatch" if planned == 1 else "unavailable", None)


@pytest.mark.parametrize("how", ["step", "optimizer"])
@pytest.mark.parametrize("first", [0, 1, 4])
def test_an_overrun_the_records_prove_is_found_over_an_unknown_prefix(tmp_path, first, how):
    """Whatever came before, three updates are more than two."""
    evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": 2}, range(first, first + 3), "unknown", how).close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (None, None, 3)
    assert found(evidence) == {("total_updates", first + 2): (2, 3)}
    assert states(evidence)["total_updates"] == "mismatch" and evidence["run_state"]["state"] == "unhealthy"


def test_an_unknown_prefix_hides_nothing_of_what_each_update_held_or_became(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", {**SINGLE, "updates": 3}, auto=True, start_step=4, completed_updates="unknown",
                scaler=torch.amp.GradScaler("cpu", init_scale=2.0))
    for sizes, scale in (((4,), 1.0), ((5,), float("inf")), ((4, 4), 1.0)):
        for rows in sizes:
            loop.backward(rows, scale)
            loop.session.data(batch_units={"rows": rows})
        loop.update()
    evidence = loop.close()
    updates = evidence["batch_plan"]["updates"]
    assert [updates[key] for key in ("before_session", "attempted", "recorded", "applied", "skipped", "unknown")] == [
        None, None, 3, 2, 1, 0]
    assert found(evidence) == {("units", 5): (4, 5), ("grouping", 6): (1, 2)}
    assert states(evidence)["total_updates"] == "unavailable"


def test_the_summary_of_an_unknown_prefix_still_says_what_became_of_its_updates(tmp_path):
    evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": 3}, [4, 5], "unknown", "step").close()
    [line] = [line for line in incident_summary(evidence).splitlines() if line.startswith("Batch plan")]
    assert "total updates unavailable (batch_plan_steps_missing)" in line and "None" not in line
    assert "of the 2 recorded, 0 applied, 0 skipped, 0 partly skipped, 2 not known" in line


def test_a_plan_without_a_total_needs_no_known_prefix(tmp_path):
    def run(completed):
        return trained(tmp_path / f"{completed}.jsonl", SINGLE, [4, 5], completed, "step").close()

    known, evidence = run(3), run("unknown")
    assert states(evidence) == states(known) and found(evidence) == {} and codes(evidence) == set()
    assert evidence["run_state"]["state"] == known["run_state"]["state"]
    assert evidence["batch_plan"]["updates"] == {
        **known["batch_plan"]["updates"], "before_session": None, "attempted": None}


@pytest.mark.parametrize("how", ["step", "optimizer"])
@pytest.mark.parametrize("same_run", [True, False], ids=["same run", "new run"])
@pytest.mark.parametrize("planned, same, new", [
    (6, None, None), (5, None, None), (4, (5, 5), None), (2, (3, 3), None), (1, (2, 2), (5, 2)),
], ids=["more", "as many", "one fewer", "passed before", "one"])
def test_a_resume_with_an_unknown_prefix_counts_what_its_records_hold(tmp_path, planned, same, new, same_run, how):
    """Three updates, then two by a session that does not know of them. The records of one run show all five: that can
    be too many (`same` and `new`: at which step, and how many by then), and never that there were no others."""
    for number, (labels, completed) in enumerate((([1, 2, 3], 0), ([4, 5], "unknown"))):
        run = "edges" if same_run else f"edges{number}"
        evidence = trained(tmp_path / f"{run}.jsonl", {**SINGLE, "updates": planned}, labels, completed, how,
                           run_id=run).close()
    proven, recorded = (same, 5) if same_run else (new, 2)
    if proven is None:
        no_total(evidence, recorded)
        return
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (None, None, recorded)
    totals = {key: value for key, value in found(evidence).items() if key[0] == "total_updates"}
    assert totals == {("total_updates", proven[0]): (planned, proven[1])}
    assert states(evidence)["grouping"] == states(evidence)["units"] == "matched"


@pytest.mark.parametrize("sessions, planned, proven", [
    ([([4, 5], 3), ([6], "unknown")], 5, 6), ([([4, 5], 3), ([6], "unknown")], 6, None),
    ([([4, 5, 4, 5], 3), ([6], "unknown")], 5, 6), ([([4, 5], 3), ([6], "unknown"), ([7], "unknown")], 6, 7),
    ([([4, 5], 3), ([6], "unknown"), ([7], None)], 6, 7), ([([4, 5], 3), ([6], 2), ([7], "unknown")], 5, None),
    ([([4, 5], 10), ([6], "unknown")], 5, None),
], ids=["one too many", "as many", "steps done again", "unknown twice", "then told nothing", "disputed", "no room"])
def test_an_unknown_prefix_keeps_the_updates_proven_before_it(tmp_path, sessions, planned, proven):
    """A session told of 3 updates records steps 4 and 5. A later one that does not know its count takes none of the
    five back: they can prove one too many, and never how many there were. A count that a later session's contradicts
    (`disputed`), or that is more than can come before its step (`no room`), proves nothing: only the records do."""
    for labels, completed in sessions:
        evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": planned}, labels, completed, "step").close()
    recorded = len({label for labels, _ in sessions for label in labels})
    if proven is None:
        no_total(evidence, recorded)
        return
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (None, None, recorded)
    assert found(evidence) == {("total_updates", proven): (planned, proven)}
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": "mismatch"}
    assert evidence["run_state"]["state"] == "unhealthy"


@pytest.mark.parametrize("planned", [5, 6])
@pytest.mark.parametrize("labels, later, recorded", [([4, 5, 1, 2], 3, (4, 3)), ([4, 5, 3, 4, 5], 6, (3, 4))],
                         ids=["to 1", "to 3"])
def test_a_session_that_goes_back_before_its_first_step_drops_its_prefix(tmp_path, labels, later, recorded, planned):
    """The 3 updates it was told of came before step 4. How many came before the step it goes back to is not known, so
    they count neither in its own total nor as proven before the next session."""
    for steps, completed, count in ((labels, 3, recorded[0]), ([later], "unknown", recorded[1])):
        plan = {**SINGLE, "updates": planned}
        no_total(trained(tmp_path / "r.jsonl", plan, steps, completed, "step").close(), count)


@pytest.mark.parametrize("how", ["step", "optimizer"])
@pytest.mark.parametrize("given, before, planned", [
    ({"completed_updates": 3}, 3, 5), ({"completed_updates": 3}, 3, 4), ({"completed_updates": "unknown"}, None, 5),
    ({"completed_updates": "unknown"}, None, 6), ({}, 4, 6),
], ids=["known", "known, one too many", "unknown", "unknown, by the numbers", "left out"])
def test_a_prefix_recorded_without_a_plan_is_counted_as_the_session_was_told(tmp_path, given, before, planned, how):
    """The run made steps 1 to 3 before it had a plan, and the planned ones follow without a gap. Only a session told
    nothing takes the number of its first step for the count, as it always did."""
    earlier = Loop(tmp_path / "r.jsonl", None, start_step=1)
    for _ in range(3):
        earlier.backward(4)
        earlier.update(1)
    earlier.close()
    loop = Loop(tmp_path / "r.jsonl", {**SINGLE, "updates": planned}, auto=how == "optimizer", start_step=4, **given)
    for _ in range(2):
        loop.backward(4)
        loop.session.data(batch_units={"rows": 4})
        loop.update()
    evidence = loop.close()
    if before is None:
        no_total(evidence, recorded=2)
        return
    updates, right = evidence["batch_plan"]["updates"], planned == before + 2
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (before, before + 2, 2)
    assert found(evidence) == ({} if right else {("total_updates", 5): (planned, before + 2)})
    assert states(evidence)["total_updates"] == ("matched" if right else "mismatch") and codes(evidence) == set()


@pytest.mark.parametrize("planned", [3, 4, 5], ids=["one too many", "as many", "more"])
@pytest.mark.parametrize("told, counted", [(0, (3, 4)), (2, (3, 4)), ("unknown", (None, None))], ids=["0", "2", "unknown"])
@pytest.mark.parametrize("first", [[], [0, 1]], ids=["no plan before", "a plan, then none"])
def test_updates_recorded_without_a_plan_are_proven_all_the_same(tmp_path, first, told, counted, planned):
    """Steps 0, 1 and 2 are on record, all of them or the last from a session without a plan. The next session adds step
    3, so four updates were tried, whatever it is told. That can prove one too many. A count below the three on record is
    no total: it matches no plan and falls short of none. Rows and microbatches are measured under a plan alone."""
    path, plan = tmp_path / "r.jsonl", {**SINGLE, "updates": planned}
    if first:
        trained(path, plan, first, 0, "step").close()
    trained(path, None, range(len(first), 3), None, "step").close()
    evidence, recorded = trained(path, plan, [3], told, "step").close(), len(first) + 1
    observed = evidence["batch_plan"]["observed"]
    assert (observed["microbatches"], observed["rows"]) == (recorded, 4 * recorded)
    if planned > 3:
        no_total(evidence, recorded, counted)
        if told != "unknown":
            contradicted(evidence, told, 3, step=3)
        return
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (*counted, recorded)
    assert found(evidence) == {("total_updates", 3): (3, 4)} and codes(evidence) == set()
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": "mismatch"}
    assert evidence["run_state"]["state"] == "unhealthy"


@pytest.mark.parametrize("planned, state", [(3, "mismatch"), (4, "unavailable")], ids=["one too many", "as many"])
def test_a_count_too_high_hides_no_update_recorded_without_a_plan(tmp_path, planned, state):
    """Told 10 at step 3, which has three numbers before it. The four updates on record are more than three all the same."""
    trained(tmp_path / "r.jsonl", None, [0, 1, 2], None, "step").close()
    evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": planned}, [3], 10, "step").close()
    assert found(evidence) == ({("total_updates", 3): (3, 4)} if state == "mismatch" else {})
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": state}


@pytest.mark.parametrize("earlier, told, state", [
    ([1, 2], 2, "matched"), ([0, 1, 2, 1, 2], 3, "matched"), ([0, 1, 2, 3, 4], 3, "matched"), ([0, 2], 2, None),
    ([0, 2], 3, "unavailable"),
], ids=["from 1", "steps done again", "rolled back", "one passed over", "one lost"])
def test_a_count_that_records_without_a_plan_bear_out_is_no_fault(tmp_path, earlier, told, state):
    """A step done again counts once, one that the resume goes back over is the later session's, and a number passed over
    is no update. Whether the total can be known after such a number (None) is not said here, only that it is no fault.
    A count that holds one more update than the records do (`one lost`) is shown, and the total is not known."""
    trained(tmp_path / "r.jsonl", None, earlier, None, "step").close()
    evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": told + 1}, [3], told, "step").close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (told, told + 1, 1)
    assert found(evidence) == {} and state in (None, states(evidence)["total_updates"])


@pytest.mark.parametrize("less", [0, 1], ids=["as planned", "one too many"])
@pytest.mark.parametrize("first, completed, before", [
    ([1, 2, 3], 0, 3), ([1, 2, 3], 1, 3), ([1, 2, 3], 3, 3), ([1, 3], 0, 2), ([1, 3], 1, 2), ([1, 3], 2, 2), ([1, 3], 3, 3),
], ids=["told 0", "told fewer", "told right", "hole, told 0", "hole, told fewer", "hole, told right", "hole, one lost"])
def test_a_known_count_takes_nothing_from_a_prefix_the_records_hold(tmp_path, first, completed, before, less):
    """In [1, 3] the loop passed over 2, or its record is lost. The count given at the resume may hold more updates than
    the records do and never fewer. Fewer contradicts them: their own count stays shown and can prove one too many, and
    never a match. Told 0 is not told nothing: no step's number takes its place."""
    for labels, given in ((first, 0), ([4, 5], completed)):
        evidence = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": before + 2 - less}, labels, given, "step").close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (before, before + 2, len(first) + 2)
    assert found(evidence) == ({("total_updates", 5): (before + 1, before + 2)} if less else {})
    state = "mismatch" if less else "matched" if completed == len(first) == 3 else "unavailable"
    assert states(evidence) == {**dict.fromkeys(CATEGORIES, "matched"), "total_updates": state}
    assert codes(evidence) == ({("total_updates", "batch_plan_steps_missing")} if state == "unavailable" else set())
    if completed < len(first) and not less:
        contradicted(evidence, completed, len(first))


@pytest.mark.parametrize("same_run", [True, False], ids=["same run", "new run"])
@pytest.mark.parametrize("planned", [5, 6, 12, 13, None],
                         ids=["counted from 1", "counted from 0", "as told", "more than told", "fewer than recorded"])
def test_a_known_count_with_too_few_steps_before_it_is_not_taken(tmp_path, planned, same_run):
    """Told 10 at step 4, after updates 1 to 3. No plan is matched, short or passed by that count, nor by the records or
    the step's number in its place. The records alone can still be too many (None: one fewer than they hold). Only the
    file of a new run holds nothing against the 10, and shows it. A session that does not know its count shows none."""
    recorded, room = (5, 3) if same_run else (2, 4)
    for number, (labels, completed) in enumerate((([1, 2, 3], 0), ([4, 5], 10))):
        run = "edges" if same_run else f"edges{number}"
        plan = {**SINGLE, "updates": planned or recorded - 1}
        evidence = trained(tmp_path / f"{run}.jsonl", plan, labels, completed, "step", run_id=run).close()
    if planned is None:
        assert found(evidence) == {("total_updates", 5): (recorded - 1, recorded)}
        return
    no_total(evidence, recorded, counted=(None, None) if same_run else (10, 12))
    contradicted(evidence, 10, room)
    if not same_run:
        loop = trained(tmp_path / "unknown.jsonl", plan, [4, 5], "unknown", "step", run_id="unknown")
        no_total(loop.close(), recorded, counted=(None, None))
        plans = [record["batch_plan"] for path in (tmp_path / f"{run}.jsonl", loop.path)
                 for record in tq.load_records(path) if "batch_plan" in record]
        assert [(held["completed"], held["completed_known"]) for held in plans] == [(10, True), (0, False)]


@pytest.mark.parametrize("planned", [4, 5], ids=["tried", "numbered"])
def test_a_trainer_that_saves_only_its_step_number_has_an_unknown_prefix(tmp_path, planned):
    """The number also moves with a batch it is told not to train on (step 2), so the 3 it saves are two updates. The
    session's own numbers and saved progress stay as they are."""
    saved = None
    for labels in ((1, 3), (4, 5)):
        given = {"start_step": 1, "completed_updates": 0} if saved is None else {
            "resume_state": tq.RestoredProgress(saved, trainer_next_step=4), "completed_updates": "unknown"}
        loop = Loop(tmp_path / "r.jsonl", {**SINGLE, "updates": planned}, **given)
        assert loop.session.next_step == labels[0]
        for label in labels:
            loop.session.record_batch_rows(batch=loop.backward(4))
            loop.update(1, step=label)
        saved = loop.session.state_dict()
        evidence = loop.close()
    assert saved["next_step"] == 6
    no_total(evidence, recorded=4)


@pytest.mark.parametrize("planned, faults", [(4, {}), (3, {("total_updates", 4): (3, 4)})], ids=["as many", "one fewer"])
def test_a_step_done_again_is_counted_once_after_an_unknown_prefix(tmp_path, planned, faults):
    """The plan is written again where the loop goes back to its first step, and says no more than it did."""
    loop = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": planned}, [1, 2, 3, 2, 1, 2, 3, 4], "unknown", "step")
    evidence = loop.close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (None, None, 4)
    assert found(evidence) == faults
    assert states(evidence)["total_updates"] == ("mismatch" if faults else "unavailable")
    assert {r["batch_plan"]["completed_known"] for r in tq.load_records(loop.path) if "batch_plan" in r} == {False}


@pytest.mark.parametrize("marker", [0, 1, "false"])
def test_a_stored_marker_that_is_no_bool_makes_no_known_prefix(tmp_path, marker):
    loop = trained(tmp_path / "r.jsonl", {**SINGLE, "updates": 2}, [1, 2], 0, "step")
    loop.close()
    records = tq.load_records(loop.path)
    records[0]["batch_plan"]["completed_known"] = marker
    evidence = tq.build_evidence(records)
    assert found(evidence) == {} and states(evidence)["total_updates"] == "unavailable"


@pytest.mark.parametrize("rows, state", [(8, "matched"), (6, "mismatch")])
def test_a_job_is_compared_where_one_rank_has_an_unknown_prefix(tmp_path, rows, state):
    """Rank 0 knows of three updates before it, and rank 1 does not know. They declare one plan, and their rows are added
    up as ever. Only the total of rank 1 is not told."""
    plan, made = {"microbatches": 1, "rows": rows, "updates": 5, "scope": "job"}, []
    for rank, completed in enumerate((3, "unknown")):
        loop = trained(tmp_path / f"{rank}.jsonl", plan, [4, 5], completed, "step")
        loop.close()
        made += [{**record, "rank": rank, "attempt": 10 + rank, "batch_units": {**record["batch_units"], "launch": "one"},
                  "data": {**record["data"], "batch_hash": f"v2:{record['step']}-{rank}"},
                  **({"batch_plan": {**record["batch_plan"], "world_size": 2}} if "batch_plan" in record else {})}
                 for record in tq.load_records(loop.path)]
    result = everywhere(made, (0, 1))
    assert {name: entry["state"] for name, entry in result["categories"].items()} == {
        "units": state, "plan_inconsistent": "matched"}
    assert result["launches"][0]["sums"]["rows"] == 16 and result["not_checked"] == []
    whole = view(made, (0, 1))
    own = {row["rank"]: row["batch_plan"] for row in whole["batch_plan_by_rank"]}
    assert [[own[rank]["updates"][key] for key in ("before_session", "attempted", "recorded")] for rank in (0, 1)] == [
        [3, 5, 2], [None, None, 2]]
    assert [own[rank]["categories"]["total_updates"]["state"] for rank in (0, 1)] == ["matched", "unavailable"]
    assert not [group for group in whole["incident_groups"] if group["kind"] == KIND]
    assert whole["kind_checks"][KIND]["categories"]["total_updates"] == "unavailable"
    assert "batch_plan_steps_missing" in degraded_by(whole)


# --- both together --------------------------------------------------------------------------------


def test_a_loop_that_counts_from_1_keeps_its_numbers_over_a_warm_up_a_save_and_a_resume(tmp_path):
    """The session's next number is the loop's own throughout, and its prefix the updates that were tried."""
    tried, saved = 0, None
    for count in (3, 2):
        given = {"start_step": 1} if saved is None else {
            "resume_state": tq.RestoredProgress(saved, trainer_next_step=tried + 1)}
        loop = Loop(tmp_path / "r.jsonl", {**PAIRS, "updates": 5}, completed_updates=tried, **given)
        with loop.session.not_a_step():
            loop.session.record_batch_rows(batch=loop.backward(4))
        loop.clear()
        assert loop.session.next_step == tried + 1
        for _ in range(count):
            for ids in torch.ones(8, 2, dtype=torch.long).split(4):
                loop.session.record_batch_rows(batch=loop.backward({"input_ids": ids}))
            tried += 1
            loop.update(2, step=tried)
        saved = loop.session.state_dict()
        assert saved == {"version": 1, "run_id": "edges", "next_step": tried + 1}
        evidence = loop.close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["before_session"], updates["attempted"], updates["recorded"]) == (3, 5, 5)
    assert [r["step"] for r in tq.load_records(loop.path)] == [1, 2, 3, 4, 5] and groups(loop.path) == [[(2, 8)]] * 5
    assert set(states(evidence).values()) == {"matched"} and found(evidence) == {} and codes(evidence) == set()
    assert evidence["kind_checks"][KIND]["value"] == "checked"


@ENDS
@pytest.mark.parametrize("completed", [0, "unknown"], ids=["known", "unknown"])
def test_a_disabled_twin_trains_the_same_and_records_nothing(tmp_path, monkeypatch, completed, auto):
    monkeypatch.chdir(tmp_path)

    def run(path, **options):
        torch.manual_seed(0)
        loop = Loop(path, PAIRS, auto=auto, start_step=1, completed_updates=completed, **options)
        for _ in range(3):
            for _ in range(2):
                loop.session.record_batch_rows(batch=loop.backward(4))
            loop.update(2)
        loop.session.close()
        return loop

    off = run(None, enabled=False)
    assert isinstance(off.session, tq.DisabledSession) and not list(tmp_path.iterdir())
    on = run(tmp_path / "on.jsonl")
    assert groups(on.path) == [[(2, 8)]] * 3
    assert all(torch.equal(a, b) for a, b in zip(off.model.parameters(), on.model.parameters()))
    session = tq.init(torch.nn.Linear(2, 1), enabled=False, quiet=True, batch_plan={"no such": 1})
    assert session.record_batch_rows(rows="x") is None
    assert session.record_batch_rows(batch=Unread(input_ids=None)) is None


def test_neither_needs_an_optional_package_nor_raises_with_warnings_as_errors(tmp_path):
    code = ("import sys\n"
            "sys.modules.update(dict.fromkeys(('accelerate', 'lightning', 'olmo_core', 'pytorch_lightning',"
            " 'torchtitan', 'transformers')))\n"
            "import warnings, torch, tensorquill as tq\n"
            "warnings.simplefilter('error')\n"
            "for enabled in (True, False):\n"
            "    sink = tq.MemorySink()\n"
            "    s = tq.init(torch.nn.Linear(2, 1), sink=sink, run_id='r', quiet=True, auto_step=False,"
            " heartbeat_seconds=None, enabled=enabled, start_step=1, completed_updates=0, batch_plan={'rows': 4})\n"
            "    for rows in ('x', 4):\n"
            "        s.record_batch_rows(rows=rows); s.step(microbatches=1)\n"
            "    s.close()\n"
            "    print([g['rows'] for r in sink.records if r['step'] == 2 for g in r['batch_units']['groups']])\n")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.splitlines() == ["[4]", "[]"], done.stderr
