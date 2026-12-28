"""What a session with `init(batch_plan=...)` records: the plan on an attempt's first record, and on every record how
many training microbatches, rows, examples and sample indices its update held, by pass over the data."""
import ast
import copy
import inspect
import itertools
import json
import queue
import subprocess
import sys
import threading
import warnings
import weakref

import pytest
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler, IterableDataset, Subset

import tensorquill as tq
from tensorquill.send import _rank_end
from tensorquill import _batch_plan
from tensorquill.sink import end_marker_path, read_end_marker, write_end_marker
from test_integration_twins import assert_same_records

FLUSH = {"microbatches": 2, "tail": "flush"}


class Points(Dataset):
    def __init__(self, n=10):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return torch.full((2,), float(index))


class Fetched(Points):
    """A dataset whose own `__getitems__` gives fewer samples than it was asked for."""

    def __getitems__(self, indices):
        return [self[i] for i in indices[1:]]


class Stream(IterableDataset):
    def __init__(self, n=5):
        self.n = n

    def __iter__(self):
        return iter(torch.zeros(self.n, 2))


def start(plan=FLUSH, sink=None, **options):
    model = torch.nn.Linear(2, 1)
    options = {"auto_step": False, "every": 2, **options}
    given = {} if plan is None else {"batch_plan": plan}
    session = tq.init(model, run_id="plan", sink=sink or tq.MemorySink(), quiet=True, heartbeat_seconds=None,
                      stack_seconds=None, **given, **options)
    return model, session


def steps(session):
    session.close()
    return [r for r in session._sink.records if r.get("seq") is None]


def groups(records):
    return [[(g["n"], g["rows"], g.get("end", False)) for g in r["batch_units"]["groups"]] for r in records]


def loop(session, loader, model, every=2, flush=True):
    """Accumulate `every` microbatches an update, with the short last group stepped on when `flush`."""
    held = 0
    for batch in loader:
        if isinstance(batch, torch.Tensor) and batch.is_floating_point():
            model(batch).sum().backward()
        held += 1
        if held == every:
            session.step()
            held = 0
    if held and flush:
        session.step()


def test_five_microbatches_at_two_are_two_two_one_with_the_pass_known_to_end():
    model, session = start()
    loop(session, session.watch_loader(DataLoader(Points(), batch_size=2)), model)
    records = steps(session)
    assert groups(records) == [[(2, 4, False)], [(2, 4, False)], [(1, 2, True)]]
    first = records[0]["batch_plan"]
    assert first["plan"] == {**FLUSH, "scope": "rank"} and first["completed"] == 0 and first["world_size"] == 1
    assert [("batch_plan" in r) for r in records] == [True, False, False]
    assert {r["batch_units"]["plan"] for r in records} == {first["digest"]}


@pytest.mark.parametrize("workers", [0, 2])
def test_batches_fetched_ahead_are_counted_only_when_handed_to_training(workers):
    model, session = start()
    loader = session.watch_loader(DataLoader(Points(12), batch_size=2, num_workers=workers,
                                             prefetch_factor=4 if workers else None))
    for i, batch in enumerate(loader):
        model(batch).sum().backward()
        if i % 2:
            session.step()
        if i == 3:
            break
    assert groups(steps(session)) == [[(2, 4, False)], [(2, 4, False)]]


def test_a_loader_wrapped_again_each_epoch_gives_each_pass_its_own_name():
    model, session = start()
    for _ in range(2):
        loop(session, session.watch_loader(DataLoader(Points(), batch_size=2)), model)
    passes = [[g["pass"] for g in r["batch_units"]["groups"]] for r in steps(session)]
    assert passes == [["loader:1"]] * 3 + [["loader:2"]] * 3


def test_evaluation_a_probe_and_not_a_step_are_not_counted():
    model, session = start(probe=lambda m: m(torch.zeros(1, 2)), probe_every=1)
    train = DataLoader(Points(4), batch_size=2)
    with session.not_a_step():
        for batch in session.watch_loader(train):
            model(batch).sum().backward()
    it = iter(session.watch_loader(train))
    model(next(it)).sum().backward()
    with session.phase("eval"):
        for batch in session.watch_loader(DataLoader(Points(6), batch_size=2)):
            model(batch)
    with session.not_a_step():
        session.data([1, 2, 3], batch_units={"rows": 3})
    model(next(it)).sum().backward()
    session.step()
    [record] = steps(session)
    assert groups([record]) == [[(2, 4, True)]] and "ended" not in record["batch_units"]


def test_a_stream_ends_where_its_loader_says_so_after_the_step():
    """A stream has no trusted length: its end is learned at StopIteration, after the short group was stepped on."""
    model, session = start({"microbatches": 1})
    for _ in range(2):
        loop(session, session.watch_loader(DataLoader(Stream(3), batch_size=2)), model, every=1)
    records = steps(session)
    assert groups(records) == [[(1, None, False)]] * 3 + [[(1, None, True)]], "the last end is told at the close"
    assert [r["batch_units"].get("ended") for r in records] == [None, None, ["loader:1"], None]


def test_a_stream_s_end_before_the_flush_is_on_the_group_itself():
    model, session = start()
    loop(session, session.watch_loader(DataLoader(Stream(3), batch_size=1)), model)
    assert groups(steps(session)) == [[(2, None, False)], [(1, None, True)]]


class Wrong(Stream):
    """A stream that says it holds fewer samples than it gives."""

    def __len__(self):
        return 2


@pytest.mark.filterwarnings("ignore:Length of IterableDataset")
def test_a_stream_s_own_length_is_no_proof_that_its_pass_ended():
    model, session = start({"microbatches": 1})
    loop(session, session.watch_loader(DataLoader(Wrong(4), batch_size=1)), model, every=1)
    assert groups(steps(session)) == [[(1, None, False)]] * 3 + [[(1, None, True)]], "not at its second batch"


@pytest.mark.parametrize("cut", ["break", "islice"])
def test_a_pass_left_early_is_never_said_to_have_ended(cut):
    model, session = start()
    for _ in range(2):
        loader = session.watch_loader(DataLoader(Points(20), batch_size=2))
        if cut == "islice":
            loop(session, itertools.islice(loader, 3), model)
        else:
            for i, batch in enumerate(loader):
                model(batch).sum().backward()
                if i % 2 or i == 2:
                    session.step()
                if i == 2:
                    break
    records = steps(session)
    assert groups(records) == [[(2, 4, False)], [(1, 2, False)]] * 2
    assert not any("ended" in r["batch_units"] for r in records)


def ids_collate(rows):
    return {"input_ids": torch.zeros(rows, 6, dtype=torch.long)}


@pytest.mark.parametrize("name,dataset,options,rows", [
    ("default", Points(4), {}, 4),
    ("subset", Subset(Subset(Points(9), range(8)), range(4)), {}, 4),
    ("own fetch", Fetched(4), {}, None),
    ("subset of an own fetch", Subset(Fetched(4), range(4)), {}, None),
    ("custom collate", Points(4), {"collate_fn": torch.stack}, None),
    ("packing", Points(4), {"collate_fn": lambda s: ids_collate(1)}, 1),
    ("filtering", Points(4), {"collate_fn": lambda s: ids_collate(3)}, 3),
    ("empty", Points(4), {"collate_fn": lambda s: ids_collate(0)}, 0),
    ("expansion", Points(4), {"collate_fn": lambda s: ids_collate(9)}, 9),
    ("flat tokens", Points(4), {"collate_fn": lambda s: {"input_ids": torch.zeros(24)}}, None),
])
def test_rows_are_known_only_from_a_shape_or_an_established_one_to_one(name, dataset, options, rows):
    _, session = start({"rows": 4})
    for _ in session.watch_loader(DataLoader(dataset, batch_size=4, **options)):
        pass
    session.step()
    [record] = steps(session)
    [group] = record["batch_units"]["groups"]
    assert (group["rows"], group["indices"], group["examples"]) == (rows, 4, None)


def test_an_uneven_last_batch_and_a_sampler_s_repeats_are_counted_as_trained():
    _, session = start({"rows": 4})
    for _ in session.watch_loader(DataLoader(Points(6), batch_size=4)):
        session.step()
    sampler = DistributedSampler(Points(5), num_replicas=2, rank=1, shuffle=False)
    for _ in session.watch_loader(DataLoader(Points(5), batch_size=4, sampler=sampler)):
        session.step()
    assert groups(steps(session)) == [[(1, 4, False)], [(1, 2, True)], [(1, 3, True)]]


class Labelled(Points):
    """Text and a number, which `default_collate` gives as a list of the strings and a tensor of the numbers."""

    def __getitem__(self, index):
        return {"text": f"sample {index}", "label": index}


@pytest.mark.parametrize("size,planned,found", [
    (256, 256, "matched"), (256, 128, "mismatch"), (5000, 5000, "matched"),
], ids=["256 rows", "256 rows where 128 are planned", "5000 rows"])
def test_a_watched_loader_s_rows_are_known_however_much_text_its_batch_holds(size, planned, found):
    """The loader made the batch itself, one row for each index it drew, so no amount of text hides its rows. A batch
    that a loop hands to a loader pass may be any object, and is still read up to a limit."""
    _, session = start({"microbatches": 1, "rows": planned})
    for batch in session.watch_loader(DataLoader(Labelled(2 * size), batch_size=size)):
        assert (len(batch["text"]), batch["label"].shape) == (size, (size,))
        session.step()
    records = steps(session)
    assert groups(records) == [[(1, size, False)], [(1, size, True)]]
    held = states(records)
    assert (held["grouping"], held["units"]) == ("matched", found)


def test_what_a_loop_states_wins_over_the_shape_and_an_unknown_part_leaves_the_sum_unknown():
    _, session = start({"rows": 8, "examples": 20})
    batch = {"input_ids": torch.zeros(4, 3, dtype=torch.long)}
    session.data([1, 2], batch=batch, epoch=0, batch_units={"rows": 5, "examples": 11})
    session.data([3, 4], batch=batch, epoch=0, batch_units={"examples": 9, "pass_end": True})
    session.step()
    session.data([5], epoch=1, batch_units={"rows": 5})
    session.data([6], epoch=1, batch_units={"examples": 2})
    session.step()
    one, two = (r["batch_units"]["groups"] for r in steps(session))
    assert one == [{"pass": "epoch:0", "n": 2, "rows": 9, "examples": 20, "indices": 4, "end": True}]
    assert two == [{"pass": "epoch:1", "n": 2, "rows": None, "examples": None, "indices": 2}]


@pytest.mark.parametrize("bad", [{"rows": -1}, {"rows": 2.5}, {"rows": True}, {"rows": "4"}, {"row": 4}, 7,
                                 {"pass_end": 1}])
def test_a_bad_batch_units_is_said_once_and_reads_unknown(bad):
    _, session = start({"rows": 4})
    batch = {"input_ids": torch.zeros(4, 3, dtype=torch.long)}
    with pytest.warns(RuntimeWarning, match="batch_units") as said:
        for _ in range(3):
            session.data([1], batch=batch if isinstance(bad, dict) and "rows" in bad else None, batch_units=bad)
    assert len(said) == 1 and said[0].filename == __file__
    session.step()
    [[group]] = [r["batch_units"]["groups"] for r in steps(session)]
    assert group["n"] == 3 and group["rows"] is None and "end" not in group


def test_nothing_raises_into_training_with_warnings_as_errors():
    code = ("import torch, tensorquill as tq, warnings\n"
            "warnings.simplefilter('error')\n"
            "s = tq.init(torch.nn.Linear(2, 1), sink=tq.MemorySink(), run_id='w', quiet=True, auto_step=False,"
            " heartbeat_seconds=None, batch_plan={'rows': 4})\n"
            "class Odd(dict):\n    def keys(self): raise RuntimeError('no')\n    __iter__ = keys\n"
            "s.data([1], batch_units={'rows': 'x'}); s.data([1], batch_units=Odd(rows=1)); s.step(); s.close()\n"
            "print(s._sink.records[0]['batch_units']['groups'][0]['n'])\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "2", done.stderr


def test_no_tensor_value_is_read():
    """A meta tensor has a shape and no values: reading one raises."""
    _, session = start({"rows": 4})
    session.data(None, batch={"input_ids": torch.zeros(4, 3, device="meta", dtype=torch.long)}, batch_units=None,
                 input_tokens=1, loss_tokens=1)
    session.step()
    assert groups(steps(session)) == [[(1, 4, False)]]


@pytest.mark.parametrize("value", [torch.tensor(4), torch.tensor(True)], ids=["count", "bool"])
@pytest.mark.parametrize("name", ["rows", "examples", "epoch"])
def test_a_tensor_given_as_a_count_is_refused_unread(name, value):
    """Reading a device's tensor waits for the device, so none is read."""
    read = []

    class Watched(torch.Tensor):
        def __index__(self):
            read.append(name)
            return 4

        __int__ = __bool__ = __index__

    _, session = start({"rows": 4})
    given = value.as_subclass(Watched)
    with pytest.warns(RuntimeWarning, match=name) as said:
        for _ in range(3):
            session.data([1], **({"epoch": given} if name == "epoch" else {"batch_units": {name: given}}))
    session.step()
    [record] = steps(session)
    [group] = record["batch_units"]["groups"]
    assert not read and len(said) == 1
    assert group["n"] == 3 and group["pass" if name == "epoch" else name] is None


class Joined(DataLoader):
    """Draws two index batches for each batch it gives, as a loader that hands parts of it to other ranks may."""

    def __iter__(self):
        drawn = super().__iter__()
        return (torch.cat(pair)[:2] for pair in zip(drawn, drawn))


def test_a_loader_of_another_type_is_not_known_to_give_a_row_an_index():
    model, session = start({"rows": 4, **FLUSH})
    loop(session, session.watch_loader(Joined(Points(8), batch_size=2)), model)
    assert [[g[:2] for g in one] for one in groups(steps(session))] == [[(2, None)]]


def test_an_end_named_by_a_step_taken_back_is_named_by_the_next(monkeypatch):
    model, session = start({"microbatches": 1})
    for batch in session.watch_loader(DataLoader(Stream(1), batch_size=1)):
        model(batch).sum().backward()
        session.step()
    commit = session._commit_scalars

    def cut(*_, **__):
        monkeypatch.setattr(session, "_commit_scalars", commit)
        raise KeyboardInterrupt

    monkeypatch.setattr(session, "_commit_scalars", cut)
    session.data([1], epoch=0)
    with pytest.raises(KeyboardInterrupt):
        session.step()
    for _ in range(2):
        session.data([1], epoch=0)
        session.step()
    records = steps(session)
    assert [r["step"] for r in records] == [0, 1, 2]
    assert [r["batch_units"].get("ended") for r in records] == [None, ["loader:1"], None]


def test_a_microbatch_of_no_named_pass_does_not_join_one_that_ended():
    _, session = start()
    session.data([1], batch_units={"pass_end": True})
    session.data([2])
    session.data([3])
    session.step()
    session.data([4], epoch=0, batch_units={"pass_end": True})
    session.data([5], epoch=0)
    session.step()
    assert groups(steps(session)) == [[(1, None, True), (2, None, False)], [(2, None, False)]]


def drawn_ahead(loader, size=2):
    """A loader's batches, drawn by a thread of their own up to `size` ahead."""
    held, done = queue.Queue(size), object()

    def draw():
        for batch in loader:
            held.put(batch)
        held.put(done)

    threading.Thread(target=draw, daemon=True).start()
    while (batch := held.get()) is not done:
        yield batch


@pytest.mark.parametrize("before", [False, True], ids=["always", "after a pass drawn by the loop"])
@pytest.mark.parametrize("stated", [False, True])
def test_batches_drawn_on_another_thread_leave_the_count_unknown(stated, before):
    model, session = start({**FLUSH, "rows": 8, "updates": 8 if before else 4})
    loader = DataLoader(Points(32), batch_size=4)
    if before:
        loop(session, session.watch_loader(loader), model)
    held = 0
    for batch in drawn_ahead(session.watch_loader(loader)):
        model(batch).sum().backward()
        held += 1
        if held == 2:
            session.step(microbatches=2) if stated else session.step()
            held = 0
    records = steps(session)
    ahead = records[4:] if before else records
    assert [r["batch_units"]["groups"] for r in ahead] == [[]] * 4
    assert [r.get("microbatches") for r in ahead] == [2 if stated else None] * 4
    found = tq.build_evidence(records)
    assert not [i for i in found["incidents"] if i["kind"] == "batch_plan_mismatch"]
    assert found["batch_plan"]["categories"]["units"]["state"] == "unavailable"


def test_without_a_plan_nothing_is_recorded_and_no_work_is_done(monkeypatch):
    def boom(*_, **__):
        raise AssertionError("called without a plan")

    monkeypatch.setattr("tensorquill.capture.noted", boom)
    monkeypatch.setattr("tensorquill.data.rows_of", boom)
    monkeypatch.setattr("tensorquill.data.one_row_an_index", boom)
    model, session = start(None)
    loop(session, session.watch_loader(DataLoader(Points(), batch_size=2)), model)
    session.data([1], batch_units={"rows": "ignored"})
    session.step()
    records = steps(session)
    assert len(records) == 4 and not any({"batch_plan", "batch_units"} & r.keys() for r in records)


def test_existing_token_counts_are_the_same_with_and_without_a_plan():
    batch = {"input_ids": torch.tensor([[1, 2, 0], [3, 0, 0]]), "labels": torch.tensor([[1, 2, -100], [3, -100, -100]])}
    found = []
    for plan in (None, {"rows": 2}):
        _, session = start(plan)
        session.data([1, 2], batch=batch, pad_token_id=0)
        session.step()
        found.append(steps(session)[0]["data"])
    assert found[0] == found[1] and found[0]["input_tokens"] == 6 and found[0]["pad_tokens"] == 3


def test_a_step_taken_back_leaves_its_microbatches_out():
    model, session = start({"microbatches": 1}, every=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    session.data([1], batch_units={"rows": 1})
    session._step_account.take_back_step()
    session.data([2, 3], batch_units={"rows": 2})
    optimizer.step()
    session.step()
    [record] = steps(session)
    assert groups([record]) == [[(1, 2, False)]] and "batch_plan" in record


def test_the_plan_is_written_again_when_the_attempt_goes_back_to_its_first_step():
    _, session = start({"rows": 1})
    for step in (0, 1, 2, 1, 2, 0, 1):
        session.data([step], batch_units={"rows": 1})
        session.step(step=step)
    assert [(r["step"], "batch_plan" in r) for r in steps(session)] == [
        (0, True), (1, False), (2, False), (1, False), (2, False), (0, True), (1, False)]


def test_updates_done_before_the_session_are_its_starting_step():
    _, session = start({"updates": 9}, start_step=5)
    session.step()
    [record] = steps(session)
    assert record["step"] == 5 and record["batch_plan"]["completed"] == 5
    assert record["batch_units"]["groups"] == [] and "microbatches" not in record


def test_a_resume_state_gives_the_updates_done_before():
    _, session = start({"updates": 9}, every=1)
    for _ in range(3):
        session.step()
    state = {"tensorquill": session.state_dict()}
    session.close()
    _, resumed = start({"updates": 9}, resume_state=state)
    resumed.step()
    [record] = steps(resumed)
    assert (record["step"], record["batch_plan"]["completed"]) == (3, 3)


@pytest.mark.parametrize("plan,said", [
    ([2], "mapping"), ({"micro": 2}, "no key micro"), ({"rows": 0}, "rows"), ({"rows": 2.0}, "rows"),
    ({"updates": True}, "updates"), ({"microbatches": 2}, "tail"), ({"microbatches": 2, "tail": "keep"}, "tail"),
    ({"rows": 2, "scope": "world"}, "scope")])
def test_a_plan_that_cannot_be_meant_raises_before_anything_is_opened(tmp_path, monkeypatch, plan, said):
    monkeypatch.chdir(tmp_path)
    model = torch.nn.Linear(2, 1)
    with pytest.raises(ValueError, match=said):
        tq.init(model, run_id="bad", quiet=True, batch_plan=plan)
    assert not list(tmp_path.iterdir()) and not model._forward_hooks


@pytest.mark.parametrize("plan", [{"microbatches": 4, "tail": "drop", "rows": 3}, {"rows": 8, "examples": 2},
                                  {"microbatches": 1}, {"tail": "flush"}, {}])
def test_a_plan_that_filtering_or_expansion_makes_possible_is_taken(plan):
    assert _batch_plan.checked_plan(plan) == {**plan, "scope": "rank"}


def test_a_disabled_session_takes_both_arguments_and_checks_neither():
    session = tq.init(torch.nn.Linear(2, 1), enabled=False, quiet=True, batch_plan={"no such": 1})
    assert session.data([1], batch_units={"rows": "x"}) is None
    session.close()


def test_the_launch_is_written_once_for_a_job_of_several_ranks(monkeypatch):
    monkeypatch.setattr("tensorquill.capture._world_size", lambda: 2)
    _, session = start({"rows": 1}, every=1)
    monkeypatch.setattr(session, "_launch_for_records", iter([None, "launch-a", "launch-a", "launch-a"]).__next__)
    for step in range(4):
        session.step(step=step)
    records = steps(session)
    assert [r["batch_units"].get("launch") for r in records] == [None, "launch-a", None, None]
    assert records[0]["batch_plan"]["world_size"] == 2


def test_the_launch_is_written_again_with_the_plan_after_a_rollback(monkeypatch):
    monkeypatch.setattr("tensorquill.capture._world_size", lambda: 2)
    _, session = start({"rows": 1}, every=1)
    monkeypatch.setattr(session, "_launch_for_records", lambda: "launch-a")
    for step in (0, 1, 0, 1):
        session.step(step=step)
    records = steps(session)
    assert [("batch_plan" in r, r["batch_units"].get("launch")) for r in records] == [
        (True, "launch-a"), (False, None)] * 2


@pytest.mark.parametrize("raised", [False, True])
def test_the_end_marker_names_the_last_step_written(tmp_path, raised):
    path = tmp_path / "r.rank0.jsonl"
    _, session = start({"updates": 9}, sink=tq.JsonlSink(path))
    try:
        with session:
            for _ in range(5):
                session.step()
            if raised:
                raise KeyError("stop")
    except KeyError:
        pass
    end = read_end_marker(path)
    assert (end["state"], end["outcome"], end["last_step"]) == ("closed", "raised" if raised else "closed", 4)
    assert end["attempt"] == json.loads(path.read_text().splitlines()[-1])["attempt"]


def closing(tmp_path, tail):
    """The end marker and the end a stream is told of a script whose session trains four steps, then does `tail`."""
    path = tmp_path / "r.rank0.jsonl"
    code = ("import sys, torch, tensorquill as tq\n"
            "from tensorquill import capture\n"
            "capture._tell_end = lambda sink, end: print('END', end, flush=True)\n"
            f"s = tq.init(torch.nn.Linear(2, 1), sink=tq.JsonlSink({str(path)!r}), run_id='r', quiet=True,"
            " auto_step=False, heartbeat_seconds=None, batch_plan={'updates': 9})\n"
            "def train(steps=4):\n    for _ in range(steps): s.step()\n" + tail)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    [told] = [line[4:] for line in done.stdout.splitlines() if line.startswith("END ")]
    return read_end_marker(path), ast.literal_eval(told)


@pytest.mark.parametrize("tail", [
    "try:\n    train(); raise RuntimeError('x')\nfinally:\n    s.close()\n",
    "try:\n    train(); raise RuntimeError('x')\nexcept RuntimeError:\n    s.close()\n",
    "with s:\n    train(); raise RuntimeError('x')\n",
], ids=["finally", "except", "with"])
def test_an_exception_in_flight_at_close_is_the_outcome(tmp_path, tail):
    marker, told = closing(tmp_path, tail)
    assert (marker["outcome"], marker["exception"]) == ("raised", "RuntimeError")
    assert told == {"state": "closed", "last_step": 3, "outcome": "raised", "exception": "RuntimeError"}


@pytest.mark.parametrize("error", [MemoryError, StopIteration])
def test_an_exception_from_before_the_session_or_a_loader_s_end_is_not_its_outcome(tmp_path, error):
    path = tmp_path / "r.rank0.jsonl"
    session = None if error is MemoryError else start({"updates": 1}, sink=tq.JsonlSink(path))[1]
    try:
        raise error
    except error:
        session = session or start({"updates": 1}, sink=tq.JsonlSink(path))[1]
        session.step()
        session.close()
    end = read_end_marker(path)
    assert (end["outcome"], end["last_step"]) == ("closed", 0)


@pytest.mark.parametrize("tail", ["train(); sys.exit(1)\n", "train()\n"], ids=["sys.exit", "script ends"])
def test_a_close_at_the_interpreter_s_exit_is_no_verified_clean_end(tmp_path, tail):
    marker, told = closing(tmp_path, tail)
    assert (marker["state"], marker["outcome"], marker["last_step"]) == ("closed", "unknown", 3)
    assert told == {"state": "closed", "last_step": 3, "outcome": "unknown"}
    assert _rank_end(marker) == told, "sent from the file, it says what the stream says"


def test_a_close_the_script_makes_is_a_verified_clean_end(tmp_path):
    marker, told = closing(tmp_path, "train(); s.close()\n")
    assert marker["last_step"] == 3 and told == {"state": "closed", "last_step": 3, "outcome": "closed"}


def test_a_marker_with_no_last_step_reads_as_it_did(tmp_path):
    path = tmp_path / "r.rank0.jsonl"
    _, session = start(None, sink=tq.JsonlSink(path))
    session.close()
    assert "last_step" not in read_end_marker(path)
    assert write_end_marker(path, run_id="r", rank=0, attempt=3)
    assert "last_step" not in json.loads(end_marker_path(path).read_text())
    assert read_end_marker(path)["state"] == "closed"


def test_the_loader_draws_the_same_order_with_a_plan():
    def drawn(plan):
        torch.manual_seed(3)
        _, session = start(plan)
        out = [b[:, 0].tolist() + [torch.rand(()).item()]
               for b in session.watch_loader(DataLoader(Points(), batch_size=2, shuffle=True))]
        session.close()
        return out

    assert drawn(None) == drawn({"rows": 2})


class Text(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return {"input_ids": torch.tensor([index % 7, 1, 2]), "labels": torch.tensor([index % 7, 1, 2])}


class TextStream(IterableDataset):
    def __iter__(self):
        return (Text(5)[i] for i in range(5))


class SharedStream(IterableDataset):
    """Ten samples, each worker its share."""

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        return (Text(10)[i] for i in range(info.id, 10, info.num_workers))


class Embedded(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Embedding(8, 8)

    def forward(self, input_ids, labels=None):
        return {"loss": torch.nn.functional.cross_entropy(self.net(input_ids).flatten(0, 1), labels.flatten())}


def trainer_records(tmp_path, dataset, plan, trained=None, resume=None, **options):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    sink = tq.MemorySink()
    callback = TensorQuillCallback(sink=sink, run_id="hf", quiet=True, batch_plan=plan)
    args = transformers.TrainingArguments(**{"output_dir": str(tmp_path), "report_to": "none", "save_strategy": "no",
                                             "disable_tqdm": True, "use_cpu": True, **options})
    model = Embedded()
    if trained is not None:
        model.register_forward_pre_hook(lambda module, inputs: trained.append(1) if module.training else None)
    trainer = transformers.Trainer(model=model, args=args, train_dataset=dataset, callbacks=[callback])
    trainer.train(resume_from_checkpoint=resume)
    return [r for r in sink.records if r.get("seq") is None]


@pytest.mark.parametrize("stream", [False, True])
def test_a_real_trainer_run_gives_rows_passes_and_ends(tmp_path, stream):
    length = {"max_steps": 3, "per_device_train_batch_size": 1} if stream else {
        "num_train_epochs": 2, "per_device_train_batch_size": 2}
    trained = []
    records = trainer_records(tmp_path, TextStream() if stream else Text(10), {**FLUSH, "rows": 4},
                              trained=trained, gradient_accumulation_steps=2, **length)
    if stream:
        # Trainer releases differ on whether update three flushes the short fetch or draws from the next pass.
        # Count actual training forwards independently of the callback and demand the corresponding exact groups.
        third = {5: [(1, 1, True)], 7: [(1, 1, True), (2, 2, False)]}
        assert groups(records) == [[(2, 2, False)], [(2, 2, False)], third[len(trained)]]
        return
    assert groups(records) == [[(2, 4, False)], [(2, 4, False)], [(1, 2, True)]] * 2
    assert [r["batch_units"]["groups"][0]["pass"] for r in records] == ["loader:1"] * 3 + ["loader:2"] * 3
    assert [r["microbatches"] for r in records] == [2, 2, 1] * 2 and not any("microbatches_noted" in r for r in records)


def test_a_trainer_s_streaming_workers_end_on_short_batches_without_a_fault(tmp_path):
    plan = {"microbatches": 1, "rows": 2}
    records = trainer_records(tmp_path, SharedStream(), plan, max_steps=6, per_device_train_batch_size=2,
                              dataloader_num_workers=2)
    assert [g[0][1] for g in groups(records)] == [2, 2, 2, 2, 1, 1]
    assert {tuple(g["stream"]) for r in records for g in r["batch_units"]["groups"]} == {(2, None)}
    evidence = tq.build_evidence(records)
    assert not [i for i in evidence["incidents"] if i["kind"] == "batch_plan_mismatch"]
    from transformers.data.data_collator import default_data_collator

    loader = DataLoader(SharedStream(), batch_size=2, num_workers=2, collate_fn=default_data_collator)
    _, watched = start(plan)
    loop(watched, itertools.islice(watched.watch_loader(loader), 6), None, every=1)
    _, looped = start(plan)
    prefetched(looped, loader, every=1, updates=6)
    expected = units(records, stream=True)
    assert units(steps(watched), stream=True) == expected and units(steps(looped), stream=True) == expected


def test_lightning_hands_the_plan_on_and_counts_alone_are_known(tmp_path):
    lightning = pytest.importorskip("lightning.pytorch")
    from tensorquill.integrations.lightning import TensorQuillCallback

    class Module(lightning.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Linear(2, 1)

        def training_step(self, batch, _):
            return self.net(batch).sum()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    sink = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lightning.Trainer(max_epochs=1, accumulate_grad_batches=2, accelerator="cpu", logger=False,
                          enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                          default_root_dir=tmp_path, callbacks=[TensorQuillCallback(sink=sink, quiet=True, batch_plan=FLUSH)],
                          ).fit(Module(), DataLoader(Points(), batch_size=2))
    records = [r for r in sink.records if r.get("seq") is None]
    assert [r["microbatches"] for r in records] == [2, 2, 1] and "batch_plan" in records[0]
    assert all(r["batch_units"]["groups"] == [] for r in records)


class Texts(IterableDataset):
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        at, of = (info.id, info.num_workers) if info else (0, 1)
        return iter([{"input_ids": torch.zeros(3, dtype=torch.long)} for _ in range(at, self.n, of)])


@pytest.mark.parametrize("workers, options, expected", [
    (0, {}, [(4, False, None), (4, False, None), (1, True, None)]),
    (3, {}, [(3, False, [3, 1]), (3, False, [3, 1]), (3, True, [3, 1])]),
    (0, {"drop_last": True}, [(4, False, None), (4, True, None)]),
], ids=["no worker", "3 workers", "drop_last"])
def test_a_stream_s_short_batch_is_noted_as_a_worker_s_last(workers, options, expected):
    _, session = start({"microbatches": 1, "rows": 4})
    for _ in session.watch_loader(DataLoader(Texts(9), batch_size=4, num_workers=workers, **options)):
        session.step()
    held = [g for r in steps(session) for g in r["batch_units"]["groups"]]
    assert [(g["rows"], g.get("end", False), g.get("stream")) for g in held] == expected


@pytest.mark.parametrize("every", [1, 2, 50])
def test_a_pass_that_ended_after_the_last_step_is_told_at_the_close(every):
    model, session = start({"microbatches": 2, "tail": "flush"}, every=every)
    for number, batch in enumerate(session.watch_loader(DataLoader(Stream(5), batch_size=1))):
        model(batch).sum().backward()
        if number % 2 or number == 4:
            session.step()
    assert [g[-1][2] for g in groups(steps(session))] == [False, False, True]


def test_a_pass_left_early_is_not_told_as_ended_at_the_close():
    model, session = start({"microbatches": 1})
    for batch in session.watch_loader(DataLoader(Stream(5), batch_size=1)):
        model(batch).sum().backward()
        session.step()
        break
    assert groups(steps(session)) == [[(1, None, False)]]


def test_exhaustion_after_explicit_flush_reaches_the_file_and_sender(tmp_path):
    path = tmp_path / "plan.rank0.jsonl"
    model, session = start(sink=tq.JsonlSink(path))
    for i, batch in enumerate(session.watch_loader(DataLoader(Stream(5), batch_size=1))):
        model(batch).sum().backward()
        if i in (1, 3, 4):
            session.step()
            session.flush()
    session.close()
    assert tq.build_evidence(path)["batch_plan"]["categories"]["grouping"]["state"] == "matched"
    from tensorquill import mcp_source

    assert _rank_end(read_end_marker(path))["batch_pass_end"] == 2
    reader = mcp_source.Source(path)
    assert reader.capture_evidence(path, 0)["batch_plan"]["categories"]["grouping"]["state"] == "matched"
    marker = end_marker_path(path)
    held = json.loads(marker.read_text())
    del held["batch_pass_end"]
    marker.write_text(json.dumps(held))
    assert reader.capture_evidence(path, 0)["batch_plan"]["categories"]["grouping"]["state"] == "unavailable"


# --- A loop that fetches batches ahead of training them: session.loader_pass ---


def recorded(records):
    """What each step's record says of its batches."""
    return [{key: r.get(key) for key in ("step", "data", "microbatches", "batch_plan", "batch_units")} for r in records]


def units(records, stream=False):
    """Each step's number and whole `batch_units` as JSON text, which tells 1 from True and shows every null. A `stream`
    has no sample indices, so none may be counted there."""
    counted = [g["indices"] for r in records for g in r["batch_units"]["groups"]]
    assert not stream or counted == [None] * len(counted), "placeholders were counted as sample indices"
    return [json.dumps([r["step"], r["batch_units"]]) for r in records]


def states(records):
    return {name: held["state"] for name, held in tq.build_evidence(records)["batch_plan"]["categories"].items()}


def prefetched(session, loader, model=None, every=2, skip=0, updates=None, late=False, **fields):
    """Fetch each update's microbatches before any of them is trained, and note each one where it is trained. A short
    fetch says that the loader ran out, or with `late` only the empty one after the last update. `skip` batches were
    trained before a resume, and `updates` stops the loop before the loader runs out."""
    passed, stream = session.loader_pass(loader), isinstance(loader.dataset, IterableDataset)
    indices = None if stream else list(loader.batch_sampler)
    batches = itertools.islice(enumerate(loader), skip, None)
    for _ in itertools.count() if updates is None else range(updates):
        held = list(itertools.islice(batches, every))
        for at, batch in held:
            if model is not None:
                model(batch).sum().backward()
            passed.data(None if stream else indices[at], inputs=batch, batch_index=at, **fields)
        out = len(held) < every and not (late and held)
        if out:
            passed.exhausted()
        if held:
            session.step()
        if out:
            return


def same_records(tmp_path, plan, train):
    """Run `train(session, model, ahead)` twice from the same weights, over a watched loader and fetching ahead. Every
    field of the two files must be the same, its type too. Returns the records of the one that fetched ahead."""
    paths = [tmp_path / name / "plan.rank0.jsonl" for name in ("watched", "prefetched")]
    for ahead, path in enumerate(paths):
        torch.manual_seed(0)
        model, session = start(plan, sink=tq.JsonlSink(path), capture="full", data_wait=True)
        train(session, model, bool(ahead))
        session.close()
    return assert_same_records(paths[1], paths[0])


def test_a_prefetching_loop_records_what_a_loop_over_a_watched_loader_does(tmp_path):
    def train(session, model, ahead):
        loader = DataLoader(Points(), batch_size=2)
        for epoch in range(2):
            if ahead:
                prefetched(session, loader, model, epoch=epoch, shuffle=False, batch_ref=True)
            else:
                loop(session, session.watch_loader(loader, epoch=epoch, batch_refs=True), model)

    rows = same_records(tmp_path, {**FLUSH, "rows": 4}, train)
    assert all(r["layers"] and r["grad_norms"] and r["data"]["microbatches"] and "data_wait" in r for r in rows)
    assert groups(rows) == [[(2, 4, False)], [(2, 4, False)], [(1, 2, True)]] * 2
    assert [r["batch_units"]["groups"][0]["pass"] for r in rows] == ["loader:1"] * 3 + ["loader:2"] * 3


@pytest.mark.parametrize("options", [{}, {"num_workers": 3}, {"drop_last": True}],
                         ids=["no worker", "3 workers", "drop_last"])
def test_a_prefetched_stream_shows_its_workers_ends_as_a_watched_one_does(tmp_path, options):
    def train(session, _, ahead):
        loader = DataLoader(Texts(9), batch_size=4, **options)
        if ahead:
            prefetched(session, loader, every=1, epoch=0, batch_ref=True)
        else:
            loop(session, session.watch_loader(loader, batch_refs=True), None, every=1)

    rows = same_records(tmp_path, {"microbatches": 1, "rows": 4}, train)
    assert units(rows, stream=True) and groups(rows)[-1][0][2]


def test_a_stream_s_placeholders_are_no_indices_and_the_ids_a_loop_gives_are():
    """PyTorch draws one None a place for every batch of a stream, for its short last one too."""
    loader = DataLoader(Texts(9), batch_size=4)
    assert next(iter(loader.batch_sampler)) == [None] * 4
    _, session = start({"microbatches": 1})
    loop(session, session.watch_loader(loader, ids=lambda batch: list(range(len(batch["input_ids"])))), None, every=1)
    passed = session.loader_pass(loader)
    for given in (None, [None] * 4, [7], ["a", "b"], torch.tensor([3, 4, 5])):
        passed.data(given, inputs=ids_collate(4))
        session.step()
        session.data(given, epoch=0)
        session.step()
    counted = [g["indices"] for r in steps(session) for g in r["batch_units"]["groups"]]
    assert counted == [4, 4, 1] + [None] * 4 + [1, 1, 2, 2, 3, 3]


class Shrinking:
    """Sample indices that give their items once, with a length that is what is left of them: 0 once they were read.

    `reads` counts the passes asked of it. Each pass is an iterator of its own: an object that is its own iterator
    has `__iter__` called twice by one comprehension on Python 3.13 (seen on 3.13.9 with PyTorch 2.15.0, Dec 27, 2026),
    which would count one read of the capture as two."""

    def __init__(self, indices):
        self.left, self.reads = list(indices), 0

    def __iter__(self):
        self.reads += 1
        return self._items()

    def _items(self):
        while self.left:
            yield self.left.pop(0)

    def __len__(self):
        return len(self.left)


@pytest.mark.parametrize("once", [iter, Shrinking], ids=["iterator", "sized iterator"])
def test_indices_that_can_be_read_once_count_as_the_list_they_hold(once):
    """PyTorch's map-style fetcher takes any iterable of indices and reads it once. The count is of what was hashed,
    never of what is left after that, and no reference is kept where none is asked for."""
    held = []
    for given in (list, once):
        drawn = [given(indices) for indices in ([7, 9], [2, 4], [1, 3, 5])]
        _, session = start({"rows": 2})
        passed = session.loader_pass(DataLoader(Points(), batch_size=2))
        for indices in drawn[:2]:
            passed.data(indices)
            session.step()
        session.data(drawn[2], batch_units={"rows": 2})
        session.step()
        held.append(steps(session))
    group = {"pass": "loader:1", "n": 1, "rows": 2, "examples": None, "indices": 2}
    assert [g for r in held[1] for g in r["batch_units"]["groups"]] == [
        group, group, {**group, "pass": None, "indices": 3}]
    assert [r["data"]["batch_hash"] for r in held[1]] == [
        tq.batch_hash([7, 9]), tq.batch_hash([2, 4]), tq.batch_hash([1, 3, 5])]
    assert not any("microbatches" in r["data"] for r in held[1])
    assert recorded(held[0]) == recorded(held[1]) and states(held[1])["units"] == "matched"
    assert all(indices.reads == 1 for indices in drawn if isinstance(indices, Shrinking))


@pytest.mark.parametrize("loader", [False, True], ids=["session", "pass"])
@pytest.mark.parametrize("plan, ref", [({"rows": 2}, False), (None, True), (None, False)],
                         ids=["plan", "reference", "hash"])
def test_a_batch_that_draws_its_indices_in_iter_draws_only_once(loader, plan, ref):
    class Draw:
        draws = 0

        def __iter__(self):
            self.draws += 1
            self.items = iter([7, 9] if self.draws == 1 else [2, 4])
            return self

        def __next__(self):
            return next(self.items)

    class DrawList(Draw, list):
        pass

    _, session = start(plan)
    source = session.loader_pass(DataLoader(Points(), batch_size=2)) if loader else session
    batches = [Draw(), DrawList([1, 3])]
    for batch in batches:
        source.data(batch, batch_ref=ref, batch_units={"rows": 2})
        session.step()
    records = steps(session)
    assert [batch.draws for batch in batches] == [1, 1]
    assert [r["data"]["batch_hash"] for r in records] == [tq.batch_hash([7, 9])] * 2
    for record in records:
        if plan:
            assert record["batch_units"]["groups"][0]["indices"] == 2
        if ref:
            assert record["data"]["microbatches"][0]["ref"]["indices"] == [7, 9]
        else:
            assert "microbatches" not in record["data"]


def test_a_loader_found_empty_after_the_flush_ends_its_pass_on_the_next_record():
    model, session = start()
    for _ in range(2):
        prefetched(session, DataLoader(Stream(5), batch_size=1), model, late=True)
    records = steps(session)
    assert groups(records) == [[(2, None, False)], [(2, None, False)], [(1, None, False)],
                               [(2, None, False)], [(2, None, False)], [(1, None, True)]]
    assert [r["batch_units"].get("ended") for r in records] == [None, None, None, ["loader:1"], None, None]
    assert states(records)["grouping"] == "matched"


@pytest.mark.parametrize("every,found", [(2, "matched"), (3, "mismatch")])
def test_a_prefetching_loop_is_held_to_its_plan(every, found):
    model, session = start({**FLUSH, "rows": 4})
    prefetched(session, DataLoader(Points(), batch_size=2), model, every=every)
    held = states(steps(session))
    assert (held["grouping"], held["units"]) == (found, found)


def test_a_batch_fetched_and_never_trained_is_in_no_record():
    _, session = start()
    loader = DataLoader(Points(), batch_size=2)
    passed, fetched = session.loader_pass(loader), list(zip(loader.batch_sampler, loader))
    for at, (indices, batch) in enumerate(fetched[:3]):
        passed.data(indices, inputs=batch, batch_index=at)
        if at:
            session.step()
    assert type(loader.batch_sampler) is BatchSampler, "the loop gives the indices, so no sampler is tapped"
    records = steps(session)
    assert groups(records) == [[(2, 4, False)], [(1, 2, False)]]
    assert not any("ended" in r["batch_units"] for r in records)


def test_training_that_fails_after_the_last_fetch_shows_no_end():
    """The last microbatch and the end of its pass belong to an update that never came."""
    _, session = start()
    loader = DataLoader(Points(6), batch_size=2)
    passed = session.loader_pass(loader)
    with pytest.raises(KeyError), session:
        for at, (indices, batch) in enumerate(zip(loader.batch_sampler, loader)):
            passed.data(indices, inputs=batch, batch_index=at)
            if at == 1:
                session.step()
        passed.exhausted()
        raise KeyError("training failed")
    [record] = steps(session)
    assert groups([record]) == [[(2, 4, False)]] and "ended" not in record["batch_units"]


def test_a_step_taken_back_leaves_its_prefetched_microbatches_out():
    _, session = start({"microbatches": 1})
    passed = session.loader_pass(DataLoader(Points(6), batch_size=2))
    passed.data([0, 1], batch_index=0)
    session._step_account.take_back_step()
    passed.data([2, 3], batch_index=1)
    session.step()
    passed.data([4, 5])
    session._step_account.take_back_step()
    passed.data([4, 5])
    session.step()
    passed.exhausted()
    assert groups(steps(session)) == [[(1, 2, False)], [(1, 2, True)]], "trained again, the last one is recorded"


def test_a_resumed_loop_goes_on_from_its_place_in_the_pass():
    _, session = start(start_step=1)
    prefetched(session, DataLoader(Points(), batch_size=2), skip=2)
    records = steps(session)
    assert groups(records) == [[(2, 4, False)], [(1, 2, True)]]
    assert [r["step"] for r in records] == [1, 2] and records[0]["batch_plan"]["completed"] == 1


def test_the_next_pass_fetched_before_this_one_is_trained_keeps_its_own_count():
    _, session = start({"microbatches": 2, "tail": "carry"})
    loader, trained = DataLoader(Points(6), batch_size=2), itertools.count(1)
    fetched = [(session.loader_pass(loader), list(zip(loader.batch_sampler, loader))) for _ in range(2)]
    for passed, held in fetched:
        for at, (indices, batch) in enumerate(held):
            passed.data(indices, inputs=batch, batch_index=at)
            if next(trained) % 2 == 0:
                session.step()
    records = steps(session)
    assert groups(records) == [[(2, 4, False)], [(1, 2, True), (1, 2, False)], [(2, 4, True)]]
    assert [[g["pass"] for g in r["batch_units"]["groups"]] for r in records] == [
        ["loader:1"], ["loader:1", "loader:2"], ["loader:2"]]
    assert states(records)["grouping"] == "matched"


def test_watched_and_prefetched_passes_of_a_session_share_one_numbering():
    model, session = start()
    loader = DataLoader(Points(4), batch_size=2)
    loop(session, session.watch_loader(loader), model)
    prefetched(session, loader, model)
    loop(session, session.watch_loader(loader), model)
    assert [r["batch_units"]["groups"][0]["pass"] for r in steps(session)] == ["loader:1", "loader:2", "loader:3"]


def test_only_the_pass_trained_last_can_be_said_to_have_ended_and_once():
    _, session = start({"microbatches": 1})
    loader = DataLoader(Stream(9), batch_size=1)
    older, newer, unused, evaluated = (session.loader_pass(loader) for _ in range(4))
    for passed in (older, newer):
        passed.data()
        session.step()
    with session.phase("eval"):
        evaluated.data()
    for passed in (older, unused, evaluated, newer, newer):
        passed.exhausted()
    for _ in range(2):
        session.data(epoch=0)
        session.step()
    assert [r["batch_units"].get("ended") for r in steps(session)] == [None, None, ["loader:2"], None]


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("told", [False, True])
def test_an_end_is_told_only_where_the_last_microbatch_of_its_pass_is_recorded(tmp_path, monkeypatch, told, cut):
    """The first record holds one microbatch where the plan has two. The step after it is taken back, before its end or
    `cut` inside it. It held the last microbatch of the same pass, so no record can hold that pass's end, or, where the
    loader had already run out (`told`), one of the next pass, and the end stays."""
    def interrupted(*_, **__):
        raise KeyboardInterrupt

    found = {}
    for flush, more in itertools.product((False, True), repeat=2):
        path = tmp_path / f"{flush}-{more}" / "plan.rank0.jsonl"
        path.parent.mkdir()
        _, session = start(sink=tq.JsonlSink(path))
        loader = DataLoader(Stream(1 if told else 2), batch_size=1)
        passed, following = session.loader_pass(loader), session.loader_pass(loader)
        passed.data()
        session.step()
        if flush:
            session.flush()
        if told:
            passed.exhausted()
        (following if told else passed).data()
        if cut:
            with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
                patched.setattr(session, "_commit_scalars", interrupted)
                session.step()
        else:
            session._step_account.take_back_step()
        if not told:
            passed.exhausted()
        if more:
            session.data(epoch=0)
            session.data(epoch=0)
            session.step()
        session.close()
        written = [r["batch_units"] for r in map(json.loads, path.read_text().splitlines()) if "batch_units" in r]
        assert len(written) == 1 + more
        said = any("ended" in held or any("end" in g for g in held["groups"]) for held in written)
        found[flush, more] = (states(path)["grouping"], said or "batch_pass_end" in read_end_marker(path))
    assert found == dict.fromkeys(found, ("matched", True) if told else ("unavailable", False)), "by (flush, more)"


def test_batches_another_thread_drew_are_counted_where_the_loop_trains_them():
    _, session = start({**FLUSH, "rows": 8})
    loader = DataLoader(Points(32), batch_size=4)
    passed, indices = session.loader_pass(loader), list(loader.batch_sampler)
    for at, batch in enumerate(drawn_ahead(loader)):
        passed.data(indices[at], inputs=batch, batch_index=at)
        if at % 2:
            session.step()
    records = steps(session)
    assert groups(records) == [[(2, 8, False)]] * 3 + [[(2, 8, True)]]
    held = states(records)
    assert (held["grouping"], held["units"]) == ("matched", "matched")


def test_what_a_loop_states_of_a_prefetched_microbatch_wins_over_what_its_loader_shows():
    _, session = start({"rows": 2})
    passed = session.loader_pass(DataLoader(Points(4), batch_size=2))
    passed.data([0, 1], batch_index=0, batch_units={"rows": 5, "examples": 9, "pass_end": True})
    session.step()
    passed.data([2, 3], batch_index=1, batch_units={"pass_end": False})
    session.step()
    stream = session.loader_pass(DataLoader(Texts(9), batch_size=4))
    stream.data(inputs=ids_collate(4), batch_units={"rows": 2})
    session.step()
    assert [g for r in steps(session) for g in r["batch_units"]["groups"]] == [
        {"pass": "loader:1", "n": 1, "rows": 5, "examples": 9, "indices": 2, "end": True},
        {"pass": "loader:1", "n": 1, "rows": 2, "examples": None, "indices": 2},
        {"pass": "loader:2", "n": 1, "rows": 2, "examples": None, "indices": None},
    ], "the stream gave a whole batch, so fewer rows stated for it do not prove that the stream ended"


@pytest.mark.parametrize("workers,samples,rows,updates,ended,found", [
    (0, 40, 4, [2, 1], False, ("unavailable", "unavailable")),
    (0, 6, 4, [2, 1], True, ("matched", "matched")),
    (2, 64, 8, [2, 2, 2, 2], False, ("matched", "mismatch")),
    (2, 4, 8, [2], True, ("matched", "matched")),
], ids=["no worker, left early", "no worker, ended", "2 workers, left early", "2 workers, ended"])
def test_half_a_stream_s_batch_is_no_proof_that_the_stream_ended(tmp_path, workers, samples, rows, updates, ended,
                                                                 found):
    """A stream's loader gives a short batch only where a worker's share ends. A loop that cuts each batch in two and
    states two rows for each half says nothing of that, so only its own `pass_end` excuses a short update."""
    path = tmp_path / "plan.rank0.jsonl"
    _, session = start({**FLUSH, "rows": rows}, sink=tq.JsonlSink(path))
    loader = DataLoader(Texts(samples), batch_size=4, num_workers=workers)
    passed = session.loader_pass(loader)
    halves = (half for batch in loader for half in batch["input_ids"].split(2))
    stated = [[{"rows": 2}] * count for count in updates]
    if ended:
        stated[-1][-1] = {"rows": 2, "pass_end": True}
    for update in stated:
        for said, half in zip(update, halves):
            passed.data(inputs={"input_ids": half}, batch_units=said)
        session.step()
    session.close()
    assert (next(halves, None) is None) is ended, "the stream has more to give wherever the loop left it early"
    written = [r["batch_units"] for r in map(json.loads, path.read_text().splitlines()) if "batch_units" in r]
    assert [sum(g["n"] for g in held["groups"]) for held in written] == updates
    assert any("end" in g for held in written for g in held["groups"]) is ended
    held = states(path)
    assert (held["grouping"], held["units"]) == found


@pytest.mark.parametrize("workers,samples,rows,updates,ended,found", [
    (0, 40, 4, [2, 1], False, ("unavailable", "unavailable")),
    (0, 40, 8, [2, 2], False, ("matched", "mismatch")),
    (0, 6, 4, [2, 1], True, ("matched", "matched")),
    (2, 64, 4, [2, 1], False, ("unavailable", "unavailable")),
    (2, 64, 8, [2, 2, 2], False, ("matched", "mismatch")),
    (2, 4, 8, [2], True, ("matched", "matched")),
], ids=["no worker, lone half", "no worker, half the rows", "no worker, ended",
        "2 workers, lone half", "2 workers, half the rows", "2 workers, ended"])
def test_halves_at_the_one_place_of_a_stream_s_batch_prove_no_end(tmp_path, workers, samples, rows, updates, ended,
                                                                  found):
    """The same cut with no rows stated: each half has the place of the loader's batch it came from, 0 for the first.
    A place given twice shows that this pass cuts its batches. So no half excuses a short update, nor does one alone in
    the last update. The pass's own `exhausted` does, and so does a worker's short batch that was given whole."""
    path = tmp_path / "plan.rank0.jsonl"
    _, session = start({**FLUSH, "rows": rows}, sink=tq.JsonlSink(path))
    loader = DataLoader(Texts(samples), batch_size=4, num_workers=workers)
    passed = session.loader_pass(loader)
    halves = ((at, half) for at, batch in enumerate(loader) for half in batch["input_ids"].split(2))
    for update, count in enumerate(updates, 1):
        for at, half in itertools.islice(halves, count):
            passed.data(inputs={"input_ids": half}, batch_index=at)
        if ended and update == len(updates):
            passed.exhausted()
        session.step()
    session.close()
    assert (next(halves, None) is None) is ended, "the stream has more to give wherever the loop left it early"
    written = [r for r in map(json.loads, path.read_text().splitlines()) if "batch_units" in r]
    ends = [False] * (len(updates) - 1) + [ended]
    assert groups(written) == [[(count, 2 * count, end)] for count, end in zip(updates, ends)]
    held = states(path)
    assert (held["grouping"], held["units"]) == found


@pytest.mark.parametrize("samples,size,updates,told,ends,found", [
    (8, 2, [2, 1], False, [False, False], ("unavailable", "unavailable")),
    (8, 2, [2, 1, 1], True, [False, False, True], ("mismatch", "mismatch")),
    (8, 2, [2, 2], True, [False, True], ("matched", "matched")),
    (6, 2, [2, 1], True, [False, True], ("matched", "matched")),
    (12, 4, [2, 1], False, [False, True], ("matched", "matched")),
], ids=["three halves", "three halves, then the fourth", "every half", "short last batch", "whole batches"])
def test_halves_at_the_one_place_of_a_map_style_batch_prove_no_end(tmp_path, samples, size, updates, told, ends, found):
    """The last place of a map-style loader shows the end of a pass that gives each batch whole. A place given twice
    shows that this pass cuts its batches: the first half at the last place is then no end, and only `exhausted` tells
    one."""
    path = tmp_path / "plan.rank0.jsonl"
    _, session = start({**FLUSH, "rows": 2 * size}, sink=tq.JsonlSink(path))
    loader = DataLoader(Text(samples), batch_size=4)
    passed = session.loader_pass(loader)
    pieces = ((at, piece) for at, batch in enumerate(loader) for piece in batch["input_ids"].split(size))
    for update, count in enumerate(updates, 1):
        for at, piece in itertools.islice(pieces, count):
            passed.data(inputs={"input_ids": piece}, batch_index=at)
        if told and update == len(updates):
            passed.exhausted()
        session.step()
    session.close()
    assert (next(pieces, None) is None) is ends[-1], "the loader has more to give wherever the loop left it early"
    written = [r for r in map(json.loads, path.read_text().splitlines()) if "batch_units" in r]
    assert groups(written) == [[(count, size * count, end)] for count, end in zip(updates, ends)]
    held = states(path)
    assert (held["grouping"], held["units"]) == found


@pytest.mark.parametrize("cut", [False, True], ids=["taken back", "cut in its commit"])
@pytest.mark.parametrize("first,lost,kept,ended", [
    ([(0, 4)], [(1, 4)], [(1, 4)], True),
    ([(0, 4)], [(1, 2), (1, 2)], [(1, 4)], True),
    ([(0, 2), (0, 2)], [(1, 2)], [(1, 2)], False),
], ids=["whole both times", "halves, then whole", "halves both times"])
def test_a_map_style_pass_is_cut_only_where_a_recorded_step_shows_it(monkeypatch, first, lost, kept, ended, cut):
    """Each microbatch is a place and its rows, of a loader with two batches. `lost` is taken back and `kept` recorded
    instead. The last place given again there is no cut, nor does one count that was itself taken back. A cut in a
    recorded step still costs the last place its proof."""
    def interrupted(*_, **__):
        raise KeyboardInterrupt

    _, session = start()
    passed = session.loader_pass(DataLoader(Text(8), batch_size=4))
    for update in (first, lost, kept):
        for place, rows in update:
            passed.data(inputs=ids_collate(rows), batch_index=place)
        if update is not lost:
            session.step()
        elif cut:
            with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
                patched.setattr(session, "_commit_scalars", interrupted)
                session.step()
        else:
            session._step_account.take_back_step()
    assert groups(steps(session)) == [
        [(len(update), sum(rows for _, rows in update), end)] for update, end in ((first, False), (kept, ended))]


@pytest.mark.parametrize("cut", [False, True], ids=["taken back", "cut in its commit"])
@pytest.mark.parametrize("first,last,proven", [
    ([[0, 1]], [[2]], True),
    ([[0, 1]], [[2], [2]], True),
    ([[0, 1]], [[None], [2]], True),
    ([[0, 1]], [[1], [2]], True),
    ([[0, 1]], [[None], [1], [2]], True),
    ([[None, 1], [0, 1]], [[2]], True),
    ([[0, 1]], [[2], [None]], False),
    ([[None, 1]], [[2], [2]], False),
    ([[None, 1]], [[None], [2]], False),
    ([[0, 0]], [[2], [2]], False),
], ids=["no retry", "same place again", "missing", "repeated", "missing, then repeated", "missing in the first update",
        "missing in the retry", "recorded missing", "recorded missing, then missing", "recorded repeated"])
def test_a_refused_place_costs_a_stream_its_end_only_where_its_step_is_recorded(tmp_path, monkeypatch, first, last,
                                                                                proven, cut):
    """Ten rows by four: the short last batch shows that the stream ran out, but only while the places are in order.
    Each update is tried with each of its lists of places, and every try but the last is taken back. A place missing or
    repeated in one of those costs nothing. One in a recorded step costs the pass its end, whatever is taken back after
    it, until the loop says that the loader ran out."""
    def interrupted(*_, **__):
        raise KeyboardInterrupt

    for exhausted in (False, True):
        path = tmp_path / str(exhausted) / "plan.rank0.jsonl"
        path.parent.mkdir()
        _, session = start({**FLUSH, "rows": 8}, sink=tq.JsonlSink(path))
        loader = DataLoader(Texts(10), batch_size=4)
        passed, batches = session.loader_pass(loader), list(loader)
        for drawn, tries in ((batches[:2], first), (batches[2:], last)):
            for number, places in enumerate(tries, 1):
                for batch, place in zip(drawn, places):
                    passed.data(inputs=batch, batch_index=place)
                if number == len(tries):
                    session.step()
                elif cut:
                    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
                        patched.setattr(session, "_commit_scalars", interrupted)
                        session.step()
                else:
                    session._step_account.take_back_step()
        if exhausted:
            passed.exhausted()
        session.close()
        written = [r for r in map(json.loads, path.read_text().splitlines()) if "batch_units" in r]
        ended = proven or exhausted
        assert groups(written) == [[(2, 8, False)], [(1, 2, ended)]]
        held, found = states(path), "matched" if ended else "unavailable"
        assert (held["grouping"], held["units"]) == (found, found)


def test_a_worker_s_short_batch_counts_again_once_a_refused_place_is_taken_back():
    """Two workers give ten rows as 4, 4, 1 and 1. The rows their last batches lack are known only from places in
    order, and a try that was taken back is no part of that order."""
    loader = DataLoader(Texts(10), batch_size=4, num_workers=2)
    batches = list(loader)
    for refused in ([None, 3], [1, 3], [2, None], [2, 2]):
        _, session = start({**FLUSH, "rows": 8})
        passed = session.loader_pass(loader)
        for drawn, places in ((batches[:2], [0, 1]), (batches[2:], refused), (batches[2:], [2, 3])):
            for batch, place in zip(drawn, places):
                passed.data(inputs=batch, batch_index=place)
            if places is refused:
                session._step_account.take_back_step()
            else:
                session.step()
        records = steps(session)
        assert groups(records) == [[(2, 8, False)], [(2, 2, False)]]
        assert records[1]["batch_units"]["groups"][0]["stream"] == [2, 6], refused
        assert states(records)["units"] == "matched"


NOTE = _batch_plan.BatchNote("loader:9", 4, 4, 4, True)


@pytest.mark.parametrize("ahead,given,wrong", [
    (False, 7, "a mapping, not int"), (False, NOTE, "a mapping, not BatchNote"),
    (True, 7, "a mapping, not int"), (True, [("rows", 4)], "a mapping, not list"),
    (True, NOTE, "a mapping, not BatchNote"), (True, {"rows": "4"}, "a whole number"),
], ids=["session number", "session note", "pass number", "pass pairs", "pass note", "pass text"])
def test_batch_units_that_cannot_be_read_are_refused_with_nothing_in_their_place(ahead, given, wrong):
    """Neither the shape nor the count of indices stands for rows the loop tried to state, and the package's own note is
    no way around the mapping."""
    _, session = start({"rows": 4})
    passed = session.loader_pass(DataLoader(Points(40), batch_size=4)) if ahead else None
    with pytest.warns(RuntimeWarning, match=wrong) as said:
        for at in range(3):
            if ahead:
                passed.data([0, 1, 2, 3], inputs=ids_collate(4), batch_index=at, batch_units=given)
            else:
                session.data([0, 1, 2, 3], batch=ids_collate(4), batch_units=given)
    assert len(said) == 1 and said[0].filename == __file__
    session.step()
    [record] = steps(session)
    assert record["batch_units"]["groups"] == [
        {"pass": "loader:1" if ahead else None, "n": 3, "rows": None, "examples": None, "indices": 12}]


class Unreadable:
    """An object whose class cannot be read, which `isinstance` asks it for. `reads` notes each try."""

    def __init__(self):
        self.reads = []

    @property
    def __class__(self):
        self.reads.append("class")
        raise RuntimeError("no class")


@pytest.mark.parametrize("place", [torch.zeros((), device="meta", dtype=torch.long), True, 1.0, "1",
                                   lambda: weakref.proxy(Points()), Unreadable],
                         ids=["tensor", "bool", "float", "text", "dead proxy", "unreadable class"])
def test_a_place_that_is_no_whole_number_shows_no_end_and_raises_nothing(monkeypatch, place):
    """The loader's second batch is its last. A tensor's value is not read, and the batch's reference holds a place only
    when it is a whole number, with a plan or without."""
    place = place() if callable(place) else place  # made here: pytest asks a parameter for its class
    read = []

    def item(tensor):
        read.append(tensor)
        raise RuntimeError("a meta tensor has no value")

    for plan in (None, FLUSH):
        _, session = start(plan)
        passed = session.loader_pass(DataLoader(Points(4), batch_size=2))
        with warnings.catch_warnings(record=True) as said, monkeypatch.context() as patched:
            warnings.simplefilter("always")
            patched.setattr(torch.Tensor, "item", item)
            passed.data([2, 3], batch_index=place, batch_ref=True)
        session.step()
        passed.data([2, 3], batch_index=1, batch_ref=True)
        session.step()
        records = steps(session)
        assert not read and not said
        assert [mb["ref"] for r in records for mb in r["data"]["microbatches"]] == [
            {"indices": [2, 3]}, {"indices": [2, 3], "batch_index": 1}]
    assert groups(records) == [[(1, 2, False)], [(1, 2, True)]]


def test_a_place_or_indices_left_out_are_not_inferred():
    """The second note of a loader of two batches need not be its last, and a batch size is no count of rows."""
    _, session = start({**FLUSH, "rows": 4})
    loader = DataLoader(Points(4), batch_size=2)
    passed = session.loader_pass(loader)
    for indices, batch in zip(loader.batch_sampler, loader):
        passed.data(indices, inputs=batch)
    session.step()
    passed.data(inputs=torch.zeros(2, 2), batch_index=0)
    session.step()
    assert groups(steps(session)) == [[(2, 4, False)], [(1, None, False)]]


def test_a_note_that_fails_does_not_touch_the_one_after_it():
    """Indices that raise when iterated or counted raise nothing into training. The step's `data` and its groups count
    the same microbatches, and the notes after it read as they do alone."""
    class Broken:
        def __iter__(self):
            raise ValueError("no indices")

    class Uncounted(list):
        @property
        def numel(self):
            raise RuntimeError("no count")

    _, clean = start({"microbatches": 1})
    clean.data([5], epoch=3)
    clean.step()
    [alone] = steps(clean)
    for indices, ref in itertools.product((Broken(), Uncounted([0, 1])), (False, True)):
        _, session = start({"microbatches": 1})
        passed = session.loader_pass(DataLoader(Points(2), batch_size=2))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            passed.data(indices, batch_index=0, batch_ref=ref)
            session.data([5], epoch=3)
        session.step()
        session.data([5], epoch=3)
        session.step()
        first, second = steps(session)
        held = first["batch_units"]["groups"]
        assert held[-1:] == alone["batch_units"]["groups"] and first["data"]["batches"] == sum(g["n"] for g in held)
        assert (second["data"], second["batch_units"]) == (alone["data"], alone["batch_units"])


def test_inputs_are_read_for_their_shape_alone_whatever_iterable_gave_them():
    """No token is counted, and a meta tensor raises when its values are read."""
    inputs, held = {"input_ids": torch.zeros(4, 3, device="meta", dtype=torch.long)}, []
    for ahead in (False, True):
        _, session = start({"rows": 4})
        if ahead:
            passed = session.loader_pass(iter([inputs]))
            passed.data([0, 1, 2, 3], inputs=inputs, batch_index=0)
            passed.exhausted()
        else:
            session.data([0, 1, 2, 3])
        session.step()
        held.append(steps(session))
    assert held[0][0]["data"] == held[1][0]["data"] and groups(held[1]) == [[(1, 4, True)]]


def test_a_pass_without_a_plan_adds_nothing_to_session_data(monkeypatch):
    called = []
    work = ("noted", "add_note", "rows_of", "index_count", "one_row_an_index", "stream_batches", "pass_length")
    for module, name in itertools.product((_batch_plan, tq.capture, tq.data), work):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, lambda *_, name=name, **__: called.append(name))
    batch = {"input_ids": torch.tensor([[1, 2, 0], [3, 0, 0]]), "labels": torch.tensor([[1, 2, -100], [3, -100, -100]])}
    fields, held = {"epoch": 0, "batch": batch, "batch_index": 0, "batch_ref": True, "pad_token_id": 0}, []
    for ahead in (False, True):
        _, session = start(None)
        if ahead:
            passed = session.loader_pass(DataLoader(Points(2), batch_size=2))
            passed.data([0, 1], inputs=batch, **fields)
            passed.exhausted()
        else:
            session.data([0, 1], **fields)
        session.step()
        held.append(recorded(steps(session)))
    assert held[0] == held[1] and held[1][0]["data"]["input_tokens"] == 6 and called == []


def test_a_disabled_session_s_pass_takes_the_same_calls_and_neither_shows_a_plan():
    def shown(passed):
        public = {name: inspect.signature(getattr(passed, name)) for name in dir(passed) if not name.startswith("_")}
        return {name: [(p.name, p.kind, p.default) for p in call.parameters.values()] for name, call in public.items()}

    _, session = start()
    disabled = tq.init(torch.nn.Linear(2, 1), enabled=False, quiet=True, batch_plan=FLUSH)
    real, inert = session.loader_pass(DataLoader(Points(4), batch_size=2)), disabled.loader_pass(object())
    session.close()
    assert shown(real) == shown(inert) and shown(real).keys() == {"data", "exhausted"}
    assert inert.data([1], inputs=object(), batch_index="x", batch_units=7) is None and inert.exhausted() is None


def test_a_pass_does_nothing_once_its_session_is_closed():
    _, session = start()
    loader = DataLoader(Points(4), batch_size=2)
    passed = session.loader_pass(loader)
    passed.data([0, 1], batch_index=0)
    session.step()
    before = copy.deepcopy(steps(session))
    for late in (passed, session.loader_pass(loader)):
        late.data([2, 3], batch_index=1)
        late.exhausted()
    assert steps(session) == before and groups(before) == [[(1, 2, False)]]


@pytest.mark.parametrize("end", ["close", "stop"])
def test_a_pass_that_notes_nothing_does_not_read_its_place(end):
    """A pass kept from before its session closed or stopped, one asked for after that, and a disabled session's."""
    place, loader = Unreadable(), DataLoader(Points(4), batch_size=2)
    reads = place.reads  # an assert that names `place` would have pytest ask for its class
    _, session = start()
    disabled = tq.init(torch.nn.Linear(2, 1), enabled=False, quiet=True, batch_plan=FLUSH)
    kept = session.loader_pass(loader)
    kept.data([0, 1], batch_index=0)
    session.step()
    if end == "close":
        session.close()
    else:
        with pytest.warns(RuntimeWarning, match="planted"):
            session.stop(RuntimeError("planted"))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for passed in (kept, session.loader_pass(loader), disabled.loader_pass(loader)):
            passed.data([2, 3], batch_index=place, batch_ref=True)
            passed.exhausted()
    records = steps(session)
    assert not reads and not said
    assert groups(records) == [[(1, 2, False)]] or (end == "stop" and not records)
