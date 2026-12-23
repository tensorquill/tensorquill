"""What a session with `init(batch_plan=...)` records: the plan on an attempt's first record, and on every record how
many training microbatches, rows, examples and sample indices its update held, by pass over the data."""
import ast
import itertools
import json
import queue
import subprocess
import sys
import threading
import warnings

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset, Subset

import tensorquill as tq
from tensorquill.send import _rank_end
from tensorquill import _batch_plan
from tensorquill.sink import end_marker_path, read_end_marker, write_end_marker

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


def trainer_records(tmp_path, dataset, plan, trained=None, **options):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    sink = tq.MemorySink()
    callback = TensorQuillCallback(sink=sink, run_id="hf", quiet=True, batch_plan=plan)
    args = transformers.TrainingArguments(output_dir=str(tmp_path), report_to="none", save_strategy="no",
                                          disable_tqdm=True, use_cpu=True, **options)
    model = Embedded()
    if trained is not None:
        model.register_forward_pre_hook(lambda module, inputs: trained.append(1) if module.training else None)
    transformers.Trainer(model=model, args=args, train_dataset=dataset, callbacks=[callback]).train()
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
    records = trainer_records(tmp_path, SharedStream(), {"microbatches": 1, "rows": 2}, max_steps=6,
                              per_device_train_batch_size=2, dataloader_num_workers=2)
    assert [g[0][1] for g in groups(records)] == [2, 2, 2, 2, 1, 1]
    assert {tuple(g["stream"]) for r in records for g in r["batch_units"]["groups"]} == {(2, None)}
    evidence = tq.build_evidence(records)
    assert not [i for i in evidence["incidents"] if i["kind"] == "batch_plan_mismatch"]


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
