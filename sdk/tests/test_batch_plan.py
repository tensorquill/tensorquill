"""A declared batch plan against real loops: each loop keeps its own count of what it trained, and the evidence must
agree with that count, not with the plan."""
import itertools
import time
from collections import ChainMap, defaultdict
from types import MappingProxyType, SimpleNamespace

import pytest
import torch
import torch._dynamo.testing
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset, Subset

import tensorquill as tq
from tensorquill.evidence_rank import RankJudge
from test_batch_plan_ranks import everywhere

KIND = "batch_plan_mismatch"


class Items(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.tensor([float(i), 1.0])


class Stream(IterableDataset):
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        return (torch.tensor([float(i), 1.0]) for i in range(self.n))


class Loop:
    """A plain training loop with accumulation. `trained` is the loop's own trace: (microbatches, rows) an update."""

    def __init__(self, path, plan, *, scaler=None, **options):
        self.path, self.trained = path, []
        self.model = torch.nn.Linear(2, 1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.scaler, self.held, self.rows = scaler, 0, 0
        options.setdefault("run_id", "plan")
        self.session = tq.init(self.model, sink=tq.JsonlSink(path), batch_plan=plan, every=2, scaler=scaler, quiet=True,
                               system=False, heartbeat_seconds=None, stack_seconds=None, **options)

    def backward(self, batch):
        loss = self.model(batch).pow(2).mean()
        (self.scaler.scale(loss) if self.scaler else loss).backward()
        self.held, self.rows = self.held + 1, self.rows + len(batch)

    def update(self):
        self.trained.append((self.held, self.rows))
        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.clear()

    def clear(self):
        self.optimizer.zero_grad()
        self.held = self.rows = 0

    def epoch(self, loader, every, tail):
        for batch in loader:
            self.backward(batch)
            if self.held == every:
                self.update()
        if self.held and tail == "flush":
            self.update()
        elif tail == "drop":
            self.clear()

    def close(self):
        self.session.close()
        return self.evidence()

    def evidence(self):
        return tq.build_evidence(self.path)


def found(evidence):
    return {(i["category"], i["step"]): (i["planned"], i["observed"]) for i in evidence["incidents"] if i["kind"] == KIND}


def states(evidence):
    return {category: held["state"] for category, held in evidence["batch_plan"]["categories"].items()}


def codes(evidence):
    return {(g["category"], g["check"]) for g in evidence.get("not_checked", ()) if KIND in g.get("kinds", ())}


def counted(path):
    return [(r["microbatches"], sum(g["rows"] for g in r["batch_units"]["groups"])) for r in tq.load_records(path)]


def test_the_declared_plan_is_compared_with_what_was_trained(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 2, "tail": "flush", "rows": 8, "updates": 6})
    loader = DataLoader(Items(20), batch_size=4)
    for _ in range(2):
        loop.epoch(loop.session.watch_loader(loader), 2, "flush")
    evidence = loop.close()
    assert loop.trained == [(2, 8), (2, 8), (1, 4)] * 2 == counted(loop.path)
    assert found(evidence) == {} and codes(evidence) == set()
    assert set(states(evidence).values()) == {"matched"}
    check = evidence["kind_checks"][KIND]
    assert check["value"] == "checked" and check["enough_history"] and evidence["run_state"]["state"] == "healthy"
    assert evidence["batch_plan"]["observed"]["rows"] == 40 and evidence["batch_plan"]["tails"]["legitimate"] == 2


def test_a_dropped_tail_gives_two_whole_groups(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 2, "tail": "drop", "rows": 8})
    for _ in range(3):
        loop.epoch(loop.session.watch_loader(DataLoader(Items(20), batch_size=4)), 2, "drop")
    evidence = loop.close()
    assert loop.trained == [(2, 8), (2, 8)] * 3
    assert found(evidence) == {} and codes(evidence) == set()
    assert states(evidence)["grouping"] == states(evidence)["units"] == "matched"


@pytest.mark.parametrize("workers", [0, 2])
def test_each_planted_fault_is_found_alone_at_its_step(tmp_path, workers):
    def run(name, plan, fault):
        loop = Loop(tmp_path / f"{name}.jsonl", plan)
        for number, batch in enumerate(loop.session.watch_loader(DataLoader(Items(24), batch_size=4, num_workers=workers))):
            loop.backward(batch)
            if loop.held == 2 or (fault == "early" and number == 2):
                loop.update()
                if fault == "extra" and number == 3:
                    loop.update()
        return loop, loop.close()

    plan = {"microbatches": 2, "tail": "flush"}
    loop, early = run("early", plan, "early")
    assert loop.trained[1] == (1, 4)
    assert found(early) == {("grouping", 1): (2, 1)}
    assert early["run_state"]["state"] == "unhealthy"
    _, clean = run("clean", {**plan, "rows": 8, "updates": 3}, None)
    assert found(clean) == {} and set(states(clean).values()) == {"matched"}
    if workers:
        return
    loop, extra = run("extra", plan, "extra")
    assert loop.trained[2] == (0, 0)
    assert found(extra) == {("grouping", 2): (2, 0)}
    _, wrong = run("rows", {**plan, "rows": 6}, None)
    assert found(wrong) == {("units", 0): (6, 8)}


def test_a_tail_is_proven_and_never_by_a_clean_close(tmp_path):
    plan = {"microbatches": 2, "tail": "flush"}

    def run(name, make):
        loop = Loop(tmp_path / f"{name}.jsonl", plan)
        make(loop)
        return loop.close()

    sized = run("sized", lambda loop: loop.epoch(loop.session.watch_loader(DataLoader(Items(5))), 2, "flush"))
    assert states(sized)["grouping"] == "matched"

    def stream(loop):
        for _ in range(2):
            loop.epoch(loop.session.watch_loader(DataLoader(Stream(5), batch_size=1)), 2, "flush")
    streamed = run("stream", stream)
    assert streamed["batch_plan"]["tails"] == {"legitimate": 2, "unresolved": 0}, "the stream ended before each update"
    assert states(streamed)["grouping"] == "matched"

    def stepped_first(loop):
        for _ in range(2):
            for number, batch in enumerate(loop.session.watch_loader(DataLoader(Stream(5), batch_size=1))):
                loop.backward(batch)
                if loop.held == 2 or number == 4:
                    loop.update()
    ahead = run("ahead", stepped_first)
    assert ahead["batch_plan"]["tails"] == {"legitimate": 2, "unresolved": 0}, "the close tells the last end"
    assert codes(ahead) == set() and found(ahead) == {} and ahead["kind_checks"][KIND]["value"] == "checked"

    def left_early(loop):
        for batch in loop.session.watch_loader(DataLoader(Stream(5), batch_size=1)):
            loop.backward(batch)
            loop.update()
            break
    early = run("early", left_early)
    assert codes(early) == {("grouping", "batch_pass_unknown")} and found(early) == {}
    assert early["kind_checks"][KIND]["value"] == "unavailable" and early["run_state"]["state"] == "degraded"

    def sliced(loop):
        loop.epoch(itertools.islice(loop.session.watch_loader(DataLoader(Items(20))), 5), 2, "flush")
    assert codes(run("islice", sliced)) == {("grouping", "batch_pass_unknown")}

    def by_hand(said):
        def make(loop):
            for number in range(3):
                loop.session.data([number], epoch=0, batch_units={"rows": 1, "pass_end": said and number == 2})
                loop.backward(torch.ones(1, 2))
                if number:
                    loop.update()
        return make
    assert states(run("said", by_hand(True)))["grouping"] == "matched"
    assert states(run("unsaid", by_hand(False)))["grouping"] == "unavailable"


def test_a_live_run_waits_and_is_not_degraded(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 1, "updates": 10})
    loop.epoch(loop.session.watch_loader(DataLoader(Items(4))), 1, "flush")
    loop.session.flush()
    deadline = time.monotonic() + 30
    while len(records := tq.load_records(loop.path)) < 4 and time.monotonic() < deadline:
        time.sleep(0.02)
    for evidence in (loop.evidence(), tq.build_evidence(records)):
        check = evidence["kind_checks"][KIND]
        assert (check["value"], check["enough_history"], check["pending"]) == ("checked", False, ["total_updates"])
        assert (check["records"], check["records_needed"]) == (len(records), 10)
        assert evidence["batch_plan"]["categories"]["total_updates"]["waits_for"] == "batch_plan_incomplete_trace"
        assert evidence["run_state"]["state"] == "healthy" and not codes(evidence) and not found(evidence)
    assert found(loop.close()) == {("total_updates", 3): (10, 4)}
    assert found(tq.build_evidence(tq.load_records(loop.path))) == {}, "bare records know no end"


def test_an_exception_before_the_total_is_incomplete_not_a_mismatch(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", {"updates": 10})
    with pytest.raises(RuntimeError):
        with loop.session:
            loop.epoch(loop.session.watch_loader(DataLoader(Items(4))), 1, "flush")
            raise RuntimeError("the loop fell over")
    evidence = loop.evidence()
    assert found(evidence) == {} and codes(evidence) == {("total_updates", "batch_plan_incomplete_trace")}
    assert evidence["kind_checks"][KIND]["value"] == "unavailable" and evidence["run_state"]["state"] == "degraded"


def test_a_skipped_update_is_attempted_and_not_applied(tmp_path):
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0)
    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 1, "updates": 4}, scaler=scaler)
    for number, batch in enumerate(loop.session.watch_loader(DataLoader(Items(4)))):
        loop.backward(batch * (float("inf") if number == 2 else 1.0))
        loop.update()
    evidence = loop.close()
    updates = evidence["batch_plan"]["updates"]
    assert (updates["attempted"], updates["applied"], updates["skipped"], updates["unknown"]) == (4, 3, 1, 0)
    assert states(evidence)["total_updates"] == "matched" and found(evidence) == {}
    plain = Loop(tmp_path / "plain.jsonl", {"updates": 4})
    plain.epoch(plain.session.watch_loader(DataLoader(Items(4))), 1, "flush")
    updates = plain.close()["batch_plan"]["updates"]
    assert (updates["attempted"], updates["applied"], updates["unknown"]) == (4, 0, 4), "no flag is not applied"


@pytest.mark.parametrize("same_run", [True, False])
def test_a_resume_counts_the_prefix_once_and_reports_a_hole(tmp_path, same_run):
    plan = {"microbatches": 1, "updates": 8}

    def run(name, start):
        path = tmp_path / f"{name}.jsonl"
        first = Loop(path, plan)
        first.epoch(first.session.watch_loader(DataLoader(Items(5))), 1, "flush")
        first.session.close()
        second = Loop(path if same_run else tmp_path / f"{name}2.jsonl", plan, start_step=start,
                      run_id="plan" if same_run else "plan2")
        second.epoch(second.session.watch_loader(DataLoader(Items(8 - start))), 1, "flush")
        return second.close()

    for start in (5, 3):
        evidence = run(f"from{start}", start)
        updates = evidence["batch_plan"]["updates"]
        assert (updates["before_session"], updates["attempted"]) == (start, 8)
        assert states(evidence)["total_updates"] == "matched" and found(evidence) == {}
    hole = run("hole", 7)
    if same_run:
        assert codes(hole) == {("total_updates", "batch_plan_steps_missing")} and found(hole) == {}
    else:
        assert states(hole)["total_updates"] == "matched", "a new run holds no record of what came before it"


def test_restored_progress_past_the_plan_contradicts_it(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", {"updates": 3}, start_step=5)
    loop.epoch(loop.session.watch_loader(DataLoader(Items(1))), 1, "flush")
    assert found(loop.close())[("plan_inconsistent", 5)] == (3, 5)


def test_rows_are_never_taken_from_indices_that_may_not_be_rows(tmp_path):
    def run(name, loader, plan, **note):
        loop = Loop(tmp_path / f"{name}.jsonl", {"microbatches": 1, **plan})
        for batch in loop.session.watch_loader(loader):
            loop.backward(batch["input_ids"].float() if isinstance(batch, dict) else batch)
            loop.update()
        return loop.close()

    def filtered(items):
        return torch.stack(items[:-1])

    def packed(items):
        return {"input_ids": torch.stack(items).reshape(1, -1)[:, :2].long()}

    unknown = run("filtered", DataLoader(Items(8), batch_size=4, collate_fn=filtered), {"rows": 4})
    assert codes(unknown) == {("units", "batch_units_unknown")} and found(unknown) == {}
    assert unknown["batch_plan"]["observed"]["rows"] is None and unknown["batch_plan"]["observed"]["indices"] == 8
    one = run("packed", DataLoader(Items(8), batch_size=4, collate_fn=packed), {"rows": 4})
    assert found(one) == {("units", 0): (4, 1)}, "four indices became one physical row"
    nested = run("subset", DataLoader(Subset(Items(9), range(8)), batch_size=4), {"rows": 4})
    assert states(nested)["units"] == "matched"
    examples = run("examples", DataLoader(Items(8), batch_size=4), {"rows": 4, "examples": 4})
    assert codes(examples) == {("units", "batch_units_unknown")}
    assert [g["units"] for g in examples["not_checked"] if g["check"] == "batch_units_unknown"] == [["examples"]]


class Named:
    """A batch that is no mapping: it has `keys` and gives a value by its name, and nothing else."""

    def __init__(self, held):
        self.held = held

    def keys(self):
        return self.held.keys()

    def __getitem__(self, name):
        return self.held[name]


@pytest.mark.parametrize("how", ["record_batch_rows", "data", "watch_loader"])
@pytest.mark.parametrize("kind, names", [
    (defaultdict, ["features"]), (defaultdict, ["features", "input_ids"]), (Named, ["features", "input_ids"]),
    (MappingProxyType, ["features"]), (MappingProxyType, ["features", "input_ids"]),
    (ChainMap, ["features"]), (ChainMap, ["features", "input_ids"]),
    (lambda held: ChainMap(ChainMap({}), held), ["features", "input_ids"]),
], ids=["no key", "own key", "no mapping", "proxy no key", "proxy own key", "chain no key", "chain own key",
        "own key after a chain"])
def test_rows_are_read_only_from_a_key_the_batch_holds(tmp_path, how, kind, names):
    """A `defaultdict` makes the key it is asked for, also through a `MappingProxyType` or a `ChainMap`. The loop's
    batch would change, and four rows be counted where it trained three. A key the batch holds says its rows, also in a
    batch that is no mapping."""
    made, seen = [], []

    def make():
        made.append(1)
        return torch.ones(4, 3)

    def collate(items):
        held = dict.fromkeys(names, torch.stack(items))
        if kind is Named:
            return Named(held)
        held = defaultdict(make, held)
        return held if kind is defaultdict else kind(held)

    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 2, "tail": "flush", "rows": 6})
    loader = DataLoader(Items(12), batch_size=3, collate_fn=collate)
    for batch in loop.session.watch_loader(loader) if how == "watch_loader" else loader:
        loop.backward(batch["features"])
        if how == "data":
            loop.session.data(batch=batch)
        elif how == "record_batch_rows":
            loop.session.record_batch_rows(batch=batch)
            loop.session.record_microbatches(loop.held)
        seen.append(list(batch.keys()))
        if loop.held == 2:
            loop.update()
    evidence = loop.close()
    assert (made, seen, found(evidence)) == ([], [names] * 4, {})
    rows = 6 if "input_ids" in names else None
    groups = [group for record in tq.load_records(loop.path) for group in record["batch_units"]["groups"]]
    assert loop.trained == [(2, 6)] * 2 and [(group["n"], group["rows"]) for group in groups] == [(2, rows)] * 2
    assert states(evidence)["grouping"] == "matched"
    assert states(evidence)["units"] == ("matched" if rows else "unavailable")
    assert codes(evidence) == (set() if rows else {("units", "batch_units_unknown")})


class Refused:
    """Lists `input_ids`, and refuses to give them."""

    def __getitem__(self, name):
        if name == "input_ids":
            raise KeyError(name)
        return super().__getitem__(name)


class First:
    """Gives the first row alone of what it holds."""

    def __getitem__(self, name):
        return super().__getitem__(name)[:1]


class RefusedDict(Refused, dict):
    pass


class RefusedChain(Refused, ChainMap):
    pass


class FirstDict(First, dict):
    pass


class FirstChain(First, ChainMap):
    pass


def behind(held):
    """The two maps of a chain: the first would make the `input_ids` that it lacks and the second holds."""
    return defaultdict(lambda: pytest.fail("a key was made in the loop's batch"), features=held["features"]), held


@pytest.mark.parametrize("how", ["record_batch_rows", "data", "watch_loader"])
@pytest.mark.parametrize("given, wrap", [
    (None, RefusedDict), (2, FirstDict),
    (None, lambda held: MappingProxyType(RefusedDict(held))), (2, lambda held: MappingProxyType(FirstDict(held))),
    (None, RefusedChain), (2, FirstChain),
    (2, lambda held: MappingProxyType(FirstChain(held))),
    (None, lambda held: ChainMap(MappingProxyType(RefusedDict(held)))), (2, lambda held: ChainMap(FirstChain(held))),
    (None, lambda held: FirstChain(*behind(held))), (None, lambda held: MappingProxyType(FirstChain(*behind(held)))),
], ids=["dict refuses", "dict gives one", "proxy refuses", "proxy gives one", "chain refuses", "chain gives one",
        "proxy of a chain", "chain of a proxy", "chain of a chain", "chain behind a maker", "proxy behind a maker"])
def test_rows_a_batch_holds_and_does_not_give_are_never_counted(tmp_path, how, given, wrap):
    """The loop trains on one row of each microbatch. `input_ids` holds four, as many as planned, and a batch asked for
    them refuses, or gives the first. The four, read past its own `__getitem__`, would match the plan. An update's rows
    are those its batches give (`given`), or unknown, and a batch is not asked where that makes a key in it."""
    def collate(items):
        ids = torch.stack(items)
        return wrap({"features": ids[:1], "input_ids": ids})

    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 2, "tail": "flush", "rows": 8})
    loader = DataLoader(Items(16), batch_size=4, collate_fn=collate)
    for batch in loop.session.watch_loader(loader) if how == "watch_loader" else loader:
        loop.backward(batch["features"])
        if how == "data":
            loop.session.data(batch=batch, input_tokens=1)  # with its tokens given, it is read for its rows alone
        elif how == "record_batch_rows":
            loop.session.record_batch_rows(batch=batch)
            loop.session.record_microbatches(loop.held)
        if loop.held == 2:
            loop.update()
    evidence = loop.close()
    rows = [group["rows"] for record in tq.load_records(loop.path) for group in record["batch_units"]["groups"]]
    assert loop.trained == [(2, 2)] * 2 and rows in ([None] * 2, [given] * 2)
    assert states(evidence)["grouping"] == "matched" and states(evidence)["units"] != "matched"
    if rows[0] is None:
        assert found(evidence) == {} and codes(evidence) == {("units", "batch_units_unknown")}


@pytest.mark.parametrize("how", ["record_batch_rows", "data", "watch_loader"])
@pytest.mark.parametrize("size, rows", [(-1, None), (0, 4)], ids=["negative", "zero"])
def test_a_negative_size_leaves_the_rows_unknown_and_zero_is_a_count(tmp_path, how, size, rows):
    """Each update holds a microbatch of four rows and one whose shape says `size`. -1 is no number of rows: those of
    the update are unknown, not three. 0 is one, and four rows stay four."""
    batches = itertools.cycle([{"input_ids": SimpleNamespace(shape=(held, 3))} for held in (4, size)])
    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 2, "tail": "flush", "rows": 4})
    loader = DataLoader(Items(4), collate_fn=lambda items: next(batches))
    for batch in loop.session.watch_loader(loader) if how == "watch_loader" else loader:
        loop.backward(torch.ones(4, 2) * (batch["input_ids"].shape[0] > 0))
        if how == "data":
            loop.session.data(batch=batch)
        elif how == "record_batch_rows":
            loop.session.record_batch_rows(batch=batch)
            loop.session.record_microbatches(loop.held)
        if loop.held == 2:
            loop.update()
    evidence = loop.close()
    groups = [group for record in tq.load_records(loop.path) for group in record["batch_units"]["groups"]]
    assert [(group["n"], group["rows"]) for group in groups] == [(2, rows)] * 2 and found(evidence) == {}
    assert states(evidence)["grouping"] == "matched"
    assert states(evidence)["units"] == ("unavailable" if rows is None else "matched")
    assert codes(evidence) == ({("units", "batch_units_unknown")} if rows is None else set())


def accumulated(path, how, auto=True, **plan):
    """The records of updates of 2, 3 and 2 microbatches of four rows, where 2 are planned. The loop counts them itself.
    It states their rows alone (`rows`), also beside an evaluation's data note (`evaluated`), notes the data of each
    (`data`), or says no more than the count (`count`)."""
    loop = Loop(path, {"microbatches": 2, "rows": 8, **plan}, auto_step=auto)
    for size in (2, 3, 2):
        for _ in range(size):
            loop.backward(torch.ones(4, 2))
            if how == "data":
                loop.session.data(batch_units={"rows": 4})
            elif how != "count":
                loop.session.record_batch_rows(rows=4)
        if how == "evaluated":
            with loop.session.phase("eval"):
                loop.session.data([7])
        if auto:
            loop.session.record_microbatches(loop.held)
        loop.optimizer.step()
        if not auto:
            loop.session.step(microbatches=loop.held)
        loop.clear()
    loop.close()
    return tq.load_records(path)


def of_two_ranks(records):
    """What every reader says of a job whose two ranks each trained as `records` say."""
    return everywhere([
        {**record, "rank": rank, "attempt": 10 + rank, "batch_units": {**record["batch_units"], "launch": "one"},
         **({"batch_plan": {**record["batch_plan"], "world_size": 2}} if "batch_plan" in record else {})}
        for rank in range(2) for record in records], (0, 1))


@pytest.mark.parametrize("auto", [False, True], ids=["step", "optimizer"])
@pytest.mark.parametrize("scope", ["rank", "job"])
@pytest.mark.parametrize("tail", ["drop", "carry"])
@pytest.mark.parametrize("how, trained", [("rows", None), ("evaluated", 0)], ids=["rows alone", "beside an evaluation"])
def test_rows_stated_beside_a_count_hide_no_update_that_is_too_large(tmp_path, how, trained, tail, scope, auto):
    """The count is the loop's own, of what the update trained on: no tail that `drop` discards is in it. The rows add
    what they show to what the count alone shows, and take nothing back."""
    plan = {"tail": tail, "scope": scope}
    bare = accumulated(tmp_path / "count.jsonl", "count", auto, **plan)
    stated = accumulated(tmp_path / "rows.jsonl", how, auto, **plan)
    assert counted(tmp_path / "rows.jsonl") == [(2, 8), (3, 12), (2, 8)]
    assert [record.get("data", {}).get("train_batches") for record in stated] == [trained] * 3
    alone, beside = tq.build_evidence(bare), tq.build_evidence(stated)
    assert found(alone) == {("grouping", 1): (2, 3)} and codes(alone) == {("units", "batch_units_unknown")}
    assert found(beside) == {("grouping", 1): (2, 3), ("units", 1): (8, 12)} and codes(beside) == set()
    across = of_two_ranks(stated)
    assert across == of_two_ranks(bare), "nothing names the samples, so the ranks' rows are not added up"
    assert across["launches"][0]["sums"]["microbatches"] == 14 and not across["incidents"]
    assert [gap["check"] for gap in across["not_checked"]] == ["batch_units_unknown"] * (scope == "job")


@pytest.mark.parametrize("scope", ["rank", "job"])
@pytest.mark.parametrize("tail", ["drop", "carry"])
@pytest.mark.parametrize("kept", [True, False], ids=["train_batches", "no train_batches"])
def test_data_notes_that_name_no_pass_may_still_hold_a_dropped_tail(tmp_path, kept, tail, scope):
    """A loop notes a batch when it draws it, also one whose group it then drops, and a record does not say whether its
    count was made of those notes. An older record with `data` and no `train_batches` does not say either."""
    records = accumulated(tmp_path / "r.jsonl", "data", tail=tail, scope=scope)
    assert [record["data"]["train_batches"] for record in records] == [2, 3, 2]
    for record in () if kept else records:
        del record["data"]["train_batches"]
    evidence, across, unsure = tq.build_evidence(records), of_two_ranks(records), tail == "drop"
    assert found(evidence) == ({} if unsure else {("grouping", 1): (2, 3), ("units", 1): (8, 12)})
    assert codes(evidence) == ({(name, "batch_pass_unknown") for name in ("grouping", "units")} if unsure else set())
    assert across["launches"][0]["sums"]["microbatches"] == (None if unsure else 14) and not across["incidents"]
    assert [gap["check"] for gap in across["not_checked"]] == (
        ["batch_pass_unknown"] * unsure + ["batch_units_unknown"] if scope == "job" else [])


def test_a_sampler_that_pads_a_replica_is_counted_as_trained(tmp_path):
    rows = 0
    for rank in range(2):
        sampler = DistributedSampler(Items(5), num_replicas=2, rank=rank, shuffle=False)
        loop = Loop(tmp_path / f"r{rank}.jsonl", {"microbatches": 1, "rows": 3}, run_id=f"pad{rank}")
        loop.epoch(loop.session.watch_loader(DataLoader(Items(5), batch_size=3, sampler=sampler)), 1, "flush")
        evidence = loop.close()
        assert states(evidence)["units"] == "matched" and loop.trained == [(1, 3)]
        rows += evidence["batch_plan"]["observed"]["rows"]
    assert rows == 6, "the repeated sample was trained, so it is counted"


def test_evaluation_probes_and_dry_passes_are_not_trained(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 2, "tail": "flush", "rows": 2, "updates": 2})
    loader = loop.session.watch_loader(DataLoader(Items(4)))
    with loop.session.not_a_step():
        for batch in loop.session.watch_loader(DataLoader(Items(3))):
            loop.model(batch)
    for batch in loader:
        loop.backward(batch)
        if loop.held == 2:
            loop.update()
        with loop.session.phase("eval"):
            for held_out in loop.session.watch_loader(DataLoader(Items(3))):
                loop.model(held_out)
    evidence = loop.close()
    assert loop.trained == [(2, 2), (2, 2)] and found(evidence) == {} and codes(evidence) == set()
    assert evidence["batch_plan"]["observed"]["microbatches"] == 4


def test_without_a_plan_nothing_is_recorded(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", None)
    loop.epoch(loop.session.watch_loader(DataLoader(Items(4))), 1, "flush")
    evidence = loop.close()
    assert not any(key in record for record in tq.load_records(loop.path) for key in ("batch_plan", "batch_units"))
    assert "batch_plan" not in evidence and evidence["kind_checks"][KIND]["value"] == "not_configured"


@pytest.mark.parametrize("plan", [[], {"microbatch": 2}, {"rows": 0}, {"rows": True}, {"updates": 1.5},
                                  {"microbatches": 2}, {"microbatches": 2, "tail": "keep"}, {"rows": 1, "scope": "all"}])
def test_a_plan_that_cannot_be_read_is_refused_before_anything_is_opened(tmp_path, plan):
    model, sink = torch.nn.Linear(2, 1), tq.JsonlSink(tmp_path / "r.jsonl")
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(ValueError, match="batch_plan"):
        tq.init(model, sink=sink, batch_plan=plan)
    assert sorted(p.name for p in tmp_path.iterdir()) == before and not model._forward_hooks
    sink.close()


def test_a_plan_with_fewer_rows_than_microbatches_is_kept(tmp_path):
    loop = Loop(tmp_path / "r.jsonl", {"microbatches": 3, "tail": "flush", "rows": 2, "examples": 1})
    for rows in (1, 0, 1):
        loop.session.data([0], epoch=0, batch_units={"rows": rows, "examples": rows and int(loop.rows == 0)})
        loop.backward(torch.ones(rows or 1, 2) * bool(rows))
    loop.update()
    evidence = loop.close()
    assert states(evidence)["units"] == states(evidence)["grouping"] == "matched"


def test_a_file_cut_inside_a_record_waits_and_is_never_a_shortfall(tmp_path):
    loop = Loop(tmp_path / "cut.jsonl", {"microbatches": 1, "updates": 4})
    loop.epoch(loop.session.watch_loader(DataLoader(Items(4))), 1, "flush")
    loop.close()
    whole = loop.path.read_bytes()
    assert tq.build_evidence(loop.path)["batch_plan"]["categories"]["total_updates"]["state"] == "matched"
    loop.path.write_bytes(whole[:whole.rstrip().rfind(b"\n") + 40])
    cut = tq.build_evidence(loop.path)
    assert cut["batch_plan"]["categories"]["total_updates"]["state"] != "matched"
    assert not [i for i in cut["incidents"] if i["kind"] == KIND], "the end names a step the file no longer holds"


def test_records_given_in_parts_say_what_the_whole_says(tmp_path):
    loop = Loop(tmp_path / "parts.jsonl", {"microbatches": 2, "tail": "flush", "rows": 2, "updates": 5})
    for _ in range(2):
        loop.epoch(loop.session.watch_loader(DataLoader(Items(5))), 2, "flush")
    loop.close()
    records = tq.load_records(loop.path)
    whole = tq.build_evidence(records)
    for size in (1, 2, 4):
        judge = RankJudge()
        for at in range(0, len(records), size):
            judge.feed(records[at:at + size])
        assert judge.evidence() == whole, size


def test_a_plan_adds_no_recompile_and_no_graph_break(tmp_path):
    """The frames compiled after each batch are those of a session without a plan, all of them at the first batch."""
    def compiled(name, **given):
        torch._dynamo.reset()
        model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Linear(4, 1))
        session = tq.init(model, sink=tq.JsonlSink(tmp_path / f"{name}.jsonl"), run_id=name, every=2, quiet=True, system=False,
                          auto_step=False, **given)
        counts, seen = torch._dynamo.testing.CompileCounter(), []
        model.compile(backend=counts, fullgraph=True)
        for _ in range(2):
            for number, batch in enumerate(session.watch_loader(DataLoader(Items(16), batch_size=4))):
                model(batch).sum().backward()
                seen.append(counts.frame_count)
                if number % 2:
                    session.step()
        session.close()
        return seen

    with_plan = compiled("plan", batch_plan={"microbatches": 2, "tail": "flush", "rows": 8})
    assert with_plan == compiled("bare") and len(with_plan) == 8 and len(set(with_plan)) == 1 and with_plan[0] > 0
    check = tq.build_evidence(tmp_path / "plan.jsonl")
    assert states(check)["grouping"] == states(check)["units"] == "matched"


class Texts(IterableDataset):
    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        return iter([{"input_ids": torch.ones(2, dtype=torch.long)} for _ in range(info.id, 20, info.num_workers)])


def stacked(samples):
    return {"input_ids": torch.stack([one["input_ids"] for one in samples])}


@pytest.mark.parametrize("collate, state", [(None, "matched"), (stacked, "unavailable")], ids=["proven", "own collate"])
def test_workers_that_end_on_short_batches_are_no_fault_of_a_healthy_stream(tmp_path, collate, state):
    loop = Loop(tmp_path / "stream.jsonl", {"microbatches": 1, "rows": 4})
    loader = loop.session.watch_loader(DataLoader(Texts(), batch_size=4, num_workers=3, collate_fn=collate,
                                                  persistent_workers=True))
    for _ in range(2):
        for batch in loader:
            loop.backward(batch["input_ids"].float())
            loop.update()
    evidence = loop.close()
    assert [rows for _, rows in counted(loop.path)] == [4, 4, 4, 3, 3, 2] * 2
    assert states(evidence)["units"] == state and found(evidence) == {}


def test_a_step_that_only_makes_the_optimizer_s_state_is_never_called_a_fault(tmp_path):
    """TorchTitan's `init_optim_state` and DeepSpeed's take one step with zero gradients before the first batch: a step
    before any batch is not known to be a fault, also where a loader is already watched."""
    loop = Loop(tmp_path / "state.jsonl", {"microbatches": 1, "rows": 2})
    loader = loop.session.watch_loader(DataLoader(Items(4), batch_size=2))
    for parameter in loop.model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    loop.optimizer.step()
    loop.epoch(loader, 1, "flush")
    evidence = loop.close()
    assert found(evidence) == {} and ("grouping", "batch_count_unknown") in codes(evidence)
