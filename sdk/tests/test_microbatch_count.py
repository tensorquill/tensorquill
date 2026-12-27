"""How many microbatches each update covered, on its step record as `microbatches`: the count the caller states at
the step call (`session.step(microbatches=n)`, `session.record_step(microbatches=n)`), or else the batches the step's
`data()` notes made while the phase is `"train"`. With neither the record has no count, which reads unknown, never 1.
A count, stated or counted, that differs from the number of the step's notes (`data.batches`, an evaluation's
included) is the one recorded, with the notes' number beside it (`microbatches_noted`), and the evidence's
`microbatches` block lists such steps. An automatic update's count can also be said to be unknown
(`session.record_microbatches("unknown")`): its record has none, and keeps its notes and their number.
"""

from __future__ import annotations

import json

import pytest
import torch
from torch.utils.data import DataLoader

import tensorquill
from tensorquill import evidence as ev
from tensorquill import mcp_render, mcp_server
from tensorquill.flight import record_to_row, row_to_record
from test_batch_plan import Stream, codes, found, of_two_ranks, states
from test_incident_batches import BAD, batch_of, hit
from test_not_a_step import BATCH, DIM, EXPERTS, Model, without_wall_clock
from test_per_block_compile import WIDTH, Block as PerBlock, Stack, _DynamoLog, _entries

ACCUMULATION = {"one": [1, 1, 1, 1], "two": [2, 2, 2, 1], "eight": [8, 8, 3]}
NOT_READ = {"available": False, "reason": "the gradient is read once an update, after its last microbatch"}


def run(counts, *, stated=True, noted="all", steps_by="manual", call="step", evaluate=False, warm_up=False,
        probe=False, sink=None, **options):
    """Update `i` runs `counts[i]` microbatches, a forward and backward each. With `stated` (manual steps) the step
    call gives `microbatches=counts[i]`. `noted`: `"all"` notes each microbatch with `session.data`, None none, a
    list how many of update `i`'s. `evaluate` runs an evaluation forward after each update under
    `phase("eval")`, its batch noted too; `warm_up` a forward and backward before the first update inside
    `not_a_step()`, its batch noted; `probe` a probe forward at every step end. Returns the step records."""
    torch.manual_seed(0)
    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    generator = torch.Generator().manual_seed(1)
    if probe:
        held = torch.randn(BATCH, DIM, generator=torch.Generator().manual_seed(2))
        options = {**options, "probe": lambda m: m(held), "probe_every": 1}
    if sink is None and "endpoint" not in options:
        sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id="micro", sink=sink, every=2, heartbeat_seconds=None, quiet=True,
                               auto_step=steps_by == "auto", routers={"router": EXPERTS}, **options)
    if warm_up:
        with session.not_a_step():
            model(torch.randn(BATCH, DIM, generator=generator)).pow(2).mean().backward()
            session.data(input_tokens=BATCH, loss_tokens=BATCH)
        optimizer.zero_grad(set_to_none=True)
    for i, n in enumerate(counts):
        notes = n if noted == "all" else 0 if noted is None else noted[i]
        for j in range(n):
            (model(torch.randn(BATCH, DIM, generator=generator)).pow(2).mean() / n).backward()
            if j < notes:
                session.data(input_tokens=BATCH, loss_tokens=BATCH)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if steps_by == "manual":
            given = {"microbatches": n} if stated else {}
            (session.step if call == "step" else session.record_step)(**given)
        if evaluate:
            with session.phase("eval"):
                model.eval()
                with torch.no_grad():
                    model(torch.randn(BATCH, DIM, generator=generator))
                session.data(input_tokens=BATCH, loss_tokens=BATCH)
                model.train()
    session.close()
    return [r for r in sink.records if "step" in r and r.get("seq") is None] if sink is not None else []


@pytest.mark.parametrize("call", ["step", "record_step"])
@pytest.mark.parametrize("name", list(ACCUMULATION))
def test_a_count_stated_at_the_step_call_is_on_its_record(name, call):
    """Accumulation over 1, 2 and 8 microbatches, each with a last update of fewer (the end of an epoch)."""
    counts = ACCUMULATION[name]
    records = run(counts, call=call)
    assert [r["microbatches"] for r in records] == counts
    assert not any("microbatches_noted" in r for r in records)


@pytest.mark.parametrize("steps_by", ["manual", "auto"])
@pytest.mark.parametrize("name", list(ACCUMULATION))
def test_with_no_count_stated_it_is_the_steps_data_notes(name, steps_by):
    counts = ACCUMULATION[name]
    records = run(counts, stated=False, steps_by=steps_by)
    assert [r["microbatches"] for r in records] == counts
    assert [r["data"]["batches"] for r in records] == counts


@pytest.mark.parametrize("steps_by", ["manual", "auto"])
def test_with_neither_the_record_has_no_count_so_it_reads_unknown(steps_by):
    records = run(ACCUMULATION["two"], stated=False, noted=None, steps_by=steps_by)
    assert len(records) == 4 and not any("microbatches" in r for r in records)
    assert "microbatches" not in tensorquill.build_evidence(records)


@pytest.mark.parametrize("steps_by", ["manual", "auto"])
def test_an_evaluation_a_warm_up_and_a_probe_add_nothing_to_the_count(steps_by):
    """On the counted path: an evaluation's forward with its batch noted under `phase("eval")`, a warm-up with its
    batch noted inside `not_a_step()`, and a probe forward at each step end."""
    counts = ACCUMULATION["two"]
    records = run(counts, stated=False, steps_by=steps_by, evaluate=True, warm_up=True, probe=True)
    assert [r["microbatches"] for r in records] == counts
    assert all("probe" in r for r in records)


def test_a_stated_count_that_differs_from_the_notes_is_recorded_and_the_notes_listed():
    records = run([2, 2, 2, 2], noted=[2, 1, 2, 0])
    assert [r["microbatches"] for r in records] == [2, 2, 2, 2]
    assert [r.get("microbatches_noted") for r in records] == [None, 1, None, None]
    block = tensorquill.build_evidence(records)["microbatches"]
    assert block == {"known": 4, "unknown": 0, "counts": {"2": 4}, "per_microbatch_gradients": NOT_READ,
                     "noted_differs": {"steps": 1, "first_step": 1, "stated": 2, "noted": 1}}


@pytest.mark.parametrize("stated", [True, False], ids=["stated", "counted"])
def test_an_evaluations_note_on_a_steps_data_is_listed_beside_the_count(stated):
    """An evaluation after each update notes its batch under `phase("eval")`: the next update's `data` holds it, so
    its `data.batches` is 3 against a count of 2, whether the count was stated or counted from the two training notes.
    The record keeps the count and its data the notes; the evidence lists such steps apart (`batches_differ`), and
    no stated count differs from the training notes (`noted_differs`)."""
    records = run([2, 2, 2, 2], stated=stated, evaluate=True)
    assert [r["microbatches"] for r in records] == [2, 2, 2, 2]
    assert [r["data"]["batches"] for r in records] == [2, 3, 3, 3]
    assert [r.get("microbatches_noted") for r in records] == [None] * 4
    block = tensorquill.build_evidence(records)["microbatches"]
    assert block["batches_differ"] == {"steps": 3, "first_step": 1, "count": 2, "batches": 3}
    assert "noted_differs" not in block
    judge = ev.RankJudge(samples=False)
    judge.feed(records[:2])
    judge.feed(records[2:])
    assert judge.evidence()["microbatches"] == block


@pytest.mark.parametrize("stated, noted, data, batches_differ", [
    (3, 2, [2, 3, 3, 3], None),
    (4, 2, [2, 3, 3, 3], {"steps": 3, "first_step": 1, "count": 4, "batches": 3}),
], ids=["evaluation-note-makes-up-the-count", "both-differ"])
def test_a_stated_count_is_compared_with_the_training_notes_whatever_an_evaluation_noted(stated, noted, data,
                                                                                         batches_differ):
    """The loop states a count its training notes do not reach, and an evaluation after each update notes a batch
    too. The stated count is compared with the training notes alone (`microbatches_noted`, `noted_differs`), so an
    evaluation's note that brings the step's notes up to the stated count hides nothing; where the notes of every phase
    differ from both, that is listed too (`batches_differ`)."""
    records = run([stated] * 4, noted=[noted] * 4, evaluate=True)
    assert [r["microbatches"] for r in records] == [stated] * 4
    assert [r["data"]["batches"] for r in records] == data
    assert [r.get("microbatches_noted") for r in records] == [noted] * 4
    block = tensorquill.build_evidence(records)["microbatches"]
    assert block["noted_differs"] == {"steps": 4, "first_step": 0, "stated": stated, "noted": noted}
    assert block.get("batches_differ") == batches_differ


def test_notes_from_an_evaluation_alone_that_number_as_many_as_the_stated_count_are_listed():
    """Only the evaluation's batches are noted, one before each update of one microbatch: `data.batches` equals the
    stated count, and `data.train_batches` of 0 says none of them is the update's. Nothing listed such a step until
    Dec 21, 2026."""
    records = run([1] * 4, noted=None, evaluate=True)
    assert [r["microbatches"] for r in records] == [1] * 4
    assert [r.get("data", {}).get("batches") for r in records] == [None, 1, 1, 1]
    assert [r["data"]["train_batches"] for r in records[1:]] == [0] * 3
    block = tensorquill.build_evidence(records)["microbatches"]
    assert block == {"known": 4, "unknown": 0, "counts": {"1": 4},
                     "batches_differ": {"steps": 3, "first_step": 1, "count": 1, "batches": 1}}


def test_an_update_with_no_forward_reads_zero_when_stated_and_unknown_otherwise():
    stated = run([2, 0, 2])
    assert [r["microbatches"] for r in stated] == [2, 0, 2]
    counted = run([2, 0, 2], stated=False)
    assert [r.get("microbatches", "unknown") for r in counted] == [2, "unknown", 2]


@pytest.mark.parametrize("value,error", [(True, TypeError), (2.0, TypeError), ("2", TypeError),
                                         (torch.tensor(2), TypeError), (-1, ValueError)],
                         ids=["bool", "float", "str", "tensor", "negative"])
@pytest.mark.parametrize("call", ["step", "record_step"])
def test_a_count_that_is_not_a_whole_number_of_zero_or_more_is_refused_at_the_call(call, value, error):
    """Refused from its type and sign alone, as `skipped=` is: a tensor would need a read of the device."""
    session = tensorquill.init(torch.nn.Linear(2, 2), sink=tensorquill.MemorySink(), auto_step=False,
                               heartbeat_seconds=None, quiet=True)
    try:
        with pytest.raises(error, match="microbatches"):
            getattr(session, call)(microbatches=value)
    finally:
        session.close()


def test_a_disabled_session_takes_the_count():
    session = tensorquill.init(torch.nn.Linear(2, 2), enabled=False)
    session.step(microbatches=2)
    session.record_step(microbatches=2)


def test_the_evidence_counts_the_steps_by_their_count_and_the_unknown_and_the_judge_gives_the_same():
    """`build_evidence` and a `RankJudge` fed the records in two parts give the same block; records written
    before the count (no key, a data block with `batches` notwithstanding) count as unknown."""
    records = run([2, 2, 8, 1], stated=False)
    older = [{k: v for k, v in r.items() if k != "microbatches"} for r in run([2, 2], stated=False)]
    for r, step in zip(older, (4, 5)):
        r["step"] = step
    mixed = records + older
    want = tensorquill.build_evidence(mixed)
    assert want["microbatches"] == {"known": 4, "unknown": 2, "counts": {"1": 1, "2": 2, "8": 1},
                                    "per_microbatch_gradients": NOT_READ}
    judge = ev.RankJudge(samples=False)
    judge.feed(mixed[:3])
    judge.feed(mixed[3:])
    assert judge.evidence()["microbatches"] == want["microbatches"]
    assert "microbatches" not in tensorquill.build_evidence(older)


def test_where_an_update_covered_several_microbatches_the_evidence_says_no_gradient_is_read_for_each():
    """The gradient is read once an update, so a run with accumulation lists gradient statistics of each
    microbatch as unavailable with that reason, in `build_evidence` and from a `RankJudge` alike; a run whose
    every update covered one microbatch has nothing to list."""
    several = run([2, 2, 8, 1])
    block = tensorquill.build_evidence(several)["microbatches"]
    assert block["per_microbatch_gradients"] == NOT_READ
    judge = ev.RankJudge(samples=False)
    judge.feed(several)
    assert judge.evidence()["microbatches"]["per_microbatch_gradients"] == NOT_READ
    assert "per_microbatch_gradients" not in tensorquill.build_evidence(run([1, 1, 1, 1]))["microbatches"]


def test_a_scalar_row_is_no_step_and_counts_neither_known_nor_unknown():
    """A record of `log(step=N)` carries `seq` and is never a training step: `build_evidence`, a `RankJudge` and
    `evidence.microbatches` count the step records alone."""
    torch.manual_seed(0)
    model = Model()
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id="micro", sink=sink, every=2, heartbeat_seconds=None, quiet=True,
                               auto_step=False, routers={"router": EXPERTS})
    for step in range(4):
        model(torch.randn(BATCH, DIM)).pow(2).mean().backward()
        session.step(microbatches=1)
        session.log(loss=float(step), step=1000 + step)
    session.close()
    records = list(sink.records)
    assert sum(r.get("seq") is not None for r in records) == 4
    want = {"known": 4, "unknown": 0, "counts": {"1": 4}}
    assert tensorquill.build_evidence(records)["microbatches"] == want
    judge = ev.RankJudge(samples=False)
    judge.feed(records)
    assert judge.evidence()["microbatches"] == want
    assert ev.microbatches(records) == want


def test_the_count_reaches_the_report_the_store_reader_and_the_all_ranks_view(tmp_path):
    from test_judge_report import _read_back, _status_beside

    records = run([2, 2, 2, 1], noted=[2, 1, 2, 1])
    want = tensorquill.build_evidence(records)["microbatches"]
    got, _, report = _read_back(tmp_path, records)
    assert report["microbatches"] == want and got["microbatches"] == want
    folder = tmp_path / "runs" / "micro" / f"rank={report['rank']}"
    _status_beside(folder, report)
    view = ev.all_ranks_evidence(folder.parent)
    assert view["microbatches_by_rank"] == [{"rank": report["rank"], "microbatches": want}]


def _write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_the_cli_and_mcp_give_the_count(tmp_path, monkeypatch):
    import sys

    records = run([2, 2, 8, 1])
    capture = _write(tmp_path / "micro.rank0.jsonl", records)
    out = tmp_path / "evidence.json"
    monkeypatch.setattr(sys, "argv", ["tensorquill", str(capture), "-o", str(out)])
    ev.main()
    assert json.loads(out.read_text())["microbatches"] == {"known": 4, "unknown": 0, "counts": {"1": 1, "2": 2, "8": 1},
                                                         "per_microbatch_gradients": NOT_READ}
    source = mcp_server.Source(capture)
    series = mcp_server.get_series(source, {"kind": "scalar", "name": "microbatches"})
    assert (series["steps"], series["values"]) == ([0, 1, 2, 3], {"value": [2, 2, 8, 1]})
    reply = mcp_server.call_tool(source, 1, {"name": "list_incidents", "arguments": {}})
    answer = json.loads(reply["result"]["content"][0]["text"])
    words, topic = mcp_render.BLOCK_NOTES["microbatches"]  # an MCP answer carries the block's note
    assert answer["microbatches"] == {"known": 4, "unknown": 0, "counts": {"1": 1, "2": 2, "8": 1},
                                      "per_microbatch_gradients": NOT_READ, "note": f"{words} {mcp_render.topic(topic)}"}


def test_records_written_before_the_count_read_as_unknown_in_every_reader(tmp_path):
    older = [{k: v for k, v in r.items() if k != "microbatches"} for r in run([2, 2], stated=False)]
    capture = _write(tmp_path / "micro.rank0.jsonl", older)
    assert "microbatches" not in tensorquill.build_evidence(older)
    source = mcp_server.Source(capture)
    reply = mcp_server.call_tool(source, 1, {"name": "list_incidents", "arguments": {}})
    assert "microbatches" not in json.loads(reply["result"]["content"][0]["text"])
    reply = mcp_server.call_tool(source, 2, {"name": "get_series", "arguments": {"kind": "scalar", "name": "microbatches"}})
    assert reply["result"]["isError"] is True


def test_the_count_travels_in_extra_json_and_comes_back_unchanged():
    """`microbatches` and `microbatches_noted` are no columns of the Arrow schema: each goes in `extra_json` and comes
    back unchanged, so no protocol change is needed."""
    records = run([2, 2, 2, 1], noted=[2, 1, 2, 1])
    assert any("microbatches_noted" in r for r in records)
    for record in records:
        row = record_to_row(record)
        extra = json.loads(row["extra_json"]) if row["extra_json"] else {}
        for key in ("microbatches", "microbatches_noted"):
            assert key not in row
            assert extra.get(key, "-") == record.get(key, "-")
        assert row_to_record(row) == record


def test_the_count_through_a_real_server(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow.flight")
    import test_flight_e2e as e2e

    if e2e.BINARY is None:
        pytest.skip("tensorquill-server is not built (TENSORQUILL_SERVER_BIN)")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    store = tmp_path / "store"
    server = e2e.Server(store)
    try:
        assert run([2, 2, 2, 1], noted=[2, 1, 2, 1], endpoint=server.endpoint) == []
        [written_file] = (tmp_path / "tensorquill-out").glob("micro*.jsonl")
        written = [json.loads(line) for line in written_file.read_text().splitlines()]
        written = [r for r in written if "step" in r and r.get("seq") is None]
        assert [r["microbatches"] for r in written] == [2, 2, 2, 1]
        assert [r.get("microbatches_noted") for r in written] == [None, 1, None, None]
        assert e2e.stored_records(store, "micro") == written
        assert tensorquill.load_records(store / "runs" / "micro") == written
    finally:
        assert server.terminate() == 0


def _compiled(how: str, capture: bool, n: int = 12, steps: int = 3, micro: int = 2):
    """`n` blocks of `test_per_block_compile`'s stack compiled `how` (`"whole"`: `torch.compile` after `init`;
    `"blocks"`: each block's `compile()` before it) with `aot_eager`, `steps` updates of `micro` microbatches each
    noted with `data()` and the count stated. Returns the forward's compiled entries after the first update and at
    the end, the graph breaks and the records."""
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    torch.manual_seed(0)
    model = Stack([PerBlock() for _ in range(n)])
    if how == "blocks":
        for block in model.blocks:
            block.compile(backend="aot_eager")
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, run_id="compiled", sink=sink, every=1, heartbeat_seconds=None, quiet=True,
                               auto_step=False) if capture else None
    runner = torch.compile(model, backend="aot_eager") if how == "whole" else model
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    forward = PerBlock.forward if how == "blocks" else Stack.forward
    first = None
    with _DynamoLog():
        for _ in range(steps):
            for _ in range(micro):
                runner(torch.randn(4, WIDTH)).sum().backward()
                if session is not None:
                    session.data(input_tokens=4, loss_tokens=4)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if session is not None:
                session.step(microbatches=micro)
            if first is None:
                first = _entries(forward)
    if session is not None:
        session.close()
    return {"first": first, "end": _entries(forward), "graph_breaks": dict(torch._dynamo.utils.counters["graph_break"]),
            "records": [r for r in sink.records if "step" in r and r.get("seq") is None]}


@pytest.mark.parametrize("how", ["whole", "blocks"])
def test_the_count_adds_no_compiled_entry_and_no_recompile(how):
    plain = _compiled(how, capture=False)
    counted = _compiled(how, capture=True)
    assert counted["first"] == counted["end"] == plain["end"]
    assert counted["graph_breaks"] == {}
    assert [r["microbatches"] for r in counted["records"]] == [2, 2, 2]


def test_automatic_count_preserves_batch_evidence():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=2) as session:
        session.record_microbatches(1)
        session.record_microbatches(3)
        with session.not_a_step():
            session.record_microbatches(7)
        optimizer.step()
        optimizer.step()
        session.data([8])
        session.record_microbatches(2)
        optimizer.step()
        session.record_microbatches(0)
        optimizer.step()
        session.record_microbatches(4)
        session.record_microbatches(None)
        optimizer.step()
    assert [row.get("microbatches") for row in sink.records] == [3, None, 2, 0, None]
    assert "data" not in sink.records[0]
    assert sink.records[2]["data"]["batches"] == sink.records[2]["microbatches_noted"] == 1
    assert "batch_hash" in sink.records[2]["data"]
    session.record_microbatches(False)
    tensorquill.init(model, enabled=False).record_microbatches(False)


# --- an automatic count that is not known ----------------------------------------------------------

PLAN = {"microbatches": 2, "tail": "flush", "rows": 8, "updates": 3}


def automatic(*updates, plan=None):
    """A plain loop with automatic steps. Each update is what the loop does before its `optimizer.step()`, in turn:
    `"train"` trains on a microbatch of 4 rows and says nothing of it, `"data"` also notes it, `"rows"` also states its
    rows, "eval" notes an evaluation batch, and anything else is given to `record_microbatches`. Returns the step records."""
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, run_id="micro", sink=sink, every=2, heartbeat_seconds=None, quiet=True,
                          batch_plan=plan) as session:
        for update in updates:
            for said in update:
                if said == "eval":
                    with session.phase("eval"):
                        session.data([4])
                    continue
                if said not in ("train", "data", "rows"):
                    session.record_microbatches(said)
                    continue
                model(torch.ones(4, 2)).pow(2).mean().backward()
                if said == "data":
                    session.data([0, 1, 2, 3], batch_units={"rows": 4})
                elif said == "rows":
                    session.record_batch_rows(rows=4)
            optimizer.step()
            optimizer.zero_grad()
    return sink.records


def grouped(records):
    return [[(g["n"], g["rows"]) for g in r["batch_units"]["groups"]] for r in records]


def reevaluated(said, enabled=True):
    """Three updates of one batch each under LBFGS, which evaluates its closure once for the first and the last and
    several times for the second. Every evaluation notes the batch, so the second update has more notes than batches.
    `said` is given to `record_microbatches` before it. Returns the step records, the evaluations of each update and
    the parameters after them."""
    torch.manual_seed(0)
    model, batches, evaluations = torch.nn.Linear(2, 1), torch.randn(3, 4, 2), [0, 0, 0]
    optimizer = torch.optim.LBFGS(model.parameters(), lr=0.1, max_iter=3)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, run_id="micro", sink=sink, every=2, heartbeat_seconds=None, quiet=True,
                          enabled=enabled, batch_plan={"microbatches": 1, "rows": 4, "updates": 3}) as session:
        def evaluate(update):
            optimizer.zero_grad()
            loss = model(batches[update]).pow(2).mean()
            loss.backward()
            evaluations[update] += 1
            session.data([update], input_tokens=8, loss_tokens=8, batch_units={"rows": 4})
            return loss

        for update, most in enumerate((1, 3, 1)):
            optimizer.param_groups[0]["max_iter"] = most
            session.log(loss=float(update))
            if update == 1:
                session.record_microbatches(said)
            optimizer.step(lambda update=update: evaluate(update))
    return sink.records, evaluations, [p.detach().clone() for p in model.parameters()]


def test_a_repeated_closure_s_notes_are_kept_and_are_no_count_where_the_loop_says_it_is_unknown():
    """Counted by its notes, as None leaves it, the second update would hold too many microbatches and rows."""
    records, evaluations, trained = reevaluated("unknown")
    counted, same, _ = reevaluated(None)
    repeats = evaluations[1]
    assert evaluations == same == [1, repeats, 1] and repeats > 1
    assert [r["microbatches"] for r in counted] == evaluations
    assert found(tensorquill.build_evidence(counted)) == {("grouping", 1): (1, repeats), ("units", 1): (4, 4 * repeats)}

    assert [r.get("microbatches", "absent") for r in records] == [1, "absent", 1]
    assert [r.get("microbatches_noted") for r in records] == [None, repeats, None]
    assert grouped(records) == [[(1, 4)], [], [(1, 4)]]
    of_the_count = {"microbatches", "microbatches_noted", "batch_plan", "batch_units"}
    kept, measured = ([{k: v for k, v in r.items() if k not in of_the_count} for r in without_wall_clock(made)]
                      for made in (records, counted))
    assert kept == measured and all(r["grad_norms"] and r["scalars"] for r in kept), "nothing else is lost"
    assert [r["data"]["train_batches"] for r in kept] == evaluations

    evidence = tensorquill.build_evidence(records)
    assert evidence["microbatches"] == {"known": 2, "unknown": 1, "counts": {"1": 2}}
    assert found(evidence) == {} and states(evidence)["grouping"] == states(evidence)["units"] == "unavailable"
    judge = ev.RankJudge(samples=False)
    for record in records:
        judge.feed([record])
    assert [judge.evidence()[key] for key in ("microbatches", "batch_plan")] == [
        evidence[key] for key in ("microbatches", "batch_plan")]
    batch = batch_of(records[1])
    assert (batch["microbatches"], batch["train_batches"]) == (None, repeats)
    assert batch["batch_hash"] == records[1]["data"]["batch_hash"] is not None
    assert batch["incomplete"] == ["microbatches_unknown", "references_unavailable"]
    row = record_to_row(records[1])
    assert not {"microbatches", "microbatches_noted"} & row.keys(), "no column of its own"
    assert "microbatches" not in json.loads(row["extra_json"]) and row_to_record(row) == records[1]

    nothing, off, untouched = reevaluated("unknown", enabled=False)
    assert nothing == [] and off == evaluations and all(torch.equal(a, b) for a, b in zip(untouched, trained))


@pytest.mark.parametrize("said, count, noted", [
    (("unknown",), None, 2), ((5, "unknown"), None, 2), ((None, "unknown"), None, 2),
    (("unknown", None), 2, None), (("unknown", 2), 2, None), (("unknown", 1), 1, 2), (("unknown", 0), 0, 2),
], ids=["unknown", "after a number", "after none", "then none", "then as noted", "then fewer", "then zero"])
def test_the_last_call_before_an_automatic_update_says_its_count(said, count, noted):
    """The update has two data notes. The next one is counted by its own, whatever was said of this one."""
    first, second = automatic(("data", "data", *said), ("data",))
    assert ("microbatches" in first, first.get("microbatches"), first.get("microbatches_noted")) == (
        count is not None, count, noted)
    assert first["data"]["train_batches"] == 2
    assert (second["microbatches"], second.get("microbatches_noted")) == (1, None)


def test_an_unknown_count_with_no_notes_adds_nothing_to_the_record():
    first, second = automatic(("train", "unknown"), ("train", 1))
    assert not {"data", "microbatches", "microbatches_noted"} & first.keys() and second["microbatches"] == 1


@pytest.mark.parametrize("evaluate", [False, True], ids=["no notes", "evaluation only"])
def test_zero_training_notes_are_valid_when_a_planned_count_is_unknown(tmp_path, evaluate):
    whole = ("data", "data")
    middle = ("train", "eval", "unknown") if evaluate else ("train", "unknown")
    records = automatic(whole, middle, whole, plan=PLAN)
    record = row_to_record(record_to_row(records[1]))
    assert record["microbatches_noted"] == 0 and "microbatches" not in record
    batch = batch_of(record)
    assert (batch["microbatches"], batch["train_batches"]) == (None, 0)
    assert batch["incomplete"] == ["microbatches_unknown", "non_training_notes" if evaluate else "no_batch_notes",
                                    "hash_unavailable", "references_unavailable"]
    records[1] = {**record, **BAD}
    judge = ev.RankJudge(samples=False)
    judge.feed(records)
    evidence = judge.evidence()
    assert hit(evidence)["batch"] == batch and not found(evidence)
    saved = ev.write_evidence(evidence, tmp_path / "one.evidence.json")
    [item] = mcp_server.list_incidents(mcp_server.Source(saved), {})["incidents"]
    assert item["batch"] == batch
    for conflict in (dict(microbatches=1), dict(batch_units={}), dict(microbatches_noted=False),
                     dict(data={"batches": 1, "train_batches": 1})):
        assert "invalid_evidence" in batch_of({**record, **conflict})["incomplete"]


@pytest.mark.parametrize("how", ["data", "rows", "train"], ids=["noted", "rows stated", "nothing said"])
@pytest.mark.parametrize("before", ["data", "rows"], ids=["after notes", "after rows"])
def test_a_plan_gets_no_group_and_no_verdict_from_an_unknown_count(before, how):
    """The second update trains on three microbatches where two are planned. With its count unknown it is neither too
    large nor empty, for one rank and for a job of two, and the updates beside it are compared as ever."""
    def trained(**plan):
        whole = (before, before, 2)
        return automatic(whole, (how, how, how, "unknown"), whole, plan={**PLAN, **plan})

    records = trained()
    assert [r.get("microbatches", "absent") for r in records] == [2, "absent", 2]
    assert (records[1].get("microbatches_noted") or 0) == (3 if how == "data" else 0)
    assert grouped(records) == [[(2, 8)], [], [(2, 8)]], "nor do its rows reach the next update"
    evidence = tensorquill.build_evidence(records)
    held = evidence["batch_plan"]
    assert found(evidence) == {} and {category for category, _ in codes(evidence)} == {"grouping", "units"}
    assert states(evidence) == {"grouping": "unavailable", "units": "unavailable", "total_updates": "matched",
                                "plan_inconsistent": "matched"}
    assert [held["categories"][category]["compared"] for category in ("grouping", "units")] == [2, 2]
    assert (held["observed"]["microbatches"], held["observed"]["rows"]) == (None, None), "not known is not 0"
    job = of_two_ranks(trained(scope="job"))
    assert job["incidents"] == [] and job["categories"]["units"]["state"] == "unavailable"
    assert job["launches"][0]["sums"]["microbatches"] is None


@pytest.mark.parametrize("update, count, groups, faults", [
    (("rows", "rows", "unknown", 2), 2, [(2, 8)], {}), (("data", "data", "unknown", None), 2, [(2, 8)], {}),
    (("unknown", 0), 0, [], {("grouping", 1): (2, 0), ("units", 1): (8, 0)}),
], ids=["a number", "none", "zero"])
def test_a_count_given_after_an_unknown_one_is_judged_as_ever(update, count, groups, faults):
    """A number keeps the stated rows, None counts the notes, and zero still says that the update held none."""
    whole = ("data", "data")
    records = automatic(whole, update, whole, plan=PLAN)
    assert records[1]["microbatches"] == count and "microbatches_noted" not in records[1]
    assert grouped(records) == [[(2, 8)], groups, [(2, 8)]]
    evidence = tensorquill.build_evidence(records)
    assert found(evidence) == faults and codes(evidence) == set()


def test_an_update_of_unknown_count_hides_no_pass_that_went_on():
    """The first update holds one microbatch of the two planned, and its pass goes on in the second, whose count is
    unknown. The loader then runs out. That does not show that the pass ended at the first update."""
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, every=2, heartbeat_seconds=None, quiet=True,
                          batch_plan={"microbatches": 2, "tail": "flush"}) as session:
        for size in (1, 2):
            for number, batch in enumerate(session.watch_loader(DataLoader(Stream(2), batch_size=1)), start=1):
                model(batch).pow(2).mean().backward()
                if number % size == 0:
                    if (size, number) == (1, 2):
                        session.record_microbatches("unknown")
                    optimizer.step()
                    optimizer.zero_grad()
    assert [[g["n"] for g in r["batch_units"]["groups"]] for r in sink.records] == [[1], [], [2]]
    evidence = tensorquill.build_evidence(sink.records)
    assert evidence["batch_plan"]["tails"]["legitimate"] == 0
    assert found(evidence) == {} and states(evidence)["grouping"] == "unavailable"


@pytest.mark.parametrize("cut_in", ["_cadence_probe", "_commit_scalars"], ids=["before", "after"])
def test_an_unknown_count_marks_one_update_alone(monkeypatch, cut_in):
    """It is dropped with an update that is cut short, before its count is read or after it. Said inside `not_a_step()`
    or after the close it marks nothing."""
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=2, heartbeat_seconds=None, quiet=True)
    whole = getattr(session, cut_in)

    def cut(*_, **__):
        monkeypatch.setattr(session, cut_in, whole)
        raise KeyboardInterrupt

    def update(*said):
        session.data([1])
        for count in said:
            session.record_microbatches(count)
        optimizer.step()

    monkeypatch.setattr(session, cut_in, cut)
    with pytest.raises(KeyboardInterrupt):
        update("unknown")
    update()
    update("unknown")
    with session.not_a_step():
        session.record_microbatches("unknown")
    update()
    session.close()
    session.record_microbatches("unknown")
    assert [r.get("microbatches") for r in sink.records] == [1, None, 1]


@pytest.mark.parametrize("value", [True, 2.0, "2", "Unknown", torch.tensor(2), -1],
                         ids=["bool", "float", "text", "misspelled", "tensor", "negative"])
def test_an_automatic_count_that_is_neither_a_number_nor_unknown_is_refused(value):
    """The refused call changes nothing: the count given before it stands."""
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, heartbeat_seconds=None, quiet=True) as session:
        session.record_microbatches(3)
        with pytest.raises((TypeError, ValueError), match="microbatches"):
            session.record_microbatches(value)
        optimizer.step()
    assert [r["microbatches"] for r in sink.records] == [3]


def test_a_manual_step_takes_no_unknown_count():
    """It is given a number at the step call or none at all, and `record_microbatches` still says nothing of it."""
    sink = tensorquill.MemorySink()
    session = tensorquill.init(torch.nn.Linear(2, 1), sink=sink, auto_step=False, every=2, heartbeat_seconds=None,
                               quiet=True)
    for call in (session.step, session.record_step):
        session.data([1])
        session.record_microbatches("unknown")
        with pytest.raises(TypeError, match="microbatches"):
            call(microbatches="unknown")
        call()
    session.close()
    assert [(r["microbatches"], r.get("microbatches_noted")) for r in sink.records] == [(1, None)] * 2


def test_record_grads_stays_outside_autograd():
    modes = []

    class Observe(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if any(isinstance(arg, torch.Tensor) for arg in args):
                modes.append(torch.is_grad_enabled())
            return func(*args, **(kwargs or {}))

    model = torch.nn.Linear(2, 1)
    with tensorquill.init(model, auto_step=False, sink=tensorquill.MemorySink()) as session:
        model(torch.ones(2, 2)).sum().backward()
        with torch.enable_grad(), Observe():
            session.record_grads()
            session.record_grads()
        session.step()
    assert modes and not any(modes)
