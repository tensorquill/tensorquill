"""Backward evidence is scoped to a completed training update."""

import math
import sys
import threading
import warnings

import pytest
import torch

import tensorquill as tq


def _train(sink, *, manual=False, planted=True):
    model = torch.nn.Linear(1, 1, bias=False)
    weight = model.weight
    weight.detach().fill_(8)
    opt = torch.optim.SGD(model.parameters(), lr=0.25)
    weights = []
    with tq.init(model, sink=sink, run_id="objective", every=2, auto_step=not manual) as session:
        for i in range(1, 11):
            value = (weight - weight.detach()).sum() + i
            if planted:
                value = value + {3: math.nan, 6: math.inf, 7: -math.inf}.get(i, 0.0)
            contribution = value / 2
            contribution.backward()
            session.record_training_loss(contribution)
            contribution.detach().fill_(400)
            if i % 2 == 0:
                assert weight.grad.item() == 1
                opt.step()
                if manual:
                    session.step()
                if i == 4:
                    session.flush()
                opt.zero_grad()
                weights.append(weight.item())
    return weights


def _values(rows):
    return [(r["step"], str(r["training_loss"]["value"])) for r in rows if "seq" not in r]


def test_training_loss_belongs_to_the_completed_update(monkeypatch):
    from tensorquill import capture

    # An extra synchronous copy for the identified loss would add a host wait on CUDA.
    real = capture._cpu_copy
    copied = []

    def copy(part):
        copied.append((part.device, part.dtype, part.shape))
        return real(part)

    monkeypatch.setattr(capture, "_cpu_copy", copy)
    controls = []
    for identify, log in ((False, False), (True, False), (True, True)):
        copied.clear()
        model = torch.nn.Linear(1, 1)
        with tq.init(model, sink=tq.MemorySink(), auto_step=False) as session:
            for i in range(2):
                session.log({"ordinary": torch.tensor(2.)})
                if identify:
                    session.record_training_loss(torch.tensor(2.), log=log)
                session.step()
        controls.append(list(copied))
    assert controls[1] == controls[2] == controls[0]
    for every in (1, 3):
        controls = []
        for identify in (False, True):
            copied.clear()
            sink = tq.MemorySink()
            with tq.init(model, sink=sink, auto_step=False, every=every) as session:
                if identify:
                    session.record_training_loss(torch.tensor(2.), log=True)
                session.step()
                session.log_after_step({"train/loss": 3}, add=True)
            assert sink.records[0]["scalars"]["train/loss"] == (5 if identify else 3)
            controls.append(list(copied))
        assert controls[1] == controls[0]
    for manual in (False, True):
        for planted in (True, False):
            sink = tq.MemorySink()
            assert _train(sink, manual=manual, planted=planted) == [7.75, 7.5, 7.25, 7, 6.75]
            expected = ["1.5", "nan", "inf", "-inf", "9.5"] if planted else ["1.5", "3.5", "5.5", "7.5", "9.5"]
            assert _values(sink.records) == list(enumerate(expected))
            for row in sink.records:
                assert row["training_loss"]["contributions"] == 2
                assert row["training_loss"]["name"] == "train/loss"


def test_training_loss_is_independent_of_scalar_delivery(monkeypatch):
    from capture_tracker_stand_ins import wandb_stand_in
    from tensorquill.flight_rows import ColumnsNotRead

    tracker = wandb_stand_in(lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    tracker.module.init()
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="loss", auto_step=False, sink=sink, mirror_scalars=True,
                 every=3) as session:
        session.record_training_loss(math.nan)
        tracker.module.log({"train/loss": 17})
        session.record_step(loss=9.)
        session.log_after_step({"train/loss": 23})
        session.log({"train/loss": 31}, step=900)
        session.record_training_loss(1., loss_name="objective")
        with session.phase("eval"):
            session.record_training_loss(12.)
        with session.not_a_step():
            session.record_training_loss(27.)
        session.record_training_loss(2., loss_name="objective")
        session.step()
        session.log_after_step({"objective": math.nan})
        session.log({"half": torch.tensor(1., dtype=torch.float16)})
        session.record_training_loss(torch.tensor(70000.))
        session.step()
        session.record_training_loss(5., loss_name=None)
        session.record_step(loss=99.)
    a, b, c, d = [r for r in sink.records if "seq" not in r]
    scalar, = [r for r in sink.records if "seq" in r]
    assert a["scalars"]["train/loss"] == 23 and tracker.values() == [{"train/loss": 17}]
    assert tq.training_loss(a) == {"value": "nan", "name": "train/loss", "contributions": 1}
    assert tq.training_loss(b) == {"value": 3., "name": "objective", "contributions": 2}
    assert tq.training_loss(c)["value"] == 70000.
    assert d["scalars"]["train/loss"] == 99 and "training_loss" not in d
    assert scalar["step"] == 900 and "training_loss" not in scalar
    scalar["training_loss"] = a["training_loss"]
    invalid = [scalar, d, {"training_loss": {"name": "x", "value": 1, "contributions": True}},
               {"columns_not_read": ColumnsNotRead(extra_json="broken")}]
    assert len({tq.training_loss(r)["reason"] for r in invalid}) == 4
    assert all(tq.training_loss(r)["state"] == "not_checked" for r in invalid)


def test_committed_loss_wins_over_the_tracker_but_respects_explicit_logs(monkeypatch):
    from capture_tracker_stand_ins import wandb_stand_in

    tracker = wandb_stand_in(lambda name, module: monkeypatch.setitem(sys.modules, name, module))
    tracker.module.init()
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="logged", auto_step=False, sink=sink,
                 mirror_scalars=True, every=2) as session:
        for step in range(4):
            tracker.module.log({"objective": 40})
            session.record_training_loss(torch.tensor(2.), loss_name="objective", log=True)
            if step == 1:
                session.log({"objective": 17})
            session.step()
            with session.phase("eval"):
                tracker.module.log({"objective": 60, "validation": 7})
            if step == 2:
                session.log_after_step({"objective": 3, "other": torch.tensor(16777217., dtype=torch.float64)},
                                       add=True)
        tracker.module.log({"objective": 80})
    assert [row["scalars"]["objective"] for row in sink.records] == [2., 17, 5., 2.]
    assert [row["scalars"]["validation"] for row in sink.records] == [7] * 4
    assert sink.records[2]["scalars"]["other"] == 16777217.
    assert [tq.training_loss(row)["value"] for row in sink.records] == [2.] * 4

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="added", auto_step=False, sink=sink, every=2) as session:
        for term in (16777215, 1e40):
            session.record_training_loss(torch.tensor(2.), log=True)
            session.step()
            session.log_after_step({"train/loss": term}, add=True)
    assert [row["scalars"]["train/loss"] for row in sink.records] == [16777217., 1e40]
    assert [tq.training_loss(row)["value"] for row in sink.records] == [2., 2.]


def test_training_loss_isolated_on_error_and_close(monkeypatch):
    from test_session_reads import _Cut, _cut_the_step_end_after_its_number_is_taken

    class Bad:
        def __getattribute__(self, name):
            raise AssertionError("must not inspect this input")

    model = torch.nn.Linear(1, 1)
    with tq.init(model, enabled=False) as disabled:
        disabled.record_training_loss(Bad(), loss_name=Bad())
    sink = tq.MemorySink()
    with warnings.catch_warnings(), tq.init(model, sink=sink, auto_step=False) as s:
        warnings.simplefilter("error")
        for bad in (True, "x", torch.ones(2), torch.ones(1, device="meta"), torch.tensor(1j),
                    torch.sparse_coo_tensor([[0]], [1.], (1,), check_invariants=True)):
            s.record_training_loss(1)
            s.record_training_loss(bad)
            s.record_training_loss(2)
            s.step()
        s.record_training_loss(1)
        s.record_training_loss(2, loss_name="other")
        s.step()
        s.record_training_loss(100)
        s.record_training_loss(None)
        s.record_training_loss(55)
        trace, fired = _cut_the_step_end_after_its_number_is_taken()
        sys.settrace(trace)
        try:
            with pytest.raises(_Cut):
                s.step()
        finally:
            sys.settrace(None)
        assert fired
        s.record_training_loss(1)
        s.record_training_loss(2)
        s.step()
        s.record_training_loss(333)
    assert all("training_loss" not in r for r in sink.records[:-1])
    assert tq.training_loss(sink.records[-1]) == {"name": "train/loss", "value": 3, "contributions": 2}
    s.record_training_loss(Bad())

    written = tq.MemorySink()
    with tq.init(model, sink=written, auto_step=False) as session:
        session.record_training_loss(torch.tensor(100.), log=True)
        session.record_training_loss(None)
        session.step()
        session.record_training_loss(1e40, log=True)
        session.record_training_loss(torch.tensor(0.), log=True)
        session.step()
    assert "scalars" not in written.records[0] and "training_loss" not in written.records[0]
    assert written.records[1]["scalars"]["train/loss"] == tq.training_loss(written.records[1])["value"] == 1e40

    stopping = tq.MemorySink()
    closing = tq.init(model, sink=stopping, auto_step=False)
    closing.record_training_loss(1.)
    original = torch.Tensor.to
    calls = []

    def close_now(tensor, *args, **kwargs):
        if not calls:
            calls.append(True)
            closing.close()
        return original(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "to", close_now)
        closing.record_training_loss(torch.tensor(9.))
    assert calls and closing.closed and not stopping.records

    started, release = threading.Event(), threading.Event()

    class Slow(tq.MemorySink):
        def write(self, rows):
            started.set()
            assert release.wait(15)
            super().write(rows)

    slow = Slow()
    owner = tq.init(model, sink=slow, every=1, auto_step=False)
    try:
        for i in (4, 5):
            owner.record_training_loss(i)
            owner.step()
        assert started.wait(5)
        closer = threading.Thread(target=owner.close)
        closer.start()
        separate = tq.MemorySink()
        with pytest.raises(ValueError, match="train failed"):
            with tq.init(torch.nn.Linear(1, 1), sink=separate, auto_step=False) as other:
                other.record_training_loss(7)
                owner.record_training_loss(101)
                other.step()
                raise ValueError("train failed")
        assert _values(separate.records) == [(0, "7.0")]
    finally:
        release.set()
        owner.close()
    closer.join(10)
    assert _values(slow.records) == [(0, "4.0"), (1, "5.0")]


def test_training_loss_round_trip_and_prefixes(tmp_path, monkeypatch, capsys):
    from tensorquill import flight, judge
    from test_resume_progress import _replay

    path = tmp_path / "objective.rank0.jsonl"
    _train(tq.JsonlSink(path))
    rows = tq.load_records(path, all_attempts=True)
    assert _values(rows) == list(enumerate(["1.5", "nan", "inf", "-inf", "9.5"]))
    _replay(rows)
    old = [{k: v for k, v in r.items() if k != "training_loss"} for r in rows]
    assert "training_loss" not in tq.build_evidence(old)
    _compare_readers(tmp_path, monkeypatch, capsys, old, rows)
    for end, row in enumerate(rows, 1):
        back = flight.row_to_record(flight.record_to_row(row))
        read = tq.training_loss(row)
        assert tq.training_loss(back) == read
        evidence = tq.build_evidence(rows[:end])
        report = judge.report_from_evidence(evidence, attempt=row["attempt"], last_step=end - 1, steps=end)
        expected = {"known": end, "missing": 0, "last": {"step": end - 1, "attempt": row["attempt"], **read}}
        expected["first_non_finite"] = ({"step": 1, "attempt": row["attempt"], "name": "train/loss",
                                         "value": "nan", "contributions": 2} if end >= 2 else None)
        assert report["training_loss"] == evidence["training_loss"] == expected
        _compare_with_unmarked(evidence, tq.build_evidence(old[:end]), fired=end >= 2)
    scalar = {"schema_version": 2, "record": "scalars", "run_id": "objective", "step": 900, "seq": 1, "scalars": {"train/loss": 8},
              "training_loss": rows[-1]["training_loss"]}
    later = {**old[2], "attempt": rows[0]["attempt"] + 1}
    assert tq.build_evidence(rows + [scalar])["training_loss"] == tq.build_evidence(rows)["training_loss"]
    assert [r["step"] for r in tq.load_records(rows + [scalar])] == list(range(5))
    rollback = rows + [scalar, later, rows[-1]]
    _replay(rollback)
    block = tq.build_evidence(rollback)["training_loss"]
    assert block["known"] == 2 and block["missing"] == 1
    assert block["last"]["step"] == 2 and block["last"]["state"] == "not_checked"


def test_training_loss_survives_the_real_store(tmp_path, monkeypatch):
    from _judge_harness import HAS_BINARY, HAS_PYARROW
    from test_resume_progress import _through_store

    if not (HAS_BINARY and HAS_PYARROW):
        pytest.skip("needs the server binary and pyarrow")
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    path = tmp_path / "records/objective.rank0.jsonl"
    path.parent.mkdir()
    _train(tq.JsonlSink(path))
    rows = tq.load_records(path, all_attempts=True)
    _through_store(tmp_path, path, "objective", rows, "training_loss")
    for end, expected in ((2, "nan"), (3, "inf"), (4, "-inf")):
        root = tmp_path / expected
        prefix = root / "records" / path.name
        prefix.parent.mkdir(parents=True)
        prefix.write_text("".join(path.read_text().splitlines(keepends=True)[:end]))
        assert tq.training_loss(rows[end - 1])["value"] == expected
        _through_store(root, prefix, "objective", rows[:end], "training_loss")
    refused = tmp_path / "refused"
    prefix = refused / "records" / path.name
    prefix.parent.mkdir(parents=True)
    with tq.init(torch.nn.Linear(1, 1), run_id="objective", sink=tq.JsonlSink(prefix), auto_step=False) as session:
        session.record_training_loss(True)
        session.step()
    _through_store(refused, prefix, "objective", tq.load_records(prefix), "training_loss")


def _compare_with_unmarked(result, old, *, fired):
    assert not old["incidents"]
    assert "training_loss" not in old
    if fired:
        batch = {"rank": result["rank"], "attempt": result["training_loss"]["first_non_finite"]["attempt"],
                 "step": 1, "step_skipped": None, "microbatches": None, "train_batches": None,
                 "batch_hash": None, "references": [], "incomplete": ["microbatches_unknown", "no_batch_notes",
                                                                      "hash_unavailable", "references_unavailable"]}
        assert result["incidents"] == [{"kind": "non_finite", "class": "invariant", "step": 1,
                                         "batch": batch,
                                         "training_loss": {"name": "train/loss", "value": "nan", "contributions": 2},
                                         "layers": [], "gradients": []}]
        assert result["run_state"]["state"] == "unhealthy"
        assert result["compute_at_risk"]["since_step"] == 1
    else:
        assert not result["incidents"]
    copy = dict(result)
    del copy["training_loss"]
    checks = dict(copy["kind_checks"])
    check = dict(checks["non_finite"])
    assert check["needs"] == old["kind_checks"]["non_finite"]["needs"] + " or training_loss"
    check["needs"] = old["kind_checks"]["non_finite"]["needs"]
    checks["non_finite"] = check
    copy["kind_checks"] = checks
    if fired:
        for key in ("incidents", "run_state", "compute_at_risk"):
            copy[key] = old[key]
    assert copy == old


def _compare_readers(tmp_path, monkeypatch, capsys, old, rows):
    import json
    from tensorquill import evidence, mcp_server
    from tensorquill.trigger import Trigger
    from test_capture_stopped_every_reader import _command

    projections = []
    for records in (old, rows):
        path = tmp_path / "source.rank0.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        out = tmp_path / "evidence.json"
        text = _command(monkeypatch, capsys, str(path), "-o", str(out))
        status = mcp_server.Source(path).open(None)
        assert status["source"]["steps"] == {"first": 0, "last": 4, "records": 5}
        report = json.loads(out.read_text())
        trigger = Trigger("true")
        try:
            trigger.look(report, out, rank=0)
            trigger.look(report, out, rank=0)
            assert len(trigger.deliveries) == (1 if records is rows else 0)
        finally:
            trigger.close()
        both = records + [{**r, "rank": 1} for r in records]
        by_rank = [evidence.build_evidence(both, rank=rank) for rank in (0, 1)]
        assert ("training loss train/loss = nan" in text) == (records is rows)
        projections.append([report, *by_rank])
    for unmarked, marked in zip(*projections):
        _compare_with_unmarked(marked, unmarked, fired=True)
