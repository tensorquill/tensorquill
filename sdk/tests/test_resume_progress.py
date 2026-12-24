"""Resume at the update the training program restored."""

import pytest
import torch

import tensorquill as tq


def test_resume_uses_the_selected_checkpoint(tmp_path):
    _rollback(tmp_path)


def _rollback(tmp_path):
    path = tmp_path / "rollback.rank0.jsonl"
    saved = tmp_path / "train.pt"
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    with tq.init(model, run_id="rollback", sink=tq.JsonlSink(path), every=37) as session:
        assert session.state_dict() == {"version": 1, "run_id": "rollback", "next_step": 0}
        for i in range(800):
            optimizer.zero_grad()
            model.weight.sum().backward()
            optimizer.step()
            if i == 499:
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "tensorquill": session.state_dict()}
                torch.save(state, saved)
        assert state["tensorquill"]["next_step"] == 500
    checkpoint = torch.load(saved, weights_only=True)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    with tq.init(model, resume_state=checkpoint, sink=tq.JsonlSink(path)) as resumed:
        assert resumed.next_step == 500
        assert resumed.run.run_id == "rollback"
        assert resumed.attempt != session.attempt
        for _ in range(2):
            optimizer.zero_grad()
            model.weight.sum().backward()
            optimizer.step()
    history = tq.load_records(path, all_attempts=True)
    assert [r["step"] for r in history] == [*range(800), 500, 501]
    assert [r["step"] for r in tq.load_records(path)] == list(range(502))
    assert [r["step"] for r in history if "load" in r.get("checkpoint", {})] == [500]
    assert history[-2]["resume_position"] == {"source": "tensorquill", "next_step": 500, "saved_next_step": 500}
    assert "resume_position" not in history[-1]
    return path, history


def test_resume_precedence_and_refusals():
    class Broken(dict):
        def get(self, key, default=None):
            raise RuntimeError("unreadable")

    model = torch.nn.Linear(1, 1)
    saved = {"version": 1, "run_id": "r", "next_step": 500}
    with tq.init(model, enabled=False, resume_state=Broken()) as disabled:
        assert disabled.state_dict() == {}
    for state in (None, Broken(), {}, {"step": 500, "global_step": 500, "epoch": 500},
                  {"model": model.state_dict()}, {"tensorquill": {**saved, "version": 2}},
                  {"tensorquill": {**saved, "run_id": "../r"}}, {"tensorquill": saved},
                  *({"tensorquill": {**saved, "next_step": n}} for n in (-1, True, 1.0, 2**63, torch.tensor(3)))):
        sink = tq.MemorySink()
        with pytest.warns(RuntimeWarning, match="resume position") as warnings:
            with tq.init(model, run_id="other", resume_state=state, sink=sink) as unknown:
                assert unknown.next_step is None and unknown.state_dict() == {}
                unknown.log({"metric": 2}, step=1)
                unknown.step()
        assert not sink.records and len(warnings) == 1
    for source, given, want in (("start_step", {"start_step": 0}, 0), ("start_step", {"start_step": 17}, 17),
                                 ("tensorquill", {}, 500)):
        progress = tq.RestoredProgress(saved, trainer_next_step=499, checkpoint_next_step=498)
        sink = tq.MemorySink()
        with pytest.warns(RuntimeWarning, match="disagree"):
            with tq.init(model, resume_state=progress, sink=sink, auto_step=False, **given) as session:
                assert session.next_step == want
                session.step()
        assert tq.resume_position(sink.records[0]) == {"source": source, "next_step": want, "saved_next_step": 500,
                                                       "trainer_next_step": 499, "checkpoint_next_step": 498,
                                                       "reason": "resume counters disagree"}
    for counter, want in ((499, 499), (None, 498)):
        progress = tq.RestoredProgress(trainer_next_step=counter, checkpoint_next_step=498)
        with tq.init(model, resume_state=progress, sink=tq.MemorySink()) as session:
            assert session.next_step == want
    for bad in (None, {}, {"source": "trainer", "next_step": 4, "trainer_next_step": False},
                {"source": "start_step", "next_step": 4, "attempt": 0}):
        assert tq.resume_position({"step": 50, "resume_position": bad})["state"] == "not_checked"
    corrupt = {"step": 500, "resume_position": {"source": "tensorquill", "next_step": 500, "saved_next_step": 1}}
    assert tq.resume_position(corrupt)["state"] == "not_checked"
    assert any(n["check"] == "resume_position" for n in tq.build_evidence([corrupt])["not_checked"])
    assert saved == {"version": 1, "run_id": "r", "next_step": 500}


def _replay(rows):
    from tensorquill import evidence
    from test_rank_judge import _hold_the_prefix_rule, _text

    assert _hold_the_prefix_rule("progress", rows, sizes=(1, 2)) >= len(rows)
    for end in range(1, len(rows) + 1):
        chunks = [rows[i:min(i + 2, end)] for i in range(0, end, 2)]
        judge = evidence.RankJudge()
        assert judge.feed_all(lambda: iter(chunks)) == "ok"
        assert _text(judge.evidence()) == _text(tq.build_evidence(rows[:end]))


def _restart(path):
    saved = None
    for start, count in ((None, 4), (2, 2)):
        model = torch.nn.Linear(1, 1)
        opts = {} if start is None else {"resume_state": {"model": model.state_dict(), "tensorquill": saved}}
        with tq.init(model, run_id="progress", auto_step=False, sink=tq.JsonlSink(path), **opts) as session:
            for i in range(count):
                session.step()
                if i == 1 and start is None:
                    saved = session.state_dict()
            session.log({"value": 1}, step=900)
    return tq.load_records(path, all_attempts=True, scalars=True)


def test_resume_round_trip_and_prefixes(tmp_path):
    from tensorquill import flight, judge

    rows = _restart(tmp_path / "progress.rank0.jsonl")
    assert [r["step"] for r in rows if "seq" not in r] == [0, 1, 2, 3, 2, 3]
    assert [flight.row_to_record(flight.record_to_row(r)) for r in rows] == rows
    _replay(rows)
    _replay(rows + [rows[0]])
    current = tq.load_records(rows)
    want = {"attempt": current[-1]["attempt"], "step": 2, "next_step": 2, "source": "tensorquill",
            "saved_next_step": 2}
    built = tq.build_evidence(rows)
    assert built["resume_position"] == want
    report = judge.report_from_evidence(built, attempt=want["attempt"], last_step=3, steps=4)
    assert report["resume_position"] == want
    assert "resume_position" not in tq.build_evidence(rows + [{"run_id": "progress", "attempt": 5, "step": 4}])


def test_resume_counts_only_completed_attempts():
    def train(restart):
        sink = tq.MemorySink()
        weights = []
        state = None
        for lo, hi in ([(0, 2), (2, 4)] if restart else [(0, 4)]):
            model = torch.nn.Linear(1, 1, bias=False)
            model.weight.detach().fill_(8)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
            scaler = torch.amp.GradScaler("cpu")
            if lo:
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                scaler.load_state_dict(state["scaler"])
            options = {"resume_state": state} if lo else {}
            with tq.init(model, run_id="r", sink=sink, scaler=scaler, every=3, grads=2, weights=3, **options) as session:
                for i in range(lo, hi):
                    optimizer.zero_grad()
                    count = (2, 2, 2, 1)[i]
                    total = 0
                    for _ in range(count):
                        value = model.weight.sum() / count
                        total += value.detach()
                        scaler.scale(value).backward()
                    session.log({"train/loss": total})
                    if i == 2:
                        model.weight.grad.fill_(float("inf"))
                    scaler.step(optimizer)
                    if i != 2:
                        assert session.state_dict() == {}
                    scaler.update()
                    assert session.state_dict()["next_step"] == i + 1
                    weights.append(model.weight.item())
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scaler": scaler.state_dict(), "tensorquill": session.state_dict()}
        return weights, [(r["step"], r["step_skipped"], r["scalars"]["train/loss"]) for r in sink.records]

    assert train(False) == train(True) == ([7.75, 7.5, 7.5, 7.25],
                                           [(0, False, 8), (1, False, 7.75), (2, True, 7.5), (3, False, 7.5)])


def test_resume_keeps_load_order_and_snapshot_ownership():
    import sys
    import threading
    import warnings
    from test_session_reads import _Cut, _cut_the_step_end_after_its_number_is_taken

    started, release = threading.Event(), threading.Event()

    class Paused(tq.MemorySink):
        def write(self, records):
            started.set()
            assert release.wait(10)
            super().write(records)

    model = torch.nn.Linear(1, 1)
    checkpoint = {"tensorquill": {"run_id": "one", "version": 1, "next_step": 13}, "model": model.state_dict()}
    sink = Paused()
    session = tq.init(model, sink=sink, resume_state=checkpoint, auto_step=False, every=1)
    original = session.state_dict()
    session.state_dict().clear()
    assert session.state_dict() == original == checkpoint["tensorquill"]
    try:
        trace, fired = _cut_the_step_end_after_its_number_is_taken()
        sys.settrace(trace)
        try:
            with pytest.raises(_Cut):
                session.step()
        finally:
            sys.settrace(None)
        assert fired and session.next_step == 13
        session.step()
        session.step()
        assert started.wait(5)
        snapshot = session.state_dict()
        assert snapshot["next_step"] == 15
        closing = threading.Thread(target=session.close)
        closing.start()
        with tq.init(torch.nn.Linear(1, 1), run_id="two", auto_step=False, sink=tq.MemorySink()) as other:
            other.step()
            assert other.state_dict() == {"run_id": "two", "version": 1, "next_step": 1}
    finally:
        release.set()
        session.close()
    closing.join(10)
    assert not closing.is_alive() and session.state_dict() == {}
    assert snapshot["next_step"] == 15 and original["next_step"] == 13
    assert [r["step"] for r in sink.records] == [13, 14]
    assert [r["step"] for r in sink.records if "load" in r.get("checkpoint", {})] == [13]
    assert [r["step"] for r in sink.records if "resume_position" in r] == [13]

    class Unreadable(dict):
        def get(self, key, default=None):
            if key != "tensorquill":
                raise RuntimeError("manifest failed")
            return super().get(key, default)

        def items(self):
            raise RuntimeError("manifest failed")

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    with tq.init(model, run_id="auto", sink=tq.MemorySink()) as auto:
        model.weight.sum().backward()
        trace, fired = _cut_the_step_end_after_its_number_is_taken()
        sys.settrace(trace)
        try:
            with pytest.raises(_Cut):
                optimizer.step()
        finally:
            sys.settrace(None)
        assert fired and auto.state_dict() == {}
        optimizer.step()
        assert auto.state_dict()["next_step"] == 1

    with tq.init(model, auto_step=False, sink=tq.MemorySink()) as manual:
        optimizer.step()
        assert manual.state_dict() == {}
        manual.step()
        assert manual.state_dict()["next_step"] == 1

    seen = tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="original"):
            with tq.init(model, resume_state=Unreadable(checkpoint), sink=seen, auto_step=False) as other:
                other.step()
                raise ValueError("original")
    assert seen.records[0]["resume_position"]["next_step"] == 13


def _through_store(tmp_path, path, run, rows, field):
    from _judge_harness import Served, judged
    from tensorquill import evidence as ev, flight
    from test_judge_worker import _last, _rank_differences
    from test_scalar_store_seams import _Server

    def facts(history):
        return sorted((r.get("attempt"), r["step"], r.get("seq", -1), r.get(field), r.get("checkpoint"))
                      for r in history)

    store = tmp_path / "flight"
    server = _Server(store)
    try:
        for delivery in range(2):
            if delivery:
                flight.offset_path(path).unlink()
            assert flight.send_file(path, server.endpoint, run, 0, timeout=60)
    finally:
        server.close()
    empty = tmp_path / "empty"
    empty.mkdir()
    for folder in (store, tmp_path / "folder"):
        served = Served(tmp_path, path.parent if folder != store else empty, folder)
        try:
            served.wait_for(lambda: judged(served.store, run, {0: _last(rows)}), "training record judged")
            directory = served.store / "runs" / run
            stored = tq.load_records(directory, all_attempts=True, scalars=True)
            assert facts(stored) == facts(rows)
            assert facts(tq.load_records(directory)) == facts(tq.load_records(rows))
            assert _rank_differences(served, run, 0, path) == []
            rank = directory / "rank=0"
            status = ev.read_watchdog(directory / "watchdog.json")
            evidence = ev._report_evidence(rank, ev.read_server_report(rank), status)
            expected = tq.build_evidence(rows)[field]
            assert evidence[field] == expected == served.get(f"/v1/runs/{run}/ranks/0/report")[1][field]
        finally:
            assert served.stop() == 0, served.said()


def test_restored_progress_survives_the_real_store(tmp_path, monkeypatch):
    from _judge_harness import HAS_BINARY, HAS_PYARROW

    if not (HAS_BINARY and HAS_PYARROW):
        pytest.skip("needs the server binary and pyarrow")
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    path = tmp_path / "records" / "progress.rank0.jsonl"
    path.parent.mkdir()
    _through_store(tmp_path, path, "progress", _restart(path), "resume_position")
    root = tmp_path / "rollback"
    (root / "records").mkdir(parents=True)
    path, rows = _rollback(root / "records")
    _through_store(root, path, "rollback", rows, "resume_position")
