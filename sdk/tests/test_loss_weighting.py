"""Compare an explicitly declared training objective with independently measured totals."""

import math

import pytest
import torch

import tensorquill as tq
from tensorquill import evidence as ev


def _row(value, *, step=0, terms=((50., 100), (1800., 900)), **declaration):
    return {"step": step, "rank": 0, "run_id": "loss", "attempt": 1,
            "training_loss": {"name": "nll", "value": value, "contributions": len(terms)},
            "loss_weighting": {"objective": "token_mean", "precision": "float32", "rank_reduction": "local",
                               "terms": [{"loss_sum": s, "target_count": n} for s, n in terms], **declaration}}


def _hits(result):
    return [hit for hit in result.get("incidents", []) + result.get("run_incidents", [])
            if hit["kind"] == "loss_weighting_mismatch"]


def test_independent_sum_exposes_mean_of_means():
    result = tq.build_evidence([_row(1.85), _row(1.25, step=1), _row(1.85, step=2)])
    hit, = _hits(result)
    assert hit["step"] == 1 and hit["class"] == "invariant"
    assert hit["expected"] == 1.85 and hit["observed"] == 1.25
    assert hit["target_count"] == 1000 and hit["loss_sum"] == 1850
    assert hit["tolerance"] == 12 * 2**-23 * 1.85
    assert result["loss_weighting"]["compared"] == 3
    assert result["loss_weighting"]["last"]["step"] == 2
    assert result["kind_checks"]["loss_weighting_mismatch"]["records"] == 3
    assert result["run_state"]["state"] == "unhealthy"


@pytest.mark.parametrize("precision,p", [("float32", 23), ("float64", 52)])
def test_rounding_budget_is_inclusive(precision, p):
    for units in (11, 12, 13):
        row = _row(1 + units * 2**-p, precision=precision, terms=((1., 1), (1., 1)))
        result = tq.build_evidence([row])
        assert bool(_hits(result)) == (units == 13)
        assert result["loss_weighting"]["last"]["tolerance"] == 12 * 2**-p


def test_short_groups_use_actual_terms_and_declared_objective():
    from test_loss_verdict import _all_partitions

    for objective, expected, wrong in (("microbatch_mean", 1.25, 1.85), ("token_mean", 1.85, 1.25)):
        rows = [_row(expected, objective=objective),
                _row(1.25, objective=objective, step=1, terms=((50., 100), (200., 100))),
                dict(_row(wrong, objective=objective, step=2), step_skipped=True)]
        _all_partitions(rows)
        hit, = _hits(tq.build_evidence(rows))
        assert hit["step"] == 2 and hit["step_skipped"] is True and hit["expected"] == expected
        for value, terms, want in ((.625, ((50., 100), (1800., 900)), expected), (1., ((1800., 900),), 2.)):
            assert _hits(tq.build_evidence([_row(value, terms=terms, objective=objective)]))[0]["expected"] == want


def _refusal(result, reason):
    assert not _hits(result)
    check = result["kind_checks"]["loss_weighting_mismatch"]
    assert (check["value"], check["records"], check["reason"]) == ("unavailable", 0, reason)
    assert any(note["reason"] == reason for note in result["not_checked"])


def test_unavailable_is_neither_disagreement_nor_agreement():
    from tensorquill.flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

    invalid = "missing or invalid independent loss sums or target counts"
    nonfinite = "loss weighting inputs are non-finite or out of range"
    undefined = "loss weighting mean is undefined for zero targets"
    scope = "loss weighting objective or rank reduction is missing or unsupported"
    window = "loss weighting contributions do not match the backward window"
    old = tq.build_evidence([{"step": 1}])
    assert "loss_weighting" not in old
    assert old["kind_checks"]["loss_weighting_mismatch"]["value"] == "not_configured"
    for row, reason in [
        (dict(_row(0), **{COLUMNS_NOT_READ: ColumnsNotRead(extra_json="bad")}), "training loss column could not be read"),
        ({"step": 1, "loss_weighting": {}}, "no identified training loss"),
        (_row(True), "invalid training loss evidence"),
        (_row(0, objective="sequence_mean"), scope), (_row(0, rank_reduction=None), scope),
        (_row(0, precision="bf16"), "loss weighting precision is missing or unsupported"),
        (dict(_row(1), microbatches=4), window), (dict(_row(1), training_loss=_row(1, terms=((1, 1),))["training_loss"]), window),
        (_row(0, terms=((0., 0),)), undefined), (_row(2, terms=((0., 0), (2., 1)), objective="microbatch_mean"), undefined),
        (dict(_row(1), loss_weighting={"state": "not_checked", "reason": "trust me"}), invalid),
        *[(_row(0, terms=((s, n),)), invalid) for s, n in [(None, 1), (-1., 1), (2., 0), (2., -1), (True, 1), (1., True), (1., 2.5)]],
        *[(_row(0, terms=((s, n),)), nonfinite) for s, n in [(1., 2**53), (1e39, 1), ("inf", 1), (math.nan, 1)]],
        (_row(0, terms=((1e308, 1), (1e308, 1)), precision="float64"), nonfinite),
    ]:
        result = tq.build_evidence([row])
        _refusal(result, reason)
        assert all(hit["kind"] != "non_finite" for hit in result["incidents"])
    rows = [_row(bad, step=i) for i, bad in enumerate(("nan", "inf", "-inf"))]
    result = tq.build_evidence([*rows, _row(0., step=3, terms=((0., 1),))])
    assert [i["kind"] for i in result["incidents"]] == ["non_finite"]
    assert result["loss_weighting"]["compared"] == 1 and result["loss_weighting"]["missing"] == 3
    assert result["kind_checks"]["loss_weighting_mismatch"]["value"] == "unavailable"
    assert [i["records"] for i in result["not_checked"] if i["reason"] == nonfinite] == [3]


def _term(s=1., n=1, **extra):
    return {"objective": "token_mean", "rank_reduction": "local", "precision": "float32",
            "loss_sum": s, "target_count": n, **extra}


def test_record_training_loss_weighting(monkeypatch):
    from tensorquill import capture

    copies = []
    original = capture._cpu_copy

    def observe(tensor):
        copies.append((tensor.dtype, tensor.shape))
        return original(tensor)

    monkeypatch.setattr(capture, "_cpu_copy", observe)
    control = None
    for enabled in (False, True):
        copies.clear()
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.detach().fill_(1.)
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        sink = tq.MemorySink()
        with tq.init(model, sink=sink, every=1) as session:
            for mean, n in ((.5, 100), (2., 900)):
                count = torch.tensor(n, dtype=torch.int64)
                total = (model.weight * torch.full((n,), mean)).sum()
                value = total / count / 2
                value.backward()
                session.record_training_loss(value, log=True, weighting=_term(total, count) if enabled else None)
                total.detach().zero_()
                count.zero_()
            opt.step()
        row, = sink.records
        assert row["training_loss"]["value"] == row["scalars"]["train/loss"] == 1.25
        assert model.weight.item() == .875
        if enabled:
            assert copies == control
            assert row["loss_weighting"] == _row(1.25)["loss_weighting"]
            assert _hits(tq.build_evidence([row]))[0]["expected"] == 1.85
        else:
            control = list(copies)
            assert "loss_weighting" not in row


def test_bad_reference_does_not_cost_a_backward_observation(monkeypatch):
    import warnings
    from tensorquill import capture_transfer

    window = "loss weighting contributions do not match the backward window"
    invalid = "missing or invalid independent loss sums or target counts"
    precision = "loss weighting precision is missing or unsupported"
    sink = tq.MemorySink()
    cases = [([None, _term()], window), ([_term(), None], window),
             ([_term(), _term(objective="microbatch_mean")], window),
             ([_term(precision="float64")], precision), ([_term(torch.tensor(1.).half())], precision),
             ([_term(n=-(10**5000))], invalid), ([_term(None)], invalid), ([_term(n=torch.tensor(1.))], invalid),
             ([_term(torch.tensor(1.))], invalid), ([_term(10**5000)], "loss weighting inputs are non-finite or out of range")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        original = capture_transfer._LossBatch.value

        def fail_reference(batch, index):
            if batch.stack.dtype == torch.float64:
                raise RuntimeError("reference transfer failed")
            return original(batch, index)

        monkeypatch.setattr(capture_transfer._LossBatch, "value", fail_reference)
        cases[-2][0][0]["loss_sum"] = torch.tensor(1., dtype=torch.float64)
        with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True) as session:
            session.record_training_loss(1., weighting=_term())
            session.record_training_loss(None)
            session.step()
            for terms, _ in cases:
                for term in terms:
                    session.record_training_loss(torch.tensor(1.), weighting=term, log=True)
                session.step(skipped=True)
            session.record_training_loss(1., weighting=_term())
            session.step()
            session.record_training_loss(True, weighting=_term())
            session.step()
    assert "loss_weighting" not in sink.records[0]
    for row, (terms, reason) in zip(sink.records[1:-2], cases, strict=True):
        assert row["training_loss"]["contributions"] == len(terms)
        assert row["scalars"]["train/loss"] == len(terms) and row["step_skipped"]
        _refusal(tq.build_evidence([row]), reason)
        import json
        json.dumps(row)
    assert tq.build_evidence(sink.records[-2:-1])["loss_weighting"]["compared"] == 1
    _refusal(tq.build_evidence(sink.records[-1:]), "no identified training loss")


def _pair(a=.5, b=2., *, step=0, reduction="ddp_mean", objective="token_mean", window="run-1", terms=None):
    terms = terms or (((50., 100),), ((1800., 900),))
    return [dict(_row(value, step=step, terms=local, rank_reduction=reduction, objective=objective,
                      world_size=2, window_id=window), rank=rank, attempt=rank + 1, step_skipped=rank == 1)
            for rank, (value, local) in enumerate(zip((a, b), terms))]


def _combined(rows):
    from tensorquill.evidence_all_ranks import combine_rank_evidence

    return combine_rank_evidence({rank: tq.build_evidence([r for r in rows if r["rank"] == rank])
                                  for rank in sorted({r["rank"] for r in rows})}, replica_records=rows)


def test_unequal_ranks_compare_once_in_the_declared_scope():
    large = _pair(3002399751580340., 3002399751580340., reduction="global",
                  terms=(((2**53, 1), (1., 1)), ((1., 1),)))
    for row in large:
        row["loss_weighting"]["precision"] = "float64"
    pooled = _combined(large)
    assert pooled["loss_weighting"]["last"]["expected"] == 3002399751580331.5
    assert not _hits(pooled)
    for rows, expected, observed in [
        (_pair(), 1.85, 1.25), (_pair(.1, 3.6), 1.85, 1.85),
        (_pair(objective="microbatch_mean"), 1.25, 1.25),
        (_pair(1.85, 1.85, reduction="global"), 1.85, 1.85), (_pair(1.25, 1.25, reduction="global"), 1.85, 1.25),
        (_pair(0, 4, terms=(((0., 0),), ((1800., 900),))), 2., 2.),
        *[(_pair(a, b, objective=obj, terms=(((50., 100), (600., 300)), ((1200., 600),))), want, seen)
          for a, b, obj, want, seen in [(1.3, 2.4, "token_mean", 1.85, 1.85),
                                      (1.625, 2., "token_mean", 1.85, 1.8125),
                                      (1., 2., "microbatch_mean", 1.5, 1.5)]],
    ]:
        for row in rows:
            _refusal(tq.build_evidence([row]), "loss weighting requires all declared ranks")
        result = _combined(rows)
        state = result["loss_weighting"]
        assert state["compared"] == 1 and state["missing"] == 0
        assert state["last"]["expected"] == expected and state["last"]["observed"] == observed
        assert result["kind_checks"]["loss_weighting_mismatch"]["value"] == "checked"
        assert not result.get("not_checked_by_rank")
        assert len(_hits(result)) == (expected != observed)
        if expected != observed:
            hit, = result["run_incidents"]
            assert hit["ranks"] == [0, 1] and hit["attempts"] == {"0": 1, "1": 2}
            assert hit["step_skipped"] == {"0": False, "1": True}
            assert result["run_state"]["state"] == "unhealthy"


def test_window_identity_and_missing_peers():
    different = "loss weighting ranks or windows do not agree"
    missing = "loss weighting requires all declared ranks"
    undefined = "loss weighting mean is undefined for zero targets"
    local = "missing or invalid independent loss sums or target counts"
    a, b = _pair()
    larger_run = _combined([a, b, {"run_id": "loss", "rank": 2, "attempt": 1, "step": 0}])
    _refusal(larger_run, different)
    another = _pair(.1, 3.6, window="same step, next update")
    repeated = _combined([a, b, *another])
    assert repeated["loss_weighting"]["compared"] == 2 and _hits(repeated)[0]["window_id"] == "run-1"
    assert repeated["loss_weighting"]["last"]["window_id"] == "same step, next update"
    _refusal(_combined([a, b, *_pair(.1, 3.6, step=1)]), different)
    for rows, reason in [([a], missing), ([b], missing), ([a, a, b], different),
                         (_pair(.5, 2., reduction="global"), different),
                         ([a, _pair(window="other")[1]], different),
                         ([a, _pair(objective="microbatch_mean")[1]], different),
                         (_pair(0., 0., terms=(((0., 0),), ((0., 0),))), undefined)]:
        result = _combined(rows)
        _refusal(result, reason)
        if reason == missing:
            assert result["not_checked"][0]["ranks"] == [1 - rows[0]["rank"]]
    for key in ("rank", "attempt", "run_id"):
        bad = dict(a)
        del bad[key]
        _refusal(tq.build_evidence([bad]), different)
    result = _combined([_row(1., terms=((None, 1),)), *_pair(.1, 3.6, step=1)])
    assert result["kind_checks"]["loss_weighting_mismatch"]["reason"] == local
    assert result["not_checked_by_rank"][0]["not_checked"][0]["reason"] == local


def test_distributed_prefixes_agree_with_worker_and_whole_replay(monkeypatch):
    from tensorquill import evidence_loss

    calls = []
    original = evidence_loss.LossWeighting.compare

    def count(state, facts, means):
        calls.append(facts["step"])
        return original(state, facts, means)

    with monkeypatch.context() as patch:
        patch.setattr(evidence_loss.LossWeighting, "compare", count)
        alignment = evidence_loss.Alignment()
        sources = {rank: (1, []) for rank in (0, 1)}
        for i in range(5):
            for row in reversed(_pair(step=i, window=str(i))):
                sources[row["rank"]][1].extend(evidence_loss.distributed([row]))
                state = alignment.update(sources)
                assert alignment.update(sources).block() == state.block()
        assert calls == list(range(5)) and state.compared == 5
        sources[0] = (2, [])
        restarted = alignment.update(sources)
        assert restarted.compared == 0 and restarted.missing == 5
    from tensorquill import judge
    from test_loss_verdict import _all_partitions

    a, b = _pair()
    c, d = _pair(.1, 3.6, step=1, window="second")
    x, y = [dict(r, attempt=r["attempt"] + 2) for r in _pair(.1, 3.6, window="restart")]
    scalar = dict(a, record="scalars", schema_version=2, seq=1, scalars={"nll": "nan"}, step=900)
    _all_partitions([scalar, a, c, x, c])
    _all_partitions([_row(1.85), _row(1.25, step=2), _row(1., step=2), _row(0., step=1)])
    for trace in ([a, scalar, c, b, d, x, y, c], [b, a, d, c, y, x], [c, d, a, b]):
        for n in range(1, len(trace) + 1):
            prefix = trace[:n]
            expected = _combined(prefix)
            crosses, whole = {}, {}
            for rank in sorted({r["rank"] for r in prefix}):
                cross = crosses[rank] = judge.RankCross(rank)
                cross.feed(prefix)
                replay = judge._Whole(rank)
                for i, row in enumerate(prefix):
                    replay.add(str(i), [row])
                whole[rank] = replay.finish()
            for parts in (crosses, whole):
                result = judge.cross_rank_object(parts, .1)["replica"]["loss_weighting"]
                assert {k: result[k] for k in ("compared", "missing", "last")} == expected["loss_weighting"]
                for hit in result["incidents"]:
                    assert hit.pop("proven") == "cpu" and "tolerance" in hit.pop("sentence")
                    hit.pop("guidance", None)
                assert result["incidents"] == _hits(expected)
                assert result["not_checked"] == expected.get("not_checked", [])
    assert _hits(_combined([a, b, c, d]))[0]["step"] == 0
    _refusal(_combined([a, b, c, d, x]), "loss weighting ranks or windows do not agree")
    restored = _combined([a, b, c, d, x, y, c])
    assert restored["loss_weighting"]["compared"] == 1 and not _hits(restored)


def test_weighting_reaches_watch_summary_mcp_and_report(tmp_path):
    import json
    from tensorquill import judge, mcp_server

    rows = [_row(1.25), _row(1.85, step=1)]
    path = tmp_path / "loss.rank0.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = tq.build_evidence(path)
    report = judge.report_from_evidence(result, attempt=1, last_step=1, steps=2)
    assert "2 compared" in ev.incident_summary(result)
    assert report["loss_weighting"] == result["loss_weighting"]
    assert report["incidents"][0]["proven"] == "cpu"
    for text in (report["incidents"][0]["sentence"], ev.incident_summary(result)):
        assert all(s in text for s in ("token_mean", "1.25", "1.85", "tolerance"))
    updates = []
    target = tmp_path / "loss.evidence.json"
    ev.watch(path, target, polls=1, on_update=lambda fresh, _: updates.append(fresh))
    assert updates[0]["loss_weighting"] == result["loss_weighting"]
    source = mcp_server.Source(target)
    assert mcp_server.list_incidents(source, {})["loss_weighting"] == report["loss_weighting"]
    assert mcp_server.get_incident(source, {"id": "loss_weighting_mismatch@0"})["proven"] == "cpu"
    folder = tmp_path / "loss" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1/part-00000000-00000001.parquet").touch()
    report["checked"] = [kind for kind in report["checked"] if kind != "loss_weighting_mismatch"]
    (folder / "incidents.json").write_bytes(judge.report_body(report))
    assert ev.read_server_report(folder)["state"] == "unusable"


def test_real_store_weighting_and_duplicate_flight_delivery(tmp_path, monkeypatch):
    from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
    from test_resume_progress import _through_store

    if not (HAS_BINARY and HAS_PYARROW):
        pytest.skip("needs the server binary and pyarrow")
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    path = tmp_path / "records/loss.rank0.jsonl"
    path.parent.mkdir()
    with tq.init(torch.nn.Linear(1, 1), run_id="loss", sink=tq.JsonlSink(path), auto_step=False) as session:
        session.record_training_loss(.25, weighting=_term(50., 100))
        session.record_training_loss(1., weighting=_term(1800., 900))
        session.step(skipped=True)
        session.record_training_loss(0., weighting=_term(math.inf))
        session.step()
    _through_store(tmp_path, path, "loss", tq.load_records(path), "loss_weighting")

    records = tmp_path / "pair"
    records.mkdir()
    for rank in (0, 1):
        sink = tq.JsonlSink(records / f"loss.rank{rank}.jsonl")
        sink.write([dict(row, schema_version=1) for row in (_pair()[rank], _pair(.1, 3.6, step=1, window="2")[rank])])
        sink.close()
    served = Served(tmp_path, records, tmp_path / "store")
    run = served.store / "runs/loss"
    try:
        served.wait_for(lambda: judged(served.store, "loss", {0: 1, 1: 1}) and
                        (ev.read_watchdog(run / "watchdog.json") or {}).get("replica", {}).get("loss_weighting", {}).get("compared") == 2,
                        "both windows judged")
        status = ev.read_watchdog(run / "watchdog.json")
        view = ev.all_ranks_evidence(run)
        assert view["loss_weighting"]["compared"] == 2
        assert _hits(view) == _hits(_combined([*_pair(), *_pair(.1, 3.6, step=1, window="2")]))
        assert view["kind_checks"]["loss_weighting_mismatch"]["value"] == "checked"
        assert status["run_state"]["state"] == view["run_state"]["state"] == "unhealthy"
        assert "loss_weighting_mismatch" in status["run_state"]["reasons"][0]["kinds"]
        assert "loss_weighting_participants" not in str(status["run_state"]) + str(view["run_state"])
    finally:
        assert served.stop() == 0, served.said()


def test_independent_unit_weight_cross_entropy_after_shifting_and_padding():
    labels = torch.tensor([7, 8, -100, 9, -100])
    shifted = torch.tensor([8, -100, 9, -100])
    for targets in (labels[1:], shifted):
        logits = torch.full((4, 10), -math.inf, dtype=torch.float64)
        logits[:, 0] = 0.
        logits[0, 8], logits[2, 9] = -math.log(math.expm1(.5)), -math.log(math.expm1(1.5))
        logits.requires_grad_()
        total = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
        count = (targets != -100).sum()
        assert count.item() == 2 and total.item() == pytest.approx(2.)
        sink = tq.MemorySink()
        with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False) as session:
            for divisor in (count, (labels != -100).sum()):
                value = total / divisor
                value.backward(retain_graph=True)
                session.record_training_loss(value, weighting=_term(total, count, precision="float64"))
                session.step(microbatches=1)
        hit, = _hits(tq.build_evidence(sink.records))
        assert hit["step"] == 1
        assert hit["expected"] == pytest.approx(1.) and hit["observed"] == pytest.approx(2 / 3)


def test_cross_result_must_match_reports_and_trigger_once():
    from tensorquill import judge
    from tensorquill.trigger import Trigger

    rows = _pair()
    reports, crosses = {}, {}
    for row in rows:
        n = row["rank"]
        crosses[n] = judge.RankCross(n)
        crosses[n].feed([row])
        reports[n] = dict(tq.build_evidence([row]), detection={
            "state": "current", "report_attempt": row["attempt"], "report_last_step": 0})
    replica = dict(judge.cross_rank_object(crosses, .1)["replica"], made_with={"loss_weighting": 1},
                   covers={"0": [1, 0], "1": [2, 0]})
    broken = [{"loss_weighting": dict(replica["loss_weighting"], **changes)} for changes in (
        {"missing": 1}, {"compared": 2}, {"last": None}, {"incidents": None}, {"check": {}},
        {"check": {"value": "checked", "records": 0}}, {"not_checked": [None]})]
    for stale in (*broken, {"remake_pending": True}, {"not_made": "oversize"}, {"waiting": {"1": "part"}},
                  {"covers": {"0": [1, 0], "1": [1, 0]}}, {"made_with": {}}):
        result = ev.combine_rank_evidence(reports, status={"replica": {**replica, **stale}})
        assert not _hits(result)
        assert result["kind_checks"]["loss_weighting_mismatch"]["value"] == "unavailable"
    result = ev.combine_rank_evidence(reports, status={"replica": replica})
    assert len(_hits(result)) == 1
    unit, = Trigger(command="unused")._collect(dict(result, view="all_ranks"), None)
    assert unit["kind"] == "loss_weighting_mismatch" and unit["ranks"] == [0, 1]


def _cuda_pair(trace, mode, destination):
    """Manual two-rank driver. Each invocation starts a fresh matched arm."""
    import os
    from pathlib import Path

    import torch.distributed as dist

    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        assert dist.get_world_size() == 2
        rank = dist.get_rank()
        torch.manual_seed(42)
        model = torch.nn.Linear(1, 1, bias=False, device="cuda")
        model.weight.detach().fill_(1.)
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device])
        opt = torch.optim.SGD(ddp.parameters(), lr=.1)
        before = model.weight.detach().clone()
        folder = Path(destination) / trace / mode
        records = folder / "records"
        records.mkdir(parents=True, exist_ok=True)
        n = (0 if trace == "empty" else 100) if rank == 0 else 900
        x = torch.full((n, 1), (.5, 2.)[rank], device="cuda")
        count = torch.ones(n, dtype=torch.int64, device="cuda").sum()
        enabled = mode == "on"
        sink = tq.JsonlSink(records / f"loss.rank{rank}.jsonl") if enabled else None
        with tq.init(ddp, run_id="loss", sink=sink, enabled=enabled) as session:
            with torch.cuda.nvtx.range("training"):
                total = ddp(x).sum()
                term = total / count if trace in ("fault", "equal") else total * 2 / (900 if trace == "empty" else 1000)
                term.backward()
                session.record_training_loss(term, weighting=_term(
                    total, count, objective="microbatch_mean" if trace == "equal" else "token_mean",
                    rank_reduction="ddp_mean", world_size=2, window_id=trace))
                opt.step()
        saved = {k: v.detach().cpu() for k, v in dict(count=count, total=total, term=term, gradient=model.weight.grad,
                                                      before=before, after=model.weight).items()}
        filename = f"rank{rank}.pt"
        torch.save(saved, folder / filename)
        if enabled:
            control = torch.load(folder.parent / "off" / filename, weights_only=True)
            assert all(torch.equal(v, control[k]) for k, v in saved.items())
        print(trace, mode, rank, saved)
    finally:
        dist.destroy_process_group()


def test_weighting_follows_step_rollback_and_stays_with_its_session():
    import sys
    import threading
    from test_session_reads import _Cut, _cut_the_step_end_after_its_number_is_taken

    model = torch.nn.Linear(1, 1)
    sink = tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False) as session:
        session.record_training_loss(100., weighting=_term(40., 2))
        trace, fired = _cut_the_step_end_after_its_number_is_taken()
        sys.settrace(trace)
        try:
            with pytest.raises(_Cut):
                session.step()
        finally:
            sys.settrace(None)
        assert fired
        foreign = threading.Thread(target=session.record_training_loss, args=(90.,), kwargs={"weighting": _term()})
        foreign.start()
        foreign.join()
        other = tq.MemorySink()
        with tq.init(torch.nn.Linear(1, 1), sink=other, auto_step=False) as second:
            second.record_training_loss(2., weighting=_term(4., 2))
            session.record_training_loss(.05, weighting=_term(50., 100))
            session.flush()
            second.step()
        session.record_training_loss(1.8, weighting=_term(1800., 900))
        session.step(microbatches=2)
        session.record_training_loss(7., weighting=_term())
    assert sink.records[-1]["loss_weighting"] == _row(1.85)["loss_weighting"]
    assert tq.build_evidence(other.records)["loss_weighting"]["last"]["expected"] == 2.
    assert session.closed
    session.record_training_loss(1., weighting=_term())
    with tq.init(model, enabled=False) as disabled:
        disabled.record_training_loss(1., weighting=_term())
    closed = tq.MemorySink()
    closing = tq.init(model, auto_step=False, sink=closed)

    class CloseOnRead(dict):
        def __getitem__(self, key):
            closing.close()
            return super().__getitem__(key)

    closing.record_training_loss(1., weighting=CloseOnRead(_term()))
    assert closing.closed and not closed.records
