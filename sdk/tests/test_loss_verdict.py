"""Only an identified backward loss can extend the first non_finite verdict."""

import math

import pytest

import tensorquill as tq
from tensorquill import evidence as ev


def _row(step, value, **fields):
    return {"step": step, "training_loss": {"name": "objective", "value": value, "contributions": 2}, **fields}


def _hits(result):
    return [hit for hit in result["incidents"] if hit["kind"] == "non_finite"]


@pytest.mark.parametrize("step,bad", [(1, "nan"), (2, "inf"), (3, "-inf")])
def test_finite_gradients_do_not_hide_bad_loss(step, bad):
    rows = [_row(i, 1.5 + 2 * i, grad_norm=1.0) for i in range(5)]
    rows[step]["training_loss"]["value"] = float(bad)
    _all_partitions(rows)
    assert not _hits(tq.build_evidence(rows[:step]))
    result = tq.build_evidence(rows)
    loss = {"name": "objective", "value": bad, "contributions": 2}
    assert _hits(result) == [{"kind": "non_finite", "class": "invariant", "step": step,
                              "layers": [], "gradients": [], "training_loss": loss,
                              "batch": {"rank": 0, "attempt": 0, "step": step, "step_skipped": None,
                                        "microbatches": None, "train_batches": None, "batch_hash": None, "references": [],
                                        "incomplete": ["microbatches_unknown", "no_batch_notes",
                                                       "hash_unavailable", "references_unavailable"]}}]
    assert result["training_loss"]["first_non_finite"] == {"attempt": 0, "step": step, **loss}
    assert result["kind_checks"]["non_finite"]["records"] == 5


def test_only_identified_loss_can_fire():
    old = {"step": 0, "scalars": {"train/loss": "nan"}}
    assert not _hits(tq.build_evidence([old]))
    assert "training_loss" not in tq.build_evidence([old])
    rows = [_row(0, -0.0, scalars={"train/loss": "nan", "objective": "inf"}),
            _row(1, -2, scalars={"objective": "-inf"})]
    late = {"step": 900, "seq": 1, "schema_version": 2, "record": "scalars",
            "scalars": {"objective": "nan"}, "training_loss": _row(0, "inf")["training_loss"]}
    assert not _hits(tq.build_evidence(rows + [late]))
    rows.append(_row(2, "inf", scalars={"objective": 17}))
    result = tq.build_evidence(rows + [late])
    assert _hits(result)[0]["training_loss"] == rows[2]["training_loss"]
    assert result["training_loss"]["known"] == 3
    assert result["kind_checks"]["non_finite"]["records"] == 3


def test_missing_losses_are_counted_by_reason_without_hiding_other_sources():
    from tensorquill.flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

    rows = [{"step": 0}, _row(1, 0), _row(2, True), {"step": 3, COLUMNS_NOT_READ: ColumnsNotRead(extra_json="bad")},
            {"step": 4}]
    _all_partitions(rows)
    result = tq.build_evidence(rows)
    assert not _hits(result)
    assert result["kind_checks"]["non_finite"]["records"] == 1
    assert "training_loss" in result["kind_checks"]["non_finite"]["needs"]
    assert [(item["step"], item["records"], item["reason"]) for item in result["not_checked"]
            if item["check"] == "training_loss"] == [
        (0, 2, "no identified training loss"), (2, 1, "invalid training loss evidence"),
        (3, 1, "training loss column could not be read")]
    assert result["training_loss"]["missing"] == 4
    partial = tq.build_evidence([{"step": 0, "grad_norm": "inf"}, _row(1, "nan")])
    assert _hits(partial)[0]["gradients"] == ["<total>"]
    assert "training_loss" not in _hits(partial)[0]
    assert partial["training_loss"]["first_non_finite"]["step"] == 1
    assert partial["kind_checks"]["non_finite"]["value"] == "checked"
    assert partial["run_state"]["state"] == "unhealthy"
    assert tq.build_evidence(rows[:2])["run_state"]["state"] == "degraded"
    assert tq.build_evidence([rows[2]])["kind_checks"]["non_finite"]["value"] == "unavailable"
    skipped = {"step": 0, "step_skipped": True, "grad_norm": "inf", "training_loss_requested": True}
    check = tq.build_evidence([skipped])["kind_checks"]["non_finite"]
    assert (check["records"], check["value"]) == (0, "unavailable")
    assert "training loss objective = nan" in ev.incident_summary(partial)


def test_a_refused_request_survives_commit_but_cancellation_does_not():
    import torch
    from tensorquill import flight

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False) as session:
        session.record_training_loss(True)
        session.step()
        session.record_training_loss(True)
        session.record_training_loss(None)
        session.step()
        session.record_training_loss(math.inf)
        session.flush()
        session.record_training_loss(-math.inf)
        session.step(skipped=True)
    refused, cancelled, skipped = sink.records
    assert refused["training_loss_requested"] is True and "training_loss" not in refused
    assert flight.row_to_record(flight.record_to_row(refused))["training_loss_requested"] is True
    assert "training_loss_requested" not in cancelled and "training_loss_requested" not in skipped
    first = tq.build_evidence([refused])
    assert first["training_loss"]["known"] == 0 and first["training_loss"]["missing"] == 1
    assert first["run_state"]["state"] == "degraded"
    result = tq.build_evidence(sink.records)
    assert _hits(result)[0]["step_skipped"] is True
    assert _hits(result)[0]["training_loss"]["value"] == "nan"
    assert result["training_loss"]["first_non_finite"]["step_skipped"] is True


def test_training_loss_sources_and_support_reach_readers(tmp_path):
    from tensorquill import judge, mcp_server

    record = _row(4, "-inf", layers={"block": {"abs_max": "inf"}}, grad_norms={"p": "nan"})
    for skipped in (False, True):
        _all_partitions([{**record, "step_skipped": skipped}])
        result = tq.build_evidence([{**record, "step_skipped": skipped}])
        hit, = _hits(result)
        assert hit["layers"] == ["block"] and hit["gradients"] == ([] if skipped else ["p"])
        assert hit["step_skipped"] is skipped and result["kind_checks"]["non_finite"]["records"] == 1
        report = judge.report_from_evidence(result, attempt=0, last_step=4, steps=1)
        sentence = report["incidents"][0]["sentence"]
        assert "training loss objective = -inf" in sentence and "block" in sentence
        assert ("skipped" in sentence) == skipped
        assert report["incidents"][0]["proven"] == "cpu"
        assert "CPU only" in ev.incident_summary(result)
    path = tmp_path / "run.evidence.json"
    ev.write_evidence(result, path)
    got = mcp_server.get_incident(mcp_server.Source(path), {"id": "non_finite@4"})
    assert got["proven"] == "cpu" and got["where"]["training_loss"] == "objective"
    summary = mcp_server.list_incidents(mcp_server.Source(path), {})
    assert summary["incidents"][0]["training_loss"]["value"] == "-inf"
    assert summary["incidents"][0]["step_skipped"] is True
    assert summary["training_loss"]["first_non_finite"]["step"] == 4
    other = tq.build_evidence([{**record, "training_loss": {**record["training_loss"], "name": "other"},
                               "step_skipped": True}])
    assert len(ev.combine_rank_evidence({0: result, 1: other})["incident_groups"]) == 2


def test_report_before_the_loss_verdict_needs_rejudgment(tmp_path):
    from tensorquill import judge

    folder = tmp_path / "runs" / "r" / "rank=0"
    (folder / "attempt=1").mkdir(parents=True)
    (folder / "attempt=1/part-00000000-00000001.parquet").touch()
    rows = [_row(i, 1, rank=0, run_id="r", attempt=1) for i in range(2)]
    report = judge.report_from_evidence(tq.build_evidence(rows), attempt=1, last_step=1, steps=2)
    path = folder / "incidents.json"
    path.write_bytes(judge.report_body(report))
    assert ev.read_server_report(folder)["state"] == "current"
    del report["training_loss"]["first_non_finite"]
    path.write_bytes(judge.report_body(report))
    assert ev.read_server_report(folder)["state"] == "unusable"
    from tensorquill import mcp_server
    stale = mcp_server.list_incidents(mcp_server.Source(path), {})
    assert stale["run_state"]["state"] == "unknown"
    from tensorquill import runs, compare
    records = tmp_path / "local"
    records.mkdir()
    (records / "r.rank0.jsonl").write_text('{"step":1,"run_id":"r","rank":0}\n')
    saved = records / "r.rank0.evidence.json"
    saved.write_bytes(judge.report_body({**report, "run_state": {"state": "healthy"}}))
    assert compare.open_run(saved)["evidence"]["run_state"]["state"] == "unknown"
    assert runs.list_runs(records)[0]["run_state"] == "unknown"
    (records / "r.rank1.jsonl").write_text('{"step":1,"run_id":"r","rank":1}\n')
    (records / "r.rank1.evidence.json").write_bytes(judge.report_body(
        {**report, "rank": 1, "run_state": {"state": "healthy"}}))
    assert runs.list_runs(records)[0]["run_state"] == "unknown"
    del report["training_loss"]
    path.write_bytes(judge.report_body(report))
    assert ev.read_server_report(folder)["state"] == "current"


def _all_partitions(rows):
    for end in range(1, len(rows) + 1):
        expected = tq.build_evidence(rows[:end])
        for mask in range(1 << (end - 1)):
            cuts = [0, *(i for i in range(1, end) if mask & (1 << (i - 1))), end]
            chunks = [rows[a:b] for a, b in zip(cuts, cuts[1:])]
            judge = ev.RankJudge()
            for chunk, stop in zip(chunks, cuts[1:]):
                if judge.feed(chunk) == "start_over":
                    judge = ev.RankJudge()
                    assert judge.feed(rows[:stop]) == "ok"
                assert judge.feed([]) == "ok"
                assert judge.evidence() == judge.evidence() == tq.build_evidence(rows[:stop])
            replay = ev.RankJudge()
            assert replay.feed_all(lambda: iter([[], *chunks, []])) == "ok"
            assert replay.evidence() == expected == judge.evidence()


def test_loss_coverage_and_first_fault_follow_resolved_prefixes(tmp_path):
    import json

    first = [_row(i, value, attempt=9, run_id="r") for i, value in enumerate([0, "nan", "inf", "-inf", 2])]
    scalar = {"step": 900, "seq": 1, "schema_version": 2, "record": "scalars",
              "run_id": "r", "attempt": 9, "training_loss": first[1]["training_loss"], "scalars": {"loss": "nan"}}
    later = _row(1, 0, attempt=3, run_id="r")
    _all_partitions(first)
    _all_partitions([_row(i, i * 2 + 1.5) for i in range(5)])
    _all_partitions([scalar, *first[:2], later, first[2]])
    _all_partitions([{"step": 0}, _row(2, "nan"), _row(2, "nan"), _row(1, "inf"), _row(3, None)])
    assert not _hits(tq.build_evidence(first + [later, first[2]]))
    path = tmp_path / "r.rank0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [*first, scalar]))
    updates = []
    ev.watch(path, tmp_path / "seen.json", polls=1, on_update=lambda result, _: updates.append(result))
    assert len(updates) == 1
    expected = tq.build_evidence(first)
    for name in ("training_loss", "incidents", "kind_checks", "run_state"):
        assert updates[0][name] == expected[name]
