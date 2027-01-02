"""Saved scores share scalar delivery, without becoming training observations."""

from concurrent.futures import ThreadPoolExecutor

import pytest


def _score(observation, value):
    from tensorquill.evaluation import score

    return score(source="plain", observation=observation, domain="math", task="math", key="accuracy",
                 value=value, unit="percent", direction="higher", evaluator="v1", settings="prompt-v1",
                 dataset="math", revision="r1", split="test", population="set1", scorer="match",
                 filter="none", reduction="mean", count=100, planned=100, status="complete")


def _save(session, event, step):
    from tensorquill.capture_continuity import CheckpointRecorder

    recorder = CheckpointRecorder(session)
    recorder.save(event, ordinal=event, group=0, after_step=step)
    recorder.receipt(event, success=True)
    session.step()
    return dict(attempt=session.attempt, rank=0, event_id=event, ordinal=event, after_step=step)


def test_concurrent_scores_reach_the_writer_once_per_offer_and_compare_once_per_observation():
    torch = pytest.importorskip("torch")
    import tensorquill as tq

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), layers=(), auto_step=False, sink=sink, run_id="retain") as session:
        assert session.record_evaluation({"prompt": "private"}, step=7) == "invalid"
        first = _save(session, 1, 0)
        second = _save(session, 2, 1)
        session.flush()
        session.log({"eval/other": 9}, step=13)
        assert session.record_evaluation(_score("before", 80), step=0, checkpoint=first) == "pending"
        after = _score("later", 77)

        def offer(_):
            return session.record_evaluation(after, step=1, checkpoint=second, baseline=first)

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(pool.map(offer, range(8))) == ["pending"] * 8
        after.clear()
    rows = sink.records
    assert [r["step"] for r in rows if "seq" not in r] == [0, 1]
    assert [r["seq"] for r in rows if "seq" in r] == list(range(10))
    assert sum("evaluation" in r for r in rows) == 9
    assert "private" not in str(rows)
    from tensorquill.evaluation import read_evaluations

    result = read_evaluations(rows)
    assert len(result["observations"]) == 2
    assert [r["delta"] for r in result["observations"] if r["linked"] and r["delta"] is not None] == [-3]


def test_scoped_evidence_distinguishes_partial_from_absent_and_survives_report_replay():
    from tensorquill.evidence import RankJudge, build_evidence
    from tensorquill.judge import report_from_evidence

    original = {"schema_version": 1, "run_id": "a", "rank": 0, "attempt": 1, "step": 0,
                "expert_parameters": {"v": 1, "scope": "rank", "omitted": 0, "parameters": {
                    "stack": {"source": "explicit", "layout": "stacked", "n_experts": 2, "expert_ids": [0, 1],
                              "elements": 2, "grad_l2": [0, 5], "weight_l2": [1, 2], "update_rms": [0, 0.25],
                              "missing": {}}}}}
    legacy = {k: v for k, v in original.items() if k != "expert_parameters"}
    assert "expert_parameters" not in build_evidence([legacy])
    partial = dict(legacy, step=1, passes={"unexpected": "private"}, expert_parameters=None)
    judge = RankJudge()
    judge.feed([original])
    judge.feed([partial])
    view = judge.evidence()
    assert view == build_evidence([original, partial])
    assert view["expert_parameters"]["rows"][0]["value"]["parameters"]["stack"]["grad_l2"] == [0, 5]
    assert view["passes"]["rows"][0]["value"]["not_checked"] == ["invalid_passes"]
    assert {"passes", "expert_parameters"} <= {item["check"] for item in view["not_checked"]}
    assert "private" not in str(view)
    report = report_from_evidence(view, attempt=1, last_step=1, steps=2, rebuilds=0)
    assert report["expert_parameters"] == view["expert_parameters"]
    assert report["passes"] == view["passes"]
    rolled = build_evidence([original, partial, dict(legacy, attempt=2)])
    assert "expert_parameters" not in rolled and "passes" not in rolled


def test_late_score_changes_reported_retention_without_rejudging_training():
    torch = pytest.importorskip("torch")
    import tensorquill as tq
    from tensorquill.evaluation import read_evaluations
    from tensorquill.evidence import RankJudge, build_evidence
    from tensorquill.judge import report_from_evidence

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), layers=(), auto_step=False, sink=sink, run_id="late") as session:
        saved = _save(session, 1, 0)
        session.flush()
        session.record_evaluation(_score("after", 77), step=0, checkpoint=saved)
        session.record_evaluation(_score("unknown", 42), step=900)
    training, *scores = sink.records
    judge = RankJudge()
    judge.feed([training])
    before = judge.evidence()
    assert judge.feed(scores) == "ok"
    expected = read_evaluations(sink.records)
    assert sorted(row["linked"] for row in expected["observations"]) == [False, True]
    after = judge.evidence()
    assert after["retention"] == expected
    assert after == {**before, "retention": expected}
    assert after == build_evidence(sink.records)
    report = report_from_evidence(after, attempt=session.attempt, last_step=0, steps=1, rebuilds=0)
    assert report["retention"] == expected
    replay = RankJudge()
    replay.feed_all(lambda: iter([scores, [training]]))
    assert replay.evidence() == after


def test_late_scalar_part_updates_only_retention_and_replay_finds_the_same_save(tmp_path):
    import json

    torch = pytest.importorskip("torch")
    import tensorquill as tq
    from tensorquill.evaluation import read_evaluations
    from test_judge_listing_work import _judge, _part

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="late", layers=(), auto_step=False, sink=sink) as session:
        ref = _save(session, 1, 0)
        session.record_evaluation(_score("late", 80), step=0, checkpoint=ref)
    training, score = sink.records
    training["attempt"] = score["attempt"] = 1
    score["evaluation"]["checkpoint"]["attempt"] = "1"
    expected = read_evaluations(sink.records)
    assert expected["observations"][0]["linked"]
    part = _part(tmp_path, "late", 0, 1, [training])
    judge, _ = _judge(tmp_path)
    reports = []

    def accept(path, body):
        if path.endswith("/report"):
            reports.append(json.loads(body))
        return 204, "", ""

    judge.put = accept
    judge.look()
    assert len(reports) == 1 and "retention" not in reports[0]
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tensorquill.flight import records_to_batch

    pq.write_table(pa.Table.from_batches([records_to_batch([score])]),
                   part.with_name("scalars-00000000-00000000.parquet"))
    judge.look()
    judge.look()
    assert len(reports) == 2
    assert reports[-1]["steps"] == reports[-1]["training_parts"] == 1
    assert reports[-1]["last_step"] == 0
    assert reports[-1]["retention"] == expected
    replay, _ = _judge(tmp_path)
    replay.put = accept
    replay.look()
    assert len(reports) == 3 and reports[-1]["retention"] == expected
    damaged = part.with_name("scalars-00000001-00000001.parquet")
    damaged.write_bytes(b"unreadable")
    replay.look()
    assert reports[-1]["retention"]["omissions"] == ["incomplete_history"]
    assert not reports[-1]["retention"]["observations"][0]["linked"]
    assert reports[-1]["steps"] == 1
    from tensorquill.evidence import build_evidence, read_server_report

    folder = part.parent.parent
    report_path = folder / "incidents.json"
    report_path.write_text(json.dumps(reports[-2]))
    looked = read_server_report(folder)
    assert looked["state"] == "current" and looked["report"]["last_step"] == 0
    assert looked["report"]["retention"] == {"observations": [], "omissions": ["incomplete_history"]}
    from tensorquill.evidence import watch

    report_path.write_text(json.dumps(reports[-1]))
    refreshed = read_server_report(folder)
    assert refreshed["report"]["retention"] == reports[-1]["retention"]
    count = len(reports)
    replay.look()
    assert len(reports) == count
    updates = []

    def append_late(view, _):
        updates.append(view["retention_by_rank"][0]["retention"])
        if len(updates) == 1:
            part.with_name("scalars-00000002-00000002.parquet").write_bytes(b"not yet readable")

    watch(folder.parent, rank="all", polls=2, interval=0.01, on_update=append_late, output=tmp_path / "all.json")
    assert updates == [reports[-1]["retention"], looked["report"]["retention"]]
    pq.write_table(pa.Table.from_batches([records_to_batch([dict(score, seq=2)])]),
                   part.with_name("scalars-00000002-00000002.parquet"))
    direct = build_evidence(folder)
    assert direct["retention"] == reports[-1]["retention"]
    assert direct["incidents"] == build_evidence([training])["incidents"]
    report_path.write_text(json.dumps({**reports[-2], "passes": {"prompt": "private text"}}))
    sanitized = read_server_report(folder)["report"]
    assert "private text" not in str(sanitized)
    assert any(item["check"] == "passes" for item in sanitized["not_checked"])
    pq.write_table(pa.Table.from_batches([records_to_batch([dict(score, seq=1)])]), damaged)
    replay.look()
    assert reports[-1]["retention"] == expected


def test_a_score_arriving_between_watch_polls_is_discoverable_in_the_report_and_mcp(tmp_path):
    import json

    torch = pytest.importorskip("torch")
    import tensorquill as tq
    from tensorquill.evaluation import read_evaluations
    from tensorquill.evidence import watch
    from tensorquill.evidence_report import _rank_file_report
    from tensorquill.mcp_source import Source
    from test_mcp_outputs import listed, read, selection

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="read", layers=(), auto_step=False, sink=sink) as session:
        saved = _save(session, 1, 0)
        session.record_evaluation(_score("after", 77), step=0, checkpoint=saved)
    training, score = sink.records
    path = tmp_path / "read.rank0.jsonl"
    path.write_text(json.dumps(training) + "\n")
    seen = []

    def receive(evidence, _):
        seen.append(evidence.get("retention"))
        if len(seen) == 1:
            with path.open("a") as out:
                out.write(json.dumps(score) + "\n")

    watch(path, polls=2, interval=0.01, on_update=receive)
    expected = read_evaluations(sink.records)
    assert seen == [None, expected]
    report, _ = _rank_file_report(path, generated_at_utc="2026-12-31T00:00:00Z")
    assert report["checkpoints_and_evaluations"]["carried"]["retention"] == expected
    assert not report["checkpoints_and_evaluations"]["evaluations"]
    source = Source(path)
    result = read(source, selection(listed(source), "retention"))
    assert [item["payload"] for item in result["items"]] == expected["observations"]
    with path.open("a") as out:
        out.write('{"evaluation":')
    cut = tq.build_evidence(path)["retention"]
    assert cut["omissions"] == ["incomplete_history"] and not cut["observations"][0]["linked"]
    report, _ = _rank_file_report(path, generated_at_utc="2026-12-31T00:00:00Z")
    assert report["checkpoints_and_evaluations"]["carried"]["retention"] == cut


def test_selected_rank_export_carries_scoped_values_and_rejects_untrusted_extensions(tmp_path):
    import json
    from tensorquill import evidence_report, offline

    raw = {"block": "loop", "expected": 2, "same_population": True, "bypasses": {}, "forwards": [2],
           "targets": [{"name": "loop", "kind": "activation", "calls": [
               dict(forward=1, ordinal=p, elements=1, mean=x, std=0, amax=x, zero_fraction=0, l2=x)
               for p, x in enumerate([2.0, 6.0], 1)]}], "not_checked": []}
    path = tmp_path / "trial.rank0.jsonl"
    path.write_text(json.dumps(dict(schema_version=1, run_id="trial", rank=0, step=7,
                                    attempt=15, ts=2.0, grad_norm=1.0, passes=raw)) + "\n")
    report, _ = evidence_report._rank_file_report(path, generated_at_utc="2027-01-01T00:00:00Z")
    selected = offline.Occurrence("trial", report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", 15, 7, 7, "parts"),))
    payload = offline.export_summary(json.dumps(report).encode(), occurrence=selected)
    exported = offline.read_summary(payload, selected=selected)
    entry, = exported["payload"]["capture"]
    assert entry["rank"] == 0
    row, = entry["passes"]["rows"]
    assert row["value"]["targets"][0]["pairs"][0]["ratio"] == 3
    forged = json.loads(payload)
    forged["payload"]["capture"][0]["passes"]["rows"][0]["value"]["prompt"] = "sensitive"
    with pytest.raises(ValueError):
        offline.read_summary(json.dumps(forged).encode(), selected=selected)
    forged = json.loads(payload)
    forged_value = forged["payload"]["capture"][0]["passes"]["rows"][0]["value"]
    forged_value["block"] = forged_value["targets"][0]["name"] = "prompt.secret"
    with pytest.raises(ValueError):
        offline.read_summary(json.dumps(forged).encode(), selected=selected)
    for field, forged_id in (("attempt", "16"), ("step", "8")):
        forged = json.loads(payload)
        forged["payload"]["capture"][0]["passes"]["rows"][0][field] = forged_id
        with pytest.raises(ValueError):
            offline.read_summary(json.dumps(forged).encode(), selected=selected)


def test_full_accumulation_router_history_survives_both_composite_exports(tmp_path):
    import json
    from tensorquill import evidence_report, offline, offline_operations, offline_research
    from test_offline_research import source

    calls = [dict(forward=f, ordinal=p, form="counts", point="requested", tokens=128, counts=[1] * 128)
             for f in range(1, 33) for p in (1, 2, 3)]
    router = dict(name="loop", kind="routing", calls=calls, experts=128, top_k=1)
    raw = dict(block="loop", expected=3, same_population=True, bypasses={}, forwards=[3] * 32,
               targets=[router], not_checked=[])
    path = tmp_path / "trial.rank0.jsonl"
    path.write_text(json.dumps(dict(schema_version=1, run_id="trial", rank=0, step=7,
                                    attempt=15, ts=2.0, grad_norm=1.0, passes=raw)) + "\n")
    report, _ = evidence_report._rank_file_report(path, generated_at_utc="2027-01-01T00:00:00Z")
    selected = offline.Occurrence("trial", report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", 15, 7, 7, "parts"),))
    data = json.dumps(report).encode()
    operations = offline_operations.export_operations(data, occurrence=selected)
    research = offline_research.export_research(json.dumps(source(report, selected, [])).encode(),
                                                report=data, occurrence=selected)
    for payload in (offline_operations.read_operations(operations, selected=selected),
                    offline_research.read_research(research, selected=selected)["basis"]):
        entry, = payload["payload"]["capture"]
        row, = entry["passes"]["rows"]
        target, = row["value"]["targets"]
        assert target["paired"] == 32 and target["calls"][-1]["counts"] == [1] * 128


def test_other_rank_scores_never_enter_an_implicitly_selected_training_prefix():
    from tensorquill.evaluation import envelope
    from tensorquill.evidence import RankJudge, build_evidence

    train = dict(schema_version=1, run_id="trial", rank=2, attempt=12, step=0, ts=1.0)
    score = dict(train, schema_version=2, record="scalars", seq=0, scalars={},
                 evaluation=envelope(_score("A", 80), step=0))
    foreign = dict(score, rank=1, evaluation=envelope(_score("A", 77), step=0))
    for chunks in (([foreign], [train], [score]), ([train, score], [foreign]), ([train, foreign],)):
        judge = RankJudge()
        rows = []
        for chunk in chunks:
            rows.extend(chunk)
            judge.feed(chunk)
            if train in rows:
                assert judge.evidence() == build_evidence(rows)
        replay = RankJudge()
        replay.feed_all(lambda: iter(chunks))
        assert replay.evidence() == build_evidence(rows)


def test_unreadable_first_scalar_part_degrades_only_score_coverage_then_recovers(tmp_path):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tensorquill.evaluation import envelope
    from tensorquill.evidence import watch
    from tensorquill.flight import records_to_batch
    from test_judge_listing_work import _judge, _part

    train = dict(schema_version=1, run_id="trial", rank=0, attempt=1, step=0, ts=1.0)
    score = dict(train, schema_version=2, record="scalars", seq=0, scalars={},
                 evaluation=envelope(_score("A", 80), step=0))
    part = _part(tmp_path, "trial", 0, 1, [train]).with_name("scalars-00000000-00000000.parquet")
    part.write_bytes(b"unreadable")
    reports = []

    def accept(path, body):
        if path.endswith("/report"):
            reports.append(json.loads(body))
        return 204, "", ""

    judge, _ = _judge(tmp_path)
    judge.put = accept
    judge.look()
    assert reports[-1]["steps"] == 1 and reports[-1]["evaluation_gap"] is True
    assert reports[-1]["retention"]["omissions"] == ["incomplete_history"]
    table = pa.Table.from_batches([records_to_batch([score])])
    pq.write_table(table, part)
    judge.look()
    assert len(reports[-1]["retention"]["observations"]) == 1
    updates = []

    def receive(view, _):
        updates.append(view["retention"])
        if len(updates) == 1:
            damaged = table.set_column(table.schema.get_field_index("extra_json"), "extra_json", pa.array(["{"]))
            pq.write_table(damaged, part.with_name("scalars-00000001-00000001.parquet"))

    watch(part.parent.parent, polls=2, interval=0.01, on_update=receive, server_reports=False,
          output=tmp_path / "watch.json")
    assert len(updates) == 2 and updates[0]["omissions"] == []
    assert updates[1]["omissions"] == ["incomplete_history"]


def test_report_refuses_extra_capture_fields_and_summary_identifies_recent_saves_and_gaps():
    from tensorquill import evidence_report
    from tensorquill.evaluation import envelope
    from tensorquill.evidence import build_evidence
    from tensorquill.evidence_diagnostics import lines

    train = dict(schema_version=1, run_id="trial", rank=2, attempt=15, step=7, ts=1.,
                 passes={"not_checked": ["capture_limit"]})
    scores = []
    for i in range(9):
        checkpoint = dict(attempt=15 + i, rank=2, event_id=i, ordinal=i, after_step=7)
        scores.append(dict(schema_version=2, record="scalars", run_id="trial", rank=2, seq=i,
                           attempt=15, step=7, ts=2. + i, scalars={},
                           evaluation=envelope(_score(f"math{i}", 50 + i), step=7, checkpoint=checkpoint)))
    view = build_evidence([train, *scores])
    out = lines(view)
    assert any("attempt 23" in line and "event 8" in line and "58" in line for line in out)
    assert any("1 earlier" in line for line in out)
    assert any("capture_limit" in line and "step 7" in line for line in out)
    view["passes"]["rows"][0]["value"]["prompt"] = "sensitive"
    report = evidence_report._summary(view, generated_at_utc="2027-01-01T00:00:00Z")
    assert "sensitive" not in str(report)
    assert "passes" not in report["learning_and_numerics"]["carried"]


def test_released_run_retries_a_damaged_scalar_without_republishing_until_repaired(tmp_path, monkeypatch):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tensorquill import judge as jd
    from tensorquill.flight import records_to_batch
    from test_judge_listing_work import _finished, _judge

    _finished(tmp_path, "trial", ranks=1, parts=1)
    path = tmp_path / "runs/trial/rank=0/attempt=1/scalars-00000000-00000000.parquet"
    path.write_bytes(b"unreadable")
    reports = []

    def accept(route, body):
        if route.endswith("/report"):
            reports.append(json.loads(body))
        return 204, "", ""

    judge, _ = _judge(tmp_path)
    judge.put = accept
    monkeypatch.setattr(jd, "PART_READS", [])
    judge.look()
    judge.look()
    assert reports[-1]["evaluation_gap"]
    assert judge.ranks["trial", 0].judge is None
    jd.PART_READS.clear()
    for _ in range(3):
        judge.look()
    assert len(reports) == 1 and not jd.PART_READS
    row = dict(schema_version=2, record="scalars", run_id="trial", rank=0, attempt=1,
               seq=0, step=9, ts=1., scalars={"loss": 1.})
    pq.write_table(pa.Table.from_batches([records_to_batch([row])]), path)
    judge.look()
    judge.look()
    assert len(reports) == 2 and "evaluation_gap" not in reports[-1]
    assert "retention" not in reports[-1] and reports[-1]["steps"] == 10


@pytest.mark.parametrize("rank", [0, "all"])
def test_training_grace_cannot_restore_a_score_after_another_scalar_arrives(tmp_path, rank):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tensorquill.evaluation import envelope
    from tensorquill.evidence import watch
    from tensorquill.flight import records_to_batch
    from test_judge_listing_work import _judge, _part, _records

    part = _part(tmp_path, "trial", 0, 1, _records("trial", 0, 0, 0))

    def write(seq, value):
        row = dict(schema_version=2, record="scalars", run_id="trial", rank=0, attempt=1, step=0,
                   seq=seq, ts=2., scalars={}, evaluation=envelope(_score("a", value), step=0))
        pq.write_table(pa.Table.from_batches([records_to_batch([row])]),
                       part.with_name(f"scalars-{seq:08}-{seq:08}.parquet"))

    def accept(route, body):
        if route.endswith("/report"):
            (part.parent.parent / "incidents.json").write_text(json.dumps(json.loads(body)))
        return 204, "", ""

    write(0, 80)
    judge, _ = _judge(tmp_path)
    judge.put = accept
    judge.look()
    seen = []

    def update(view, _):
        seen.append(view["retention"] if rank == 0 else view["retention_by_rank"][0]["retention"])
        if len(seen) == 1:
            _part(tmp_path, "trial", 0, 1, _records("trial", 0, 1, 1))
            write(1, 77)

    watch(part.parents[2], tmp_path / "view.json", rank=rank, interval=0, polls=3,
          report_grace=3600, on_update=update)
    assert seen[0]["observations"][0]["score"]["value"] == 80
    assert seen[1:] == [{"observations": [], "omissions": ["incomplete_history"]}]
