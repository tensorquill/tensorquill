"""A judgment covers all training parts, including those added below its last step."""

import json
import time

import pytest

from tensorquill import compare, runs
from tensorquill import evidence as ev
from tensorquill import evidence_records, evidence_report, evidence_report_store, judge, mcp_source, mcp_status
from tensorquill.runs_find import RunLookupError
from _judge_harness import JUDGE_REVISION, WITHOUT_BATCHES
from test_activation_compare_judge import _probe_records
from test_whole_norms_judge import OBJECT, REPORTS, Store, _resumed


def row(attempt, step, **values):
    return {"schema_version": 1, "run_id": "r", "rank": 0, "attempt": attempt, "step": step,
            "grad_norm": 1.0, **values}


def add(store, record):
    step = record["step"]
    path = store.run / f"rank=0/attempt={record['attempt']}/part-{step:08}-{step:08}.parquet"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record) + "\n")
    return path


def order(store, *numbers):
    path = store.run / "rank=0/attempts.json"
    path.write_text(json.dumps({"attempts": [{"attempt": n} for n in numbers]}))


@pytest.fixture(autouse=True)
def text_parts(monkeypatch):
    # Store's parts hold JSON records in place of Parquet.
    monkeypatch.setattr(judge, "_read_footer", lambda part: None)


@pytest.fixture
def store(tmp_path, monkeypatch):
    made = Store(tmp_path, monkeypatch, [row(2, 5), row(2, 6)])
    order(made, 2)
    made.restart()
    return made


def look(store):
    return ev.read_server_report(store.run / "rank=0")


def test_a_late_part_changes_every_store_read_before_the_next_judgment(store):
    order(store, 900, 2)
    add(store, row(900, 4, grad_norm="nan"))
    before = look(store)
    assert (before["state"], before["stored"]) == ("behind", (2, 6))
    assert before["reason"] == "The stored training parts have changed since this report was judged."
    with pytest.raises(RunLookupError, match="behind"):
        compare.open_run("r", source=store.folder, read_parts=False)
    assert runs.list_runs(source=store.folder)[0]["evidence"]["state"] == "ranks_unknown"
    view = ev.all_ranks_evidence(store.run)
    assert view["unknown_ranks"] == [0] and view["clean_ranks"] == view["judged_ranks"] == []
    report, _ = evidence_report_store._store_document(store.run, generated_at_utc="2026-12-25T14:00:00Z")
    status = mcp_status.get_all_ranks_status(mcp_source.Source(store.run), {})
    for fresh in (report["progress"]["freshness"], status["freshness"], evidence_report._progress(view)[0]["freshness"]):
        assert fresh["current"] is False and fresh["why"] == "records_newer"
        assert fresh["judged_to_step"] == fresh["records_to_step"] == 6 and fresh["unjudged_steps"] is None
    store.judge.look()
    assert look(store)["state"] == "current"
    assert [i["step"] for i in look(store)["report"]["incidents"] if i["kind"] == "non_finite"] == [4]
    assert ev.all_ranks_evidence(store.run)["ranks"][0]["detection"]["report_training_parts"] == 2


def test_an_unseen_older_attempt_above_the_tip_is_rolled_back(store):
    order(store, 900, 2)
    add(store, row(900, 10, grad_norm="nan"))
    store.judge.look()
    report = look(store)["report"]
    assert not any(i["kind"] == "non_finite" for i in report["incidents"])
    assert report["steps"] == 2 and report["training_parts"] == 2
    assert store.restart() == ([], [])


def test_a_late_intermediate_attempt_and_a_lower_rollback_floor(store):
    order(store, 900, 4, 2)
    add(store, row(900, 3, grad_norm="nan"))
    store.judge.look()
    assert any(i["kind"] == "non_finite" for i in look(store)["report"]["incidents"])
    add(store, row(4, 4, grad_norm="nan"))
    assert look(store)["state"] == "behind"
    store.judge.look()
    add(store, row(2, 3))
    assert look(store)["state"] == "behind"
    store.judge.look()
    assert look(store)["state"] == "current"
    assert not any(i["kind"] == "non_finite" for i in look(store)["report"]["incidents"])


def test_unreadable_late_part_waits_and_a_scalar_or_replay_cannot_change_coverage(store):
    order(store, 900, 2)
    folder = store.run / "rank=0/attempt=2"
    (folder / "scalars-9-9.parquet").touch()
    assert look(store)["state"] == "current" and store.restart() == ([], [])
    part = add(store, row(900, 4))
    text = part.read_text()
    part.write_text("{")
    store.judge.look()
    assert look(store)["state"] == "behind"
    part.write_text(text)
    store.judge.look()
    assert look(store)["state"] == "current"
    assert store.restart() == ([], [])


def test_only_legacy_reports_can_lack_the_marker(store):
    report = store.read(REPORTS[0])
    report.pop("training_parts", None)
    for revision in (JUDGE_REVISION, WITHOUT_BATCHES):
        store.write(REPORTS[0], {**report, "judge_revision": revision})
        assert look(store)["state"] != "current"
    report["judge_revision"] = 7
    for invalid in (True, 1.0, None, 0, -1, "1", 3):
        store.write(REPORTS[0], {**report, "training_parts": invalid})
        assert look(store)["state"] != "current"
    store.write(REPORTS[0], report)
    assert look(store)["state"] == "current"
    assert store.restart()[0] == [REPORTS[0], OBJECT]
    assert store.read(REPORTS[0])["training_parts"] == 1


@pytest.mark.parametrize("startup", [False, True], ids=["reader", "judge"])
def test_a_part_between_reading_the_report_and_listing_counts(store, monkeypatch, startup):
    path = store.file(REPORTS[0])
    read = type(path).read_text

    def after(file, *args, **kwargs):
        text = read(file, *args, **kwargs)
        if file == path:
            monkeypatch.setattr(type(path), "read_text", read)
            add(store, row(2, 3))
        return text

    monkeypatch.setattr(type(path), "read_text", after)
    if startup:
        store.restart(looks=1)
        assert store.read(REPORTS[0])["training_parts"] == 2
    else:
        assert look(store)["state"] == "behind"


def test_a_part_before_put_does_not_date_the_report_or_its_retry(tmp_path, monkeypatch):
    kept = Store(tmp_path, monkeypatch, [row(2, 5)])
    seen = []

    def race(name, body):
        if name == REPORTS[0]:
            seen.append(json.loads(body))
            if len(seen) == 1:
                add(kept, row(1, 3))
                return 503, "later", "later"

    kept.restart(looks=1, refuse=race)
    assert seen[0]["training_parts"] == 1
    kept.judge.look()
    assert seen[1]["training_parts"] == 2 and look(kept)["state"] == "current"


@pytest.mark.parametrize("rank", [0, "all"])
def test_watching_an_equal_tip_change_does_not_reuse_the_last_clean_report(store, monkeypatch, tmp_path, rank):
    _watch_late_part(store, monkeypatch, tmp_path, rank, forward=False)


@pytest.mark.parametrize("rank", [0, "all"])
@pytest.mark.parametrize("republished", [None, 6, 7])
def test_a_late_part_and_a_forward_step_together_end_the_watchers_wait(store, monkeypatch, tmp_path, rank, republished):
    _watch_late_part(store, monkeypatch, tmp_path, rank, forward=True, republished=republished)


def _watch_late_part(store, monkeypatch, tmp_path, rank, *, forward, republished=None):
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    seen = []

    def update(evidence, path):
        seen.append(evidence)
        if len(seen) == 1:
            order(store, 900, 2)
            add(store, row(900, 4, grad_norm="nan"))
            if republished == 7:
                add(store, row(2, 7))
            if republished:
                store.judge.look()
            if forward:
                add(store, row(2, 8 if republished == 7 else 7))
        elif len(seen) == 2:
            store.judge.look()

    ev.watch(store.run, tmp_path / "view.json", rank=rank, interval=0, polls=3, report_grace=3600, on_update=update)
    assert len(seen) == 3
    if rank == "all":
        assert seen[1]["unknown_ranks"] == [0] and seen[1]["clean_ranks"] == []
        assert seen[2]["ranks_with_incidents"] == [0]
    else:
        assert seen[1]["detection"]["source"] == "python"
        assert any(i["kind"] == "non_finite" for i in seen[1]["incidents"])
        assert seen[2]["detection"]["state"] == "current"


def test_restart_between_the_rank_and_comparison_puts_repairs_only_the_comparison(tmp_path, monkeypatch):
    kept = Store(tmp_path, monkeypatch, [*_resumed(0), *_resumed(1)])
    kept.restart()
    old = kept.read(OBJECT)
    add(kept, row(10, 12))
    kept.restart(looks=1, refuse=lambda name, _: (503, "later", "later") if name == OBJECT else None)
    assert kept.read(OBJECT) == old
    assert look(kept)["state"] == "current"
    assert "batch_plan" not in ev.all_ranks_evidence(kept.run)
    assert kept.restart()[0] == [OBJECT]
    fixed = kept.read(OBJECT)
    assert fixed["replica"]["covers"] == old["replica"]["covers"]
    assert fixed["replica"]["training_parts"] == {"0": 3, "1": 2}
    assert kept.restart() == ([], [])


def test_a_report_cannot_match_an_incomplete_listing(store, monkeypatch):
    scan = evidence_records.os.scandir
    order(store, 900, 2)
    add(store, row(900, 3))

    def listing(path):
        if str(path).endswith("attempt=900"):
            raise PermissionError("unreadable attempt")
        return scan(path)

    monkeypatch.setattr(evidence_records.os, "scandir", listing)
    assert look(store)["state"] != "current"


def test_a_watcher_judging_here_restores_the_attempt_order(store, monkeypatch, tmp_path):
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    seen = []

    def update(evidence, path):
        seen.append(evidence)
        if len(seen) == 1:
            order(store, 900, 2)
            add(store, row(900, 9, grad_norm="nan"))

    ev.watch(store.run, tmp_path / "view.json", rank=0, interval=0, polls=2, server_reports=False, on_update=update)
    assert len(seen) == 2
    assert not any(i["kind"] == "non_finite" for i in seen[1]["incidents"])


def test_a_comparison_needs_matching_integer_marks_for_every_rank(tmp_path, monkeypatch):
    kept = Store(tmp_path, monkeypatch, [*_resumed(0), *_resumed(1)])
    kept.restart()
    document = kept.read(OBJECT)
    reports = {}
    for n in (0, 1):
        folder = kept.run / f"rank={n}"
        reports[n] = ev._report_evidence(folder, ev.read_server_report(folder), document)
    assert "batch_plan" in ev.all_ranks_evidence(kept.run)
    assert "batch_plan" in ev.combine_rank_evidence(reports, status=document)
    for counts in ({"0": 1, "1": 2}, {"0": 2.0, "1": 2}, {"0": 2}, None):
        document["replica"]["training_parts"] = counts
        kept.write(OBJECT, document)
        assert "batch_plan" not in ev.all_ranks_evidence(kept.run)
        assert "batch_plan" not in ev.combine_rank_evidence(reports, status=document)
        assert kept.restart()[0] == [OBJECT]


@pytest.mark.parametrize("rank", [0, "all"])
def test_watching_an_ordinary_append_still_waits_for_the_next_report(store, tmp_path, rank):
    _forward_only(store, tmp_path, rank, republished=False)


@pytest.mark.parametrize("rank", [0, "all"])
def test_a_republished_report_on_forward_steps_preserves_the_watchers_wait(store, tmp_path, rank):
    _forward_only(store, tmp_path, rank, republished=True)


def _forward_only(store, tmp_path, rank, *, republished):
    seen = []

    def update(evidence, path):
        seen.append(evidence)
        if len(seen) == 1:
            add(store, row(2, 7))
            if republished:
                store.restart(looks=1, refuse=lambda name, _: (503, "later", "later") if name == OBJECT else None)
                add(store, row(2, 8))

    ev.watch(store.run, tmp_path / "view.json", rank=rank, interval=0, polls=2, report_grace=3600, on_update=update)
    assert len(seen) == 1 and look(store)["state"] == "behind"


def test_an_empty_one_rank_comparison_has_no_verdict_to_wait_for(store):
    status = store.read(OBJECT)
    status.pop("duplicate_batches")
    status.update(summary="active", server_running=True, world_size=1, written_at_ms=int(time.time() * 1000),
                  refresh_seconds=30.0, ranks=[{"rank": 0, "attempt": 2, "last_step": 7, "phase": "train",
                                               "state": "active", "stream": "open"}])
    store.write(OBJECT, status)
    add(store, row(2, 7))
    store.restart(looks=1, refuse=lambda name, _: (503, "later", "later") if name == OBJECT else None)
    assert store.read(OBJECT) == status and look(store)["state"] == "current"
    assert ev.all_ranks_evidence(store.run)["run_state"]["state"] == "healthy"
    assert ev._report_evidence(store.run / "rank=0", look(store), status)["run_state"]["state"] == "healthy"


def test_the_gap_is_unknown_when_new_parts_change_earlier_steps_too(store):
    add(store, row(2, 7))
    add(store, row(2, 3))
    status = mcp_status.get_all_ranks_status(mcp_source.Source(store.run), {})
    fresh = status["freshness"]
    assert fresh["current"] is False and fresh["why"] == "records_newer"
    assert (fresh["judged_to_step"], fresh["records_to_step"], fresh["unjudged_steps"]) == (6, 7, None)


def _comparison_store(tmp_path, monkeypatch, incident, *, fingerprints=True):
    rows = _probe_records(4, 5, 7, {(n, a): "launch" for n in (0, 1) for a in (1, 2)},
                          every=1, differ=[(1, 1, 3)] if incident else [])
    for rank, records in rows.items():
        if not incident:
            records[:] = [r for r in records if r["attempt"] == 2]
        for record in records:
            record["run_id"] = "r"
            step = record["step"]
            record["data"] = {"batches": 1, "epoch": 0, "data_rank": rank,
                              "batch_hash": "v2:shared" if incident and step == 3 else f"v2:{rank}-{step}"}
            if incident and rank == 1 and step == 2:
                record["replica"]["params"]["w"].update(fp=[2.0, 2.0, 0.25], sig="99")
            if not fingerprints:
                record.pop("replica", None)
                record.pop("replica_probe", None)
    kept = Store(tmp_path, monkeypatch, rows[0] + rows[1])
    kept.restart()
    before = kept.read(OBJECT)
    before.update(summary="active", server_running=True, world_size=2, written_at_ms=int(time.time() * 1000),
                  refresh_seconds=30.0, ranks=[{"rank": n, "attempt": 2, "last_step": 6, "phase": "train",
                                               "state": "active", "stream": "open"} for n in (0, 1)])
    if not incident:
        before.pop("duplicate_batches")
    kept.write(OBJECT, before)
    return kept, rows, before


@pytest.mark.parametrize("incident", [False, True])
def test_a_rank_rejudged_at_the_same_tip_invalidates_every_stored_comparison(tmp_path, monkeypatch, incident):
    kept, rows, before = _comparison_store(tmp_path, monkeypatch, incident)
    kinds = {"replica_drift", "replica_activation_mismatch", "duplicate_batches"}
    initial = ev.all_ranks_evidence(kept.run)
    assert {i["kind"] for i in initial["run_incidents"]} == (kinds if incident else set())
    assert all(initial["kind_checks"][kind]["value"] == "checked" for kind in kinds)
    local = ev.combine_rank_evidence({n: ev.build_evidence(records, watchdog=before) for n, records in rows.items()},
                                     status=before)
    assert all(local["kind_checks"][kind]["value"] == "checked" for kind in kinds)
    add(kept, row(2, 2))
    kept.restart(looks=1, refuse=lambda name, _: (503, "later", "later") if name == OBJECT else None)
    assert kept.read(OBJECT) == before
    reports = {}
    for n in (0, 1):
        folder = kept.run / f"rank={n}"
        look = ev.read_server_report(folder)
        reports[n] = {**ev._report_evidence(folder, look, before), "last_step": look["report"]["last_step"]}
    listed = {**before, "incidents": [{"kind": "duplicate_batches", **before["duplicate_batches"]}] if incident else []}
    for view in (ev.all_ranks_evidence(kept.run), ev.combine_rank_evidence(reports, status=listed)):
        assert view["judged_ranks"] == [0, 1]
        assert not view["run_incidents"]
        assert all(view["kind_checks"][kind]["value"] != "checked" for kind in kinds)
        if not incident:
            assert view["run_state"]["state"] == "unknown"
            assert any(r["code"] == "report_not_current" for r in view["run_state"]["reasons"])
    assert not any(i["kind"] == "duplicate_batches" for i in reports[0]["incidents"])
    if not incident:
        assert reports[0]["run_state"]["state"] == "unknown"
        failing = {**reports[0], "incidents": [{"kind": "non_finite", "step": 6, "layers": [], "grads": ["w"]}]}
        alert = ev.combine_rank_evidence({**reports, 0: failing}, status=listed)
        assert alert["run_state"]["state"] == "unhealthy"
    assert kept.read(OBJECT) == before
    assert kept.restart()[0] == [OBJECT]
    repaired_status = kept.read(OBJECT)
    assert repaired_status["replica"]["covers"] == before["replica"]["covers"]
    assert repaired_status.pop("duplicate_batches") is None
    kept.write(OBJECT, repaired_status)
    repaired = ev.all_ranks_evidence(kept.run)
    # The new judgment still includes historical probes and fingerprints, but only resolved batch hashes.
    assert {i["kind"] for i in repaired["run_incidents"]} == (kinds - {"duplicate_batches"} if incident else set())
    assert all(repaired["kind_checks"][kind]["value"] == "checked" for kind in kinds)
    unmarked = {n: {k: v for k, v in report.items() if k != "detection"} for n, report in reports.items()}
    bare = ev.combine_rank_evidence(unmarked, status=repaired_status)
    assert all(bare["kind_checks"][kind]["value"] != "checked" for kind in kinds)
    repaired_status["replica"]["covers"]["0"][1] = 6.0
    kept.write(OBJECT, repaired_status)
    wrong = ev.all_ranks_evidence(kept.run)
    assert all(wrong["kind_checks"][kind]["value"] != "checked" for kind in kinds)
    for report in reports.values():
        report["detection"].pop("report_training_parts")
    legacy = repaired_status["replica"]
    legacy.pop("training_parts")
    legacy["made_with"]["judge_revision"] = 7
    legacy["covers"]["0"][1] = 6
    old = ev.combine_rank_evidence(reports, status=repaired_status)
    assert all(old["kind_checks"][kind]["value"] == "checked" for kind in kinds)


@pytest.mark.parametrize("in_grace", [False, True])
def test_a_watcher_emits_the_repaired_comparison_even_when_only_its_marks_change(tmp_path, monkeypatch, in_grace):
    kept, _, before = _comparison_store(tmp_path, monkeypatch, False)
    add(kept, row(2, 2))
    kept.restart(looks=1, refuse=lambda name, _: (503, "later", "later") if name == OBJECT else None)
    assert kept.read(OBJECT) == before
    seen = []

    def update(evidence, path):
        seen.append(evidence["run_state"])
        if len(seen) == 1:
            assert kept.restart()[0] == [OBJECT]
            after = kept.read(OBJECT)
            assert after.pop("duplicate_batches") is None
            kept.write(OBJECT, after)
            if in_grace:
                add(kept, row(2, 7))

    ev.watch(kept.run, tmp_path / "view.json", rank=0, interval=0, polls=3, on_update=update)
    assert [v["state"] for v in seen] == ["unknown", "healthy"]
    assert [r["code"] for r in seen[0]["reasons"]] == ["report_not_current"]


def test_a_local_fallback_drops_the_obsolete_duplicate_but_keeps_a_live_alert(tmp_path, monkeypatch):
    kept, _, before = _comparison_store(tmp_path, monkeypatch, True)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    before["summary"] = "degraded"
    before["ranks"][1]["state"] = "lost"
    kept.write(OBJECT, before)
    add(kept, row(2, 2))
    seen = []
    ev.watch(kept.run, tmp_path / "view.json", rank=0, interval=0, polls=1, on_update=lambda e, p: seen.append(e))
    assert seen[0]["detection"]["source"] == "python"
    assert {i["kind"] for i in seen[0]["incidents"]} == {"rank_silent"}
    assert seen[0]["run_state"]["state"] == "unknown"


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("selected", [None, 0, 1])
def test_a_report_checks_comparison_marks_before_limiting_its_ranks(tmp_path, monkeypatch, recompute, selected):
    kept, _, _ = _comparison_store(tmp_path, monkeypatch, False)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    path = kept.run / f"rank={selected}" if selected is not None else kept.run

    def state():
        report, _ = evidence_report_store._store_document(path, generated_at_utc="2026-12-25T14:00:00Z", recompute=recompute)
        assert [r["rank"] for r in report["progress"]["ranks"]] == ([selected] if selected is not None else [0, 1])
        return report["progress"]["run_state"]

    assert state()["state"] == "healthy"
    add(kept, row(2, 2))
    kept.restart(looks=1, refuse=lambda name, _: (503, "later", "later") if name == OBJECT else None)
    assert state()["state"] == "unknown"
    assert kept.restart()[0] == [OBJECT]
    repaired = kept.read(OBJECT)
    assert repaired.pop("duplicate_batches") is None
    kept.write(OBJECT, repaired)
    assert state()["state"] == "healthy"


def test_recompute_preserves_a_current_duplicate_without_replica_observations(tmp_path, monkeypatch):
    kept, _, _ = _comparison_store(tmp_path, monkeypatch, True, fingerprints=False)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    report, _ = evidence_report_store._store_document(kept.run, generated_at_utc="2026-12-25T14:00:00Z", recompute=True)
    assert [i["step"] for i in report["incidents"] if i["kind"] == "duplicate_batches"] == [3]


@pytest.mark.parametrize("rank", [0, 1, None])
def test_compare_does_not_import_a_duplicate_invalidated_by_a_late_part(tmp_path, monkeypatch, rank):
    kept, _, _ = _comparison_store(tmp_path, monkeypatch, True)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)

    def duplicates():
        evidence = compare.open_run("r", source=kept.folder, rank=rank)["evidence"]
        return [i["step"] for i in evidence["incidents"] if i["kind"] == "duplicate_batches"]

    assert duplicates() == [3]
    add(kept, row(2, 2))
    if rank is None:
        (kept.run / "rank=1/attempt=2/part-00000002-00000002.parquet").write_text(json.dumps(row(2, 2, rank=1)) + "\n")
    assert duplicates() == []


def test_compare_judges_a_new_attempt_here_when_its_stored_report_is_still_older(tmp_path, monkeypatch):
    kept, _, before = _comparison_store(tmp_path, monkeypatch, False)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    add(kept, row(3, 7, grad_norm="nan"))
    before["ranks"][0].update(attempt=3, last_step=7)
    kept.write(OBJECT, before)
    opened = compare.open_run("r", source=kept.folder)
    assert opened["read_from"]["judged_ranks"] == [0, 1]
    assert any(i["kind"] == "non_finite" and i["step"] == 7 for i in opened["evidence"]["incidents"])


@pytest.mark.parametrize("when", ["cold", "warm", "in_grace"])
def test_a_single_watcher_rechecks_a_duplicate_after_only_a_peer_was_rejudged(tmp_path, monkeypatch, when):
    kept, _, before = _comparison_store(tmp_path, monkeypatch, True, fingerprints=False)
    seen = []

    def changed():
        add(kept, row(2, 2))
        kept.restart(looks=1, refuse=lambda name, _: (503, "later", "later") if name == OBJECT else None)
        assert kept.read(OBJECT) == before

    def update(evidence, path):
        seen.append([i["step"] for i in evidence["incidents"] if i["kind"] == "duplicate_batches"])
        assert evidence["rank"] == 1 and evidence["detection"]["source"] == "server"
        if when != "cold" and len(seen) == 1:
            changed()
            if when == "in_grace":
                part = kept.run / "rank=1/attempt=2/part-00000007-00000007.parquet"
                part.write_text(json.dumps(row(2, 7, rank=1)) + "\n")

    monkeypatch.setattr(evidence_records, "_read_part", lambda part: pytest.fail(f"watch opened {part}"))
    if when == "cold":
        changed()
    ev.watch(kept.run, tmp_path / "view.json", rank=1, interval=0, polls=1 if when == "cold" else 3,
             report_grace=3600, on_update=update)
    assert seen == ([[]] if when == "cold" else [[3], []])


def test_a_threshold_override_preserves_a_current_duplicate_only_while_the_inputs_match(tmp_path, monkeypatch):
    kept, _, _ = _comparison_store(tmp_path, monkeypatch, True, fingerprints=False)
    seen = []

    def read(part):
        assert part.parent.parent.name == "rank=0"
        return judge._read_records(part)

    def update(evidence, path):
        assert evidence["detection"]["source"] == "python"
        assert evidence["detection"]["thresholds"]["starve_window"] == 20
        seen.append([i["step"] for i in evidence["incidents"] if i["kind"] == "duplicate_batches"])
        if len(seen) == 1:
            add(kept, row(2, 2))

    monkeypatch.setattr(evidence_records, "_read_part", read)
    ev.watch(kept.run, tmp_path / "view.json", rank=0, interval=0, polls=3, starve_window=20, on_update=update)
    assert seen == [[3], []]


@pytest.mark.parametrize("late", [False, True])
def test_a_peer_ends_a_clean_comparison_only_when_the_judged_history_changes(tmp_path, monkeypatch, late):
    kept, _, before = _comparison_store(tmp_path, monkeypatch, False, fingerprints=False)
    seen = []
    monkeypatch.setattr(evidence_records, "_read_part", lambda part: pytest.fail(f"watch opened {part}"))

    def update(evidence, path):
        seen.append(evidence["run_state"]["state"])
        if len(seen) == 1:
            add(kept, row(2, 7))
            if late:
                add(kept, row(2, 2))
        elif len(seen) == 2:
            assert kept.read(OBJECT) == before
            kept.judge.look()
            fixed = kept.read(OBJECT)
            assert fixed.pop("duplicate_batches") is None
            kept.write(OBJECT, fixed)

    ev.watch(kept.run / "rank=1", tmp_path / "view.json", interval=0, polls=4, report_grace=3600, on_update=update)
    assert seen == (["healthy", "unknown", "healthy"] if late else ["healthy"])


def test_an_unreadable_peer_order_cannot_establish_a_current_duplicate(tmp_path, monkeypatch):
    kept, _, _ = _comparison_store(tmp_path, monkeypatch, True, fingerprints=False)
    (kept.run / "rank=0/attempts.json").write_text("{")
    seen = []
    ev.watch(kept.run, tmp_path / "view.json", rank=1, interval=0, polls=1, on_update=lambda e, p: seen.append(e))
    for incidents in (ev.all_ranks_evidence(kept.run)["run_incidents"], seen[0]["incidents"]):
        assert not any(i["kind"] == "duplicate_batches" for i in incidents)


def test_a_pending_comparison_names_the_previous_result_without_reinstating_it(tmp_path, monkeypatch):
    kept, _, status = _comparison_store(tmp_path, monkeypatch, True)
    replica = status["replica"]
    replica["remake_pending"] = True
    kept.write(OBJECT, status)
    shown = ev.all_ranks_evidence(kept.run)
    assert "replica" in shown and "replica_drift" in {i["kind"] for i in shown["run_incidents"]}
    assert ("The ranks' replica comparison is being made again from every rank's parts; the one shown is the last"
            " made, through rank 0 step 6 of attempt 2, rank 1 step 6 of attempt 2.") in ev._all_ranks_summary(shown)
    reports = {}
    for n in (0, 1):
        folder = kept.run / f"rank={n}"
        reports[n] = ev._report_evidence(folder, ev.read_server_report(folder), status)
    replica["covers"] = {str(n): [2, n] for n in range(22)}
    replica["covers"].update({"unsafe-rank": [2, 3], "23": ["unsafe-attempt", 3], "24": [2, "unsafe-step"],
                              "25": [True, 3], "26": [2, 1.0], "27": [2, -1]})
    kept.write(OBJECT, status)
    for held in (ev.all_ranks_evidence(kept.run), ev.combine_rank_evidence(reports, status=status)):
        assert "replica" not in held and "activation_across_ranks" not in held and not held["run_incidents"]
        assert held["replica_note"]["code"] == "status_replica_remake_pending"
        detail = held["replica_note"]["detail"]
        assert "the last comparison is withheld" in detail and "unsafe" not in detail
        assert detail.count(" of attempt ") == 20 and detail.endswith("and 2 more")
        assert all(held["kind_checks"][k]["value"] != "checked"
                   for k in ("replica_drift", "duplicate_batches", "replica_activation_mismatch"))


def test_whole_norms_wait_for_the_same_training_parts_even_at_an_unchanged_tip(tmp_path, monkeypatch):
    kept = Store(tmp_path, monkeypatch, [*_resumed(0), *_resumed(1)])
    kept.restart()
    source = mcp_source.Source(kept.run)

    def readings():
        path = tmp_path / "view.json"
        ev.watch(kept.run, path, rank="all", polls=1)
        return ev.all_ranks_evidence(kept.run), mcp_status.get_all_ranks_status(source, {}), json.loads(path.read_text())

    old = kept.read(OBJECT)["replica"]
    for view in readings():
        assert view["whole_norms"]["groups"][0]["weights"]["params"]["w"]["whole"] == 10.0
    add(kept, row(10, 12))
    kept.restart(looks=1, refuse=lambda name, _: (503, "later", "later") if name == OBJECT else None)
    for view in readings():
        assert "whole_norms" not in view
    kept.restart()
    new = kept.read(OBJECT)["replica"]
    assert new["covers"] == old["covers"] and new["training_parts"] == {"0": 3, "1": 2}
    for view in readings():
        assert view["whole_norms"] == new["whole_norms"]


@pytest.mark.parametrize("peer", [False, True])
def test_a_damaged_order_cannot_make_a_displaced_clean_attempt_the_basis_of_a_comparison(tmp_path, monkeypatch, peer):
    records = [row(1, 5, grad_norm="nan")] + [row(2, s, scalars={"loss": 1.0}) for s in range(40)]
    if peer:
        records.append(row(3, 5, rank=1))
    kept = Store(tmp_path, monkeypatch, records)
    other = Store(tmp_path / "reference", monkeypatch, records)
    other.restart()
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    order(kept, 1, 2)
    kept.restart()
    (kept.run / "rank=0/attempts.json").write_text("{")
    run = compare.open_run("r", source=kept.folder)
    assert run["read_from"].get("unknown_ranks") == [0]
    assert run["read_from"]["unknown_why"][0].startswith("earlier_attempt:")
    assert run["read_from"]["judged_ranks"] == ([1] if peer else [])
    assert run["evidence"]["run_state"]["state"] == "unknown"
    selected = compare.compare_runs(kept.run, other.run, rank=0)["divergence"]
    assert selected["state"] == "no_answer" and "earlier_attempt" in selected["detail"]
    if peer:
        whole = compare.compare_runs(kept.run, other.run)["divergence"]
        assert whole["ranks_compared"] == [1] and set(whole["ranks_not_read"]) == {0}
    order(kept, 1, 2)
    assert not compare.open_run("r", source=kept.folder)["read_from"].get("unknown_ranks")
    assert compare.compare_runs(kept.run, other.run, rank=0)["divergence"]["state"] == "no_divergence"


def test_a_cold_watch_cannot_judge_the_numeric_fallback_after_a_rollback(tmp_path, monkeypatch):
    kept = Store(tmp_path, monkeypatch, [row(9, 5), row(2, 5, grad_norm="nan")])
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    order(kept, 9, 2)
    kept.restart()
    path = kept.run / "rank=0/attempts.json"
    path.write_text("{")
    out = tmp_path / "rank.json"
    ev.watch(kept.run, out, rank=0, polls=1)
    held = json.loads(out.read_text())
    assert held["run_state"]["state"] == "unknown"
    assert held["freshness"]["why"] == "earlier_attempt" and not held.get("kind_checks")
    order(kept, 9, 2)
    ev.watch(kept.run, out, rank=0, polls=1)
    assert [i["kind"] for i in json.loads(out.read_text())["incidents"]] == ["repeated_steps", "non_finite"]


@pytest.mark.parametrize("state", ["missing", "unreadable", "unusable", "other_thresholds"])
def test_an_unreadable_order_cannot_supply_a_fallback_judgment(tmp_path, monkeypatch, state):
    kept = Store(tmp_path, monkeypatch, [row(2, 5, grad_norm="nan"), row(9, 6)])
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    order(kept, 2, 9)
    kept.restart()
    rank = kept.run / "rank=0"
    (rank / "attempts.json").write_text("{")
    path = rank / "incidents.json"
    if state == "missing":
        path.unlink()
    elif state != "other_thresholds":
        path.write_text("{" if state == "unreadable" else "{}")
    options = {"drift_tolerance": 0.0156} if state == "other_thresholds" else {}

    def watch(**kwargs):
        out = tmp_path / "rank.json"
        ev.watch(kept.run, out, rank=0, polls=1, **options, **kwargs)
        return json.loads(out.read_text())

    held = watch()
    assert held["detection"]["state"] == state
    assert held["run_state"]["state"] == "unknown" and not held.get("kind_checks") and not held["incidents"]
    assert any(r["code"] == "report_not_current" and "no current report" in r["detail"]
               for r in held["run_state"]["reasons"])
    assert held["detection"]["stored_attempt"] == 9
    judged = state == "other_thresholds"
    assert held["freshness"] == {"why": "thresholds_changed" if judged else "nothing_judged", "current": False,
                                 "judged_to_step": 6 if judged else None, "records_to_step": 6}
    assert ("report_attempt" in held["detection"]) == judged
    direct = watch(server_reports=False, attempt_order={("r", 0): [2, 9]})
    order(kept, 2, 9)
    assert watch()["incidents"] == direct["incidents"] and any(i["kind"] == "non_finite" for i in direct["incidents"])


@pytest.mark.parametrize("change", ["tolerance", "overflow", "version", "settings", "report", "partial", "both"])
def test_a_comparison_requires_the_settings_of_its_covered_reports(tmp_path, monkeypatch, change):
    kept = Store(tmp_path, monkeypatch, [*_resumed(0), *_resumed(1)])
    kept.restart()
    root = kept.run
    status = kept.read(OBJECT)
    replica = status["replica"]
    if change == "tolerance":
        replica["tolerance"] = 0.01
    elif change == "overflow":
        replica["made_with"]["drift_tolerance"] = 10**390
    elif change == "version":
        replica["v"] = True
    elif change == "settings":
        replica["made_with"]["whole_norms"] = True
    else:
        for n in range(2 if change == "both" else 1):
            path = root / f"rank={n}/incidents.json"
            report = json.loads(path.read_bytes())
            if change == "report":
                report["judge_revision"] = 999
            else:
                report["thresholds"]["drift_tolerance"] = 0.01
            path.write_text(json.dumps(report))
    kept.write(OBJECT, status)
    view = ev.all_ranks_evidence(root)
    assert "whole_norms" not in view and view["run_state"]["state"] != "healthy"
    assert "whole_norms" not in mcp_status.get_all_ranks_status(mcp_source.Source(root), {})
    if change != "partial":
        assert view["judged_ranks"] == [0, 1]
    path = tmp_path / "all.json"
    ev.watch(root, path, rank="all", polls=1)
    assert "whole_norms" not in json.loads(path.read_text())


@pytest.mark.parametrize("reverse", [True, False])
def test_a_recomputing_watch_follows_order_changes_without_a_new_part(tmp_path, monkeypatch, reverse):
    from tensorquill import evidence_watch

    kept = Store(tmp_path, monkeypatch, [row(9, 5), row(2, 5, grad_norm="nan")])
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    first, second = ((2, 9), (9, 2)) if reverse else ((9, 2), (2, 9))
    order(kept, *first)
    path = kept.run / "rank=0/attempts.json"
    actions = iter([lambda: order(kept, *second), lambda: path.write_text("{"), lambda: order(kept, *second)])
    monkeypatch.setattr(evidence_watch.time, "sleep", lambda _: next(actions)())
    seen = []
    ev.watch(kept.run, tmp_path / "out.json", rank=0, polls=4, interval=0, server_reports=False,
             on_update=lambda answer, _: seen.append(answer))
    assert [any(i["kind"] == "non_finite" for i in s["incidents"]) for s in seen] == [
        not reverse, reverse, False, reverse]
    assert seen[2]["run_state"]["state"] == "unknown" and not seen[2].get("kind_checks")
    assert seen[2]["freshness"]["why"] == "nothing_judged"


@pytest.mark.parametrize("cli", [False, True])
def test_a_direct_judgment_does_not_clear_a_comparison_with_stale_settings(tmp_path, monkeypatch, cli):
    from test_batch_plan_end_races import command

    kept, _, status = _comparison_store(tmp_path, monkeypatch, False)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)

    def read():
        return command(kept.run, "--rank", "0") if cli else ev.build_evidence(kept.run, rank=0)

    assert read()["run_state"]["state"] == "healthy"
    status["replica"]["made_with"]["drift_tolerance"] = 0.01
    kept.write(OBJECT, status)
    assert read()["run_state"]["state"] == "unknown"


@pytest.mark.parametrize("rank", [0, "all"])
def test_an_ineligible_report_cannot_become_the_verified_prefix_during_grace(tmp_path, monkeypatch, rank):
    from tensorquill import evidence_watch

    kept = Store(tmp_path, monkeypatch, [row(2, 5), row(9, 5, grad_norm="nan")])
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    order(kept, 2, 9)
    kept.restart()
    (kept.run / "rank=0/attempts.json").write_text("{")

    def repair_order(_):
        order(kept, 2, 9)
        (kept.run / "rank=0/incidents.json").unlink()

    monkeypatch.setattr(evidence_watch.time, "sleep", repair_order)
    seen = []
    ev.watch(kept.run, tmp_path / "out.json", rank=rank, polls=2, interval=0, report_grace=3600,
             on_update=lambda answer, _: seen.append(answer))
    assert seen[0]["run_state"]["state"] == "unknown"
    if rank == "all":
        assert seen[-1]["ranks_by_state"] == {"missing": [0]} and not seen[-1]["incident_groups"]
    else:
        assert seen[-1]["detection"]["source"] == "python"
        assert "non_finite" in {i["kind"] for i in seen[-1]["incidents"]}


def test_a_supplied_order_can_resolve_the_rank_when_the_stored_order_cannot(tmp_path, monkeypatch):
    kept = Store(tmp_path, monkeypatch, [row(2, 5), row(9, 5, grad_norm="nan")])
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    order(kept, 2, 9)
    kept.restart()
    (kept.run / "rank=0/attempts.json").write_text("{")
    out = tmp_path / "rank.json"
    for ranked, expected in (([2, 9], True), ([9, 2], False)):
        ev.watch(kept.run, out, rank=0, polls=1, attempt_order={("r", 0): ranked})
        result = json.loads(out.read_text())
        assert result["detection"]["source"] == "python"
        assert any(i["kind"] == "non_finite" for i in result["incidents"]) == expected


@pytest.mark.parametrize("number", [0, 1])
@pytest.mark.parametrize("key, value", [
    ("judge_revision", 999), ("judge_revision", None), ("judge_revision", True),
    ("drift_tolerance", None), ("drift_tolerance", 10**390), ("drift_tolerance", True),
    ("overload_threshold", 10**390), ("starve_ratio", 10**390),
], ids=["unknown_revision", "no_revision", "typed_revision", "assumed", "overflow", "boolean", "overload", "ratio"])
def test_recombination_requires_the_original_mark_and_an_applied_tolerance(tmp_path, monkeypatch, number, key, value):
    kept = Store(tmp_path, monkeypatch, [*_resumed(0), *_resumed(1)])
    kept.restart()
    status = kept.read(OBJECT)
    path = kept.run / f"rank={number}/incidents.json"
    original = path.read_bytes()
    damaged = json.loads(original)
    fields = damaged if key == "judge_revision" else damaged["thresholds"]
    if value is None:
        del fields[key]
    else:
        fields[key] = value
    for contents, repaired in [(json.dumps(damaged).encode(), False), (original, True)]:
        path.write_bytes(contents)
        supported = repaired or key in ("overload_threshold", "starve_ratio")
        reports = {}
        for n in (0, 1):
            folder = kept.run / f"rank={n}"
            look = ev.read_server_report(folder)
            reports[n] = ev._report_evidence(folder, look, status)
            detection = reports[n]["detection"]
            if repaired or n != number:
                assert detection.get("report_judge_revision") == JUDGE_REVISION
            elif key != "judge_revision":
                assert key in detection["thresholds_assumed"]
        combined = ev.combine_rank_evidence({n: json.loads(json.dumps(r)) for n, r in reports.items()}, status=status)
        assert ("batch_plan" in combined) is supported
        direct = ev.all_ranks_evidence(kept.run)
        assert direct["judged_ranks"] == [0, 1]
        assert ("whole_norms" in direct) is supported
        assert ("whole_norms" in mcp_status.get_all_ranks_status(mcp_source.Source(kept.run), {})) is supported


@pytest.mark.parametrize("mode", ["direct", "watch", "threshold"])
def test_new_rows_under_the_same_tip_cannot_keep_an_older_comparison(tmp_path, monkeypatch, mode):
    kept, _, _ = _comparison_store(tmp_path, monkeypatch, True, fingerprints=False)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    original = evidence_records._parquet_parts
    inserted = []

    def select(*args, **kwargs):
        if not inserted:
            inserted.append(add(kept, row(2, 2, grad_norm="nan")))
        return original(*args, **kwargs)

    def read():
        if mode == "direct":
            view = ev.build_evidence(kept.run, rank=0)
        else:
            options = {"server_reports": False} if mode == "watch" else {"starve_window": 20}
            output = tmp_path / "held.json"
            ev.watch(kept.run, output, polls=1, interval=0, rank=0, **options)
            view = json.loads(output.read_bytes())
        return {(i["kind"], i["step"]) for i in view["incidents"]}

    assert ("duplicate_batches", 3) in read()
    monkeypatch.setattr(evidence_records, "_parquet_parts", select)
    during = read()
    assert inserted and ("non_finite", 2) in during
    assert ("duplicate_batches", 3) not in during
    assert during == read()


@pytest.mark.parametrize("first,last", [(2, 9), (9, 2)])
@pytest.mark.parametrize("stage", ["judgment", "setup", "divergence"])
def test_rejected_order_cannot_be_reopened_to_compare_steps(tmp_path, monkeypatch, first, last, stage):
    inputs = [row(first, 5, grad_norm="nan")] + [row(last, s, scalars={"loss": 1.0}) for s in range(40)]
    kept, other = (Store(p, monkeypatch, inputs) for p in (tmp_path, tmp_path / "other"))
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    for store in (kept, other):
        order(store, first, last)
        store.restart()
    if stage == "judgment":
        (kept.run / "rank=0/incidents.json").unlink()
    original = evidence_records._parquet_parts
    damage = []

    def change(folder, *args, **kwargs):
        if (not damage and (folder == kept.run or kept.run in folder.parents)
                and (stage != "divergence" or kwargs.get("scalars"))):
            damage.append((kept.run / "rank=0/attempts.json").write_text("{"))
        return original(folder, *args, **kwargs)

    def state():
        return compare.compare_runs(kept.run, other.run, rank=0)["divergence"]["state"]

    assert state() == "no_divergence"
    monkeypatch.setattr(evidence_records, "_parquet_parts", change)
    observed = state()
    assert damage and observed == "no_answer"
    assert state() == "no_answer"
    order(kept, first, last)
    assert state() == "no_divergence"


def test_an_unidentified_part_ends_grace_even_if_the_report_is_missing(tmp_path, monkeypatch):
    kept, _, _ = _comparison_store(tmp_path, monkeypatch, True, fingerprints=False)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    rank = kept.run / "rank=0"
    report = rank / "incidents.json"
    original = report.read_bytes()
    bad = rank / "attempt=1/part-unknown.parquet"
    readings = []

    def update(evidence, path):
        readings.append((evidence["run_state"]["state"], {i["kind"] for i in evidence["incidents"]}))
        if len(readings) == 1:
            report.unlink()
            bad.write_text(json.dumps(row(1, 1)) + "\n")
        elif len(readings) == 2:
            bad.unlink()
            report.write_bytes(original)

    ev.watch(kept.run, tmp_path / "out.json", rank=0, interval=0, polls=3, report_grace=3600, on_update=update)
    assert readings == [("unhealthy", {"duplicate_batches"}), ("unknown", set()), ("unhealthy", {"duplicate_batches"})]


@pytest.mark.parametrize("rank", [0, None])
def test_a_later_divergence_read_respects_the_opened_report_marks(tmp_path, monkeypatch, rank):
    rows = [row(2, s, rank=n, scalars={"loss": 1.0}) for s in range(40) for n in (0, 1)]
    kept, other = (Store(p, monkeypatch, rows) for p in (tmp_path, tmp_path / "other"))
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    for store in (kept, other):
        order(store, 2)
        store.restart()
    opened = [compare.open_run(store.run, rank=rank) for store in (kept, other)]

    def divergence():
        return compare.where_runs_part(opened, ["A", "B"])

    assert divergence()["state"] == "no_divergence"
    added = add(kept, row(2, 15))
    changed = divergence()
    if rank is None:
        assert changed["ranks_compared"] == [1] and 0 in changed["ranks_not_read"]
    else:
        assert changed["state"] == "no_answer"
    added.unlink()
    assert divergence()["state"] == "no_divergence"


def test_a_failed_owner_listing_cannot_supply_a_comparison(tmp_path, monkeypatch):
    import os

    kept, _, _ = _comparison_store(tmp_path, monkeypatch, True, fingerprints=False)
    monkeypatch.setattr(evidence_records, "_read_part", judge._read_records)
    scan = os.scandir
    failed = []

    def blocked(folder):
        if folder == kept.run:
            failed.append(folder)
            raise OSError("temporarily unavailable")
        return scan(folder)

    with monkeypatch.context() as unavailable:
        unavailable.setattr(os, "scandir", blocked)
        with pytest.raises(ValueError):
            ev.build_evidence(kept.run, rank=0)
        assert failed
    assert "duplicate_batches" in {i["kind"] for i in ev.build_evidence(kept.run, rank=0)["incidents"]}
