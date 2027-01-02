"""A gradient boundary belongs only to its own incident, including on replay."""

import copy
import hashlib
import json

from tensorquill.evidence import build_evidence
from tensorquill.judge import report_from_evidence


def _guidance(report):
    hit, = [entry for entry in report["incidents"] if entry["kind"] == "non_finite"]
    return hit["guidance"]


def _receipt(report):
    incident, = [entry for entry in report["incidents"] if entry["kind"] == "non_finite"]
    data = [report["gradient_layout_digest"], report["gradient_boundary"], incident["gradients"], incident["batch"]]
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def _measurement(guidance):
    first = guidance["supporting_measurements"][0]
    assert first["name"] == "evidence.gradient_boundary"
    assert first["step"] == 42
    return first


def test_legacy_gradient_names_do_not_establish_a_finite_suffix():
    evidence = build_evidence([dict(run_id="boundary", rank=0, attempt=2, step=42,
                                    grad_norms={"blocks.0.weight": "inf", "blocks.1.weight": 1.0})])
    report = report_from_evidence(evidence, attempt=2, last_step=42, steps=1, rebuilds=0)
    guidance = _guidance(report)
    first = _measurement(guidance)
    assert first["status"] == "unavailable"
    assert first["value"] == {"status": "unavailable", "reason": "evidence_missing"}
    assert "replay" in guidance["next_check"]["action"].lower()


def test_observed_boundary_precedes_replay_and_keeps_the_recorded_scope():
    from _gradient_boundary import case

    row, manifest = case()
    evidence = build_evidence([row], run_manifest=manifest)
    report = report_from_evidence(evidence, attempt=2, last_step=42, steps=1, rebuilds=0)
    proof = evidence["gradient_boundary"]
    assert report["gradient_boundary"] == proof
    guidance = _guidance(report)
    first = _measurement(guidance)
    assert first["status"] == "present"
    assert first["value"] == proof["value"]
    assert first["value"]["boundary"] == [17, 18]
    assert "18–35" in guidance["observed"]["summary"]
    action = guidance["next_check"]["action"].lower()
    assert action.index("17 and 18") < action.index("replay")
    proof["value"]["examples"][0] = "/home/alice/secret"
    forged = report_from_evidence(evidence, attempt=2, last_step=42, steps=1)
    assert "secret" not in json.dumps(forged)
    assert _measurement(_guidance(forged))["status"] == "unavailable"


def test_late_layout_updates_watch_and_mcp_without_changing_the_incident(tmp_path):
    from _gradient_boundary import case
    from tensorquill import mcp_server as mcp
    from tensorquill.evidence import watch

    row, manifest = case()
    path = tmp_path / "boundary.rank0.jsonl"
    path.write_text(json.dumps(row) + "\n")
    layout = tmp_path / "boundary.run.json"
    source = mcp.Source(path)
    views = []
    replies = []
    cached = []

    def observe(evidence, _):
        views.append(evidence)
        replies.append(mcp.get_incident(source, {"id": "non_finite@42"}))
        cached.append(source.open(None)["evidence"].get("gradient_boundary"))
        if len(views) == 1:
            layout.write_text(json.dumps(manifest))
        else:
            layout.unlink(missing_ok=True)

    watch(path, polls=3, interval=0.01, on_update=observe, output=tmp_path / "evidence.json")
    assert len(views) == 3
    assert cached == [None, views[1]["gradient_boundary"], None]
    assert views[0]["incidents"] == views[1]["incidents"] == views[2]["incidents"]
    assert [answer["id"] for answer in replies] == ["non_finite@42"] * 3
    assert [_measurement(reply["guidance"])["status"] for reply in replies] == [
        "unavailable", "present", "unavailable"]
    assert _measurement(replies[1]["guidance"])["value"] == views[1]["gradient_boundary"]["value"]


def test_judge_refreshes_only_the_affected_rank_and_rejects_a_stale_or_forged_proof(tmp_path):
    from _gradient_boundary import case
    from tensorquill.evidence import read_server_report
    from tensorquill.evidence_report_store import _store_document
    from test_judge_listing_work import _judge, _part

    row, manifest = case()
    row["microbatches"] = 2
    folder = _part(tmp_path, "boundary", 0, 2, [row]).parent.parent
    other = _part(tmp_path, "boundary", 1, 2, [dict(row, rank=1, grad_norm=1., grad_norms={})]).parent.parent
    layout = folder.parent / "run.json"
    reports = []

    def accept(path, body):
        if path.endswith("/report"):
            report = json.loads(body)
            reports.append(report["rank"])
            ((folder if report["rank"] == 0 else other) / "incidents.json").write_bytes(body)
        return 204, "", ""

    def restart():
        judge, _ = _judge(tmp_path)
        judge.put = accept
        judge.look()
        return judge

    judge = restart()
    target = folder / "incidents.json"
    legacy = json.loads(target.read_text())
    assert _measurement(_guidance(legacy))["status"] == "unavailable"
    reports.clear()
    layout.write_text(json.dumps(manifest))
    judge.look()
    assert reports == [0]
    stored = json.loads(target.read_text())
    observed = _measurement(_guidance(stored))
    assert observed["value"]["boundary"] == [17, 18]
    for recompute in (False, True):
        document, _ = _store_document(folder.parent, generated_at_utc="2027-01-02T00:00:00Z", recompute=recompute)
        assert _measurement(_guidance(document)) == observed
    read = read_server_report(folder)["report"]
    assert read["gradient_boundary"] == stored["gradient_boundary"]
    assert "gradient_evidence_digest" not in read
    edited = json.loads(target.read_text())
    edited["gradient_boundary"]["value"]["timing"] = "optimizer_pre"
    target.write_text(json.dumps(edited))
    assert "gradient_boundary" not in read_server_report(folder)["report"]
    edited = copy.deepcopy(stored)
    batch = edited["incidents"][0]["batch"]
    assert batch["microbatches"] == 2
    batch["microbatches"] = 3
    target.write_text(json.dumps(edited))
    changed_batch = read_server_report(folder)["report"]
    assert changed_batch["incidents"][0]["batch"] == batch
    assert "gradient_boundary" not in changed_batch
    batch["step_skipped"] = None
    edited["gradient_evidence_digest"] = _receipt(edited)
    target.write_text(json.dumps(edited))
    assert read_server_report(folder)["report"]["gradient_boundary"] == stored["gradient_boundary"]
    assert stored["gradient_evidence_digest"] == _receipt(stored)
    edited = dict(stored)
    del edited["gradient_evidence_digest"]
    target.write_text(json.dumps(edited))
    assert "gradient_boundary" not in read_server_report(folder)["report"]
    target.write_text(json.dumps(stored))
    reports.clear()
    restart()
    assert reports == []
    target.write_text(json.dumps(legacy))
    restart()
    assert reports == [0]
    assert _measurement(_guidance(json.loads(target.read_text()))) == observed
    reports.clear()
    damaged = json.loads(target.read_text())
    damaged["gradient_boundary"]["value"]["examples"][0] = "/home/alice/private"
    target.write_text(json.dumps(damaged))
    assert "private" not in str(read_server_report(folder)["report"])
    target.write_text(json.dumps(stored))
    manifest["config"]["tensorquill_gradient_layout"]["attempt"] = 3
    layout.write_text(json.dumps(manifest))
    assert "gradient_boundary" not in read_server_report(folder)["report"]
    judge = restart()
    assert reports == [0]
    changed = json.loads(target.read_text())
    assert _measurement(_guidance(changed))["status"] == "unavailable"
    assert "gradient_evidence_digest" not in changed
    changed["gradient_boundary"] = stored["gradient_boundary"]
    changed["gradient_evidence_digest"] = _receipt(changed)
    target.write_text(json.dumps(changed))
    assert "gradient_boundary" not in read_server_report(folder)["report"]
    layout.write_text("{")
    judge.look()
    assert reports == [0, 0]
    assert _measurement(_guidance(json.loads(target.read_text()))) == _measurement(_guidance(legacy))


def test_group_guidance_stays_on_the_representative_and_rejects_ambiguous_saved_evidence(tmp_path):
    from _gradient_boundary import case
    from tensorquill import mcp_server as mcp
    from tensorquill.evidence import combine_rank_evidence

    row, manifest = case()
    other = build_evidence([dict(row, rank=2)], run_manifest=manifest)
    del row["grad_norms"]["blocks.35.weight"]
    chosen = build_evidence([dict(row, rank=1)], run_manifest=manifest)
    combined = combine_rank_evidence({1: chosen, 2: other})
    combined["view"] = "all_ranks"
    path = tmp_path / "boundary.evidence.json"

    def result():
        path.write_text(json.dumps(combined))
        answer = mcp.get_incident(mcp.Source(path), {"id": "non_finite@42"})
        assert answer["guidance"]["location"]["rank"] == 1
        return _measurement(answer["guidance"])["value"]

    assert combined["gradient_boundary_by_rank"][1]["gradient_boundary"]["value"]["status"] == "observed"
    assert result() == {"status": "unavailable", "reason": "incomplete_coverage"}
    combined["gradient_boundary_by_rank"].append(combined["gradient_boundary_by_rank"][0])
    assert result() == {"status": "unavailable", "reason": "identity_mismatch"}


def test_mcp_does_not_attach_a_later_attempt_at_the_same_step(tmp_path):
    from _gradient_boundary import case
    from tensorquill import mcp_server as mcp

    row, manifest = case()
    path = tmp_path / "boundary.rank0.jsonl"
    path.write_text(json.dumps(row) + "\n")
    manifest["config"]["tensorquill_gradient_layout"]["attempt"] = "all"
    (tmp_path / "boundary.run.json").write_text(json.dumps(manifest))

    class DuringRestore(mcp.Source):
        def open(self, *args, **kwargs):
            reading = super().open(*args, **kwargs)
            with path.open("a") as out:
                out.write(json.dumps(row) + "\n")
            return reading

    for attempt, status in [(3, "present"), (4, "unavailable")]:
        row["attempt"] = attempt
        if attempt == 4:
            del row["grad_norms"]["blocks.35.weight"]
        answer = mcp.get_incident(DuringRestore(path), {"id": "non_finite@42"})
        assert answer["incident"]["batch"]["attempt"] == attempt - 1
        assert "guidance" not in answer and answer["guidance_note"]
        current = mcp.get_incident(mcp.Source(path), {"id": "non_finite@42"})
        assert current["guidance"]["location"]["attempt"] == attempt
        measurement = _measurement(current["guidance"])
        assert measurement["status"] == status
        if attempt == 4:
            assert measurement["value"]["reason"] == "incomplete_coverage"


def test_explicit_manifest_changes_refresh_an_unchanged_training_file(tmp_path):
    from _gradient_boundary import case
    from tensorquill.evidence import watch

    row, manifest = case()
    path = tmp_path / "boundary.rank0.jsonl"
    path.write_text(json.dumps(row) + "\n")
    layout = tmp_path / "other.run.json"
    for source in (layout, {}):
        seen = []

        def update(view, _):
            seen.append(view.get("gradient_boundary", {}).get("value", {}).get("status"))
            if len(seen) in (1, 2):
                manifest["config"]["tensorquill_gradient_layout"]["attempt"] = len(seen) + 1
                if source is layout:
                    layout.write_text(json.dumps(manifest))
                else:
                    source.update(manifest)
            elif source is layout:
                layout.unlink(missing_ok=True)
            else:
                source.clear()

        watch(path, run_manifest=source, polls=5, interval=0, on_update=update, output=tmp_path / "evidence.json")
        assert seen == [None, "observed", "unavailable", None]


def test_gradient_detail_yields_to_the_original_incident_and_batch_at_both_limits(tmp_path):
    from _gradient_boundary import case
    from tensorquill import judge as jd
    from test_judge_listing_work import _judge, _part

    row, manifest = case()
    folder = _part(tmp_path, "boundary", 0, 2, [row]).parent.parent
    (folder.parent / "run.json").write_text(json.dumps(manifest))
    target = folder / "incidents.json"
    sent = []

    def accept(path, body):
        if path.endswith("/report"):
            sent.append(body)
            if len(body) > cap:
                return 413, "", ""
            target.write_bytes(body)
        return 204, "", ""

    def restart():
        worker, _ = _judge(tmp_path)
        worker.put = accept
        worker.look()

    cap = jd.INTAKE_CAP
    restart()
    original = json.loads(target.read_text())
    assert _measurement(_guidance(original))["status"] == "present"
    plain = dict(original)
    plain.pop("gradient_boundary")
    plain.pop("gradient_evidence_digest")
    plain["incidents"] = [{k: v for k, v in hit.items() if k != "guidance"} for hit in original["incidents"]]
    assert plain["incidents"][0]["batch"]["attempt"] == 2
    for keep_mark in (True, False):
        if not keep_mark:
            plain.pop("gradient_layout_digest")
        expected = jd.report_body(plain)
        cap = len(expected)
        made, body, omitted = jd._bounded_report(original, cap)
        assert omitted == 0 and made == plain and body == expected
        target.unlink()
        sent.clear()
        restart()
        assert len(sent) > 1 and sent[-1] == expected == target.read_bytes()
        for body in sent:
            offer = json.loads(body)
            assert ("gradient_boundary" in offer) == ("gradient_evidence_digest" in offer)
        sent.clear()
        restart()
        assert not sent
