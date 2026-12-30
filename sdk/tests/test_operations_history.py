"""Operations evidence read against an independent selection, without a live transport."""

import json

import pytest

from tensorquill import evidence_report, offline

from test_compute_at_risk import _spiked

AT = "2026-12-28T00:00:00Z"


def _report(tmp_path, *, stall=20, **options):
    rows = [dict(row, run_id="trial", attempt=15, rank=0) for row in _spiked(stall_at=stall, **options)]
    path = tmp_path / "trial.rank0.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    source = evidence_report._rank_file_report(path, generated_at_utc=AT)[0]
    selected = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch-A", 15, 0, len(rows) - 1, "history"),))
    return source, selected


def _read(source, selected, **options):
    from tensorquill import offline_operations as operations

    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected, **options)
    return operations.read_operations(data, selected=selected)["payload"]


def test_only_the_python_readers_first_qualifying_incident_starts_a_span(tmp_path):
    from tensorquill import offline_operations as operations

    source, selected = _report(tmp_path)
    risk = _read(source, selected)["risk"]
    assert (risk["incident"], risk["since_step"], risk["until_step"]) == ("data_stalled", "20", "29")
    assert risk["hours"] == source["progress"]["compute_at_risk"]["hours"] == 0.15
    source, selected = _report(tmp_path, stall=40)
    assert _read(source, selected)["risk"] == {"state": "no_incident"}
    source, selected = _report(tmp_path, ts=lambda s: 0 if s == 29 else s)
    risk = _read(source, selected)["risk"]
    assert risk["hours"] is None and risk["reason"] == "clock_backwards"
    wire = json.loads(operations.export_operations(json.dumps(source).encode(), occurrence=selected))
    wire["risk"]["reason"] = "missing_step"
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps(wire).encode(), selected=selected)


def test_peer_hours_keep_missing_ranks_and_do_not_become_a_total_for_a_smaller_scope(tmp_path):
    from tensorquill import offline_operations as operations
    from test_selected_run_report import _manifest_of, _report as folder_report

    for rank in range(2):
        rows = [dict(row, run_id="trial", attempt=15, rank=rank) for row in _spiked(stall_at=20 - rank)]
        (tmp_path / f"trial.rank{rank}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    _manifest_of(tmp_path, "trial", world=3)
    report = folder_report(tmp_path)
    windows = tuple(offline.RankWindow(n, "launch-A", 15, 0, 29, f"part{n}") for n in range(2))
    selected = offline.Occurrence("trial", report["snapshot"]["snapshot_sha256"], windows)
    data = operations.export_operations(json.dumps(report).encode(), occurrence=selected)
    result = operations.read_operations(data, selected=selected)
    risk = result["payload"]["risk"]
    assert (risk["since_rank"], risk["since_step"]) == (1, "19")
    assert risk["rank_hours"] == report["progress"]["compute_at_risk"]["rank_hours"]
    assert risk["ranks"] == {"0": 0.15, "1": 600 / 3600}
    assert risk["ranks_unknown"] == result["coverage"]["missing"] == [2]
    assert result["coverage"]["unjudged"] == [{"rank": 2, "state": "nothing_stored"}]
    current = selected._replace(revision="1" * 64)
    smaller = operations.scope_operations(data, ranks=(1,))
    with pytest.raises(ValueError):
        operations.read_operations(smaller, selected=current)
    old = operations.read_operations(smaller, selected=current, earlier=(selected,))
    assert old["match"] == "historical" and old["scope"] == [1]
    assert old["payload"]["risk"] == {"state": "narrowed"}
    with pytest.raises(ValueError):
        operations.scope_operations(smaller, ranks=(0, 1))
    rows[-1].pop("ts")
    (tmp_path / "trial.rank1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = folder_report(tmp_path)
    risk = _read(report, selected._replace(revision=report["snapshot"]["snapshot_sha256"]))["risk"]
    assert risk["rank_hours"] is None and risk["ranks"] == {"0": 0.15}
    assert risk["unavailable"] == {"1": "missing_clock"}


def _input(source, selected, rows):
    summary = offline.export_summary(json.dumps(source).encode(), occurrence=selected)
    return json.dumps({"version": 1, "scope": json.loads(summary)["identity"], "rows": rows}).encode()


def test_a_stopped_capture_never_advances_after_a_replay_conflict_or_refusal(tmp_path):
    from tensorquill import sink

    path = tmp_path / "trial.rank0.jsonl"
    _, selected = _report(tmp_path, steps=11)
    assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=15, reason="sink_error", step=10)
    source = evidence_report._rank_file_report(path, generated_at_utc=AT)[0]
    selected = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
    rows = [
        {"rank": 0, "at_ms": 1100, "source": "capture", "flushes": 2, "queue_high_water": 0,
         "lost_observations": 1, "started_ms": 1000},
        {"rank": 0, "at_ms": 1200, "source": "transport", "ledger": {"stored": 1, "replayed": 1,
         "conflict": 1, "late": 0, "dropped": 0, "unproven": 0}, "refused_batches": 1, "lag_ms": 120},
        {"rank": 0, "at_ms": 1700, "source": "watchdog", "phase": "eval", "heartbeat_age_seconds": 0.5,
         "contact": "stale"},
        {"rank": 0, "at_ms": 2000, "source": "trainer", "training_step": "20"},
        {"rank": 0, "at_ms": 2100, "source": "watchdog", "read_error": True},
    ]
    payload = _read(source, selected, observations=_input(source, selected, rows))
    assert payload["progress"] == [{"rank": 0, "stored_step": "10", "judged_step": "10",
                                     "capture_stopped": True, "stopped_step": "10", "observations": rows}]
    assert "gap" not in payload["progress"][0]["observations"][1]["ledger"]
    assert _read(source, selected)["progress"][0]["observations"] == []
    for invalid in ({"ledger": {"accepted": 2}}, {"ledger": {"stored": True}}, {"refused_batches": -1},
                    {"stored_step": "20"}, {"rank": 1}, {"path": "/private"}):
        with pytest.raises(ValueError):
            _read(source, selected, observations=_input(source, selected, [{**rows[1], **invalid}]))
    foreign = json.loads(_input(source, selected, rows))
    foreign["scope"]["ranks"][0]["attempt"] = "14"
    with pytest.raises(ValueError):
        _read(source, selected, observations=json.dumps(foreign).encode())


def _pairs(collector, enabled):
    return [{"rank": 0, "collector": collector, "mode": mode, "revision": "a" * 64, "setup": "b" * 64,
             "warmup": 10, "ms_per_update": duration, "p50_ms": 99, "p95_ms": 120,
             "peak_bytes": 1024, "queue_high_water": 2, "lost_observations": 0}
            for baseline in (100, 99, 100, 100, 100)
            for mode, duration in (("off", baseline), ("on", enabled))]


def test_cost_uses_measured_combined_pairs_and_the_same_revision_spread_inclusively(tmp_path):
    source, selected = _report(tmp_path)
    trials = _pairs("host", 101) + _pairs("device", 99) + _pairs("combined", 103)
    host, device, combined = _read(source, selected, benchmarks=_input(source, selected, trials))["benchmarks"]
    assert host["trials"] == trials[:10]
    assert host["control_ms"] == 100 and host["ms_per_update"] == 101 and host["spread_ms"] == 1
    assert (host["percent"], host["comparison"]) == (1, "level")
    assert (device["percent"], device["comparison"]) == (-1, "level")
    assert (combined["percent"], combined["comparison"]) == (3, "slower")
    for problem in ({"revision": "c" * 64}, {"setup": "c" * 64}, {"mode": "off"}, {"warmup": 0}):
        rows = [*trials[:9], {**trials[9], **problem}]
        (cost,) = _read(source, selected, benchmarks=_input(source, selected, rows))["benchmarks"]
        assert cost["percent"] is None and cost["comparison"] == "unknown"
    (partial,) = _read(source, selected, benchmarks=_input(source, selected, trials[:8]))["benchmarks"]
    assert partial["percent"] is None and partial["comparison"] == "unknown"
    cold = [dict(row, warmup=0) for row in trials[:10]]
    (unwarmed,) = _read(source, selected, benchmarks=_input(source, selected, cold))["benchmarks"]
    assert unwarmed["percent"] is None and unwarmed["comparison"] == "unknown"
    assert _read(source, selected)["benchmarks"] == []


def _owner(tmp_path, monkeypatch, replies, *, revision=1, attempt=15, launch="launch-A", alias=7, attempts_by_rank=None):
    import urllib.request
    from contextlib import nullcontext
    from types import SimpleNamespace

    from tensorquill.trigger import DeliveryHistory, Trigger

    def request(*args, **kwargs):
        return nullcontext(SimpleNamespace(status=replies.pop(0)))

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: SimpleNamespace(open=request))
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    history = DeliveryHistory("trial", attempt, revision, launch=launch, webhook_alias=alias,
                              attempts_by_rank=attempts_by_rank)
    return Trigger(webhook="https://private.invalid/token", state_path=tmp_path / "state.json",
                   history=history, log=lambda _: None, retry_seconds=0)


def _incident():
    return {"run_id": "trial", "incidents": [{"kind": "non_finite", "step": 7, "detail": "secret body"}]}


def test_configuring_a_trigger_is_not_delivery_and_leaves_receipt_unknown(tmp_path, monkeypatch):
    from tensorquill.trigger import Trigger

    source, selected = _report(tmp_path)
    plain = Trigger(command="unused", state_path=tmp_path / "plain.json")
    plain.look({"run_id": "trial"}, tmp_path / "run.json")
    assert plain.history_bytes() is None
    assert _read(source, selected)["history"] is None
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies)
    owner.look({"run_id": "trial"}, tmp_path / "run.json")
    history = _read(source, selected, history=owner.history_bytes())["history"]
    assert replies == [204]
    assert history["configured"][0]["target"] == "webhook"
    assert history["deliveries"] == []
    assert history["overflow"] is False
    assert b"private" not in owner.history_bytes()


def test_one_delivery_keeps_both_attempts_after_restart_and_only_explicit_confirmation_proves_receipt(
        tmp_path, monkeypatch):
    replies = [503, 204]
    owner = _owner(tmp_path, monkeypatch, replies)
    path = tmp_path / "run.json"
    owner.look(_incident(), path, rank=0)
    failed = json.loads(owner.history_bytes())
    assert [e["stage"] for e in failed["events"]] == ["configured", "matched", "reserved", "invoked", "failed"]
    source, selected = _report(tmp_path, steps=11)
    (delivery,) = _read(source, selected, history=owner.history_bytes())["history"]["deliveries"]
    assert delivery["attempts"][0]["failed_ms"] == failed["events"][-1]["at_ms"]
    owner = _owner(tmp_path, monkeypatch, replies)
    owner.look(_incident(), path, rank=0)
    owner.tick()
    assert replies == []
    source, selected = _report(tmp_path)
    data = owner.history_bytes()
    assert all(value not in data for value in (b"private", b"secret", b"token", b"trial", b"launch-A", b"run.json"))
    (delivery,) = _read(source, selected, history=data)["history"]["deliveries"]
    assert delivery["receipt"] == "unknown"
    first, second = delivery["attempts"]
    assert (first["retry"], second["retry"]) == (1, 2)
    assert "failed_ms" in first and "acknowledged_ms" in second
    assert "confirmed_ms" not in second
    owner.confirm_receipt(delivery["delivery"], target="webhook", retry=2)
    owner.confirm_receipt(delivery["delivery"], target="webhook", retry=2)
    restored = _owner(tmp_path, monkeypatch, replies)
    (confirmed,) = _read(source, selected, history=restored.history_bytes())["history"]["deliveries"]
    assert confirmed["receipt"] == "confirmed" and "confirmed_ms" in confirmed["attempts"][1]
    with pytest.raises(ValueError):
        restored.confirm_receipt(delivery["delivery"], target="webhook", retry=3)
    replayed = json.loads(data)
    replayed["events"] += failed["events"]
    assert _read(source, selected, history=json.dumps(replayed).encode())["history"]["deliveries"] == [delivery]
    replayed["events"].append({**failed["events"][-1], "stage": "acknowledged"})
    with pytest.raises(ValueError):
        _read(source, selected, history=json.dumps(replayed).encode())


def test_a_failed_start_and_a_finished_command_are_neither_transport_nor_confirmation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tensorquill.trigger import DeliveryHistory, Trigger

    outcomes = [False, True]

    def start(*args, **kwargs):
        if not outcomes.pop(0):
            raise OSError("private failure")
        return SimpleNamespace(pid=123, poll=lambda: 0)

    monkeypatch.setattr("subprocess.Popen", start)
    settings = DeliveryHistory("trial", 15, 1, launch="launch-A", command_alias=7)
    owner = Trigger(command="private command", history=settings, retry_seconds=0, log=lambda _: None)
    owner.look(_incident(), tmp_path / "run.json", rank=0)
    owner.tick()
    owner.close()
    assert outcomes == [] and b"private" not in owner.history_bytes()
    result = _read(*_report(tmp_path), history=owner.history_bytes())
    (delivery,) = result["history"]["deliveries"]
    first, second = delivery["attempts"]
    assert "failed_ms" in first and "invoked_ms" not in first
    assert "invoked_ms" in second and "completed_ms" in second and "acknowledged_ms" not in second
    assert delivery["receipt"] == "unknown"


def test_malformed_history_cannot_leak_or_rearm_a_fired_trigger(tmp_path, monkeypatch):
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies)
    path = tmp_path / "run.json"
    owner.look(_incident(), path, rank=0)
    state = tmp_path / "state.json"
    data = json.loads(state.read_bytes())
    data["delivery_history"][0]["events"][0]["payload"] = "private-value"
    state.write_text(json.dumps(data))
    restored = _owner(tmp_path, monkeypatch, replies)
    restored.look(_incident(), path, rank=0)
    assert restored.deliveries == owner.deliveries
    with pytest.raises(ValueError, match="unavailable"):
        restored.history_bytes()
    assert b"private-value" not in state.read_bytes()
    with pytest.raises(ValueError, match="unavailable"):
        _owner(tmp_path, monkeypatch, replies).history_bytes()


@pytest.mark.parametrize("alias", [7, 9])
def test_reconfigured_retries_preserve_the_original_occurrence_and_separate_destination(tmp_path, monkeypatch, alias):
    source, selected = _report(tmp_path)
    path = tmp_path / "run.json"
    replies = [503, 204]
    _owner(tmp_path, monkeypatch, replies).look(_incident(), path, rank=0)
    changed = _owner(tmp_path, monkeypatch, replies, revision=2, alias=alias)
    changed.look(_incident(), path, rank=0)
    old, new = _read(source, selected, history=changed.history_bytes())["history"]["deliveries"]
    assert old["finding"] == new["finding"]
    assert old["revision"] == 1 and "failed_ms" in old["attempts"][0]
    assert (new["revision"], new["alias"]) == (2, alias)
    assert new["attempts"][0]["retry"] == 2 and "acknowledged_ms" in new["attempts"][0]
    with pytest.raises(ValueError):
        changed.confirm_receipt(old["delivery"], target="webhook", retry=1)
    moved = _owner(tmp_path, monkeypatch, replies, revision=3, attempt=16)
    moved.look(_incident(), path, rank=0)
    with pytest.raises(ValueError):
        _read(source, selected, history=moved.history_bytes())
    with pytest.raises(ValueError):
        _read(source, selected, history=_owner(tmp_path, monkeypatch, replies, launch="B").history_bytes())
    assert replies == []


def test_a_late_receipt_survives_the_owner_restarting_without_another_send(tmp_path, monkeypatch):
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies)
    owner.look(_incident(), tmp_path / "run.json", rank=0)
    source, selected = _report(tmp_path)
    (delivery,) = _read(source, selected, history=owner.history_bytes())["history"]["deliveries"]
    _owner(tmp_path, monkeypatch, replies).confirm_receipt(delivery["delivery"], target="webhook", retry=1)
    restarted = _owner(tmp_path, monkeypatch, replies)
    (event,) = _read(source, selected, history=restarted.history_bytes())["history"]["deliveries"]
    assert event["receipt"] == "confirmed" and restarted.deliveries == owner.deliveries


def test_a_local_import_cannot_redate_a_qualifying_observation_or_relabel_a_spike(tmp_path):
    from tensorquill import offline_operations as operations

    source, selected = _report(tmp_path)
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected)
    for changed in ({"since_step": "15"}, {"since_step": "21"}, {"incident": "grad_spike"},
                    {"incident": "non_finite"}, {"until_step": "28"}, {"hours": False}):
        doc = json.loads(data)
        doc["risk"].update(changed)
        with pytest.raises(ValueError):
            operations.read_operations(json.dumps(doc).encode(), selected=selected)
    for raw in (data.replace(b'"scope":', b'"scope":[],"scope":', 1), data + b" " * 8388608):
        with pytest.raises(ValueError):
            operations.read_operations(raw, selected=selected)


def test_history_rejects_invented_retries_after_success_and_private_fields(tmp_path, monkeypatch):
    owner = _owner(tmp_path, monkeypatch, [204])
    owner.look(_incident(), tmp_path / "run.json", rank=0)
    source, selected = _report(tmp_path)
    history = json.loads(owner.history_bytes())
    invoked = history["events"][3]
    for event in ({**invoked, "retry": 2}, {**invoked, "url": "private endpoint"},
                  {**invoked, "at_ms": history["cutoff_ms"] + 1},
                  {**invoked, "alias": 99}, {**invoked, "stage": "received"}):
        forged = {**history, "events": [*history["events"], event]}
        with pytest.raises(ValueError):
            _read(source, selected, history=json.dumps(forged).encode())
    history["events"][-1]["at_ms"] = True
    with pytest.raises(ValueError):
        _read(source, selected, history=json.dumps(history).encode())


def test_an_overflowed_history_keeps_a_readable_prefix_and_does_not_stop_the_trigger(tmp_path, monkeypatch):
    replies = [204] * 90
    owner = _owner(tmp_path, monkeypatch, replies)
    owner.look({"run_id": "trial", "incidents": [{"kind": "non_finite", "step": step} for step in range(90)]},
               tmp_path / "run.json", rank=0)
    assert replies == []
    data = owner.history_bytes()
    result = _read(*_report(tmp_path, steps=90), history=data)["history"]
    assert result["overflow"] is True
    assert result["deliveries"][0]["step"] == "0"
    assert result["deliveries"][0]["receipt"] == "unknown"
    assert result["deliveries"][-1]["attempts"] == []
    assert _read(*_report(tmp_path, steps=90), history=_owner(tmp_path, monkeypatch, replies).history_bytes())[
        "history"]["overflow"] is True


def test_a_store_report_has_no_clock_and_unread_evidence_never_becomes_no_incident(tmp_path):
    from tensorquill import evidence_report_store, offline_operations
    from test_stored_judgment_report import A2, make_case

    folder = make_case(tmp_path, "current")
    doc = folder / "rank=0" / "incidents.json"
    doc.write_text(json.dumps({**json.loads(doc.read_bytes()), "incidents": [None]}))
    report, _ = evidence_report_store._store_document(folder, generated_at_utc=AT)
    occurrence = offline.Occurrence("run-current", report["snapshot"]["snapshot_sha256"],
                                    (offline.RankWindow(0, "second", A2, 12000, 12480, "parts-2"),))
    data = offline_operations.export_operations(json.dumps(report).encode(), occurrence=occurrence)
    result = offline_operations.read_operations(data, selected=occurrence)
    assert result["coverage"]["unread_incidents"] == [1]
    assert result["payload"]["risk"] == {"state": "unavailable"}


def test_a_gap_with_history_disabled_leaves_the_middle_retry_unknown(tmp_path, monkeypatch):
    from tensorquill.trigger import Trigger

    replies = [503, 503, 204]
    owner = _owner(tmp_path, monkeypatch, replies)
    path = tmp_path / "run.json"
    owner.look(_incident(), path, rank=0)
    disabled = Trigger(webhook="https://private.invalid/token", state_path=tmp_path / "state.json",
                       retry_seconds=0, log=lambda _: None)
    disabled.look(_incident(), path, rank=0)
    assert disabled.history_bytes() is None
    restored = _owner(tmp_path, monkeypatch, replies)
    restored.look(_incident(), path, rank=0)
    assert replies == []
    history = _read(*_report(tmp_path), history=restored.history_bytes())["history"]
    assert history["incomplete"] is True
    (delivery,) = history["deliveries"]
    assert [a["retry"] for a in delivery["attempts"]] == [1, 3]
    assert delivery["receipt"] == "unknown"


def test_a_pending_retry_after_an_attempt_change_is_still_for_the_original_finding(tmp_path, monkeypatch):
    source, selected = _report(tmp_path)
    path = tmp_path / "run.json"
    replies = [503, 204]
    _owner(tmp_path, monkeypatch, replies).look(_incident(), path, rank=0)
    current = _owner(tmp_path, monkeypatch, replies, attempt=16)
    current.look(_incident(), path, rank=0)
    assert replies == []
    assert not any("delivery" in event for event in json.loads(current.history_bytes())["events"])
    prior = _owner(tmp_path, monkeypatch, replies)
    (old,) = _read(source, selected, history=prior.history_bytes())["history"]["deliveries"]
    assert "acknowledged_ms" in old["attempts"][1]
    assert old["receipt"] == "unknown"


def test_matched_controls_never_add_overlapping_collector_times(tmp_path):
    source, selected = _report(tmp_path)
    trials = _pairs("host", 106) + _pairs("device", 106)
    costs = _read(source, selected, benchmarks=_input(source, selected, trials))["benchmarks"]
    assert [c["percent"] for c in costs] == [6, 6]
    trials += _pairs("combined", 110)
    costs = _read(source, selected, benchmarks=_input(source, selected, trials))["benchmarks"]
    assert [c["percent"] for c in costs] == [6, 6, 10]


def test_a_stale_launch_cannot_claim_another_attempt_even_when_step_and_rank_match(tmp_path, monkeypatch):
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies)
    evidence = {**_incident(), "detection": {"source": "server", "rank": 0, "report_attempt": 16}}
    owner.look(evidence, tmp_path / "run.json")
    history = _read(*_report(tmp_path), history=owner.history_bytes())["history"]
    assert replies == []
    assert history["incomplete"] and history["deliveries"] == []


def _peers(tmp_path, *, stopped=False, stall=20):
    from tensorquill import sink
    from test_selected_run_report import _manifest_of, _report as folder_report

    for rank in range(2):
        rows = [dict(row, run_id="trial", attempt=15 + rank, rank=rank) for row in _spiked(stall_at=stall)]
        path = tmp_path / f"trial.rank{rank}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if stopped:
        assert sink.write_stop_notice(path, run_id="trial", rank=1, attempt=16, reason="sink_error", step=29)
    _manifest_of(tmp_path, "trial", world=3)
    report = folder_report(tmp_path)
    windows = tuple(offline.RankWindow(n, "launch-A", 15 + n, 0, 29, f"part{n}") for n in range(2))
    return report, offline.Occurrence("trial", report["snapshot"]["snapshot_sha256"], windows)


def test_a_stopped_peer_retains_counted_time_and_an_unknown_tail(tmp_path):
    source, selected = _peers(tmp_path, stopped=True)
    risk = _read(source, selected)["risk"]
    assert risk["rank_hours"] == source["progress"]["compute_at_risk"]["rank_hours"] == 0.30
    assert risk["ranks"] == {"0": 0.15, "1": 0.15}
    assert risk["ranks_unknown"] == [1, 2]
    assert (risk["since_rank"], risk["since_step"]) == (0, "20")


def test_the_recomputed_reader_can_have_no_part_for_a_peer(tmp_path):
    from tensorquill import evidence_report_store
    from test_stored_judgment_report import _write_parts, finished, rank_folder, rows, run_folder, stored_report

    folder = run_folder(tmp_path, "trial", [finished(0, 15, 7), finished(1, 16, None)], world_size=2)
    records = rows("trial", 0, 15, 7, 7, nan_at=7)
    rank = rank_folder(folder, 0, [(15, 7, 7)], stored_report(records, attempt=15,
                                                            last_step=7, training_parts=1), order=(15,))
    _write_parts(rank, [(15, records)])
    report, _ = evidence_report_store._store_document(folder, generated_at_utc=AT, recompute=True)
    selected = offline.Occurrence("trial", report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch-A", 15, 7, 7, "part"),))
    assert report["scope"]["ranks_missing"] == [1]
    risk = _read(report, selected)["risk"]
    assert risk["rank_hours"] == 0 and risk["ranks"] == {"0": 0}
    assert risk["ranks_unknown"] == [1]


def test_same_step_repeats_keep_real_elapsed_time(tmp_path):
    from test_offline import _report as one, _occurrence

    one(tmp_path, bad=False)
    path = tmp_path / "trial.rank0.jsonl"
    row = json.loads(path.read_text())
    with path.open("a") as stream:
        stream.write(json.dumps({**row, "ts": 62.0}) + "\n")
    source = evidence_report._rank_file_report(path, generated_at_utc=AT)[0]
    risk = _read(source, _occurrence(source))["risk"]
    assert risk["incident"] == "repeated_steps" and risk["since_step"] == risk["until_step"] == "7"
    assert risk["hours"] == source["progress"]["compute_at_risk"]["hours"] == 1 / 60


def test_the_attachment_of_an_undated_violation_can_start_risk_without_dating_the_violation(tmp_path):
    from test_offline import _report as one, _occurrence

    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({
        "first_violation_step": None, "distinct_invariants_violated": 1,
        "violations": [{"display_name": "private", "first_step": None, "last_step": None, "occurrences": 3}]}))
    source = one(tmp_path, bad=False, traincheck=summary)
    result = _read(source, _occurrence(source))
    assert result["findings"][0]["step"] is None
    assert result["risk"]["incident"] == "traincheck_violation"
    assert result["risk"]["since_step"] == "7" and result["risk"]["hours"] == 0


def test_grouped_risk_must_start_at_the_first_qualifying_step_on_the_first_rank(tmp_path):
    from tensorquill import offline_operations as operations
    from test_offline import _seal

    source, selected = _peers(tmp_path)
    doc = json.loads(operations.export_operations(json.dumps(source).encode(), occurrence=selected))
    for changed in ({"since_rank": 1}, {"since_step": "999"}, {"since_step": "15"},
                    {"ranks_without_incident": [1], "ranks": {"0": 0.15}, "rank_hours": 0.15}):
        with pytest.raises(ValueError):
            operations.read_operations(json.dumps({**doc, "risk": {**doc["risk"], **changed}}).encode(),
                                       selected=selected)
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps({**doc, "risk": {"state": "no_incident"}}).encode(), selected=selected)
    source["progress"]["compute_at_risk"]["since_rank"] = 1
    _seal(source)
    with pytest.raises(ValueError):
        _read(source, selected._replace(revision=source["snapshot"]["snapshot_sha256"]))
    spikes, selected = _peers(tmp_path, stall=90)
    doc2 = json.loads(operations.export_operations(json.dumps(spikes).encode(), occurrence=selected))
    assert doc2["risk"]["state"] == "no_incident"
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps({**doc2, "risk": doc["risk"]}).encode(), selected=selected)


def test_an_omitted_attempt_preserves_the_known_risk_without_promoting_the_finding(tmp_path):
    from test_offline import _seal
    from tensorquill import offline_operations as operations

    source, selected = _report(tmp_path)
    stalled = next(item for item in source["incidents"] if item["kind"] == "data_stalled")
    stalled["attempt"] = None
    stalled["record"].pop("attempt", None)
    stalled["guidance"]["location"].update(attempt=None, attempt_known=False)
    _seal(source)
    selected = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
    summary = json.loads(offline.export_summary(json.dumps(source).encode(), occurrence=selected))
    assert summary["omissions"]["unsupported"] == 1
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected)
    result = operations.read_operations(data, selected=selected)
    assert result["payload"]["risk"]["hours"] == 0.15
    assert [f["kind"] for f in result["payload"]["findings"]] == ["grad_spike"]
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps({**json.loads(data), "risk": {"state": "no_incident"}}).encode(),
                                   selected=selected)


@pytest.mark.parametrize("detected", [False, True])
def test_a_shared_firing_keeps_each_ranks_own_attempt_within_one_launch(tmp_path, monkeypatch, detected):
    from tensorquill import evidence

    # Two local attempt numbers in one launch at a shared update.
    from test_selected_run_report import _manifest_of, _report as folder_report, _row, _write

    for rank in (0, 1):
        _write(tmp_path / f"trial.rank{rank}.jsonl", [_row("trial", rank, 7, 15 + rank, loss="nan")])
    _manifest_of(tmp_path, "trial", world=2)
    source = folder_report(tmp_path)
    windows = tuple(offline.RankWindow(n, "launch-A", 15 + n, 7, 7, f"part{n}") for n in range(2))
    selected = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"], windows)
    doc = evidence.all_ranks_evidence(tmp_path)
    if detected:
        doc["ranks"] = [{"rank": n, "detection": {"source": "python", "stored_attempt": 15 + n}} for n in (0, 1)]
    owner = _owner(tmp_path, monkeypatch, [204])
    owner.look(doc, tmp_path / "run.json")
    (delivery,) = _read(source, selected, history=owner.history_bytes())["history"]["deliveries"]
    assert delivery["attempts_by_rank"] == {"0": "15", "1": "16"}
    assert delivery["ranks"] == [0, 1] and "acknowledged_ms" in delivery["attempts"][0]
    altered = json.loads(owner.history_bytes())
    altered["events"][1]["attempts_by_rank"]["1"] = "15"
    with pytest.raises(ValueError):
        _read(source, selected, history=json.dumps(altered).encode())
    shifted = selected._replace(ranks=(windows[0], windows[1]._replace(launch="other")))
    with pytest.raises(ValueError):
        _read(source, shifted, history=owner.history_bytes())


def test_stall_history_uses_the_observed_episode_and_does_not_relabel_a_restart(tmp_path, monkeypatch):
    from test_trigger import _ranked, _status, detect_watchdog_incidents

    def stalled(attempt):
        findings = detect_watchdog_incidents(_status("stalled", _ranked(0, "lost", 7, attempt)))
        return {"run_id": "trial", "incidents": findings}

    path = tmp_path / "run.json"
    replies = [204, 204, 204]
    first = _owner(tmp_path, monkeypatch, replies)
    first.look(stalled(15), path, rank=0)
    source, selection = _report(tmp_path)
    (episode,) = _read(source, selection, history=first.history_bytes())["history"]["deliveries"]
    second = _owner(tmp_path, monkeypatch, replies, attempt=16, launch="launch-B")
    second.look(stalled(16), path, rank=0)
    events = json.loads(second.history_bytes())["events"]
    event, = [e for e in events if e["stage"] == "matched"]
    assert event["finding"] != episode["finding"] and event["attempts_by_rank"] == {"0": "16"}
    second.look(stalled(17), path, rank=0)
    after = json.loads(second.history_bytes())
    assert after["incomplete"] and [e for e in after["events"] if e["stage"] == "matched"] == [event]
    assert replies == []


def test_a_disabled_middle_retry_is_a_gap_on_the_original_attempt_after_restarting_elsewhere(tmp_path, monkeypatch):
    from tensorquill.trigger import Trigger

    replies = [503, 503, 204]
    owner = _owner(tmp_path, monkeypatch, replies)
    path = tmp_path / "run.json"
    owner.look(_incident(), path, rank=0)
    disabled = Trigger(webhook="https://private.invalid/token", state_path=tmp_path / "state.json",
                       retry_seconds=0, log=lambda _: None)
    disabled.look(_incident(), path, rank=0)
    current = _owner(tmp_path, monkeypatch, replies, attempt=16)
    current.look(_incident(), path, rank=0)
    original = _owner(tmp_path, monkeypatch, replies)
    history = _read(*_report(tmp_path), history=original.history_bytes())["history"]
    assert history["incomplete"] is True
    (delivery,) = history["deliveries"]
    assert [attempt["retry"] for attempt in delivery["attempts"]] == [1, 3]
    assert "acknowledged_ms" in delivery["attempts"][-1]
    assert not any("delivery" in event for event in json.loads(current.history_bytes())["events"])


def test_enabling_history_on_a_pending_retry_never_invents_the_missing_attempt(tmp_path, monkeypatch):
    from tensorquill.trigger import Trigger

    replies = [503, 204]
    _owner(tmp_path, monkeypatch, replies)
    path = tmp_path / "run.json"
    legacy = Trigger(webhook="https://private.invalid/token", state_path=tmp_path / "state.json",
                     retry_seconds=0, log=lambda _: None)
    legacy.look(_incident(), path, rank=0)
    owner = _owner(tmp_path, monkeypatch, replies)
    owner.look(_incident(), path, rank=0)
    history = _read(*_report(tmp_path), history=owner.history_bytes())["history"]
    assert history["incomplete"] is True
    (delivery,) = history["deliveries"]
    (attempt,) = delivery["attempts"]
    assert attempt["retry"] == 2 and "acknowledged_ms" in attempt
    assert delivery["receipt"] == "unknown"


def test_manual_rearming_retains_distinct_logical_firings_after_each_restart(tmp_path, monkeypatch):
    replies = [503, 204, 204]
    state = tmp_path / "state.json"
    for index in range(3):
        if index:
            document = json.loads(state.read_bytes())
            document["deliveries"].clear()
            state.write_text(json.dumps(document))
        owner = _owner(tmp_path, monkeypatch, replies)
        owner.look(_incident(), tmp_path / "run.json", rank=0)
    restored = _owner(tmp_path, monkeypatch, replies)
    data = _read(*_report(tmp_path), history=restored.history_bytes())
    first, second, third = data["history"]["deliveries"]
    assert len({d["delivery"] for d in (first, second, third)}) == 3
    assert "failed_ms" in first["attempts"][0]
    for event in (second, third):
        assert event["attempts"][0]["retry"] == 1 and "acknowledged_ms" in event["attempts"][0]


@pytest.mark.parametrize("target", ["webhook", "command"])
def test_an_interrupted_last_try_has_unknown_invocation_and_cannot_be_dispatched_twice(
        tmp_path, monkeypatch, target):
    import urllib.request
    from types import SimpleNamespace
    from tensorquill.trigger import DeliveryHistory, Trigger

    entered = []

    def interrupted(*args, **kwargs):
        entered.append(target)
        raise KeyboardInterrupt

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: SimpleNamespace(open=interrupted))
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    monkeypatch.setattr("subprocess.Popen", interrupted)

    def owner(limit):
        history = DeliveryHistory("trial", 15, 1, launch="launch-A", **{target + "_alias": 5})
        value = "https://private.invalid/token" if target == "webhook" else "unused"
        return Trigger(**{target: value}, attempts=limit, retry_seconds=0, history=history,
                       state_path=tmp_path / "state.json", log=lambda _: None)

    path = tmp_path / "run.json"
    with pytest.raises(KeyboardInterrupt):
        owner(1).look(_incident(), path, rank=0)
    restored = owner(4)
    restarted = False
    try:
        restored.look(_incident(), path, rank=0)
        restored.tick()
    except KeyboardInterrupt:
        restarted = True
    assert not restarted and entered == [target]
    (delivery,) = _read(*_report(tmp_path), history=restored.history_bytes())["history"]["deliveries"]
    (attempt,) = delivery["attempts"]
    assert attempt["retry"] == 1 and "reserved_ms" in attempt and "invoked_ms" not in attempt
    assert delivery["receipt"] == "unknown"
    with pytest.raises(ValueError):
        restored.confirm_receipt(delivery["delivery"], target=target, retry=1)


def test_failed_state_publication_does_not_send_or_claim_an_invocation(tmp_path, monkeypatch):
    import os

    path = tmp_path / "run.json"
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies)
    replace = os.replace

    def reject_reserved(source, destination):
        if json.loads(source.read_bytes())["deliveries"][0]["webhook"]["attempts"]:
            raise OSError("cannot persist")
        replace(source, destination)

    with monkeypatch.context() as blocked:
        blocked.setattr(os, "replace", reject_reserved)
        owner.look(_incident(), path, rank=0)
        assert replies == [204]
        with pytest.raises(ValueError, match="unavailable"):
            owner.history_bytes()
    restarted = _owner(tmp_path, monkeypatch, replies)
    restarted.look(_incident(), path, rank=0)
    (delivery,) = _read(*_report(tmp_path), history=restarted.history_bytes())["history"]["deliveries"]
    assert replies == [] and delivery["attempts"][0]["retry"] == 1
    assert "acknowledged_ms" in delivery["attempts"][0]


def test_an_interruption_after_publication_but_before_transport_does_not_prove_invocation(tmp_path, monkeypatch):
    import os

    path = tmp_path / "run.json"
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies)
    replace = os.replace

    def interrupt_reserved(source, destination):
        replace(source, destination)
        if json.loads(destination.read_bytes())["deliveries"][0]["webhook"]["attempts"]:
            raise KeyboardInterrupt

    with monkeypatch.context() as blocked:
        blocked.setattr(os, "replace", interrupt_reserved)
        with pytest.raises(KeyboardInterrupt):
            owner.look(_incident(), path, rank=0)
    assert replies == [204]
    restarted = _owner(tmp_path, monkeypatch, replies)
    restarted.look(_incident(), path, rank=0)
    (delivery,) = _read(*_report(tmp_path), history=restarted.history_bytes())["history"]["deliveries"]
    first, second = delivery["attempts"]
    assert "reserved_ms" in first and "invoked_ms" not in first
    assert second["retry"] == 2 and "acknowledged_ms" in second


def test_an_unusable_request_has_a_failed_attempt_but_no_transport_ack(tmp_path, monkeypatch):
    import urllib.request

    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies)

    def refuse(*args, **kwargs):
        raise ValueError("private endpoint")

    with monkeypatch.context() as rejected:
        rejected.setattr(urllib.request, "Request", refuse)
        owner.look(_incident(), tmp_path / "run.json", rank=0)
    assert replies == [204]
    owner.tick()
    (delivery,) = _read(*_report(tmp_path), history=owner.history_bytes())["history"]["deliveries"]
    first, second = delivery["attempts"]
    assert "failed_ms" in first and "invoked_ms" not in first
    assert second["retry"] == 2 and "acknowledged_ms" in second


@pytest.mark.parametrize("damage", ["event", "scope", "missing", "duplicate", "ambiguous"])
def test_an_unreadable_launch_cannot_erase_a_different_owners_history(tmp_path, monkeypatch, damage):
    path, state = tmp_path / "run.json", tmp_path / "state.json"
    replies = [204, 204]
    _owner(tmp_path, monkeypatch, replies).look(_incident(), path, rank=0)
    later = _owner(tmp_path, monkeypatch, replies, attempt=16, launch="launch-B")
    later.look({"run_id": "trial", "incidents": [{"kind": "non_finite", "step": 9}]}, path, rank=0)
    saved = json.loads(state.read_bytes())
    journals = saved["delivery_history"]
    if damage == "event":
        journals[1]["events"][-1]["retry"] = 999
    elif damage == "scope":
        journals[1]["scope"]["launch"] = "private-invalid"
    elif damage == "missing":
        journals[1] = {"private-invalid": True}
    else:
        duplicate = json.loads(json.dumps(journals[1]))
        if damage == "ambiguous":
            duplicate["scope"]["attempt"] = "17"
        journals.append(duplicate)
    state.write_text(json.dumps(saved))
    prior = _owner(tmp_path, monkeypatch, replies)
    prior.look(_incident(), path, rank=0)
    history = _read(*_report(tmp_path), history=prior.history_bytes())["history"]
    (event,) = history["deliveries"]
    assert event["step"] == "7" and "acknowledged_ms" in event["attempts"][0]
    if damage in ("scope", "missing"):
        assert history["incomplete"] and "private-invalid" not in state.read_text()
    assert replies == [] and all(d["webhook"]["attempts"] == 1 for d in prior.deliveries)
    with pytest.raises(ValueError, match="unavailable"):
        _owner(tmp_path, monkeypatch, replies, attempt=16, launch="launch-B").history_bytes()


def test_a_launch_anchor_need_not_be_the_peer_that_fires(tmp_path, monkeypatch):
    from tensorquill import evidence

    source, selected = _peers(tmp_path)
    doc = evidence.all_ranks_evidence(tmp_path)
    doc["ranks"] = [{"rank": n, "detection": {"source": "server", "report_attempt": 15 + n}} for n in (0, 1)]
    doc["incident_groups"] = [{"incident": _incident()["incidents"][0], "ranks": [1], "incident_rank": 1}]
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies, attempts_by_rank={0: 15, 1: 16})
    owner.look(doc, tmp_path / "run.json")
    assert replies == []
    (event,) = _read(source, selected, history=owner.history_bytes())["history"]["deliveries"]
    assert event["ranks"] == [1] and event["attempts_by_rank"] == {"1": "16"}


def test_a_stall_uses_each_participants_last_observation(tmp_path, monkeypatch):
    from test_trigger import _ranked, _status, detect_watchdog_incidents

    source, selected = _peers(tmp_path)
    incidents = detect_watchdog_incidents(_status("stalled", _ranked(0, "lost", 12, 15), _ranked(1, "lost", 7, 16)))
    owner = _owner(tmp_path, monkeypatch, [204])
    owner.look({"run_id": "trial", "incidents": incidents}, tmp_path / "run.json", rank=0)
    raw = owner.history_bytes()
    (event,) = _read(source, selected, history=raw)["history"]["deliveries"]
    assert event["attempts_by_rank"] == {"0": "15", "1": "16"}
    assert event["stopped_at"] == {"0": "12", "1": "7"}
    invalid = json.loads(raw)
    invalid["events"][1]["stopped_at"]["0"] = "999"
    with pytest.raises(ValueError):
        _read(source, selected, history=json.dumps(invalid).encode())


@pytest.mark.parametrize("bad_step", [None, "999"])
def test_each_counted_peer_needs_its_own_supported_start_even_when_the_first_rank_is_correct(tmp_path, bad_step):
    from tensorquill import offline_operations as operations
    from test_offline import _seal
    from test_selected_run_report import _report as folder_report

    _, selection = _peers(tmp_path)
    rows = [dict(row, run_id="trial", attempt=16, rank=1) for row in _spiked(stall_at=19)]
    (tmp_path / "trial.rank1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    source = folder_report(tmp_path)
    omitted = next(item for item in source["incidents"] if item["kind"] == "data_stalled" and item["step"] == 20)
    omitted["attempt"] = None
    omitted["record"].pop("attempt", None)
    omitted["guidance"]["location"].update(attempt=None, attempt_known=False)
    _seal(source)
    selected = selection._replace(revision=source["snapshot"]["snapshot_sha256"])
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected)
    result = operations.read_operations(data, selected=selected)["payload"]["risk"]
    assert result["since_rank"] == 1 and result["ranks"]["0"] == .15
    wire = json.loads(data)
    wire["omitted"][0]["step"] = bad_step
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps(wire).encode(), selected=selected)


def test_a_local_group_needs_its_own_attempt_witnesses_not_those_of_an_unrelated_spike(tmp_path, monkeypatch):
    from tensorquill import evidence

    source, selection = _peers(tmp_path)
    document = evidence.all_ranks_evidence(tmp_path)
    replies = [204, 204]
    missing = _owner(tmp_path, monkeypatch, replies)
    missing.look(document, tmp_path / "run.json")
    history = _read(source, selection, history=missing.history_bytes())["history"]
    assert history["incomplete"] and history["deliveries"] == []
    launch = {0: 15, 1: 16}
    supported = _owner(tmp_path / "supplied", monkeypatch, replies, attempts_by_rank=launch)
    launch[1] = 17
    supported.look(document, tmp_path / "run.json")
    (delivery,) = _read(source, selection, history=supported.history_bytes())["history"]["deliveries"]
    assert delivery["kind"] == "data_stalled" and delivery["attempts_by_rank"] == {"0": "15", "1": "16"}
    assert replies == []


def test_loss_window_attempts_apply_to_each_participant_and_conflicts_are_withheld(tmp_path, monkeypatch):
    from test_loss_weighting import _pair, _combined
    from tensorquill.trigger import ALL_RANKS_VIEW

    source, selection = _peers(tmp_path)
    rows = [{**row, "attempt": 15 + row["rank"]} for row in _pair(step=20)]
    evidence = {**_combined(rows), "view": ALL_RANKS_VIEW, "run_id": "trial"}
    replies = [204, 204]
    owner = _owner(tmp_path, monkeypatch, replies)
    owner.look(evidence, tmp_path / "run.json")
    (delivery,) = _read(source, selection, history=owner.history_bytes())["history"]["deliveries"]
    assert delivery["attempts_by_rank"] == {"0": "15", "1": "16"}
    bad = _owner(tmp_path / "conflict", monkeypatch, replies, attempts_by_rank={0: 15, 1: 15})
    bad.look(evidence, tmp_path / "conflict.json")
    history = _read(source, selection, history=bad.history_bytes())["history"]
    assert history["incomplete"] and history["deliveries"] == [] and replies == []


@pytest.mark.parametrize("attempts", [{False: 5}, {0: True}, {1: -1}, {0: 2**63}])
def test_a_launch_declaration_rejects_invalid_rank_or_attempt(tmp_path, monkeypatch, attempts):
    with pytest.raises(ValueError):
        _owner(tmp_path, monkeypatch, [], attempts_by_rank=attempts)


def test_a_retained_finding_uses_its_original_attempt_instead_of_the_current_report_tip(tmp_path, monkeypatch):
    _report(tmp_path)
    path = tmp_path / "trial.rank0.jsonl"
    with path.open("a") as output:
        output.write(json.dumps({"schema_version": 1, "run_id": "trial", "rank": 0, "attempt": 16,
                                 "step": 30, "ts": 2800, "grad_norm": 1}) + "\n")
    report = evidence_report._rank_file_report(path, generated_at_utc=AT)[0]
    selected = offline.Occurrence("trial", report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch-A", 16, 30, 30, "all"),))
    original = next(hit["record"] for hit in report["incidents"] if hit["kind"] == "data_stalled")
    assert original["attempt"] == 15
    owner = _owner(tmp_path, monkeypatch, [204], attempt=16)
    owner.look({"run_id": "trial", "incidents": [original],
                "detection": {"source": "server", "rank": 0, "report_attempt": 16}}, tmp_path / "run.json")
    history = owner.history_bytes()
    (delivery,) = _read(report, selected, history=history)["history"]["deliveries"]
    assert delivery["attempts_by_rank"] == {"0": "15"} and delivery["step"] == "20"
    bad = json.loads(history)
    bad["events"][1]["step"] = "21"
    with pytest.raises(ValueError):
        _read(report, selected, history=json.dumps(bad).encode())


@pytest.mark.parametrize("first", ["webhook", "command"])
def test_rejoining_a_partially_observed_firing_retains_both_targets_and_their_own_attempts(tmp_path, monkeypatch, first):
    from types import SimpleNamespace
    from tensorquill.trigger import DeliveryHistory, Trigger

    replies = [503] * 3
    _owner(tmp_path, monkeypatch, replies)
    command = []
    path = tmp_path / "run.json"

    def fake(*args, **kwargs):
        command.append(1)
        return SimpleNamespace(pid=1, poll=lambda: 1)

    monkeypatch.setattr("subprocess.Popen", fake)
    for revision in (0, 1, 2):
        post = revision != 1 or first == "webhook"
        run = revision != 1 or first == "command"
        history = DeliveryHistory("trial", 15, revision, launch="launch-A", command_alias=1 if run else None,
                                  webhook_alias=7 if post else None) if revision else None
        owner = Trigger(command="fake" if run else None, webhook="https://private.invalid/token" if post else None,
                        history=history, retry_seconds=0, log=lambda _: None, state_path=tmp_path / "state.json")
        owner.look(_incident(), path, rank=0)
        owner.close()
    result = _read(*_report(tmp_path), history=owner.history_bytes())["history"]
    assert result["incomplete"] is True
    seen = {(d["target"], a["retry"]) for d in result["deliveries"] for a in d["attempts"] if "failed_ms" in a}
    assert seen == {("command", 2), ("webhook", 2), (first, 3)}
    assert len(command) == 2 + (first == "command")
    assert len(replies) == (first == "command")
    later = next(d for d in result["deliveries"] if d["target"] != first)
    owner.confirm_receipt(later["delivery"], target=later["target"], retry=2)
    result = _read(*_report(tmp_path), history=owner.history_bytes())["history"]
    assert [d["target"] for d in result["deliveries"] if d["receipt"] == "confirmed"] == [later["target"]]


@pytest.mark.parametrize("target", ["webhook", "command"])
@pytest.mark.parametrize("recovery", ["tick", "restart"])
def test_a_rejected_reservation_preserves_one_try_without_replaying_the_other_target(
        tmp_path, monkeypatch, target, recovery):
    import os
    from types import SimpleNamespace
    from tensorquill.trigger import DeliveryHistory, Trigger

    replies, commands = [204], []
    _owner(tmp_path, monkeypatch, replies)

    def start(*args, **kwargs):
        commands.append(1)
        return SimpleNamespace(pid=1, poll=lambda: 0)

    def owner():
        history = DeliveryHistory("trial", 15, 1, launch="launch-A", command_alias=1, webhook_alias=7)
        return Trigger(webhook="https://private.invalid/token", command="fake", attempts=1,
                       state_path=tmp_path / "state.json", history=history, log=lambda _: None)

    monkeypatch.setattr("subprocess.Popen", start)
    replace = os.replace
    rejected = []

    def reject_once(source, destination):
        if not rejected and json.loads(source.read_bytes())["deliveries"][0][target]["attempts"]:
            rejected.append(target)
            raise OSError("cannot persist")
        replace(source, destination)

    path = tmp_path / "run.json"
    active = owner()
    monkeypatch.setattr(os, "replace", reject_once)
    active.look(_incident(), path, rank=0)
    active.close()
    assert rejected == [target]
    assert len(commands) == (target == "webhook") and len(replies) == (target == "webhook")
    assert active.deliveries[0][target]["attempts"] == 0
    (journal,) = json.loads((tmp_path / "state.json").read_bytes())["delivery_history"]
    assert not any(e["target"] == target and "retry" in e for e in journal["events"])
    if recovery == "tick":
        active.tick()
    else:
        active = owner()
        active.look(_incident(), path, rank=0)
    active.close()
    final = owner()
    final.look(_incident(), path, rank=0)
    final.tick()
    assert commands == [1] and replies == []
    history = _read(*_report(tmp_path), history=final.history_bytes())["history"]
    assert not history["incomplete"]
    outcomes = {d["target"]: d["attempts"] for d in history["deliveries"]}
    for name, end in (("webhook", "acknowledged_ms"), ("command", "completed_ms")):
        (attempt,) = outcomes[name]
        assert attempt["retry"] == 1 and "invoked_ms" in attempt and end in attempt


@pytest.mark.parametrize("target", ["webhook", "command"])
@pytest.mark.parametrize("success", [True, False])
def test_invocation_keeps_its_own_time_across_a_slow_response_or_process_start(
        tmp_path, monkeypatch, target, success):
    import urllib.request
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tensorquill.trigger import DeliveryHistory, Trigger

    now = 1000

    def dispatch(*args, **kwargs):
        nonlocal now
        now += 7
        if target == "command":
            return SimpleNamespace(pid=1, poll=lambda: 0 if success else 1)
        return nullcontext(SimpleNamespace(status=204 if success else 503))

    monkeypatch.setattr("time.time", lambda: now)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: SimpleNamespace(open=dispatch))
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    monkeypatch.setattr("subprocess.Popen", dispatch)
    history = DeliveryHistory("trial", 15, 1, launch="launch-A", **{target + "_alias": 5})
    value = "https://private.invalid/token" if target == "webhook" else "fake"
    owner = Trigger(**{target: value}, attempts=1, history=history,
                    state_path=tmp_path / "state.json", log=lambda _: None)
    owner.look(_incident(), tmp_path / "run.json", rank=0)
    owner.close()
    (delivery,) = _read(*_report(tmp_path), history=owner.history_bytes())["history"]["deliveries"]
    (attempt,) = delivery["attempts"]
    end = "acknowledged_ms" if target == "webhook" else "completed_ms"
    assert attempt["invoked_ms"] == 1_000_000
    assert attempt[end if success else "failed_ms"] == 1_007_000
    assert delivery["receipt"] == "unknown"


@pytest.mark.parametrize("rank, attempt", [(None, 15), (0, -1), (0, 2**63)])
def test_unusable_participation_never_promotes_a_delivery_or_poisons_the_next_one(
        tmp_path, monkeypatch, rank, attempt):
    replies = [204, 204]
    owner = _owner(tmp_path, monkeypatch, replies)
    first = _incident()
    first["incidents"][0]["attempt"] = attempt
    owner.look(first, tmp_path / "run.json", rank=rank)
    owner.look({"run_id": "trial", "incidents": [{"kind": "non_finite", "step": 9}]}, tmp_path / "run.json", rank=0)
    assert replies == []
    history = _read(*_report(tmp_path), history=owner.history_bytes())["history"]
    assert history["incomplete"] and [d["step"] for d in history["deliveries"]] == ["9"]
    invalid = json.loads(owner.history_bytes())
    match = next(e for e in invalid["events"] if e["stage"] == "matched")
    match.update(ranks=[], attempts_by_rank={})
    with pytest.raises(ValueError):
        _read(*_report(tmp_path), history=json.dumps(invalid).encode())


def test_an_explicit_peer_declaration_is_local_to_the_firing_rank(tmp_path, monkeypatch):
    source, selection = _peers(tmp_path)
    owner = _owner(tmp_path, monkeypatch, [204], attempts_by_rank={0: 15, 1: 16})
    owner.look({**_incident(), "detection": {"source": "server", "rank": 1, "report_attempt": 16}},
               tmp_path / "run.json")
    (delivery,) = _read(source, selection, history=owner.history_bytes())["history"]["deliveries"]
    assert delivery["attempts_by_rank"] == {"1": "16"}


@pytest.mark.parametrize("field", ["scope", "event"])
def test_an_unreadable_owner_never_transfers_a_pending_target_to_an_unrelated_launch(
        tmp_path, monkeypatch, field):
    path, state = tmp_path / "run.json", tmp_path / "state.json"
    replies = [204, 503, 204]
    _owner(tmp_path, monkeypatch, replies).look(_incident(), path, rank=0)
    other = _owner(tmp_path, monkeypatch, replies, attempt=16, launch="launch-B")
    pending = {"run_id": "trial", "incidents": [{"kind": "non_finite", "step": 9}]}
    other.look(pending, path, rank=0)
    saved = json.loads(state.read_bytes())
    second = saved["delivery_history"][1]
    if field == "scope":
        second["scope"]["launch"] = "private-invalid"
    else:
        second["events"][-1]["retry"] = 999
    state.write_text(json.dumps(saved))
    restored = _owner(tmp_path, monkeypatch, replies)
    restored.look(pending, path, rank=0)
    history = _read(*_report(tmp_path), history=restored.history_bytes())["history"]
    assert replies == [] and history["incomplete"]
    assert [d["step"] for d in history["deliveries"]] == ["7"]


@pytest.mark.parametrize("incremental", [True, False])
def test_a_local_watch_binds_the_retained_occurrence_through_retry_without_changing_the_evidence(
        tmp_path, monkeypatch, incremental):
    from tensorquill import evidence_watch

    _report(tmp_path)
    records = tmp_path / "trial.rank0.jsonl"
    with records.open("a") as output:
        output.write(json.dumps({"schema_version": 1, "run_id": "trial", "rank": 0, "attempt": 16,
                                 "step": 30, "ts": 2800, "grad_norm": 1}) + "\n")
    monkeypatch.setattr(evidence_watch, "_INCREMENTAL_WATCH", incremental)
    path = tmp_path / "view.json"
    replies = [503, 204]
    for revision in (1, 2):
        owner = _owner(tmp_path, monkeypatch, replies, attempt=16, revision=revision)
        if incremental and revision == 1:
            def interrupted(*args, **kwargs):
                replies.pop(0)
                raise KeyboardInterrupt

            monkeypatch.setattr(owner._opener, "open", interrupted)
        evidence_watch.watch(records, path, polls=1, interval=0, trigger=owner)
    assert replies == []
    raw = next(i for i in json.loads(path.read_bytes())["incidents"] if i["kind"] == "data_stalled")
    assert "attempt" not in raw
    source = evidence_report._rank_file_report(records, generated_at_utc=AT)[0]
    selection = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"],
                                   (offline.RankWindow(0, "launch-A", 16, 30, 30, "all"),))
    history = _read(source, selection, history=owner.history_bytes())["history"]
    first, second = history["deliveries"]
    assert first["attempts_by_rank"] == second["attempts_by_rank"] == {"0": "15"}
    assert first["delivery"] == second["delivery"]
    if incremental:
        assert "reserved_ms" in first["attempts"][0] and "invoked_ms" not in first["attempts"][0]
    else:
        assert "failed_ms" in first["attempts"][0]
    assert "acknowledged_ms" in second["attempts"][0] and second["receipt"] == "unknown"


@pytest.mark.parametrize("mode", ["current", "retained", "stale"])
def test_a_folder_watch_resolves_each_member_from_the_same_observed_training_read(tmp_path, monkeypatch, mode):
    from tensorquill import evidence_all_ranks, evidence_watch
    from test_selected_run_report import _report as folder_report

    source, selection = _peers(tmp_path)
    if mode != "current":
        for rank in (0, 1):
            with (tmp_path / f"trial.rank{rank}.jsonl").open("a") as output:
                output.write(json.dumps({"schema_version": 1, "run_id": "trial", "rank": rank, "attempt": 17 + rank,
                                         "step": 30, "ts": 2800, "grad_norm": 1}) + "\n")
        source = folder_report(tmp_path)
        selection = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"], tuple(
            offline.RankWindow(n, "launch-A", 17 + n, 30, 30, "all") for n in (0, 1)))
    read = evidence_all_ranks._records_read
    reads = []

    def observe(*args, **kwargs):
        reads.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(evidence_all_ranks, "_records_read", observe)
    replies = [204]
    owner = (_owner(tmp_path, monkeypatch, replies, attempt=17, attempts_by_rank={0: 17, 1: 18})
             if mode == "retained" else _owner(tmp_path, monkeypatch, replies))
    evidence_watch.watch_all_ranks(tmp_path, tmp_path / "view.json", polls=1, interval=0, trigger=owner)
    assert reads == [1] and replies == []
    if mode == "stale":
        history = json.loads(owner.history_bytes())
        assert history["incomplete"] and [e["stage"] for e in history["events"]] == ["configured"]
        return
    history = _read(source, selection, history=owner.history_bytes())["history"]
    (hit,) = history["deliveries"]
    assert not history["incomplete"] and hit["attempts_by_rank"] == {"0": "15", "1": "16"}


@pytest.mark.parametrize("scope", [0, "all"])
def test_stored_watch_uses_the_incident_attempt_the_judge_actually_attached(tmp_path, monkeypatch, scope):
    from tensorquill import evidence_report_store, evidence_watch
    from test_stored_judgment_report import finished, rank_folder, rows, run_folder, stored_report

    members = range(2 if scope == "all" else 1)
    folder = run_folder(tmp_path, "trial", [finished(n, 16 + n, 30) for n in members], world_size=len(members))
    for n in members:
        steps = [dict(row, run_id="trial", attempt=11 + n, rank=n) for row in _spiked(stall_at=20)]
        steps += rows("trial", n, 16 + n, 30, 30)
        judged = stored_report(steps, attempt=16 + n, last_step=30, training_parts=2)
        rank_folder(folder, n, [(11 + n, 0, 29), (16 + n, 30, 30)], judged, order=(11 + n, 16 + n))
    report, _ = evidence_report_store._store_document(folder, generated_at_utc=AT)
    selection = offline.Occurrence("trial", report["snapshot"]["snapshot_sha256"], tuple(
        offline.RankWindow(n, "launch-A", 16 + n, 30, 30, "parts") for n in members))
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies, attempt=16)
    evidence_watch.watch(folder, tmp_path / "view.json", polls=1, interval=0, rank=scope, trigger=owner)
    assert replies == []
    history = _read(report, selection, history=owner.history_bytes())["history"]
    (hit,) = history["deliveries"]
    assert hit["attempts_by_rank"] == {str(n): str(11 + n) for n in members}
    assert not history["incomplete"] and hit["step"] == "20"


def test_a_stale_all_ranks_owner_retains_only_its_first_episode_after_restart(tmp_path, monkeypatch):
    from tensorquill.trigger import ALL_RANKS_VIEW
    from test_trigger import _ranked, _status, detect_watchdog_incidents

    replies = [204, 204]
    for attempt in [15, 16]:
        incident = detect_watchdog_incidents(_status("stalled", _ranked(0, "lost", 7, attempt)))
        doc = {"view": ALL_RANKS_VIEW, "run_id": "trial", "run_incidents": incident,
               "ranks": [{"rank": 0, "detection": {"source": "python", "stored_attempt": attempt}}]}
        owner = _owner(tmp_path, monkeypatch, replies)
        owner.look(doc, tmp_path / "view.json")
    assert replies == [] and len(owner.deliveries) == 2
    history = _read(*_report(tmp_path), history=owner.history_bytes())["history"]
    (original,) = history["deliveries"]
    assert history["incomplete"] and original["attempts_by_rank"] == {"0": "15"}


def test_run_comparison_participants_are_distinct_from_the_holdback_rank(tmp_path, monkeypatch):
    from tensorquill.trigger import ALL_RANKS_VIEW

    source, selected = _peers(tmp_path)
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies, attempts_by_rank={0: 15, 1: 16})
    doc = {"view": ALL_RANKS_VIEW, "run_id": "trial",
           "run_incidents": [{"kind": "duplicate_batches", "step": 10, "duplicated_steps": 10,
                               "ranks": [0, 1], "ranks_compared": [0, 1, 2]}]}
    dispatch = owner._opener.open
    posted = []

    def capture(request, **kwargs):
        posted.append(json.loads(request.data))
        return dispatch(request, **kwargs)

    monkeypatch.setattr(owner._opener, "open", capture)
    for _ in range(2):
        owner.look(doc, tmp_path / "view.json")
    (firing,) = owner.deliveries
    assert firing["ranks"] == [None] and replies == []
    (payload,) = posted
    assert payload["rank"] is None and payload["ranks"] == payload["new_ranks"] == []
    assert payload["incident"]["ranks"] == [0, 1] and "attempts_by_rank" not in payload["incident"]
    history = _read(source, selected, history=owner.history_bytes())["history"]
    (hit,) = history["deliveries"]
    assert hit["attempts_by_rank"] == {"0": "15", "1": "16"} and not history["incomplete"]
    invalid = json.loads(owner.history_bytes())
    next(e for e in invalid["events"] if e["stage"] == "matched").update(ranks=[0], attempts_by_rank={"0": "15"})
    with pytest.raises(ValueError):
        _read(source, selected, history=json.dumps(invalid).encode())


@pytest.mark.parametrize("order", [None, (1, 3, 2), (3, 1, 2), (1, 2, 3), (2,), (1, 3), ()])
def test_stored_comparisons_retain_their_original_group_without_claiming_the_latest_attempt(tmp_path, monkeypatch, order):
    from tensorquill import evidence_report_store, evidence_watch, judge
    from tensorquill.trigger import DeliveryHistory, Trigger
    from test_judged_training_parts import _comparison_store

    monkeypatch.setattr(judge, "_read_footer", lambda _: None)
    kept, _, _ = _comparison_store(tmp_path, monkeypatch, True)
    if order is not None:
        rank = kept.run / "rank=0"
        if 3 in order:
            scalar = rank / "attempt=3"
            scalar.mkdir()
            value = {"schema_version": 2, "rank": 0, "run_id": "r", "attempt": 3,
                     "step": 2, "seq": 0, "scalars": {"loss": 3.0}}
            (scalar / "scalars-00000000-00000000.parquet").write_text(json.dumps(value) + "\n")
        (rank / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": n} for n in order]}))
        kept.restart()
    report = evidence_report_store._store_document(kept.run, generated_at_utc=AT)[0]
    selection = offline.Occurrence("r", report["snapshot"]["snapshot_sha256"], tuple(
        offline.RankWindow(n, "launch-A", 2, 5, 6, "parts") for n in (0, 1)))
    wanted = {"replica_activation_mismatch", "replica_drift", "duplicate_batches"}
    replies = [204] * 3
    _owner(tmp_path, monkeypatch, replies)
    active = Trigger(webhook="https://private.invalid/token", kinds=wanted, state_path=tmp_path / "state.json",
                     log=lambda _: None, history=DeliveryHistory("r", 2, 1, launch="launch-A", webhook_alias=7,
                                                                attempts_by_rank={0: 1, 1: 1}))
    evidence_watch.watch_all_ranks(kept.run, tmp_path / "view.json", polls=2, interval=0, trigger=active)
    assert replies == [] and {d["kind"] for d in active.deliveries} == wanted
    history = _read(report, selection, history=active.history_bytes())["history"]
    assert not history["incomplete"] and {e["kind"] for e in history["deliveries"]} == wanted
    for event in history["deliveries"]:
        assert event["ranks"] == [0, 1] and event["attempts_by_rank"] == {"0": "1", "1": "1"}
        assert event["receipt"] == "unknown" and "acknowledged_ms" in event["attempts"][0]
    changed = json.loads(active.history_bytes())
    next(e for e in changed["events"] if e["stage"] == "matched")["step"] = "1"
    with pytest.raises(ValueError):
        _read(report, selection, history=json.dumps(changed).encode())
    changed = json.loads(active.history_bytes())
    changed["scope"]["attempt"] = "1"
    with pytest.raises(ValueError):
        _read(report, selection, history=json.dumps(changed).encode())


def test_a_caller_supplied_watcher_still_receives_the_ordinary_rank_handoff(tmp_path):
    from tensorquill import evidence_watch

    _report(tmp_path)

    class Recorder:
        def __init__(self):
            self._history = []

        def tick(self):
            pass

        def look(self, evidence, path, *, rank):
            self._history.append((rank, path, evidence["run_id"]))

    observer = Recorder()
    target = tmp_path / "view.json"
    evidence_watch.watch(tmp_path / "trial.rank0.jsonl", target, polls=1, interval=0, trigger=observer)
    assert observer._history == [(0, target, "trial")]


def test_a_declaration_cannot_replace_the_only_observed_launch_anchor(tmp_path, monkeypatch):
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies, attempts_by_rank={0: 16})
    doc = {**_incident(), "detection": {"source": "server", "rank": 0, "report_attempt": 16}}
    owner.look(doc, tmp_path / "view.json")
    history = json.loads(owner.history_bytes())
    assert not replies and history["incomplete"]
    assert [e["stage"] for e in history["events"]] == ["configured"]


def test_a_single_comparison_member_needs_the_affected_ranks_own_attempt(tmp_path, monkeypatch):
    from tensorquill.trigger import DeliveryHistory, Trigger

    replies = [204]
    _owner(tmp_path, monkeypatch, replies)
    active = Trigger(webhook="https://private.invalid/token", kinds=["memory_imbalance"],
                     state_path=tmp_path / "state.json", log=lambda _: None,
                     history=DeliveryHistory("trial", 15, 1, launch="launch-A", webhook_alias=7))
    active.look({"run_id": "trial", "incidents": [{"kind": "memory_imbalance", "ranks": [1], "step": 7}]},
                tmp_path / "view.json", rank=0)
    history = json.loads(active.history_bytes())
    assert not replies and history["incomplete"]
    assert [e["stage"] for e in history["events"]] == ["configured"]


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize("restart", [40, 60])
def test_a_watched_group_retains_each_original_repeat_across_a_restart(tmp_path, monkeypatch, declare, restart):
    from tensorquill import evidence_watch
    from test_offline import _comparison_report
    from test_selected_run_report import _row

    folder = tmp_path / "records"
    folder.mkdir()
    rows = [r for n in (0, 1) for r in [_row("trial", n, 50, 15 + n)] * (2 + n) + [_row("trial", n, restart, 19 + n)]]
    source, selected = _comparison_report(folder, rows, world=2)
    replies = [503, 204]
    for revision in (1, 2):
        active = _owner(tmp_path, monkeypatch, replies, attempt=19, launch="run", revision=revision,
                        attempts_by_rank={0: 19, 1: 20} if declare else None)
        active.kinds.add("repeated_steps")
        evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=1, interval=0, trigger=active)
    assert not replies
    history = _read(source, selected, history=active.history_bytes())["history"]
    first, second = history["deliveries"]
    assert not history["incomplete"] and first["delivery"] == second["delivery"]
    assert first["attempts_by_rank"] == second["attempts_by_rank"] == {"0": "15", "1": "16"}
    assert first["step"] == "50" and "failed_ms" in first["attempts"][0]
    assert second["attempts"][0]["retry"] == 2 and "acknowledged_ms" in second["attempts"][0]


def _partial_probe(folder, peer_trained):
    from test_activation_compare import CASES
    from test_offline import _comparison_report

    inputs = CASES["three_ranks_one_block_differs_rank_named"]["records"]
    rows = [dict(r) for r in inputs if peer_trained or r["rank"] != 1]
    for row in rows:
        if row["rank"] == 1:
            row.pop("replica_probe", None)
    return (*_comparison_report(folder, rows, world=3), {r["rank"]: r["attempt"] for r in inputs})


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize("peer_trained", [False, True])
def test_activation_history_uses_observed_probe_members_even_when_another_peer_trained(
        tmp_path, monkeypatch, declare, peer_trained):
    from tensorquill import evidence_watch, offline_operations as operations

    folder = tmp_path / "records"
    folder.mkdir()
    source, selected, attempts = _partial_probe(folder, peer_trained)
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies, attempt=attempts[0], launch="run",
                   attempts_by_rank=attempts if declare else None)
    owner.kinds.add("replica_activation_mismatch")
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=2, interval=0, trigger=owner)
    assert not replies
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected, history=owner.history_bytes())
    history = operations.read_operations(data, selected=selected)["payload"]["history"]
    (hit,) = history["deliveries"]
    assert not history["incomplete"] and hit["ranks"] == [0, 2]
    assert hit["attempts_by_rank"] == {str(n): str(attempts[n]) for n in (0, 2)}
    smaller = operations.scope_operations(data, ranks=(0,))
    assert operations.read_operations(smaller, selected=selected)["payload"]["history"] is None
    shifted = json.loads(data)
    shifted["activation"]["index"] += 1
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps(shifted).encode(), selected=selected)
    earlier = json.loads(data)
    del earlier["activation"]
    unknown = operations.read_operations(json.dumps(earlier).encode(), selected=selected)["payload"]["history"]
    assert unknown["incomplete"] and unknown["deliveries"] == []
    wire = json.loads(data)
    match = next(e for e in wire["history"]["events"] if e["stage"] == "matched")
    match["ranks"] = [0, 1, 2]
    match["attempts_by_rank"]["1"] = str(attempts[1])
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps(wire).encode(), selected=selected)


@pytest.mark.parametrize("detail", ["absent", "contradictory", "unobserved_outlier", "truncated"])
def test_missing_or_conflicting_activation_support_does_not_imply_full_comparison(tmp_path, monkeypatch, detail):
    from tensorquill import evidence

    folder = tmp_path / "records"
    folder.mkdir()
    source, selected, attempts = _partial_probe(folder, True)
    doc = evidence.all_ranks_evidence(folder)
    incident = next(i for i in doc["run_incidents"] if i["kind"] == "replica_activation_mismatch")
    across = doc["activation_across_ranks"]
    if detail == "absent":
        across["differ"]["entries"] = []
        across["incidents"][0].pop("numbers", None)
        incident.pop("numbers", None)
    elif detail == "contradictory":
        across["differ"]["entries"][0]["compared"] = [0, 1, 2]
    elif detail == "truncated":
        across["set_aside_total"] = 24
        across["set_aside"] = []
    else:
        for row in (incident, across["incidents"][0], across["differ"]["entries"][0]):
            row["attribution"] = {"verdict": "attributed", "outliers": [1]}
    replies = [204]
    active = _owner(tmp_path, monkeypatch, replies, attempt=attempts[0], launch="run", attempts_by_rank=attempts)
    active.kinds.add("replica_activation_mismatch")
    active.look(doc, tmp_path / "view.json")
    assert json.loads(active.history_bytes())["incomplete"]
    history = _read(source, selected, history=active.history_bytes())["history"]
    assert not replies and history["incomplete"] and history["deliveries"] == []


def _memory_samples():
    from test_selected_run_report import _row

    return [{**_row("trial", n, 7 - n, 15 + n),
             "system": {"cuda": {"allocated": 1 << 30, "peak_allocated": peak << 30, "total": 20 << 30}}}
            for n, peak in enumerate((1, 10))]


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("declare", [False, True])
def test_the_high_memory_rank_keeps_its_own_sample_time_across_comparison_and_retry(
        tmp_path, monkeypatch, resumed, declare):
    from tensorquill import evidence_watch, offline_operations as operations
    from test_offline import _comparison_report
    from test_selected_run_report import _row

    folder = tmp_path / "records"
    folder.mkdir()
    rows = _memory_samples()
    if resumed:
        rows.append(_row("trial", 1, 9, 18))
    source, selected = _comparison_report(folder, rows, world=2)
    replies = [503, 204]
    peers = {r["rank"]: r["attempt"] for r in rows}
    for revision in (1, 2):
        owner = _owner(tmp_path, monkeypatch, replies, launch="run", revision=revision,
                       attempts_by_rank=peers if declare else None)
        owner.kinds.add("memory_imbalance")
        evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=1, interval=0, trigger=owner)
    assert not replies
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected, history=owner.history_bytes())
    history = operations.read_operations(data, selected=selected)["payload"]["history"]
    first, second = history["deliveries"]
    assert not history["incomplete"] and first["delivery"] == second["delivery"]
    for hit in (first, second):
        assert hit["ranks"] == [1] and hit["attempts_by_rank"] == {"1": "16"}
        assert hit["step"] == "7" and hit["sample_steps"] == {"1": "6"}
    assert "failed_ms" in first["attempts"][0] and "acknowledged_ms" in second["attempts"][0]
    invalid = json.loads(data)
    for event in invalid["history"]["events"]:
        if event["stage"] == "matched":
            event["sample_steps"]["1"] = "7"
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps(invalid).encode(), selected=selected)


def test_a_grouped_resume_uses_the_actual_change_on_each_peer_even_when_the_step_was_rewritten(tmp_path, monkeypatch):
    from tensorquill import evidence_watch
    from test_offline import _comparison_report

    folder = tmp_path / "records"
    folder.mkdir()
    rows = []
    for rank in (0, 1):
        for base, first, last, lr in [(90, 0, 59, 1e-3), (40, 40, 49, 1e-4), (15, 40, 59, 1e-4)]:
            rows.extend({"schema_version": 1, "rank": rank, "run_id": "trial", "attempt": base + rank,
                         "step": n, "ts": n + 1.0, "grad_norm": 1.0, "lr": [1e-4 if n == 0 else lr]}
                        for n in range(first, last + 1))
    source, selection = _comparison_report(folder, rows, world=2)
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies, launch="run")
    owner.kinds.add("resume_lr_change")
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=1, interval=0, trigger=owner)
    (change,) = _read(source, selection, history=owner.history_bytes())["history"]["deliveries"]
    assert not replies and change["step"] == "40" and change["attempts_by_rank"] == {"0": "40", "1": "41"}


@pytest.mark.parametrize("later", [False, True, "undated", "undated_tip", "unlisted"])
def test_a_stored_memory_sample_with_no_known_attempt_never_relabels_or_erases_an_unrelated_alert(
        tmp_path, monkeypatch, later):
    from tensorquill import evidence_report_store, evidence_watch
    from test_selected_run_report import _row
    from test_stored_judgment_report import finished, rank_folder, run_folder, stored_report

    tip = (18, 9) if later and later != "undated_tip" else (16, 6)
    folder = run_folder(tmp_path, "trial", [finished(0, 15, 7), finished(1, *tip)], world_size=2)
    for rank, sample in enumerate(_memory_samples()):
        if rank == 0:
            sample["grad_norm"] = "nan"
        rows = [sample]
        if rank == 1 and tip[0] == 18:
            rows.append(_row("trial", 1, tip[1], tip[0]))
        judged = stored_report(rows, attempt=rows[-1]["attempt"], last_step=rows[-1]["step"], training_parts=len(rows))
        if rank == 1 and later in ("undated", "undated_tip"):
            del judged["memory"]["attempt"]
        order = [tip[0]] if rank == 1 and later == "unlisted" else [r["attempt"] for r in rows]
        rank_folder(folder, rank, [(r["attempt"], r["step"], r["step"]) for r in rows], judged, order=order)
    source = evidence_report_store._store_document(folder, generated_at_utc=AT)[0]
    selection = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"],
                                   (offline.RankWindow(0, "run", 15, 7, 7, "parts"),
                                    offline.RankWindow(1, "run", tip[0], tip[1], tip[1], "parts")))
    replies = [204, 204]
    active = _owner(tmp_path, monkeypatch, replies, launch="run", attempts_by_rank={0: 15, 1: tip[0]})
    active.kinds.add("memory_imbalance")
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=2, interval=0, trigger=active)
    assert not replies
    journal = active.history_bytes()
    dated = [e["attempts_by_rank"] for e in json.loads(journal)["events"] if e.get("kind") == "memory_imbalance"]
    assert dated == ([] if later in ("undated", "undated_tip") else [{"1": "16"}])
    history = _read(source, selection, history=journal)["history"]
    deliveries = {e["kind"]: e for e in history["deliveries"]}
    assert "acknowledged_ms" in deliveries["non_finite"]["attempts"][0]
    if later in ("undated", "undated_tip"):
        assert history["incomplete"] and "memory_imbalance" not in deliveries
    else:
        assert not history["incomplete"] and deliveries["memory_imbalance"]["sample_steps"] == {"1": "6"}
        assert deliveries["memory_imbalance"]["attempts_by_rank"] == {"1": "16"}
        legacy = json.loads(active.history_bytes())
        next(e for e in legacy["events"] if e.get("kind") == "memory_imbalance").pop("sample_steps")
        earlier = _read(source, selection, history=json.dumps(legacy).encode())["history"]
        assert earlier["incomplete"]
        assert {e["kind"] for e in earlier["deliveries"]} == {"memory_imbalance", "non_finite"}
        assert all("sample_steps" not in e for e in earlier["deliveries"])


def test_bad_memory_metadata_does_not_stop_a_stored_rank_alert(tmp_path, monkeypatch):
    from tensorquill import evidence_report_store, evidence_watch
    from test_stored_judgment_report import finished, rank_folder, rows, run_folder, stored_report

    folder = run_folder(tmp_path, "trial", [finished(0, 15, 7)])
    report = stored_report(rows("trial", 0, 15, 7, 7, nan_at=7), attempt=15, last_step=7, training_parts=1)
    report["memory"] = ["unreadable"]
    rank_folder(folder, 0, [(15, 7, 7)], report, order=(15,))
    source = evidence_report_store._store_document(folder, generated_at_utc=AT)[0]
    selection = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"],
                                   (offline.RankWindow(0, "launch-A", 15, 7, 7, "parts"),))
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies)
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=2, interval=0, trigger=owner)
    (hit,) = _read(source, selection, history=owner.history_bytes())["history"]["deliveries"]
    assert not replies and hit["kind"] == "non_finite" and "acknowledged_ms" in hit["attempts"][0]


def test_import_checks_a_memory_sample_within_the_training_range_against_its_recorded_step(tmp_path, monkeypatch):
    from tensorquill import evidence_watch, offline_operations as operations
    from test_selected_run_report import _row
    from test_offline import _comparison_report

    folder = tmp_path / "inputs"
    folder.mkdir()
    source, selected = _comparison_report(folder, [_row("trial", 1, 5, 16), *_memory_samples()], world=2)
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies, launch="run")
    owner.kinds.add("memory_imbalance")
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=1, interval=0, trigger=owner)
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected, history=owner.history_bytes())
    (match,) = operations.read_operations(data, selected=selected)["payload"]["history"]["deliveries"]
    assert not replies and match["sample_steps"] == {"1": "6"}
    bad = json.loads(data)
    next(e for e in bad["history"]["events"] if e["stage"] == "matched")["sample_steps"]["1"] = "5"
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps(bad).encode(), selected=selected)


def test_one_run_can_have_two_disjoint_differing_activation_groups(tmp_path, monkeypatch):
    import copy

    from tensorquill import evidence_watch
    from test_activation_compare import CASES
    from test_offline import _comparison_report

    rows = []
    for rank in range(4):
        row = copy.deepcopy(CASES["three_ranks_one_block_differs_rank_named"]["records"][2 * (rank % 2)])
        row["rank"] = rank
        for field in ("replica", "replica_probe"):
            row[field]["group"] = [rank // 2 * 2, rank // 2 * 2 + 1]
        rows.append(row)
    folder = tmp_path / "records"
    folder.mkdir()
    source, selected = _comparison_report(folder, rows, world=4)
    replies = [204]
    active = _owner(tmp_path, monkeypatch, replies, attempt=rows[0]["attempt"], launch="run")
    active.kinds.add("replica_activation_mismatch")
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=2, interval=0, trigger=active)
    history = _read(source, selected, history=active.history_bytes())["history"]
    (hit,) = history["deliveries"]
    assert not replies and not history["incomplete"]
    assert hit["ranks"] == [0, 1] and hit["attempts_by_rank"] == {str(n): str(rows[n]["attempt"]) for n in (0, 1)}


@pytest.mark.parametrize("kind", ["replica_activation_mismatch", "replica_drift"])
@pytest.mark.parametrize("change", [-900000, 900000])
def test_launch_comparisons_keep_the_original_writer_when_a_later_attempt_rewrites_the_step(
        tmp_path, monkeypatch, kind, change):
    import copy

    from tensorquill import evidence_watch, offline_operations as operations
    from test_activation_compare import CASES
    from test_offline import _comparison_report

    folder = tmp_path / "records"
    folder.mkdir()
    rows = copy.deepcopy(CASES["three_ranks_one_block_differs_rank_named"]["records"])
    replacement = copy.deepcopy(rows[2])
    replacement["attempt"] += change
    if kind == "replica_drift":
        rows[2]["replica"]["params"]["w"].update(fp=[2.0, 2.0, 0.25], sig="99")
        for row in [*rows, replacement]:
            del row["replica_probe"]
    else:
        replacement["replica_probe"]["blocks"] = rows[0]["replica_probe"]["blocks"]
    source, selection = _comparison_report(folder, [*rows, replacement], world=3)
    assert {hit["kind"] for hit in source["incidents"]} == {"repeated_steps", kind}
    current = {w.rank: w.attempt for w in selection.ranks}
    replies = [204, 503, 204]
    for revision in (1, 2):
        active = _owner(tmp_path, monkeypatch, replies, launch="run", attempt=current[0], revision=revision,
                        attempts_by_rank=current if change < 0 else None)
        active.kinds.update([kind, "repeated_steps"])
        evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=1, interval=0, trigger=active)
    assert not replies
    history = _read(source, selection, history=active.history_bytes())["history"]
    repeated, first, retry = history["deliveries"]
    assert not history["incomplete"] and repeated["attempts_by_rank"] == {"2": str(replacement["attempt"])}
    assert first["kind"] == kind and first["delivery"] == retry["delivery"]
    assert first["attempts_by_rank"] == retry["attempts_by_rank"] == {str(r["rank"]): str(r["attempt"]) for r in rows}
    assert "failed_ms" in first["attempts"][0] and "acknowledged_ms" in retry["attempts"][0]
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selection, history=active.history_bytes())
    bad = json.loads(data)
    for event in bad["history"]["events"]:
        if event.get("kind") == kind:
            event["attempts_by_rank"]["2"] = str(replacement["attempt"])
    with pytest.raises(ValueError):
        operations.read_operations(json.dumps(bad).encode(), selected=selection)


def _launch_rows(kind):
    import copy

    from test_activation_compare import CASES

    rows = copy.deepcopy(CASES["three_ranks_one_block_differs_rank_named"]["records"])
    rows[0]["grad_norm"] = "nan"
    if kind == "replica_drift":
        rows[2]["replica"]["params"]["w"].update(fp=[2.0, 2.0, 0.25], sig="99")
        for row in rows:
            del row["replica_probe"]
    return rows


@pytest.mark.parametrize("kind", ["replica_activation_mismatch", "replica_drift"])
@pytest.mark.parametrize("add_peer", [False, True])
@pytest.mark.parametrize("retry", [False, True, "interrupt"])
def test_changed_membership_displaces_only_the_old_match_and_keeps_its_original_journal(
        tmp_path, monkeypatch, add_peer, retry, kind):
    import copy

    from tensorquill import evidence_watch, offline_operations as operations
    from test_offline import _comparison_report

    rows = _launch_rows(kind)
    retracted = kind == "replica_drift" and not add_peer
    replies = [204, 503 if retry else 204]
    if retry and not retracted:
        replies.append(204)
    for stage, partial in enumerate((add_peer, not add_peer)):
        folder = tmp_path / str(stage)
        folder.mkdir()
        records = [r for r in rows if not partial or r["rank"] != 1]
        if kind == "replica_drift" and partial and add_peer:
            records = copy.deepcopy(records)
            for row in records:
                row["replica"]["group"] = [0, 2]
        source, selected = _comparison_report(folder, records, world=3)
        owner = _owner(tmp_path, monkeypatch, replies, launch="run", attempt=rows[0]["attempt"])
        owner.kinds.add(kind)
        if not stage and retry == "interrupt":
            dispatch = owner._opener.open

            def interrupt_probe(request, **kwargs):
                if json.loads(request.data)["kind"] == kind:
                    replies.pop(0)
                    raise KeyboardInterrupt
                return dispatch(request, **kwargs)

            monkeypatch.setattr(owner._opener, "open", interrupt_probe)
        evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=1, interval=0, trigger=owner)
        if not stage:
            previous = source, selected
    assert not replies
    journal = owner.history_bytes()
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected, history=journal)
    projection = json.loads(data)["history"]
    assert projection["incomplete"] and all(e.get("kind") != kind for e in projection["events"])
    current = operations.read_operations(data, selected=selected)["payload"]["history"]
    assert current["incomplete"] and [e["kind"] for e in current["deliveries"]] == ["non_finite"]
    assert "acknowledged_ms" in current["deliveries"][0]["attempts"][0]
    previous_history = _read(*previous, history=journal)["history"]
    assert not previous_history["incomplete"]
    original = next(e for e in previous_history["deliveries"] if e["kind"] == kind)
    assert original["ranks"] == ([0, 2] if add_peer else [0, 1, 2])
    assert [a["retry"] for a in original["attempts"]] == ([1, 2] if retry and not retracted else [1])
    assert ("acknowledged_ms" in original["attempts"][-1]) == (not retry or not retracted)
    if retry == "interrupt":
        assert "reserved_ms" in original["attempts"][0] and "invoked_ms" not in original["attempts"][0]


def test_a_refreshed_memory_comparison_retains_the_latest_sample_and_other_alerts(tmp_path, monkeypatch):
    from tensorquill import evidence_watch
    from test_offline import _comparison_report

    samples = _memory_samples()
    samples[0]["grad_norm"] = "nan"
    replies = [204, 204, 204]
    active = _owner(tmp_path, monkeypatch, replies, launch="run")
    active.kinds.add("memory_imbalance")
    for revision in range(2):
        folder = tmp_path / str(revision)
        folder.mkdir()
        source, selected = _comparison_report(folder, samples, world=2)
        evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=1, interval=0, trigger=active)
        samples.append({**samples[1], "step": 9})
    history = _read(source, selected, history=active.history_bytes())["history"]
    assert not replies and history["incomplete"]
    other, peak = history["deliveries"]
    assert other["kind"] == "non_finite" and peak["sample_steps"] == {"1": "9"}


@pytest.mark.parametrize("declared", [None, 1, 2])
@pytest.mark.parametrize("case", ["activation", "cut", "fingerprint", "other_step"])
def test_a_stored_comparison_needs_a_supported_writer(tmp_path, monkeypatch, declared, case):
    from tensorquill import activation_compare, evidence_report_store, evidence_watch, judge
    from tensorquill.trigger import DeliveryHistory, Trigger
    from test_activation_compare_judge import _probe_records
    from test_whole_norms_judge import OBJECT, Store

    monkeypatch.setattr(judge, "_read_footer", lambda _: None)
    rows = _probe_records(4, 3, 5, {(n, a): "one" for n in (0, 1) for a in (1, 2)}, every=1, differ={(1, 1, 3)})
    rows[0][-1]["grad_norm"] = "nan"
    kind = "replica_activation_mismatch"
    if case in ("fingerprint", "other_step"):
        if case == "other_step":
            for records in rows.values():
                del records[4]["replica"]
        kind = "replica_drift"
        rows[1][3]["replica"]["params"]["w"].update(fp=[2.0, 2.0, 0.25], sig="99")
        for row in rows[0] + rows[1]:
            del row["replica_probe"]
    store = Store(tmp_path, monkeypatch, [dict(row, run_id="r") for row in rows[0] + rows[1]])
    store.write(OBJECT, {"schema_version": 1, "ranks": [], "world_size": 2})
    store.restart()
    if case == "cut":
        status = store.read(OBJECT)
        probe = status["replica"]["probe"]
        reduced = {**probe, "differ": {**probe["differ"], "entries": []}, "set_aside": []}
        status["replica"]["probe"] = activation_compare.bounded(probe, len(json.dumps(reduced)))
        store.write(OBJECT, status)
    source = evidence_report_store._store_document(store.run, generated_at_utc=AT)[0]
    selected = offline.Occurrence("r", source["snapshot"]["snapshot_sha256"], tuple(
        offline.RankWindow(n, "run", 2, 3, 4, "parts") for n in (0, 1)))
    replies = [204, 204]
    _owner(tmp_path, monkeypatch, replies)
    active = Trigger(webhook="https://private.invalid/token", kinds=[kind],
                     state_path=tmp_path / "state.json", log=lambda _: None,
                     history=DeliveryHistory("r", 2, 1, launch="run", webhook_alias=7,
                                             attempts_by_rank={0: declared, 1: declared} if declared else None))
    evidence_watch.watch_all_ranks(store.run, tmp_path / "view.json", polls=2, interval=0, trigger=active)
    supported = case == "activation" and declared == 1
    recorded = [e["attempts_by_rank"] for e in json.loads(active.history_bytes())["events"] if e.get("kind") == kind]
    assert recorded == ([{"0": "1", "1": "1"}] if supported else [])
    history = _read(source, selected, history=active.history_bytes())["history"]
    assert not replies
    observed = {e["kind"]: e["attempts_by_rank"] for e in history["deliveries"]}
    assert observed["non_finite"] == {"0": "2"}
    if supported:
        assert not history["incomplete"] and observed[kind] == {"0": "1", "1": "1"}
    else:
        assert history["incomplete"] and kind not in observed


@pytest.mark.parametrize("kind", ["replica_activation_mismatch", "replica_drift"])
@pytest.mark.parametrize("change", ["launch", "attempt", "legacy"])
def test_comparison_history_stays_with_the_original_launch_and_writer(tmp_path, monkeypatch, kind, change):
    from tensorquill import evidence_watch, offline_operations as operations
    from test_offline import _comparison_report

    rows = _launch_rows(kind)
    folder = tmp_path / "original"
    folder.mkdir()
    source, selected = _comparison_report(folder, rows, world=3)
    replies = [204, 204]
    owner = _owner(tmp_path, monkeypatch, replies, launch="run", attempt=rows[0]["attempt"])
    owner.kinds.add(kind)
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=1, interval=0, trigger=owner)
    assert not replies
    journal = owner.history_bytes()
    data = operations.export_operations(json.dumps(source).encode(), occurrence=selected, history=journal)
    assert rows[0]["replica"]["launch"].encode() not in data
    result = operations.read_operations(data, selected=selected)["payload"]["history"]
    assert not result["incomplete"] and {d["kind"] for d in result["deliveries"]} == {kind, "non_finite"}
    narrower = operations.scope_operations(data, ranks=(0,))
    assert operations.read_operations(narrower, selected=selected)["payload"]["history"] is None
    if change == "legacy":
        field = "activation" if kind == "replica_activation_mismatch" else "fingerprint"
        for key, value in (("origin", "1" * 64), ("index", 1), ("ranks", [0, 1])):
            changed = json.loads(data)
            changed[field][key] = value
            with pytest.raises(ValueError):
                operations.read_operations(json.dumps(changed).encode(), selected=selected)
        saved = json.loads(journal)
        next(e for e in saved["events"] if e.get("kind") == kind).pop("comparison")
        journal = json.dumps(saved).encode()
    else:
        if change == "launch":
            for row in rows:
                row["replica"]["launch"] = "new-launch"
                if "replica_probe" in row:
                    row["replica_probe"]["launch"] = "new-launch"
        else:
            rows[2]["attempt"] += 25
        folder = tmp_path / "changed"
        folder.mkdir()
        source, selected = _comparison_report(folder, rows, world=3)
    history = _read(source, selected, history=journal)["history"]
    assert history["incomplete"] and [hit["kind"] for hit in history["deliveries"]] == ["non_finite"]


def test_a_gathered_spread_remains_a_rank_alert_without_a_launch_comparison(tmp_path, monkeypatch):
    from tensorquill import evidence_watch
    from test_offline import _comparison_report
    from test_replica_reader_local_rank_files import CASES

    rows = dict(CASES)["legacy_replica_spread_above_tolerance"]["records"]
    folder = tmp_path / "records"
    folder.mkdir()
    source, selected = _comparison_report(folder, rows, world=1)
    replies = [204]
    owner = _owner(tmp_path, monkeypatch, replies, launch="run", attempt=rows[0]["attempt"])
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=2, interval=0, trigger=owner)
    history = _read(source, selected, history=owner.history_bytes())["history"]
    (hit,) = history["deliveries"]
    assert not replies and not history["incomplete"] and hit["kind"] == "replica_drift"
    assert hit["ranks"] == [0] and hit["attempts_by_rank"] == {"0": str(rows[0]["attempt"])}


@pytest.mark.parametrize("change", ["missing", "older_added", "late_part", "malformed", "gone", "callback"])
def test_a_stored_launch_cannot_claim_writers_from_an_inconsistent_listing(tmp_path, monkeypatch, change):
    from tensorquill import evidence_records, evidence_watch, judge
    from tensorquill.trigger import DeliveryHistory, Trigger
    from test_judged_training_parts import _comparison_store

    monkeypatch.setattr(judge, "_read_footer", lambda _: None)
    store, _, _ = _comparison_store(tmp_path, monkeypatch, True)
    peer = store.run / "rank=1"
    original = evidence_records._part_names
    injected = False

    def change_listing(*_):
        nonlocal injected
        injected = True
        if change == "missing":
            raise FileNotFoundError
        if change in ("older_added", "callback"):
            earlier = peer / "attempt=0"
            earlier.mkdir(exist_ok=True)
            (earlier / "part-00000000-00000000.parquet").touch()
        elif change == "late_part":
            (peer / "attempt=1" / "part-00000000-00000001.parquet").touch()
        elif change == "malformed":
            (peer / "attempt=1" / "part-unknown.parquet").touch()
        elif change == "gone":
            (peer / "attempt=2").rename(tmp_path / "unavailable")

    def listing(folder, rank, **kwargs):
        if folder == peer and rank == 1 and change != "callback":
            change_listing()
        return original(folder, rank, **kwargs)

    monkeypatch.setattr(evidence_records, "_part_names", listing)
    replies = [204] * 3
    _owner(tmp_path, monkeypatch, replies)
    watcher = Trigger(webhook="https://private.invalid/token",
                      kinds=["replica_drift", "duplicate_batches", "replica_activation_mismatch"],
                      state_path=tmp_path / "state.json", log=lambda _: None,
                      history=DeliveryHistory("r", 2, 1, launch="launch-A", webhook_alias=7,
                                              attempts_by_rank={0: 1, 1: 1}))
    evidence_watch.watch_all_ranks(store.run, tmp_path / "view.json", polls=1, interval=0, trigger=watcher,
                                   on_update=change_listing if change == "callback" else None)
    assert injected
    history = json.loads(watcher.history_bytes())
    assert not replies
    seen = {e["kind"] for e in history["events"] if e["stage"] == "matched"}
    if change == "callback":
        assert not history["incomplete"] and seen == {"replica_drift", "replica_activation_mismatch", "duplicate_batches"}
    else:
        assert history["incomplete"] and seen == {"duplicate_batches"}


@pytest.mark.parametrize("sample", ["missing", "scalar", "gap", "malformed"])
def test_an_attempt_without_the_sampled_training_step_cannot_claim_a_memory_measurement(tmp_path, monkeypatch, sample):
    from tensorquill import evidence_watch
    from test_selected_run_report import _row
    from test_stored_judgment_report import finished, rank_folder, run_folder, stored_report

    folder = run_folder(tmp_path, "trial", [finished(0, 15, 7), finished(1, 18, 9)], world_size=2)
    first, high = _memory_samples()
    first["grad_norm"] = "nan"
    rank_folder(folder, 0, [(15, 7, 7)], stored_report([first], attempt=15, last_step=7, training_parts=1))
    spans = [(18, 9, 9)]
    order = [18]
    if sample == "gap":
        spans = [(16, 4, 5), (16, 7, 8), *spans]
    if sample == "scalar":
        order = [16, 18]
    report = stored_report([high, _row("trial", 1, 9, 18)], attempt=18, last_step=9, training_parts=len(spans))
    if sample == "malformed":
        report["memory"]["attempt"] = True
    rank = rank_folder(folder, 1, spans, report, order=order)
    if sample == "scalar":
        (rank / "attempt=16").mkdir()
        (rank / "attempt=16" / "scalars-00000000-00000000.parquet").touch()
    replies = [204, 204]
    active = _owner(tmp_path, monkeypatch, replies, launch="run", attempts_by_rank={0: 15, 1: 16})
    active.kinds.add("memory_imbalance")
    evidence_watch.watch_all_ranks(folder, tmp_path / "view.json", polls=2, interval=0, trigger=active)
    history = json.loads(active.history_bytes())
    assert not replies and history["incomplete"]
    assert [e["kind"] for e in history["events"] if e["stage"] == "matched"] == ["non_finite"]


@pytest.mark.parametrize("kind,members,declared", [
    ("replica_activation_mismatch", [[0], 1], True),
    ("replica_activation_mismatch", True, False),
    ("replica_activation_mismatch", [{"rank": 0}, 1], False),
    ("replica_activation_mismatch", 2, True),
    ("replica_activation_mismatch", [False, 1], True),
    ("replica_activation_mismatch", ["0", 1], False),
    ("replica_activation_mismatch", {"bad": None}, True),
    ("replica_drift", [{"rank": 0}, 1], True),
    ("replica_drift", 3, False),
    ("replica_drift", [0, 0], True),
    ("memory_imbalance", [[0], 1], True),
    ("memory_imbalance", False, False),
    ("memory_imbalance", None, True),
    ("memory_imbalance", "missing", True),
    ("memory_imbalance", [2**64], False),
])
def test_a_damaged_comparison_never_prevents_a_stored_watch_or_repeats_a_delivery_on_repair(
        tmp_path, monkeypatch, kind, members, declared):
    from tensorquill import evidence_watch, judge
    from tensorquill.trigger import DeliveryHistory, Trigger
    from test_activation_compare_judge import _probe_records
    from test_whole_norms_judge import OBJECT, Store

    monkeypatch.setattr(judge, "_read_footer", lambda _: None)
    rows = _probe_records(4, 5, 7, {(n, a): "one" for n in (0, 1) for a in (1, 2)}, every=1, differ={(1, 1, 3)})
    rows[0][-1]["grad_norm"] = "nan"
    rows[1][2]["replica"]["params"]["w"].update(fp=[2.0, 2.0, 0.25], sig="99")
    for rank, sample in enumerate(_memory_samples()):
        rows[rank][-1]["system"] = sample["system"]
    store = Store(tmp_path, monkeypatch, [dict(row, run_id="r") for row in rows[0] + rows[1]])
    store.write(OBJECT, {"schema_version": 1, "ranks": [], "world_size": 2})
    store.restart()
    original = store.read(OBJECT)
    damaged = store.read(OBJECT)
    if kind == "replica_activation_mismatch":
        damaged["replica"]["probe"]["incidents"][0]["group"] = members
    elif kind == "replica_drift":
        damaged["incidents"] = [{"kind": kind, "step": 1, "source": "replica", "group": members}]
    else:
        damaged["incidents"] = [{"kind": kind, "step": 1, "ranks": members}]
        if members == "missing":
            del damaged["incidents"][0]["ranks"]
    store.write(OBJECT, damaged)
    replies = [204] * 6
    _owner(tmp_path, monkeypatch, replies)
    owner = Trigger(webhook="https://private.invalid/token", kinds=["memory_imbalance"],
                    state_path=tmp_path / "state.json", log=lambda _: None,
                    history=DeliveryHistory("r", 2, 1, launch="run", webhook_alias=7,
                                            attempts_by_rank={0: 1, 1: 1} if declared else None))
    output = tmp_path / "view.json"
    seen = []

    def observe(evidence, path):
        seen.append((evidence["run_id"], json.loads(path.read_bytes())["run_id"]))

    evidence_watch.watch_all_ranks(store.run, output, polls=2, interval=0, trigger=owner, on_update=observe)
    assert seen == [("r", "r")]
    assert {d["kind"] for d in owner.deliveries} >= {"non_finite", kind}
    assert len(replies) == (2 if kind == "replica_activation_mismatch" else 1)
    before = json.loads(owner.history_bytes())
    expected = {"non_finite": {"0": "2"}, "memory_imbalance": {"1": "2"}}
    if declared:
        expected["replica_drift"] = {"0": "1", "1": "1"}
        if kind != "replica_activation_mismatch":
            expected["replica_activation_mismatch"] = {"0": "1", "1": "1"}
    assert before["incomplete"]
    assert {e["kind"]: e["attempts_by_rank"] for e in before["events"] if e["stage"] == "matched"} == expected
    assert sum(e["stage"] == "acknowledged" for e in before["events"]) == len(expected)
    remaining = list(replies)
    store.write(OBJECT, original)
    evidence_watch.watch_all_ranks(store.run, output, polls=2, interval=0, trigger=owner, on_update=observe)
    assert seen == [("r", "r"), ("r", "r")] and replies == remaining
    assert json.loads(owner.history_bytes())["events"] == before["events"]


@pytest.mark.parametrize("anchor", [2, 9])
@pytest.mark.parametrize("server_reports,condition", [
    (True, "damaged"), (False, "damaged"), (True, "missing"), (True, "missing_report"),
])
def test_local_attempt_order_anchors_delivery_even_when_the_store_falls_back_to_numeric_order(
        tmp_path, monkeypatch, anchor, server_reports, condition):
    from tensorquill import evidence_watch
    from test_stored_judgment_report import _write_parts, finished, rank_folder, rows, run_folder, stored_report

    folder = run_folder(tmp_path, "trial", [finished(0, 2, 5)])
    earlier = condition == "missing_report"
    start = 4 if earlier else 5
    one = rows("trial", 0, 9, start, start, nan_at=4)
    two = rows("trial", 0, 2, 5, 5, nan_at=None if earlier else 5)
    report = None if earlier else stored_report(one + two, attempt=2, last_step=5, training_parts=2)
    rank = rank_folder(folder, 0, [(9, start, start), (2, 5, 5)], report,
                       order_text=None if condition == "missing" else "{")
    _write_parts(rank, [(9, one), (2, two)])
    replies = [503, 204, 204] if earlier else [204, 204]
    owner = _owner(tmp_path, monkeypatch, replies, attempt=anchor)
    owner.kinds = {"non_finite"}
    owner.classes.clear()
    output = tmp_path / "view.json"
    for repaired in (False, True):
        if repaired:
            (rank / "attempts.json").write_text(json.dumps({"attempts": [{"attempt": 9}, {"attempt": 2}]}))
        evidence_watch.watch(folder, output, polls=1, interval=0, rank=0, server_reports=server_reports,
                             attempt_order={("trial", 0): [9, 2]}, trigger=owner)
        view = json.loads(output.read_bytes())
        assert any(i["kind"] == "non_finite" and i["step"] == start for i in view["incidents"])
        assert len(owner.deliveries) == 1 and replies == ([204, 204] if earlier and not repaired else [204])
        history = json.loads(owner.history_bytes())
        if anchor == 9:
            assert history["incomplete"] and [e["stage"] for e in history["events"]] == ["configured"]
            continue
        assert not history["incomplete"]
        (match,) = [e for e in history["events"] if e["stage"] == "matched"]
        assert match["attempts_by_rank"] == {"0": "9" if earlier else "2"}
        outcomes = [(e["stage"], e["retry"]) for e in history["events"] if e["stage"] in ("failed", "acknowledged")]
        expected = [("failed", 1)] if earlier else [("acknowledged", 1)]
        if earlier and repaired:
            expected.append(("acknowledged", 2))
        assert outcomes == expected
