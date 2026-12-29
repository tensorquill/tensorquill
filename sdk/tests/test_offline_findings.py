"""Python detector results and the independent evidence needed to match them locally."""

import json

import pytest

from tensorquill import offline
from test_offline import _changed, _comparison_report, _export, _refuse_source, _refuse_summary, _seal
from test_selected_run_report import _row


def _memory(folder, *peaks, world=2):
    rows = []
    for rank, peak in enumerate(peaks):
        row = _row("trial", rank, 7 + rank, 15 + rank)
        if peak is not None:
            row["system"] = {"cuda": {"allocated": 1 << 30, "peak_allocated": peak << 30, "total": 20 << 30}}
        rows.append(row)
    return _comparison_report(folder, rows, world)


def test_an_even_comparison_has_an_explicit_history_while_an_old_report_cannot_prove_one(tmp_path):
    source, selected = _memory(tmp_path, 1, 1)
    result = offline.read_summary(_export(source, selected), selected=selected)
    assert result["payload"]["findings"] == []
    check = {"check": "memory_imbalance", "value": "checked", "enough_history": True}
    assert check in source["coverage"]["offline_checks"]
    assert check in result["coverage"]["offline_checks"]
    assert result["offline"]["memory_imbalance"] == {"state": "checked", "reason": None, "current_findings": []}

    source["coverage"].pop("offline_checks")
    selected = selected._replace(revision=_seal(source)["snapshot"]["snapshot_sha256"])
    old = offline.read_summary(_export(source, selected), selected=selected)
    assert old["offline"]["memory_imbalance"]["state"] == "unknown"


@pytest.mark.parametrize("world,peaks,state", [
    (2, (1, 10), "checked"), (3, (1, 10), "partial"), (3, (1, 10, None), "partial"),
    (2, (1,), "partial"), (2, (1, None), "partial"),
])
def test_a_peak_comparison_names_the_actual_group_and_needs_every_training_part(tmp_path, world, peaks, state):
    source, selected = _memory(tmp_path, *peaks, world=world)
    data = _export(source, selected)
    current = offline.read_summary(data, selected=selected)
    check = current["offline"]["memory_imbalance"]
    assert check["state"] == state
    assert check["current_findings"] == ([1] if state == "checked" else [])
    if 10 not in peaks:
        assert current["payload"]["findings"] == []
        return
    source_event, = source["incidents"]
    item, = current["payload"]["findings"]
    assert item["memory"] == {"ranks": source_event["record"]["ranks"], "peak_allocated": {
        "0": "1073741824", "1": "10737418240"}, "median_peak_allocated": 5905580032.0}
    assert item["step"] == "8" and item["occurrences"] is None
    assert current["coverage"]["missing"] == source["scope"]["ranks_missing"]
    assert offline.read_summary(data, selected=selected)["offline"] == current["offline"]
    for peer in selected.ranks:
        change = peer._replace(training_history="same-tip-late-part")
        later = selected._replace(ranks=tuple(change if r == peer else r for r in selected.ranks))
        historical = offline.read_summary(data, selected=later, earlier=(selected,))
        assert historical["payload"]["findings"] == [item]
        old = historical["offline"]["memory_imbalance"]
        assert old["state"] == "historical" and old["current_findings"] == []
    narrowed = offline.read_summary(offline.scope_summary(data, ranks=(1,)), selected=selected)
    assert narrowed["offline"]["memory_imbalance"]["state"] == "partial"
    assert narrowed["payload"]["findings"] == []


def _file_input(tmp_path, document):
    from test_offline import _report, _occurrence

    path = tmp_path / "private-analysis"
    path.write_text(json.dumps(document))
    report = _report(tmp_path, bad=False, traincheck=path)
    return report, _occurrence(report)


def _origin(source, selected):
    return offline.FileOrigin(source, "2.8" if source == "flight_recorder" else "1", selected,
                              tuple(3_000_000_000 for _ in selected.ranks), 2_000_000_000)


def _with_origins(source, selected, *origins):
    return offline.export_summary(json.dumps(source).encode(), occurrence=selected, origins=origins)


def test_explicit_rule_input_is_independent_of_the_report_and_preserves_repeat_counts(tmp_path):
    document = {"distinct_invariants_violated": 2, "first_violation_step": 3, "violations": [
        {"display_name": "private-rule", "occurrences": 9, "first_step": 3, "last_step": 6},
        {"display_name": "<private>", "occurrences": 2, "first_step": None, "last_step": None}]}
    source, selected = _file_input(tmp_path, document)
    origin = _origin("traincheck", selected)
    raw = _with_origins(source, selected, origin)
    assert b"private" not in raw and b"launch-A" not in raw
    current = offline.read_summary(raw, selected=selected, origins=(origin,))
    kind = "traincheck_violation"
    assert current["offline"][kind] == {"state": "checked", "reason": None, "current_findings": [1]}
    event, = current["payload"]["findings"]
    assert event["step"] == "3" and event["occurrences"] is None
    assert event["traincheck"] == {"distinct_invariants_violated": 2, "multiple_files": False,
                                  "violations": [{"first_step": "3", "last_step": "6", "occurrences": 9},
                                                 {"first_step": None, "last_step": None, "occurrences": 2}]}
    foreign = origin._replace(occurrence=selected._replace(run_id="foreign"))
    for local, observed, state in (
        ((), (origin,), "unknown"), ((origin,), (), "unknown"), ((foreign,), (origin,), "incompatible"),
        ((foreign,), (foreign,), "incompatible"), ((origin,), (origin._replace(version="2"),), "incompatible"),
    ):
        data = _with_origins(source, selected, *local)
        answer = offline.read_summary(data, selected=selected, origins=observed)
        assert answer["payload"]["findings"] == [event]
        assert answer["offline"][kind]["state"] == state
        assert answer["offline"][kind]["current_findings"] == []
    for bad in (False, 0, 1.5, 2**60):
        _refuse_source(_changed(source, ("incidents", 0, "record", "violations", 0, "occurrences"), bad), selected)
        _refuse_summary(_changed(json.loads(raw), ("payload", "findings", 0, "traincheck", "violations", 0,
                                                   "occurrences"), bad), selected)
    _refuse_source(_changed(source, ("performance_and_system", "carried", "traincheck",
                                     "distinct_invariants_violated"), 1), selected)


def _flight(tmp_path, monkeypatch, *, problem="hang", absent=False, newest=4, count=1, watched_attempt=15,
            status_fields=None, undated=False, participants=(0, 1)):
    from tensorquill import collectives
    from test_offline import _occurrence, _report
    from test_watchdog import _rank, _status

    # Feed the public analyzer's typed result to the Python reader, even on torch
    # versions that do not ship its loader. Nothing here opens a binary dump.
    ranks = [0] if absent else [0, 1]
    status = _status("stalled", [
        dict(_rank(i, "silent", 7, 900.0, beat=2.0, severity="critical"), attempt=watched_attempt + i)
        for i in (0, 1)
    ], world_size=2)
    status.update(run_id="trial", written_at_ms=2500)
    missing = [1] if problem == "hang" and not absent and 1 in participants else []
    event = {"type": problem, "group": {"id": "private", "desc": "private", "size": len(participants)},
             "collective": "all_reduce", "collective_seq_id": 9, "state": "started", "expected_ranks": list(participants),
             "missing_ranks": missing, "all_ranks_entered": None if absent else not missing,
             "buffer_start": 0, "mismatch": "private" if problem == "desync" else None}
    analysis = {"version": "2.8", "dumped_ranks": ranks, "groups": 1, "collectives": 3,
                "newest_dump_time": newest, "problem_count": count if problem else 0,
                "ignored_before_buffer_start": 0, "incomplete_dumps": absent, "problem": event if problem else None}
    monkeypatch.setattr(collectives, "analyze_flight_recorder", lambda *a, **kw: analysis)
    for key, value in (status_fields or {}).items():
        if value is None:
            status.pop(key)
        else:
            status[key] = value
    _report(tmp_path, bad=False)
    path = tmp_path / "trial.rank0.jsonl"
    if undated:
        row = json.loads(path.read_text())
        del row["ts"]
        path.write_text(json.dumps({**row, "step": 6, "ts": 1.0}) + "\n" + json.dumps(row) + "\n")
    source = json.loads(offline.rank_report(path, watchdog=json.dumps(status).encode(), flight_recorder=tmp_path))
    selected = _occurrence(source)
    if undated:
        selected = selected._replace(ranks=(selected.ranks[0]._replace(first_step=6),))
    peer = offline.RankWindow(1, "launch-A", 16, 7, 7, "peer-history")
    group = selected if absent else selected._replace(ranks=(*selected.ranks, peer))
    origin = _origin("flight_recorder", group)._replace(observed_ns=(newest * 10**9,) * len(ranks))
    return source, selected, origin


def test_only_the_python_confirmed_complete_and_current_dump_group_can_support_the_watcher(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch)
    watch, hang = source["incidents"]
    assert watch["record"]["assessment"] == "confirmed_hang"
    raw = _with_origins(source, selected, origin)
    assert b"private" not in raw and b"peer-history" not in raw
    incomplete = offline.read_summary(raw, selected=selected, origins=(origin,))
    assert incomplete["offline"]["collective_hang"]["state"] == "partial"
    assert not incomplete["corroboration"]
    positive = offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=(origin,))
    observed, event = positive["payload"]["findings"]
    assert event["step"] is None and event["occurrences"] is None
    assert event["collective"]["expected_ranks"] == hang["record"]["expected_ranks"]
    assert event["collective"]["missing_ranks"] == [1]
    assert event["collective"]["collective_seq_id"] == "9"
    assert event["collective"]["collective"] == "all_reduce"
    assert observed["watchdog"]["assessment"] == "confirmed_hang"
    assert positive["offline"]["collective_hang"]["current_findings"] == [hang["index"]]
    assert positive["corroboration"] == [{"watchdog": watch["index"], "collective_hang": hang["index"]}]

    current, peer = origin.occurrence.ranks
    for change in (peer._replace(launch="other"), peer._replace(training_history="late"),
                   peer._replace(attempt=56), peer._replace(last_step=11), peer._replace(first_step=0)):
        other = origin._replace(occurrence=origin.occurrence._replace(ranks=(current, change)))
        displaced = _with_origins(source, selected, other)
        rejected = offline.read_summary(displaced, selected=selected, training=origin.occurrence, origins=(other,))
        assert not rejected["corroboration"] and not rejected["offline"]["collective_hang"]["current_findings"]
        assert not offline.read_summary(raw, selected=selected, training=other.occurrence, origins=(origin,))["corroboration"]
    stale = origin._replace(observed_ns=(1_999_999_999, 4_000_000_000))
    for replacement in (None, stale, origin._replace(occurrence=origin.occurrence._replace(run_id="other")),
                        origin._replace(occurrence=selected, observed_ns=(4_000_000_000,))):
        originals = () if replacement is None else (replacement,)
        sample = _with_origins(source, selected, *originals)
        result = offline.read_summary(sample, selected=selected, training=origin.occurrence, origins=originals)
        assert not result["offline"]["collective_hang"]["current_findings"]
        assert result["payload"]["findings"] == [observed, event] and not result["corroboration"]
    later = selected._replace(ranks=(current._replace(training_history="new"),))
    previous = offline.read_summary(raw, selected=later, earlier=(selected,), origins=(origin,))
    assert previous["payload"]["findings"] == [observed, event]
    assert not previous["corroboration"] and not previous["offline"]["collective_hang"]["current_findings"]


@pytest.mark.parametrize("options,kind,state", [
    ({"absent": True}, "collective_hang", "partial"),
    ({"newest": 1}, "collective_hang", "historical"),
    ({"problem": "desync"}, "collective_desync", "checked"),
    ({"problem": None}, None, "checked"),
    ({"watched_attempt": 30}, "collective_hang", "checked"),
])
def test_unverified_watchdog_links_leave_the_independent_facts_intact(tmp_path, monkeypatch, options, kind, state):
    source, selected, origin = _flight(tmp_path, monkeypatch, **options)
    raw = _with_origins(source, selected, origin)
    answer = offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=(origin,))
    assert not answer["corroboration"]
    events = answer["payload"]["findings"]
    assert [e["kind"] for e in events] == [s["kind"] for s in source["incidents"]]
    assert events[0]["watchdog"]["assessment"] == source["incidents"][0]["record"]["assessment"]
    for name in ("collective_hang", "collective_desync"):
        check = answer["offline"][name]
        assert check["state"] == state
        assert check["current_findings"] == ([2] if name == kind and state == "checked" else [])


def test_file_checks_distinguish_unrequested_failed_and_read_without_a_finding(tmp_path):
    from test_offline import _report, _occurrence

    idle = _report(tmp_path, bad=False)
    absent = offline.read_summary(_export(idle), selected=_occurrence(idle))
    failed = _report(tmp_path, bad=False, traincheck=tmp_path / "private-missing",
                     flight_recorder=tmp_path / "private-empty")
    unread = offline.read_summary(_export(failed), selected=_occurrence(failed))
    for kind in ("traincheck_violation", "collective_hang", "collective_desync"):
        assert absent["offline"][kind]["state"] == "not_configured"
        assert unread["offline"][kind] == {"state": "unavailable", "reason": "read_error", "current_findings": []}
    assert b"private" not in _export(failed)
    broken, selection = _file_input(tmp_path, {"violations": [], "distinct_invariants_violated": 1})
    malformed = offline.read_summary(_export(broken), selected=selection)
    assert malformed["offline"]["traincheck_violation"] == unread["offline"]["traincheck_violation"]
    clean, selection = _file_input(tmp_path, {"violations": [], "distinct_invariants_violated": 0})
    origin = _origin("traincheck", selection)
    data = _with_origins(clean, selection, origin)
    read = offline.read_summary(data, selected=selection, origins=(origin,))
    assert read["offline"]["traincheck_violation"]["state"] == "checked"
    assert not read["payload"]["findings"]
    _refuse_source(_changed(clean, ("performance_and_system", "carried", "traincheck",
                                   "distinct_invariants_violated"), 1), selection)


def test_a_first_problem_is_not_a_verdict_on_the_other_recorded_collectives(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch, count=2)
    raw = _with_origins(source, selected, origin)
    answer = offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=(origin,))
    assert answer["coverage"]["file_results"]["flight_recorder"] == {
        "problem_count": 2, "collectives": 3, "ignored_before_buffer_start": 0}
    assert answer["offline"]["collective_desync"]["state"] == "partial"
    assert answer["payload"]["findings"][1]["occurrences"] is None
    for field, value in (("problem_count", False), ("problem_count", 0), ("collectives", 1),
                         ("ignored_before_buffer_start", 2), ("collectives", "3")):
        _refuse_source(_changed(source, ("performance_and_system", "carried", "flight_recorder", field), value),
                       selected)
        _refuse_summary(_changed(json.loads(raw), ("coverage", "file_results", "flight_recorder", field), value),
                        selected)
    for field, value in (("expected_ranks", [True]), ("missing_ranks", [2]), ("all_ranks_entered", True),
                         ("collective_seq_id", -1), ("type", "desync"), ("problems", 1)):
        _refuse_source(_changed(source, ("incidents", 1, "record", field), value), selected)
    for field, value in (("expected_ranks", [0, 1, 2]), ("missing_ranks", [1, 1]), ("all_ranks_entered", 1),
                         ("collective_seq_id", 9), ("collective", "private")):
        _refuse_summary(_changed(json.loads(raw), ("payload", "findings", 1, "collective", field), value), selected)
    _refuse_source(_changed(source, ("incidents",), source["incidents"][:1]), selected)
    duplicated = json.loads(raw)
    duplicated["payload"]["findings"].append({**answer["payload"]["findings"][1], "index": 3})
    duplicated["payload"]["total"] += 1
    _refuse_summary(duplicated, selected)


def test_history_gaps_and_crossed_reader_claims_cannot_establish_a_complete_peak_check(tmp_path):
    source, selected = _memory(tmp_path, 1, 10)
    raw = _export(source, selected)
    summary = json.loads(raw)
    target = ("coverage", "offline_checks")
    rows = source["coverage"]["offline_checks"]
    index = next(i for i, row in enumerate(rows) if row["check"] == "memory_imbalance")
    for history, expected in ((False, "insufficient"), (None, "unknown")):
        changed = _changed(summary, (*target, index, "enough_history"), history)
        check = offline.read_summary(json.dumps(changed).encode(), selected=selected)["offline"]["memory_imbalance"]
        assert check["state"] == expected and not check["current_findings"]
    for fields, value in ((target, [*rows, rows[index]]), ((*target, index, "enough_history"), 1),
                          ((*target, index, "value"), "clean")):
        _refuse_source(_changed(source, fields, value), selected)
        _refuse_summary(_changed(summary, fields, value), selected)
    for fields, value in ((("ranks",), [0, 2]), (("peak_allocated", "0"), "1.4"),
                          (("median_peak_allocated",), True), (("peak_allocated", "0"), "-1")):
        _refuse_summary(_changed(summary, ("payload", "findings", 0, "memory", *fields), value), selected)
    for bucket, state in (("warming_up_or_pending", "pending"), ("degraded_required_checks", "unavailable")):
        clean, _ = _memory(tmp_path, 1, 1)
        clean["coverage"][bucket].append({"check": "memory_imbalance", "source": "kind_checks"})
        selection = selected._replace(revision=_seal(clean)["snapshot"]["snapshot_sha256"])
        result = offline.read_summary(_export(clean, selection), selected=selection)
        assert result["offline"]["memory_imbalance"]["state"] == state


def test_untrusted_origin_fields_and_private_diagnostics_never_reach_the_reader(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch)
    raw = _with_origins(source, selected, origin)
    for origins in ((origin, origin), (origin._replace(observed_ns=(2,)),),
                    (origin._replace(source="unknown"),), (origin._replace(version="private"),),
                    (origin._replace(observed_ns=(1, True)),), (origin._replace(latest_training_ns=-1),)):
        with pytest.raises(ValueError):
            _with_origins(source, selected, *origins)
        with pytest.raises(ValueError):
            offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=origins)
    summary = json.loads(raw)
    for fields, value in ((("version",), "private"), (("observed_ns",), ["1"]),
                          (("observed_ns", 1), "02"), (("latest_training_ns",), 5),
                          (("identity", "ranks", 1, "launch"), "private"), (("file",), "private")):
        _refuse_summary(_changed(summary, ("coverage", "origins", "flight_recorder", *fields), value), selected)
    for fields, value in ((("assessment",), "<private>"), (("corroborated_by",), False),
                          (("ranks", 1, "attempt"), "01"), (("ranks", 0, "stopped"), "yes")):
        _refuse_summary(_changed(summary, ("payload", "findings", 0, "watchdog", *fields), value), selected)
    # A fast clock or an overlapping source group does not repair an old dump.
    first, second = origin.occurrence.ranks
    mixed = origin._replace(occurrence=origin.occurrence._replace(ranks=(first, second._replace(launch="earlier"))))
    result = offline.read_summary(_with_origins(source, selected, mixed), selected=selected, training=origin.occurrence, origins=(mixed,))
    assert result["offline"]["collective_hang"]["state"] == "incompatible"
    assert not result["corroboration"]


def test_adding_a_scalar_changes_the_report_without_moving_the_peak_comparison(tmp_path):
    from tensorquill import evidence_report_runs
    from test_offline import AT

    source, selected = _memory(tmp_path, 1, 10)
    before = offline.read_summary(_export(source, selected), selected=selected)
    scalar = {"schema_version": 2, "record": "scalars", "rank": 1, "run_id": "trial", "attempt": 16,
              "ts": 15.0, "step": 999, "seq": 1, "scalars": {"eval/loss": 0.8}}
    with (tmp_path / "trial.rank1.jsonl").open("a") as rows:
        print(json.dumps(scalar), file=rows)
    updated, _ = evidence_report_runs._folder_report(
        tmp_path, *evidence_report_runs._choose(tmp_path, "trial"), generated_at_utc=AT)
    same_history = selected._replace(revision=updated["snapshot"]["snapshot_sha256"])
    after = offline.read_summary(_export(updated, same_history), selected=same_history)
    assert after["payload"]["findings"] == before["payload"]["findings"]
    assert after["offline"]["memory_imbalance"]["current_findings"] == [1]
    assert after["identity"]["ranks"] == before["identity"]["ranks"]


def test_a_suspicion_needs_positive_source_confirmation_and_all_watched_peers(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch, newest=1)
    assert source["incidents"][0]["record"]["assessment"] == "suspected_hang"
    recent = origin._replace(observed_ns=(2_000_000_000, 2_000_000_000))
    result = offline.read_summary(_with_origins(source, selected, recent), selected=selected, training=origin.occurrence, origins=(recent,))
    assert not result["corroboration"]
    assert result["offline"]["collective_hang"]["current_findings"] == [2]
    source, selected, origin = _flight(tmp_path, monkeypatch)
    raw = _with_origins(source, selected, origin)
    for field, value in (("corroborated_by", None), ("assessment", "suspected_hang")):
        changed = _changed(json.loads(raw), ("payload", "findings", 0, "watchdog", field), value)
        result = offline.read_summary(json.dumps(changed).encode(), selected=selected, training=origin.occurrence, origins=(origin,))
        assert not result["corroboration"]
    record = source["incidents"][0]["record"]
    record["missing_ranks_omitted"] = 1
    selected = selected._replace(revision=_seal(source)["snapshot"]["snapshot_sha256"])
    origin = origin._replace(occurrence=origin.occurrence._replace(revision=selected.revision))
    result = offline.read_summary(_with_origins(source, selected, origin), selected=selected, training=origin.occurrence, origins=(origin,))
    assert not result["corroboration"]
    assert result["payload"]["findings"][0]["watchdog"]["missing_ranks_omitted"] == 1


def test_reported_problems_require_the_recorders_own_typed_result(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch)
    original = source["incidents"][1]["record"]
    for missing in ("type", "problems", "expected_ranks", "missing_ranks", "collective_seq_id"):
        changed = {k: v for k, v in original.items() if k != missing}
        _refuse_source(_changed(source, ("incidents", 1, "record"), changed), selected)
    _refuse_source(_changed(source, ("incidents", 1, "record", "collective"), {"private": 1}), selected)
    # Unknown operation names and opaque sequence labels are never displayed.
    original.update(collective="private", collective_seq_id="private")
    selected = selected._replace(revision=_seal(source)["snapshot"]["snapshot_sha256"])
    origin = origin._replace(occurrence=origin.occurrence._replace(revision=selected.revision))
    raw = _with_origins(source, selected, origin)
    assert b"private" not in raw
    result = offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=(origin,))
    details = result["payload"]["findings"][1]["collective"]
    assert details["collective"] is None and details["collective_seq_id"] is None
    assert result["offline"]["collective_hang"]["current_findings"] == [2]


def test_public_rank_report_uses_an_explicit_bounded_watchdog_and_preserves_failed_reads(tmp_path):
    from test_offline import _occurrence, _report

    _report(tmp_path, bad=False)
    path = tmp_path / "trial.rank0.jsonl"
    status = {"schema_version": 1, "run_id": "trial", "written_at_ms": 2500, "summary": "stalled",
              "ranks": [{"rank": 0, "attempt": 15, "state": "silent", "last_step": 7}], "world_size": 1}
    raw = offline.rank_report(path, watchdog=json.dumps(status).encode(), flight_recorder=tmp_path / "missing")
    report = json.loads(raw)
    selected = _occurrence(report)
    data = offline.export_summary(raw, occurrence=selected)
    answer = offline.read_summary(data, selected=selected)
    assert [e["kind"] for e in answer["payload"]["findings"]] == ["job_stalled"]
    assert answer["offline"]["collective_hang"]["state"] == "unavailable"
    assert not answer["corroboration"]
    for invalid in (b"{}", b'{"ranks":[],"schema_version":1,"ranks":[]}', b" " * (8 * 1024 * 1024 + 1),
                    b'{"schema_version":1,"ranks":"private"}'):
        with pytest.raises(ValueError, match="^invalid_watchdog$"):
            offline.rank_report(path, watchdog=invalid)
    with pytest.raises(ValueError, match="^invalid_report$"):
        offline.rank_report(tmp_path / "private.jsonl", watchdog=json.dumps(status).encode())


@pytest.mark.parametrize("fields", [
    {"run_id": "other"}, {"run_id": None}, {"written_at_ms": None}, {"written_at_ms": 1999},
    {"written_at_ms": 4001}, {"server_running": False}, {"abandoned": True},
])
def test_the_report_watch_must_belong_to_the_same_run_and_observation(tmp_path, monkeypatch, fields):
    source, selected, origin = _flight(tmp_path, monkeypatch, status_fields=fields)
    raw = _with_origins(source, selected, origin)
    result = offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=(origin,))
    assert [event["kind"] for event in result["payload"]["findings"]] == ["job_stalled", "collective_hang"]
    assert not result["corroboration"]


def test_a_link_needs_the_reported_watch_and_the_actual_training_cut(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch)
    raw = _with_origins(source, selected, origin)
    summary = json.loads(raw)
    _refuse_summary(_changed(summary, ("coverage", "blocks", "watchdog"), "not_from_records"), selected)
    incorrect = origin._replace(latest_training_ns=1_999_999_999)
    data = _with_origins(source, selected, incorrect)
    result = offline.read_summary(data, selected=selected, training=origin.occurrence, origins=(incorrect,))
    assert not result["corroboration"]
    snapshot = _changed(source, ("incidents", 0, "record", "written_at_ms"), 2400)
    other = selected._replace(revision=_seal(snapshot)["snapshot"]["snapshot_sha256"])
    new = origin._replace(occurrence=origin.occurrence._replace(revision=other.revision))
    result = offline.read_summary(_with_origins(snapshot, other, new), selected=other, training=new.occurrence,
                                 origins=(new,))
    assert not result["corroboration"]


@pytest.mark.parametrize("kind,reader", [("traincheck_violation", "traincheck"),
                                          ("collective_hang", "flight_recorder"),
                                          ("collective_desync", "flight_recorder")])
def test_an_unavailable_kind_cannot_become_an_unrequested_file(tmp_path, kind, reader):
    from test_offline import _occurrence, _report

    source = _report(tmp_path, bad=False, **{reader: tmp_path / "missing"})
    for check in source["coverage"]["degraded_required_checks"]:
        if check["check"] == reader:
            check.update(check=kind, source="kind_checks")
    for legacy in (False, True):
        if legacy:
            source["coverage"].pop("offline_checks")
        selected = _occurrence(_seal(source))
        result = offline.read_summary(_export(source, selected), selected=selected)
        assert result["coverage"]["external"][reader] == "read_error"
        assert result["offline"][kind] == {"state": "unavailable", "reason": "read_error", "current_findings": []}


@pytest.mark.parametrize("peaks", [(1, 10, None), (2, 2, None), (None, None, None)])
def test_the_same_peak_population_has_the_same_reach_even_without_a_finding(tmp_path, peaks):
    source, selected = _memory(tmp_path, *peaks, world=3)
    answer = offline.read_summary(_export(source, selected), selected=selected)
    check = answer["offline"]["memory_imbalance"]
    assert check["state"] == ("partial" if peaks[0] else "not_configured")
    inputs = answer["coverage"]["memory_inputs"]
    for rank, peak in enumerate(peaks):
        assert inputs[rank] == {
            "rank": rank, "state": "checked" if peak else "not_configured",
            "reason": None if peak else "not_configured",
            "peak_allocated": str(peak << 30) if peak else None,
            "step": str(7 + rank) if peak else None, "attempt": str(15 + rank) if peak else None,
        }
    assert not check["current_findings"]


def test_an_unavailable_peer_keeps_the_source_reason_beside_usable_peaks(tmp_path):
    from test_offline import _stored_memory

    source, selected = _stored_memory(tmp_path, 3, [0, 1], [2])
    raw = _export(source, selected)
    result = offline.read_summary(raw, selected=selected)
    assert result["coverage"]["memory_inputs"][2] == {
        "rank": 2, "state": "unavailable", "reason": "cuda", "step": None, "attempt": None, "peak_allocated": None}
    assert result["offline"]["memory_imbalance"]["state"] == "partial"
    assert b"no CUDA" not in raw


@pytest.mark.parametrize("positive", [False, True])
def test_each_peer_must_refresh_its_peak_after_a_restart_even_at_the_same_step(tmp_path, positive):
    peaks = (1, 10) if positive else (2, 2)
    for index, repeated in enumerate(((), (0,), (1,), (0, 1))):
        folder = tmp_path / str(index)
        folder.mkdir()
        rows = []
        for rank, peak in enumerate(peaks):
            sample = {"system": {"cuda": {"allocated": 1 << 30, "peak_allocated": peak << 30, "total": 20 << 30}}}
            rows.extend([{**_row("trial", rank, 7, 15 + rank), **sample},
                         {**_row("trial", rank, 8, 3 + rank), **(sample if rank in repeated else {})}])
        source, selected = _comparison_report(folder, rows, world=2)
        summary = offline.read_summary(_export(source, selected), selected=selected)
        check = summary["offline"]["memory_imbalance"]
        assert check["state"] == ("checked" if len(repeated) == 2 else "historical")
        assert check["current_findings"] == ([1] if positive and len(repeated) == 2 else [])
        assert bool(summary["payload"]["findings"]) == positive
        assert [row["attempt"] for row in summary["coverage"]["memory_inputs"]] == [
            str(3 + n if n in repeated else 15 + n) for n in (0, 1)]
        a, b = selected.ranks
        crossed = selected._replace(ranks=(a, b._replace(launch="elsewhere")))
        conflict = offline.read_summary(_export(source, crossed), selected=crossed)
        assert conflict["offline"]["memory_imbalance"]["state"] == "incompatible"
        assert not conflict["offline"]["memory_imbalance"]["current_findings"]


def test_a_memory_finding_agrees_with_each_python_peak_including_the_maximum_measured_step(tmp_path):
    source, selected = _memory(tmp_path, 1, 10)
    summary = json.loads(_export(source, selected))
    event = ("payload", "findings", 0)
    rank = ("coverage", "memory_inputs", 1)
    for fields, value in (((*event, "step"), "7"), ((*event, "memory", "ranks"), [0]),
                          ((*event, "memory", "median_peak_allocated"), 1.0),
                          ((*event, "memory", "peak_allocated", "1"), "1"),
                          ((*rank, "rank"), 0), ((*rank, "state"), "unavailable"),
                          ((*rank, "step"), "7"), ((*rank, "attempt"), "0"), ((*rank, "reason"), "private"),
                          ((*rank, "peak_allocated"), "1234"), (("coverage", "memory_inputs"), [])):
        _refuse_summary(_changed(summary, fields, value), selected)
    first, second = selected.ranks
    mixed = selected._replace(ranks=(first, second._replace(launch="foreign")))
    partial = offline.read_summary(_export(source, mixed), selected=mixed)
    assert partial["offline"]["memory_imbalance"]["state"] == "incompatible"
    for key in ("attempt", "step", "peak_allocated"):
        altered = _changed(summary, (*rank, key), None)
        _refuse_summary(altered, selected)
    del summary["coverage"]["memory_inputs"]
    old = offline.read_summary(json.dumps(summary).encode(), selected=selected)
    assert old["offline"]["memory_imbalance"]["state"] == "unknown"
    assert not old["offline"]["memory_imbalance"]["current_findings"]


def test_an_old_training_timestamp_does_not_stand_in_for_an_undated_last_record(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch, undated=True)
    raw = _with_origins(source, selected, origin)
    decision = offline.read_summary(raw, selected=selected, origins=(origin,), training=origin.occurrence)
    assert not decision["corroboration"]


def test_an_independent_training_selection_cannot_disagree_with_a_reported_memory_peer(tmp_path):
    source, selected = _memory(tmp_path, 1, 10)
    data = _export(source, selected)
    a, b = selected.ranks
    for other in (selected._replace(ranks=(a, b._replace(training_history="late"))),
                  selected._replace(ranks=(a,)), selected._replace(revision="f" * 64)):
        result = offline.read_summary(data, selected=selected, training=other)
        assert not result["offline"]["memory_imbalance"]["current_findings"]


def test_a_partial_input_group_is_visible_even_when_only_one_rank_has_a_peak(tmp_path):
    source, selected = _memory(tmp_path, 1, None, None, world=3)
    answer = offline.read_summary(_export(source, selected), selected=selected)
    assert answer["offline"]["memory_imbalance"]["state"] == "partial"
    assert [row["state"] for row in answer["coverage"]["memory_inputs"]] == [
        "checked", "not_configured", "not_configured"]


def test_a_reported_watch_gap_or_conflicting_dump_cut_cannot_support_a_link(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch)
    raw = _with_origins(source, selected, origin)
    gap = json.loads(raw)
    gap["coverage"]["degraded"].append("job_stalled")
    result = offline.read_summary(json.dumps(gap).encode(), selected=selected, training=origin.occurrence,
                                  origins=(origin,))
    assert not result["corroboration"]
    late = origin._replace(latest_training_ns=1_000_000_000, observed_ns=(1_000_000_000, 4_000_000_000))
    result = offline.read_summary(_with_origins(source, selected, late), selected=selected,
                                  training=origin.occurrence, origins=(late,))
    assert not result["offline"]["collective_hang"]["current_findings"]


@pytest.mark.parametrize("refreshed", [(), (0,), (1,), (0, 1)])
def test_new_judgments_store_the_peak_at_its_actual_attempt(tmp_path, monkeypatch, refreshed):
    from tensorquill import evidence_report_store, judge
    from test_offline import AT
    from test_whole_norms_judge import OBJECT, REPORTS, Store

    rows = []
    for i, peak in enumerate((1, 10)):
        sample = {"system": {"cuda": {"allocated": 1 << 30, "peak_allocated": peak << 30, "total": 20 << 30}}}
        rows.extend([{**_row("r", i, 5, 15), **sample},
                     {**_row("r", i, 6, 2), **(sample if i in refreshed else {})}])
    monkeypatch.setattr(judge, "_read_footer", lambda p: None)
    store = Store(tmp_path, monkeypatch, rows)
    store.write(OBJECT, {"schema_version": 1, "ranks": [], "world_size": 2})
    for i in (0, 1):
        (store.run / f"rank={i}/attempts.json").write_text(json.dumps({"attempts": [{"attempt": 15}, {"attempt": 2}]}))
    store.restart()
    for i in (0, 1):
        memory = store.read(REPORTS[i])["memory"]
        assert (memory["attempt"], memory["step"]) == ((2, 6) if i in refreshed else (15, 5))
    source, _ = evidence_report_store._store_document(store.run, generated_at_utc=AT)
    selected = offline.Occurrence("r", source["snapshot"]["snapshot_sha256"], tuple(
        offline.RankWindow(i, "launch", 2, 6, 6, f"parts-{i}") for i in (0, 1)))
    result = offline.read_summary(_export(source, selected), selected=selected)
    check = result["offline"]["memory_imbalance"]
    assert check["state"] == ("checked" if len(refreshed) == 2 else "historical")
    assert check["current_findings"] == ([1] if len(refreshed) == 2 else [])


def test_undated_stored_peaks_must_still_agree_with_the_python_result(tmp_path):
    from tensorquill import evidence_report_store
    from test_kind_checks import change_report
    from test_offline import AT, _stored_memory

    _, selected = _stored_memory(tmp_path, 2, [0, 1])
    run = tmp_path / "store" / "runs" / selected.run_id
    for n in (0, 1):
        change_report(run, n, lambda record: record["memory"].pop("attempt", None))
        source, _ = evidence_report_store._store_document(run, generated_at_utc=AT)
        selected = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
        raw = _export(source, selected)
        result = offline.read_summary(raw, selected=selected)
        assert result["offline"]["memory_imbalance"]["state"] == "unknown"
        assert result["payload"]["findings"][0]["memory"]["ranks"] == [1]
        for key, value in (("ranks", [0]), ("median_peak_allocated", 123),
                           ("peak_allocated", {"0": "1073741824", "1": "12884901888"})):
            _refuse_summary(_changed(json.loads(raw), ("payload", "findings", 0, "memory", key), value), selected)
        _refuse_summary(_changed(json.loads(raw), ("payload", "findings", 0, "step"), "0"), selected)
        _refuse_summary(_changed(json.loads(raw), ("coverage", "memory_inputs", 0, "step"), "2"), selected)


def test_memory_unavailability_keeps_each_rank_cause_without_private_diagnostics(tmp_path):
    from tensorquill import evidence_report_store
    from test_kind_checks import change_report
    from test_offline import AT, _stored_memory

    folder = tmp_path / "rows"
    folder.mkdir()
    rows = [dict(_row("trial", rank, 4, 15 + rank), system={"cuda": (
        {"allocated": 1, "peak_allocated": 1 << 30, "total": 20 << 30} if rank < 2 else
        {"unavailable": "private CPU-only message"})}) for rank in range(3)]
    source, selected = _comparison_report(folder, rows, world=3)
    raw = _export(source, selected)
    answer = offline.read_summary(raw, selected=selected)
    assert answer["coverage"]["memory_inputs"][2]["reason"] == "cuda_memory"
    assert "cuda_memory" in answer["coverage"]["degraded"]
    assert b"private" not in raw
    _, selected = _stored_memory(tmp_path, 5, [0, 1], [2, 3, 4])
    run = tmp_path / "store" / "runs" / selected.run_id
    for rank, code in ((3, "cuda_memory"), (4, "private diagnostic")):
        def modify(record):
            record["not_checked"].clear()
            record["kind_checks"]["memory_pressure"]["check"] = code
        change_report(run, rank, modify)
    source, _ = evidence_report_store._store_document(run, generated_at_utc=AT)
    selected = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
    raw = _export(source, selected)
    result = offline.read_summary(raw, selected=selected)
    assert [r["reason"] for r in result["coverage"]["memory_inputs"]] == [
        None, None, "cuda", "cuda_memory", "unavailable"]
    assert b"private" not in raw and not result["offline"]["memory_imbalance"]["current_findings"]


@pytest.mark.parametrize("reader", ["traincheck", "flight_recorder"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_file_time_is_checked_against_the_training_clock_even_without_a_usable_watch(
        tmp_path, monkeypatch, reader, offset):
    if reader == "traincheck":
        source, selected = _file_input(tmp_path, {"distinct_invariants_violated": 1, "first_violation_step": 4,
            "violations": [{"display_name": "private", "first_step": 4, "last_step": 4, "occurrences": 1}]})
        origin = _origin(reader, selected)
        kind = "traincheck_violation"
    else:
        source, selected, origin = _flight(tmp_path, monkeypatch, status_fields={"server_running": False})
        kind = "collective_hang"
    clock = 2_000_000_000 + offset
    origin = origin._replace(latest_training_ns=clock, observed_ns=(clock, *origin.observed_ns[1:]))
    raw = _with_origins(source, selected, origin)
    result = offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=(origin,))
    assert result["coverage"]["latest_training_ns"] == "2000000000"
    assert bool(result["offline"][kind]["current_findings"]) == (offset >= 0)
    assert not result["corroboration"]
    old = json.loads(raw)
    del old["coverage"]["latest_training_ns"]
    earlier = offline.read_summary(json.dumps(old).encode(), selected=selected, training=origin.occurrence,
                                   origins=(origin,))
    assert not earlier["offline"][kind]["current_findings"]


@pytest.mark.parametrize("change", ["matching", "active", "missing", "attempt", "step", "empty_attempt", "state"])
def test_listed_watcher_must_match_the_named_event_from_actual_ranks(tmp_path, monkeypatch, change):
    from tensorquill import evidence
    from test_watchdog import _rank, _status

    ranks = [dict(_rank(i, "silent", 7, 900.0, beat=2.0, severity="critical"), attempt=15 + i)
             for i in (0, 1)]
    status = _status("stalled", ranks, world_size=2)
    status.update(run_id="trial", written_at_ms=2500)
    status["incidents"] = evidence.detect_watchdog_incidents(status)
    if change == "active":
        status["summary"] = "active"
        for row in ranks:
            row["state"] = "active"
    elif change == "missing":
        ranks.pop()
    elif change == "attempt":
        ranks[1]["attempt"] -= 1
    elif change == "step":
        ranks[1]["last_step"] -= 1
    elif change == "empty_attempt":
        ranks[1]["attempt_without_steps"] = True
    elif change == "state":
        ranks[1]["state"] = "lost"
    ranks.reverse()
    source, selected, origin = _flight(tmp_path, monkeypatch, status_fields=status)
    raw = _with_origins(source, selected, origin)
    result = offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=(origin,))
    assert result["offline"]["collective_hang"]["current_findings"]
    assert any(hit["kind"] == "job_stalled" for hit in result["payload"]["findings"])
    assert bool(result["corroboration"]) == (change == "matching")


@pytest.mark.parametrize("omitted", ["version", "pg_config", "entries", "object"])
def test_an_unreadable_trusted_dump_does_not_hide_independent_training_or_watch(tmp_path, omitted):
    import pickle

    from test_offline import _occurrence, _report

    _report(tmp_path, bad=False)
    status = {"schema_version": 1, "run_id": "trial", "written_at_ms": 2500, "summary": "stalled",
              "ranks": [{"rank": 0, "attempt": 15, "state": "silent", "last_step": 7}], "world_size": 1}
    dumps = tmp_path / "private"
    dumps.mkdir()
    document = {"version": "2.8", "pg_config": {}, "entries": [{"private": 1}]}
    if omitted == "object":
        document = []
    else:
        del document[omitted]
    (dumps / "nccl_trace_rank_0").write_bytes(pickle.dumps(document))
    raw = offline.rank_report(tmp_path / "trial.rank0.jsonl", watchdog=json.dumps(status).encode(),
                              flight_recorder=dumps)
    selected = _occurrence(json.loads(raw))
    data = offline.export_summary(raw, occurrence=selected)
    answer = offline.read_summary(data, selected=selected)
    assert answer["coverage"]["external"]["flight_recorder"] == "read_error"
    assert answer["offline"]["collective_hang"]["state"] == "unavailable"
    assert answer["coverage"]["latest_training_ns"] == "2000000000"
    assert [hit["kind"] for hit in answer["payload"]["findings"]] == ["job_stalled"]
    assert not answer["corroboration"] and b"private" not in data


def test_legacy_training_without_an_explicit_attempt_preserves_only_the_scoped_peaks(tmp_path):
    from tensorquill import evidence_report_runs
    from test_offline import AT
    from test_selected_run_report import _manifest_of

    _manifest_of(tmp_path, "trial", world=2)
    for rank, peak in enumerate((1, 10)):
        row = _row("trial", rank, 7)
        del row["attempt"]
        row["system"] = {"cuda": {"allocated": 1 << 30, "total": 20 << 30, "peak_allocated": peak << 30}}
        (tmp_path / f"trial.rank{rank}.jsonl").write_text(json.dumps(row) + "\n")
    source, _ = evidence_report_runs._folder_report(
        tmp_path, *evidence_report_runs._choose(tmp_path, "trial"), generated_at_utc=AT)
    selected = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"], tuple(
        offline.RankWindow(n, "run", 0, 7, 7, f"parts-{n}") for n in (0, 1)))
    result = offline.read_summary(_export(source, selected), selected=selected)
    assert result["offline"]["memory_imbalance"]["state"] == "unknown"
    assert not result["offline"]["memory_imbalance"]["current_findings"]
    assert result["payload"]["findings"][0]["memory"]["ranks"] == [1]
    assert [r["attempt"] for r in result["coverage"]["memory_inputs"]] == [None, None]


def test_an_old_watcher_clock_alone_cannot_authorize_a_file(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch)
    summary = json.loads(_with_origins(source, selected, origin))
    coverage = summary["coverage"]
    coverage["watchdog_origin"]["latest_training_ns"] = coverage.pop("latest_training_ns")
    answer = offline.read_summary(json.dumps(summary).encode(), selected=selected, origins=(origin,),
                                  training=origin.occurrence)
    assert not answer["offline"]["collective_hang"]["current_findings"]
    assert not answer["corroboration"]
    assert [hit["kind"] for hit in answer["payload"]["findings"]] == ["job_stalled", "collective_hang"]


@pytest.mark.parametrize("own,listed", [
    ("critical", None), ("warning", None), (None, "warning"), ("critical", "warning"),
    ("warning", "critical"), (None, None), ("critical", "private"),
])
def test_a_reconnecting_peer_is_matched_by_actual_stopped_membership(tmp_path, monkeypatch, own, listed):
    from tensorquill import evidence, evidence_liveness
    from test_watchdog import _rank, _status

    ranks = [dict(_rank(0, "silent", 7, severity="critical"), attempt=15),
             dict(_rank(1, "reconnecting", 7, severity=own), attempt=16)]
    status = _status("stalled", ranks, world_size=2)
    status.update(run_id="trial", written_at_ms=2500)
    status["incidents"] = evidence.detect_watchdog_incidents(status)
    peer = status["incidents"][0]["ranks"][1]
    if listed is None:
        peer.pop("severity")
    else:
        peer["severity"] = listed
    actual = evidence_liveness.rank_is_stopped(ranks[1])
    described = evidence_liveness.rank_is_stopped(peer)
    for participants in ((0, 1), (0,)):
        for reverse in (False, True):
            folder = tmp_path / str(len(participants)) / str(reverse)
            folder.mkdir(parents=True)
            status["ranks"] = ranks[::-1] if reverse else ranks
            source, selected, origin = _flight(folder, monkeypatch, status_fields=status, participants=participants)
            raw = _with_origins(source, selected, origin)
            answer = offline.read_summary(raw, selected=selected, training=origin.occurrence, origins=(origin,))
            watch, hang = answer["payload"]["findings"]
            assert {row["rank"]: row["stopped"] for row in watch["watchdog"]["ranks"]} == {0: True, 1: described}
            assert answer["offline"]["collective_hang"]["current_findings"] == [hang["index"]]
            assert bool(answer["corroboration"]) == (actual == described and (not actual or 1 in participants))
            assert b"private" not in raw


def test_a_link_cannot_reassign_a_supported_event_to_a_different_group_or_step(tmp_path, monkeypatch):
    source, selected, origin = _flight(tmp_path, monkeypatch, participants=(0,))
    summary = json.loads(_with_origins(source, selected, origin))

    def read(data):
        result = offline.read_summary(json.dumps(data).encode(), selected=selected, training=origin.occurrence,
                                      origins=(origin,))
        assert result["offline"]["collective_hang"]["current_findings"] == [2]
        assert not result["corroboration"]

    read(summary)
    changed = _changed(summary, ("payload", "findings", 0, "watchdog", "ranks", 1, "stopped"), False)
    read(changed)
    changed["coverage"]["watchdog_origin"] = {"written_at_ms": "2500"}
    read(changed)
    source, selected, origin = _flight(tmp_path, monkeypatch)
    summary = json.loads(_with_origins(source, selected, origin))
    for path, value in ((("payload", "findings", 0, "kind"), "rank_silent"),
                        (("payload", "findings", 0, "step"), "8"),
                        (("payload", "findings", 0, "watchdog", "ranks", 1, "stopped"), False),
                        (("coverage", "watchdog_origin", "ranks", 1, "stopped"), False),
                        (("coverage", "watchdog_origin"), {"written_at_ms": "2500"})):
        read(_changed(summary, path, value))
    for path, value in ((("kind",), "private"), (("step",), 8), (("ranks",), []),
                        (("ranks", 0, "rank"), 1), (("ranks", 0, "stopped"), 1)):
        _refuse_summary(_changed(summary, ("coverage", "watchdog_origin", *path), value), selected)


@pytest.mark.parametrize("change", ["none", "unknown", "unread", "role", "progress"])
def test_an_unreadable_watcher_or_a_reassigned_peer_cannot_support_the_affected_rank(
        tmp_path, monkeypatch, change):
    from tensorquill import evidence
    from test_watchdog import _rank, _status

    ranks = [dict(_rank(0, "silent", 7, severity="critical"), attempt=15),
             dict(_rank(1, "private" if change == "unknown" else "reconnecting", 7), attempt=16)]
    status = _status("degraded", ranks, world_size=2)
    status.update(run_id="trial", written_at_ms=2500)
    status["incidents"] = evidence.detect_watchdog_incidents(status)
    hit, = status["incidents"]
    if change == "unread":
        status["incidents"].append({})
    elif change == "role":
        hit["ranks"].append(hit["other_ranks"].pop())
    elif change == "progress":
        hit["other_ranks"][0]["attempt_without_steps"] = True
    source, selected, origin = _flight(tmp_path, monkeypatch, status_fields=status, participants=(0,))
    data = _with_origins(source, selected, origin)
    answer = offline.read_summary(data, selected=selected, training=origin.occurrence, origins=(origin,))
    assert b"private" not in data
    assert any(item["kind"] == "rank_silent" for item in answer["payload"]["findings"])
    assert answer["offline"]["collective_hang"]["current_findings"]
    assert bool(answer["corroboration"]) == (change == "none")


def _watch_with_unread_roles(summary, count):
    from tensorquill import evidence
    from test_watchdog import _rank, _status

    ranks = [dict(_rank(0, "silent", 7, severity="critical"), attempt=15),
             dict(_rank(1, "reconnecting", 7), attempt=16)]
    status = _status("degraded", ranks, world_size=2)
    status.update(run_id="trial", written_at_ms=2500)
    status["incidents"] = evidence.detect_watchdog_incidents(status)
    status["incidents"][0]["other_ranks"][0]["severity"] = "warning"
    status["incidents"] *= count
    status["summary"] = summary
    return status


@pytest.mark.parametrize("summary", ["degraded", "active"])
def test_a_stopped_rank_in_the_unaffected_group_leaves_a_gap_and_only_the_named_observation(
        tmp_path, monkeypatch, summary):
    status = _watch_with_unread_roles(summary, 1)
    source, selected, origin = _flight(tmp_path, monkeypatch, status_fields=status)
    data = _with_origins(source, selected, origin)
    answer = offline.read_summary(data, selected=selected, training=origin.occurrence, origins=(origin,))
    assert answer["coverage"]["unread_incidents"] and "incidents_not_read" in answer["coverage"]["degraded"]
    assert answer["offline"]["collective_hang"]["current_findings"]
    assert not answer["corroboration"]
    observed = [item["watchdog"] for item in answer["payload"]["findings"] if "watchdog" in item]
    assert bool(observed) == (summary == "degraded")
    if observed:
        rows = observed[0]["ranks"]
        assert [row["rank"] for row in rows if row["stopped"]] == [0]
        # A hand-altered sealed record still has to satisfy the importer.
        damaged = _changed(source, ("incidents", 0, "record", "other_ranks", 0, "severity"), "warning")
        _refuse_source(damaged, selected)


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("recorder", ["none", "clean", "hang"])
def test_unread_roles_participate_in_the_original_run_state_and_offline_coverage(
        tmp_path, monkeypatch, count, recorder):
    from test_offline import _occurrence, _report

    status = _watch_with_unread_roles("active", count)
    if recorder == "none":
        _report(tmp_path, bad=False)
        raw = offline.rank_report(tmp_path / "trial.rank0.jsonl", watchdog=json.dumps(status).encode())
        source = json.loads(raw)
        selected = _occurrence(source)
        origins, training = (), selected
    else:
        source, selected, origin = _flight(tmp_path, monkeypatch, status_fields=status,
                                           problem="hang" if recorder == "hang" else None)
        origins, training = (origin,), origin.occurrence
    data = _with_origins(source, selected, *origins)
    answer = offline.read_summary(data, selected=selected, training=training, origins=origins)
    state = source["progress"]["run_state"]
    assert state["state"] == ("unhealthy" if recorder == "hang" else "degraded" if count else "healthy")
    checks = [r["checks"] for r in state["reasons"] if r["code"] == "not_checked"]
    assert checks == ([["incidents_not_read"]] if count else [])
    assert answer["coverage"]["degraded"] == (["incidents_not_read"] if count else [])
    assert answer["coverage"]["unread_incidents"] == ([1] if count else [])
    assert bool(answer["offline"]["collective_hang"]["current_findings"]) == (recorder == "hang")
    assert not answer["corroboration"]
    if count > 1:
        gap, = source["coverage"]["degraded_required_checks"]
        assert gap["detail"].startswith(f"{count} ")
        assert gap["detail"].encode() not in data


@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("also_unread", [False, True])
def test_an_unknown_watch_keeps_each_failed_source_and_its_stronger_state(tmp_path, stale, also_unread):
    import time

    from test_offline import _occurrence, _report

    _report(tmp_path, bad=False)
    status = _watch_with_unread_roles("active", 2)
    if also_unread:
        status["incidents"].append({"private": "missing kind"})
    if stale:
        status.update(server_running=True, refresh_seconds=1.0, written_at_ms=int((time.time() - 60) * 1000))
    else:
        status["ranks"][1]["state"] = "private"
    raw = offline.rank_report(tmp_path / "trial.rank0.jsonl", watchdog=json.dumps(status).encode(),
                              flight_recorder=tmp_path / "private", traincheck=tmp_path / "absent")
    source = json.loads(raw)
    state = source["progress"]["run_state"]
    reasons = {r["code"]: r for r in state["reasons"]}
    assert state["state"] == "unknown" and ("status_old" if stale else "rank_state_unknown") in reasons
    assert set(reasons["not_checked"]["checks"]) == {"incidents_not_read", "traincheck", "flight_recorder"}
    selected = _occurrence(source)
    data = offline.export_summary(raw, occurrence=selected)
    answer = offline.read_summary(data, selected=selected)
    assert answer["coverage"]["unread_incidents"] == ([1, 2] if also_unread else [1])
    assert answer["coverage"]["external"] == {"flight_recorder": "read_error", "traincheck": "read_error"}
    assert all(row["reason"].encode() not in data for row in source["coverage"]["degraded_required_checks"])
    assert b"private" not in data and not answer["corroboration"]
