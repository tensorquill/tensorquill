"""Explicit offline summaries checked against independent rank histories."""

import hashlib
import json

import pytest

from tensorquill import evidence_report, offline

AT = "2026-12-26T10:30:00Z"


def _report(tmp_path, *, bad=True, **options):
    path = tmp_path / "trial.rank0.jsonl"
    row = {"schema_version": 1, "run_id": "trial", "rank": 0, "step": 7, "attempt": 15, "ts": 2.0,
           "grad_norm": 1.0, "step_skipped": False,
           "training_loss": {"name": "objective", "value": "nan" if bad else 2.0, "contributions": 1}}
    path.write_text(json.dumps(row) + "\n")
    return evidence_report._rank_file_report(path, generated_at_utc=AT, **options)[0]


def _occurrence(report):
    return offline.Occurrence("trial", report["snapshot"]["snapshot_sha256"],
                              (offline.RankWindow(0, "launch-A", 15, 7, 7, "parts-1"),))


def _export(report, occurrence=None):
    return offline.export_summary(json.dumps(report).encode(), occurrence=occurrence or _occurrence(report))


def test_one_rank_finding_retains_the_observed_step_and_source_without_becoming_a_live_judgment(tmp_path):
    report = _report(tmp_path)
    data = _export(report)
    doc = offline.read_summary(data, selected=_occurrence(report))
    assert doc["match"] == "exact" and doc["provenance"] == "user_supplied"
    assert doc["schema_version"] == doc["source_version"] == 1
    assert (doc["source_kind"], doc["generated_at_utc"]) == ("rank_file", AT)
    assert doc["identity"]["revision"] == report["snapshot"]["snapshot_sha256"]
    assert doc["identity"]["ranks"] == [{
        "rank": 0, "launch": hashlib.sha256(b"launch-A").hexdigest(), "attempt": "15",
        "first_step": "7", "last_step": "7", "training_history": hashlib.sha256(b"parts-1").hexdigest()}]
    assert doc["payload"]["findings"] == [
        {"index": 1, "kind": "non_finite", "rank": 0, "attempt": "15", "step": "7",
         "basis": "selected", "members": [0], "in_scope": [0], "training_rows": 1, "occurrences": None}]
    assert doc["scope"] == [0] and doc["omissions"]["findings"] == 0
    assert not any(key in data for key in (b"trial", b"launch-A", b"parts-1", b"objective", b"judgment", b"run_state"))


def test_an_explicit_failed_read_is_distinct_from_unrequested_external_input_and_no_findings(tmp_path):
    source = _report(tmp_path, bad=False, traincheck=tmp_path / "private-token")
    data = _export(source)
    result = offline.read_summary(data, selected=_occurrence(source))
    coverage = result["coverage"]
    assert result["payload"]["findings"] == []
    assert source["coverage"]["degraded_required_checks"][0]["check"] == "traincheck"
    assert coverage["degraded"] == ["traincheck"]
    assert coverage["blocks"]["memory"] == "not_recorded"
    assert coverage["blocks"]["gradient_trend"] == "not_in_judged_evidence"
    assert coverage["blocks"]["traincheck"] == coverage["blocks"]["flight_recorder"] == "not_from_records"
    assert coverage["external"] == {"traincheck": "read_error", "flight_recorder": "not_configured"}
    assert coverage["blocks"]["training_loss"] == "carried"
    assert coverage["world_size"] is None
    assert b"private-token" not in data and b"redacted" not in data
    assert coverage["pending"] == len(source["coverage"]["warming_up_or_pending"])
    assert coverage["optional"] == len(source["coverage"]["optional_not_configured"])


def _seal(doc):
    snapshot = doc["snapshot"]
    snapshot.pop("snapshot_id")
    snapshot.pop("snapshot_sha256")
    body = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(body).hexdigest()
    at = snapshot["generated_at_utc"].replace("-", "").replace(":", "")
    snapshot.update(snapshot_id=f"tqrep-{at}-{digest[:12]}", snapshot_sha256=digest)
    return doc


def test_deliberately_closed_parts_and_failed_record_reads_keep_distinct_unread_incidents(tmp_path):
    from tensorquill import evidence_report_store, evidence_provenance
    from test_stored_judgment_report import A2, make_case

    folder = make_case(tmp_path, "current")
    path = folder / "rank=0" / "incidents.json"
    source = json.loads(path.read_bytes())
    source["incidents"] = [None]
    path.write_text(json.dumps(source))
    status = folder / "watchdog.json"
    progress = json.loads(status.read_bytes())
    progress["incidents"] = [{"kind": ""}]
    status.write_text(json.dumps(progress))
    report, _ = evidence_report_store._store_document(folder, generated_at_utc=AT)
    degraded = report["coverage"]["degraded_required_checks"]
    assert len({d["reason"] for d in degraded if d["check"] == "incidents_not_read"}) == 2
    for state, failed in (("not_checked", []), ("read_error", [0])):
        if failed:
            report["provenance"] = evidence_provenance.provenance_summary(
                None, source_kind="store", parts_closed=True, unread={0: "read_error"})
            _seal(report)
        selected = offline.Occurrence("run-current", report["snapshot"]["snapshot_sha256"],
                                      (offline.RankWindow(0, "second", A2, 12000, 12480, "parts-2"),))
        data = _export(report, selected)
        result = offline.read_summary(data, selected=selected)
        assert result["payload"]["findings"] == []
        coverage = result["coverage"]
        assert coverage["records"] == state and coverage["records_unreadable"] == failed
        assert coverage["unread_incidents"] == [1, 2]
        assert coverage["blocks"]["memory"] == "not_in_stored_reports"
        assert all(d["reason"].encode() not in data for d in degraded)


def _folder(tmp_path):
    from test_selected_run_report import _manifest_of, _report as folder_report, _row, _write

    for rank in range(2):
        _write(tmp_path / f"trial.rank{rank}.jsonl", [_row("trial", rank, 7 + rank, 15 + rank, loss="nan")])
    _manifest_of(tmp_path, "trial", world=3)
    report = folder_report(tmp_path)
    selected = _occurrence(report)
    return report, selected._replace(ranks=selected.ranks + (offline.RankWindow(1, "B", 16, 8, 8, "r1-1"),))


def test_reexport_omits_out_of_scope_findings_and_never_restores_them_or_hides_missing_peers(tmp_path):
    report, selected = _folder(tmp_path)
    full = _export(report, selected)
    complete = offline.read_summary(full, selected=selected)
    assert [f["rank"] for f in complete["payload"]["findings"]] == [0, 1]
    smaller = offline.scope_summary(full, ranks=(1,))
    scoped = offline.read_summary(smaller, selected=selected)
    assert scoped["scope"] == [1] and scoped["omissions"]["findings"] == 1
    assert scoped["payload"]["findings"] == [complete["payload"]["findings"][1]]
    assert scoped["coverage"] == complete["coverage"]
    assert scoped["identity"] == complete["identity"]
    assert scoped["coverage"]["world_size"] == 3
    assert scoped["coverage"]["missing"] == [2]
    assert offline.scope_summary(smaller, ranks=(1,)) == smaller
    for ranks in ((0, 1), (2,), (), (1, 1), (True,), [1]):
        with pytest.raises(ValueError):
            offline.scope_summary(smaller, ranks=ranks)
    scoped["payload"]["findings"].clear()
    assert offline.read_summary(smaller, selected=selected)["payload"]["findings"]


def test_only_independent_history_establishes_age_even_for_a_late_part_at_the_same_step(tmp_path):
    from itertools import product

    report = _report(tmp_path)
    data = _export(report)
    current = _occurrence(report)
    for changes in product((False, True), repeat=5):
        launch, restart, late, interval, revised = changes
        window = offline.RankWindow(0, "later" if launch else "launch-A", 41 if restart else 15,
                                    5 if interval else 7, 7, "parts-2" if late else "parts-1")
        selected = current._replace(ranks=(window,), revision="2" * 64 if revised else current.revision)
        for prior in ((), (current,), (current, current)):
            if len(prior) > 1 or bool(prior) != any(changes):
                with pytest.raises(ValueError):
                    offline.read_summary(data, selected=selected, earlier=prior)
            else:
                result = offline.read_summary(data, selected=selected, earlier=prior)
                assert result["match"] == ("historical" if prior else "exact")
                assert result["provenance"] == "user_supplied"
    with pytest.raises(ValueError):
        offline.read_summary(data, selected=current._replace(run_id="other"), earlier=(current,))


def test_crossed_or_changing_sources_and_conflicting_owners_are_refused_before_projection(tmp_path):
    from copy import deepcopy
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    one, two = _report(tmp_path), _report(tmp_path, bad=False)
    a, b = _occurrence(one), _occurrence(two)
    start = Barrier(4)

    def publish(doc, selection):
        start.wait(timeout=10)
        try:
            return _export(doc, selection)
        except ValueError:
            return None

    with ThreadPoolExecutor(4) as pool:
        outcomes = list(pool.map(publish, (one, two, one, two), (a, b, b, a)))
    assert outcomes == [_export(one), _export(two), None, None]
    altered = deepcopy(one)
    altered["incidents"].clear()
    with pytest.raises(ValueError):
        _export(altered)
    for fields, value in (
        (("scope", "run_id"), "other"), (("scope", "rank"), 1), (("scope", "ranks_covered"), [0, 0]),
        (("scope", "ranks_in_source"), [1]), (("scope", "writers"), {"0": "another"}),
        (("scope", "file_name_disagreements"), [{}]), (("scope", "rank_states"), [{"rank": 0, "state": "rank_collision"}]),
        (("provenance", "identity", "run_id", "value"), "other"),
        (("progress", "judged_place", "attempt"), 1), (("progress", "stored_place", "step"), 8),
        (("attempts", 0, "first_step"), 5), (("attempts", 0, "attempt"), 3),
        (("incidents", 0, "rank"), 1), (("incidents", 0, "record", "rank"), 1),
        (("incidents", 0, "record", "run_id"), "other"), (("incidents", 0, "record", "attempt"), 21),
        (("incidents", 0, "record", "step"), 6), (("incidents", 0, "record", "kind"), "grad_spike"),
        (("snapshot", "concurrent_modification_detected"), True), (("snapshot", "changed_sources"), ["other"]),
        (("report_schema_version",), True), (("artifact_kind",), "unknown"), (("snapshot", "source_kind"), "unknown"),
    ):
        doc = deepcopy(one)
        node = doc
        for field in fields[:-1]:
            node = node[field]
        node[fields[-1]] = value
        with pytest.raises(ValueError):
            _export(_seal(doc))


def test_each_selection_needs_bounded_unambiguous_rank_and_history_identity(tmp_path):
    source = _report(tmp_path)
    selected = _occurrence(source)
    w, = selected.ranks
    data = _export(source)
    for row in (w._replace(rank=False), w._replace(rank=-1), w._replace(rank=1 << 31), w._replace(attempt=15.0),
                w._replace(attempt=-1), w._replace(attempt=1 << 63), w._replace(first_step=True),
                w._replace(last_step=6), w._replace(last_step=1 << 63), w._replace(launch=""),
                w._replace(training_history=""), w._replace(training_history="x" * 4097),
                w._replace(launch="é" * 2049), w._replace(launch="<redacted:credential>"),
                w._replace(training_history="\ud800"), list(w)):
        with pytest.raises(ValueError):
            _export(source, selected._replace(ranks=(row,)))
    for invalid in (selected._replace(run_id="redacted"), selected._replace(run_id="x" * 172),
                    selected._replace(run_id="other/run"), selected._replace(revision="invalid"),
                    selected._replace(ranks=()), selected._replace(ranks=[w]),
                    selected._replace(ranks=(w, w)), list(selected)):
        with pytest.raises(ValueError):
            offline.read_summary(data, selected=invalid)
        with pytest.raises(ValueError):
            offline.read_summary(data, selected=selected, earlier=(invalid,))
    with pytest.raises(ValueError):
        offline.read_summary(data, selected=selected, earlier=[])
    full = selected._replace(ranks=(w._replace(launch="é" * 2048, training_history="z" * 4096),))
    assert offline.read_summary(_export(source, full), selected=full)["match"] == "exact"


def test_limits_apply_before_projection_even_to_private_omitted_fields(tmp_path):
    def count(item):
        if isinstance(item, dict):
            return len(item) + sum(map(count, item.values()))
        if isinstance(item, list):
            return len(item) + sum(map(count, item))
        return 0

    source = _report(tmp_path)
    for collection in (dict, list):
        node = source["provenance"]["config"]
        node["value"] = collection()
        room = 10000 - count(source)
        node["value"] = {str(i): None for i in range(room)} if collection is dict else [None] * room
        _export(_seal(source))
        if collection is dict:
            node["value"]["over"] = None
        else:
            node["value"].append(None)
        with pytest.raises(ValueError):
            _export(_seal(source))
    for string in ("é" * 2048, "😀" * 1024, '\\"[,' * 1024):
        for as_key in (False, True):
            for over in (False, True):
                text = string + ("!" if over else "")
                node["value"] = {text: None} if as_key else text
                _seal(source)
                if over:
                    with pytest.raises(ValueError):
                        _export(source)
                else:
                    _export(source)
                    offline.export_summary(json.dumps(source, ensure_ascii=False).encode(), occurrence=_occurrence(source))
    value = "[]{}"
    for _ in range(13):
        value = [value]
    node["value"] = value
    _export(_seal(source))
    node["value"] = [value]
    with pytest.raises(ValueError):
        _export(_seal(source))


def test_utf8_byte_ceiling_includes_whitespace_and_decoded_keys_must_be_unique(tmp_path):
    source = _report(tmp_path)
    selected = _occurrence(source)
    raw = json.dumps(source, ensure_ascii=False).encode()
    data = _export(source)
    for blob, consume, token in (
        (raw, lambda x: offline.export_summary(x, occurrence=selected), b'"rank": 0'),
        (data, lambda x: offline.read_summary(x, selected=selected), b'"rank":0'),
        (data, lambda x: offline.scope_summary(x, ranks=(0,)), b'"rank":0'),
    ):
        padded = blob.ljust(8 * 1024 * 1024)
        assert consume(padded)
        for bad in (padded + b" ", bytearray(blob), blob.decode(), b"\xff", b"\xef\xbb\xbf" + blob,
                    blob.decode().encode("utf-16"), blob[:-1], blob.replace(token, b'"r\\u0061nk":0,' + token, 1),
                    b'{"private":1,"priv\\u0061te":1}', b'{"private":NaN}', b'{"private":1e999}',
                    b'{"private":"\\ud800"}', b'{"x":', b'["' + b'\\"' * 4096):
            with pytest.raises(ValueError) as err:
                consume(bad)
            assert "private" not in str(err.value)


def test_closed_schema_checks_payload_coverage_identity_and_provenance_before_read_or_rescope(tmp_path):
    report = _report(tmp_path)
    original = _export(report)
    selected = _occurrence(report)
    for fields, bad in (
        (("schema_version",), 2), (("source_version",), True), (("source_kind",), "unregistered"),
        (("source_kind",), "server_store_reports"), (("generated_at_utc",), "2026-02-30T00:00:00Z"),
        (("provenance",), "live"), (("match",), "exact"), (("identity", "run"), "<script>"),
        (("identity", "revision"), "redacted"), (("identity", "ranks", 0, "rank"), False),
        (("identity", "ranks", 0, "attempt"), "015"), (("identity", "ranks", 0, "first_step"), "9"),
        (("identity", "ranks", 0, "launch"), "private"), (("identity", "ranks", 0, "training_history"), "?"),
        (("scope",), [True]), (("scope",), [1]), (("scope",), []), (("omissions", "findings"), 1),
        (("coverage", "blocks", "watchdog"), "ok"), (("coverage", "blocks", "private"), "carried"),
        (("coverage", "pending"), False), (("coverage", "optional"), -1), (("coverage", "missing"), [0]),
        (("coverage", "world_size"), 0), (("coverage", "degraded"), ["private"]),
        (("coverage", "records"), "not_checked"), (("coverage", "unread_incidents"), [1]),
        (("coverage", "external", "traincheck"), "read_error"),
        (("payload", "findings", 0, "index"), 2), (("payload", "findings", 0, "kind"), "<private>"),
        (("payload", "findings", 0, "attempt"), "16"), (("payload", "findings", 0, "step"), "8"),
        (("payload", "findings", 0, "rank"), 3), (("payload", "findings", 0, "occurrences"), -1),
        (("payload", "findings", 0, "sentence"), "private"), (("payload", "findings"), []),
    ):
        doc = json.loads(original)
        node = doc
        for field in fields[:-1]:
            node = node[field]
        node[fields[-1]] = bad
        data = json.dumps(doc).encode()
        with pytest.raises(ValueError) as error:
            offline.read_summary(data, selected=selected)
        assert "private" not in str(error.value)
        with pytest.raises(ValueError):
            offline.scope_summary(data, ranks=(0,))


def test_failed_peer_and_torn_line_stay_visible_even_when_another_peer_is_absent(tmp_path, monkeypatch):
    from test_selected_run_report import _refuse_reading, _report as folder_report

    _folder(tmp_path)
    with (tmp_path / "trial.rank0.jsonl").open("ab") as f:
        f.write(b'{"step":8')
    _refuse_reading(monkeypatch, "trial.rank1.jsonl")
    report = folder_report(tmp_path)
    selected = _occurrence(report)
    data = _export(report)
    result = offline.read_summary(data, selected=selected)
    assert result["match"] == "exact" and result["provenance"] == "user_supplied"
    assert result["scope"] == [0] and result["coverage"]["missing"] == [1, 2]
    assert result["coverage"]["records"] == "read_error"
    assert result["coverage"]["records_unreadable"] == [1]
    assert result["coverage"]["lines_left_out"] == 1
    assert b".jsonl" not in data and b"Permission" not in data


def test_inconsistent_source_metadata_cannot_become_a_well_formed_projection(tmp_path):
    from copy import deepcopy

    source = _report(tmp_path)
    for fields, bad in (
        (("scope", "rank"), False), (("scope", "rank"), None), (("scope", "all_ranks"), True),
        (("scope", "ranks_in_source"), [False]), (("progress", "stored_place", "step"), 7.0),
        (("attempts", 0, "attempt"), 15.0), (("attempts", 0, "first_step"), 7.0),
        (("progress", "judged_place", "attempt"), 15.0), (("incidents", 0, "record", "rank"), False),
        (("incidents", 0, "step"), "7"), (("incidents", 0, "attempt"), "15"),
        (("coverage", "optional_not_configured"), "private"), (("coverage", "degraded_required_checks"), [None]),
        (("provenance", "version"), 2), (("provenance", "identity", "run_id", "state"), "redacted"),
        (("performance_and_system", "not_recorded"), []), (("performance_and_system", "carried"), ["memory"]),
        (("performance_and_system", "not_from_records"), ["watchdog", "flight_recorder", "traincheck", "memory"]),
    ):
        doc = deepcopy(source)
        node = doc
        for field in fields[:-1]:
            node = node[field]
        node[fields[-1]] = bad
        with pytest.raises(ValueError):
            _export(_seal(doc))
    (tmp_path / "folder").mkdir()
    folder, selected = _folder(tmp_path / "folder")
    for fields, bad in (
        (("progress", "ranks", 1, "rank"), 0), (("progress", "ranks", 1, "current"), False),
        (("scope", "rank_states", 1, "rank"), 0), (("scope", "rank_states", 1, "state"), "not_read"),
        (("scope", "rank_states", 2, "rank"), 3), (("scope", "ranks_missing"), []),
        (("attempts", 1, "rank"), 0), (("incidents", 0, "rank"), 1),
        (("scope", "world_size_expected"), 1), (("scope", "world_size_expected"), 9),
    ):
        doc = deepcopy(folder)
        node = doc
        for field in fields[:-1]:
            node = node[field]
        node[fields[-1]] = bad
        _seal(doc)
        with pytest.raises(ValueError):
            _export(doc, selected._replace(revision=doc["snapshot"]["snapshot_sha256"]))


def test_a_failed_store_report_never_turns_into_an_absent_peer_or_a_clean_check(tmp_path):
    from tensorquill import evidence_report_store
    from test_stored_judgment_report import finished, rank_folder, rows, run_folder, stored_report

    folder = run_folder(tmp_path, "trial", [finished(0, 15, 7), finished(1, 18, 7)], world_size=2)
    rank_folder(folder, 0, [(15, 7, 7)], stored_report(rows("trial", 0, 15, 7, 7), attempt=15,
                                                     last_step=7, training_parts=1), order=(15,))
    other = rank_folder(folder, 1, [(18, 7, 7)], order=(18,))
    (other / "incidents.json").write_text("{")
    report, _ = evidence_report_store._store_document(folder, generated_at_utc=AT)
    assert report["scope"]["rank_states"][1]["state"] == "unreadable"
    data = _export(report)
    result = offline.read_summary(data, selected=_occurrence(report))
    assert result["scope"] == [0] and not result["payload"]["findings"]
    assert result["coverage"]["missing"] == []
    assert result["coverage"]["unjudged"] == [{"rank": 1, "state": "unreadable"}]
    assert result["coverage"]["records"] == "not_checked"


def test_an_external_occurrence_without_a_step_does_not_inherit_the_attachment_step(tmp_path):
    summary = tmp_path / "private-label.json"
    summary.write_text(json.dumps({
        "first_violation_step": None, "distinct_invariants_violated": 1,
        "violations": [{"display_name": "secret-prompt", "first_step": None, "last_step": None, "occurrences": 3}]}))
    report = _report(tmp_path, bad=False, traincheck=summary)
    assert report["performance_and_system"]["carried"]["traincheck"]["first_violation_step"] is None
    data = _export(report)
    result = offline.read_summary(data, selected=_occurrence(report))
    assert result["coverage"]["external"]["traincheck"] == "carried"
    finding, = result["payload"]["findings"]
    assert finding["kind"] == "traincheck_violation" and finding["step"] is None
    assert finding["occurrences"] == 3 and finding["training_rows"] is None
    assert b"private-label" not in data and b"secret-prompt" not in data


def test_omissions_and_unjudged_inputs_survive_scope_reduction_without_source_text(tmp_path):
    source, selection = _folder(tmp_path)
    source["source_limitations"].append({"section": "scope", "reason": "not_read", "field": "rank_states",
                                         "detail": "/private/user/prompt"})
    _seal(source)
    selection = selection._replace(revision=source["snapshot"]["snapshot_sha256"])
    narrow = offline.scope_summary(_export(source, selection), ranks=(0,))
    doc = offline.read_summary(narrow, selected=selection)
    assert doc["omissions"]["source_limitations"] == len(source["source_limitations"])
    assert doc["omissions"]["not_read"] == 1
    assert b"prompt" not in narrow
    assert doc["coverage"]["blocks"]["training_loss"] == "carried"
    assert doc["coverage"]["missing"] == [2]


def test_recomputed_occurrence_keeps_the_original_stored_reports_lag(tmp_path):
    from test_stored_judgment_report import A2, _write_parts, make_case, rows, store_report

    folder = make_case(tmp_path, "judged_behind")
    _write_parts(folder / "rank=0", [(A2, rows(folder.name, 0, A2, 12000, 12480, nan_at=12480))])
    report, _ = store_report._store_document(folder, generated_at_utc=AT, recompute=True)
    selected = offline.Occurrence(folder.name, report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "second", A2, 12000, 12480, "recomputed"),))
    data = _export(report, selected)
    summary = offline.read_summary(data, selected=selected)
    assert summary["source_kind"] == "server_store_recomputed"
    assert summary["coverage"]["stale_or_unjudged_stored"] == report["scope"]["ranks_stale_or_unjudged"] == [0]
    assert summary["coverage"]["records"] == "read"
    assert summary["payload"]["findings"][0]["step"] == "12480"


def _changed(doc, fields, value):
    import copy

    altered = copy.deepcopy(doc)
    node = altered
    for key in fields[:-1]:
        node = node[key]
    node[fields[-1]] = value
    return altered


def _refuse_source(doc, selection):
    _seal(doc)
    with pytest.raises(ValueError):
        _export(doc, selection._replace(revision=doc["snapshot"]["snapshot_sha256"]))


def _refuse_summary(doc, selection):
    data = json.dumps(doc).encode()
    with pytest.raises(ValueError):
        offline.read_summary(data, selected=selection)
    with pytest.raises(ValueError):
        offline.scope_summary(data, ranks=(0,))


def test_every_progress_row_and_attempt_must_belong_to_the_original_rank_inventory(tmp_path):
    source, selection = _folder(tmp_path)
    for fields, rows in ((("progress", "ranks"), source["progress"]["ranks"]), (("attempts",), source["attempts"])):
        for extra in (rows[0], {**rows[0], "rank": 2}, {**rows[0], "rank": 3, "lines_left_out": 5}):
            _refuse_source(_changed(source, fields, [*rows, extra]), selection)
    for fields, value in ((("scope", "ranks_in_source"), [0, 1, 3]),
                          (("progress", "capture_stopped"), [{"rank": 3}]),
                          (("scope", "ranks_stopped"), [2]),
                          (("progress", "ranks", 0, "run_id"), "other"),
                          (("attempts", 0, "run_id"), "other")):
        _refuse_source(_changed(source, fields, value), selection)


def test_a_stopped_restart_without_training_remains_unjudged_beside_an_observed_peer(tmp_path):
    from tensorquill import evidence_report_store
    from test_capture_stopped_every_reader import _run

    folder = _run(tmp_path, "stopped", "Y", resumed=True)
    report, _ = evidence_report_store._store_document(folder, generated_at_utc=AT)
    selected = offline.Occurrence("stopped", report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", 1, 0, 9, "first"),))
    raw = _export(report, selected)
    result = offline.read_summary(offline.scope_summary(raw, ranks=(0,)), selected=selected)
    assert result["coverage"]["stopped"] == [1]
    assert result["coverage"]["unjudged"] == [{"rank": 1, "state": "earlier_attempt"}]
    assert result["scope"] == [0] and [w["rank"] for w in result["identity"]["ranks"]] == [0]
    assert not result["payload"]["findings"]
    _refuse_summary(_changed(json.loads(raw), ("coverage", "stopped"), [2]), selected)


def test_the_recomputed_read_never_overwrites_the_outcome_of_reading_the_stored_report(tmp_path):
    from test_stored_judgment_report import A2, _write_parts, make_case, rows, store_report

    for state in ("behind", "missing", "unreadable"):
        folder = make_case(tmp_path / state, "judged_behind")
        _write_parts(folder / "rank=0", [(A2, rows(folder.name, 0, A2, 12000, 12480, nan_at=12480))])
        stored = folder / "rank=0" / "incidents.json"
        if state == "missing":
            stored.rename(tmp_path / "held.json")
        if state == "unreadable":
            stored.write_text("{")
        source, _ = store_report._store_document(folder, generated_at_utc=AT, recompute=True)
        selected = offline.Occurrence(folder.name, source["snapshot"]["snapshot_sha256"],
                                      (offline.RankWindow(0, "second", A2, 12000, 12480, "recomputed"),))
        data = _export(source, selected)
        normalized = offline.read_summary(data, selected=selected)
        assert normalized["coverage"]["stored_states"] == [{"rank": 0, "state": state}]
        assert normalized["coverage"]["records"] == "read"
        assert normalized["payload"]["findings"][0]["step"] == "12480"
        _refuse_source(_changed(source, ("progress", "ranks", 0, "report_state"), "current"), selected)
        doc = json.loads(data)
        _refuse_summary(_changed(doc, ("coverage", "stored_states", 0, "state"), "current"), selected)
        _refuse_summary(_changed(doc, ("coverage", "stored_states"), []), selected)


def test_unread_and_missing_records_must_agree_with_every_peer_before_read_or_reexport(tmp_path, monkeypatch):
    from test_selected_run_report import _refuse_reading, _report as folder_report

    _folder(tmp_path)
    _refuse_reading(monkeypatch, "trial.rank1.jsonl")
    source = folder_report(tmp_path)
    data = _export(source)
    selected = _occurrence(source)
    for change in ({"records_unreadable": [], "records": "read"}, {"missing": []}, {"missing": [1]},
                   {"records_unreadable": [2]}, {"stored_states": [{"rank": 1, "state": "unreadable"}]},
                   {"unjudged": [{"rank": 1, "state": "missing"}, {"rank": 2, "state": "nothing_stored"}]}):
        doc = json.loads(data)
        doc["coverage"].update(change)
        _refuse_summary(doc, selected)


@pytest.mark.parametrize("iteration", [None, 7, 300])
def test_violation_iteration_and_count_are_external_even_when_the_report_step_matches(tmp_path, iteration):
    file = tmp_path / "summary.json"
    violation = {"first_step": iteration, "last_step": iteration, "display_name": "private", "occurrences": 3}
    for n in (1, 2):
        file.write_text(json.dumps({"first_violation_step": iteration, "distinct_invariants_violated": n,
                                    "violations": [violation] * n}))
        report = _report(tmp_path, bad=False, traincheck=file)
        data = _export(report)
        doc = offline.read_summary(data, selected=_occurrence(report))
        found, = doc["payload"]["findings"]
        assert found["basis"] == "traincheck" and found["index"] == 1
        assert found["step"] == (None if iteration is None else str(iteration))
        assert found["occurrences"] == (3 if n == 1 else None)
        assert found["rank"] is found["attempt"] is found["training_rows"] is None
        assert b"private" not in data
        for key, value in (("rank", 0), ("attempt", "15"), ("training_rows", 1), ("basis", "selected")):
            _refuse_summary(_changed(json.loads(data), ("payload", "findings", 0, key), value), _occurrence(report))


def test_recorder_coverage_and_dump_time_are_independent_of_the_attached_training_row(tmp_path):
    # Compare the summary shape from evidence_liveness._check_other_sources on
    # the three histories in test_collectives, without a raw trace dependency.
    for ranks, partial, hanging in (([0], True, False), ([0, 1], False, False), ([0, 1], False, True)):
        source = _report(tmp_path, bad=hanging)
        system = source["performance_and_system"]
        system["not_from_records"].remove("flight_recorder")
        system["carried"]["flight_recorder"] = {
            "dumped_ranks": ranks, "incomplete_dumps": partial, "problem_count": int(hanging),
            "ignored_before_buffer_start": 0, "collectives": 2 if hanging else 1}
        if hanging:
            item, = source["incidents"]
            item.update(kind="collective_hang", record={"kind": "collective_hang", "step": 7, "attempt": 15,
                                                      "dumped_ranks": ranks, "incomplete_dumps": partial})
            item["guidance"]["location"].update(scope="external", rank=None, ranks=ranks,
                                                 attempt=None, attempt_known=False)
        _seal(source)
        data = _export(source)
        selection = _occurrence(source)
        result = offline.read_summary(data, selected=selection)
        assert result["coverage"]["flight_recorder"] == {"dumped_ranks": ranks, "incomplete_dumps": partial}
        assert result["scope"] == [0]
        if hanging:
            event, = result["payload"]["findings"]
            assert event["basis"] == "flight_recorder" and event["kind"] == "collective_hang"
            assert all(event[key] is None for key in ("step", "attempt", "rank", "training_rows", "occurrences"))
            _refuse_summary(_changed(json.loads(data), ("payload", "findings", 0, "step"), "7"), selection)
            _refuse_source(_changed(source, ("incidents", 0, "record", "dumped_ranks"), [0]), selection)
            _refuse_source(_changed(source, ("incidents", 0, "record", "expected_ranks"), [0]), selection)
            _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", "ranks"), [0, True]), selection)
        else:
            assert result["payload"]["findings"] == []
        for key, value in (("dumped_ranks", [0, 0]), ("dumped_ranks", [False]), ("incomplete_dumps", 1)):
            _refuse_summary(_changed(json.loads(data), ("coverage", "flight_recorder", key), value), selection)


def test_a_group_keeps_the_representative_and_all_original_members_after_narrowing(tmp_path):
    from test_selected_run_report import _manifest_of, _report as folder_report, _row, _write

    for rank in range(2):
        _write(tmp_path / f"trial.rank{rank}.jsonl", [_row("trial", rank, 7, 15 + rank, loss="nan")])
    _manifest_of(tmp_path, "trial", world=3)
    source = folder_report(tmp_path)
    a = _occurrence(source)
    selected = a._replace(ranks=a.ranks + (offline.RankWindow(1, "B", 16, 7, 7, "r1-1"),))
    data = _export(source, selected)
    assert source["incidents"][0]["guidance"]["location"]["ranks"] == [0, 1]
    for rank in (0, 1):
        narrowed = offline.scope_summary(data, ranks=(rank,))
        result = offline.read_summary(narrowed, selected=selected)
        event, = result["payload"]["findings"]
        assert event["members"] == [0, 1] and event["in_scope"] == [rank]
        assert (event["rank"], event["attempt"], event["step"]) == (0, "15", "7")
        assert event["training_rows"] == 1 and event["occurrences"] is None
        assert result["payload"]["total"] == 1 and result["omissions"]["findings"] == 0
        assert offline.scope_summary(narrowed, ranks=(rank,)) == narrowed
    for key, bad in (("rank", 1), ("ranks", [1]), ("ranks", [0, 0]), ("ranks", [0, 2]),
                     ("ranks", [0, 3]), ("attempt", 16), ("step", 8), ("scope", "cross_rank")):
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", key), bad), selected)
    for key, bad in (("members", [1]), ("members", [0, 0]), ("members", [0, 2]),
                     ("in_scope", [0]), ("in_scope", []), ("basis", "run")):
        _refuse_summary(_changed(json.loads(data), ("payload", "findings", 0, key), bad), selected)


def test_a_prior_finding_belongs_to_its_own_span_even_when_the_attempt_number_decreases(tmp_path):
    from test_rank_file_report import _report as rank_report, _row, _write

    def decay(step):
        return 1e-3 * min(1.0, (step + 1) / 20) * (0.999 ** max(0, step - 20))

    old = [_row(s, 90, 1.0 + s, lr=[decay(s)], grad_norm="nan" if s == 25 else 1.0) for s in range(60)]
    new = [_row(s, 15, 90.0 + s, lr=[decay(s - 40)]) for s in range(40, 80)]
    source = rank_report(_write(tmp_path, old + new))
    selected = offline.Occurrence("rb", source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "second", 15, 40, 79, "two-part-history"),))
    data = _export(source, selected)
    summary = offline.read_summary(data, selected=selected)
    assert summary["coverage"]["earlier_spans"] == [
        {"rank": 0, "attempt": "90", "first_step": "0", "last_step": "59", "superseded_from_step": "40"}]
    assert [(v["basis"], v["attempt"], v["step"], v["kind"]) for v in summary["payload"]["findings"]] == [
        ("selected", "15", "40", "resume_lr_change"), ("earlier", "90", "25", "non_finite")]
    for key, bad in (("rank", 1), ("attempt", "15"), ("first_step", "26"), ("superseded_from_step", "20"),
                     ("superseded_from_step", "41"), ("superseded_from_step", None)):
        _refuse_summary(_changed(json.loads(data), ("coverage", "earlier_spans", 0, key), bad), selected)
    _refuse_source(_changed(source, ("attempts", 0, "attempt"), 91), selected)
    for key, bad in (("step", "60"), ("attempt", "15"), ("basis", "selected")):
        _refuse_summary(_changed(json.loads(data), ("payload", "findings", 1, key), bad), selected)
    for step in (45, None):
        # A superseded or undated old observation has no supported place in the resolved history.
        old_finding = source["incidents"][1]
        for part in (old_finding, old_finding["record"], old_finding["guidance"]["location"]):
            part["step"] = step
        _seal(source)
        selection = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
        reduced = _export(source, selection)
        doc = offline.read_summary(offline.scope_summary(reduced, ranks=(0,)), selected=selection)
        assert doc["payload"]["total"] == 2 and doc["omissions"]["findings"] == 1
        assert doc["omissions"]["unsupported"] == 1 and doc["omissions"]["narrowed"] == 0
        assert [v["kind"] for v in doc["payload"]["findings"]] == ["resume_lr_change"]


def test_group_membership_needs_an_observed_step_on_each_original_rank(tmp_path):
    source, selected = _folder(tmp_path)
    # Rank 1 recorded only step 8. It cannot also be a peer of the rank 0 finding at 7.
    _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", "ranks"), [0, 1]), selected)
    data = json.loads(_export(source, selected))
    data["payload"]["findings"][0].update(members=[0, 1], in_scope=[0, 1])
    _refuse_summary(data, selected)


def test_a_current_stored_report_through_a_capture_stop_keeps_that_limit(tmp_path):
    from test_stored_judgment_report import A2, make_case, store_report

    folder = make_case(tmp_path, "stopped_rank")
    source, _ = store_report._store_document(folder, generated_at_utc=AT)
    selected = offline.Occurrence(folder.name, source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", A2, 12000, 12480, "parts"),))
    doc = json.loads(_export(source, selected))
    assert doc["coverage"]["stopped"] == [0] and doc["coverage"]["unjudged"] == []
    _refuse_summary(_changed(doc, ("coverage", "stopped"), []), selected)
    _refuse_summary(_changed(doc, ("coverage", "stored_states", 0, "state"), "current"), selected)


def test_the_full_declared_folder_inventory_survives_narrowing(tmp_path):
    source, selected = _folder(tmp_path)
    data = _export(source, selected)
    reduced = offline.scope_summary(data, ranks=(0,))
    doc = json.loads(reduced)
    assert doc["omissions"]["narrowed"] == 1 and doc["omissions"]["unsupported"] == 0
    doc["coverage"].update(missing=[], unjudged=[])
    _refuse_summary(doc, selected)


def test_sparse_folders_without_a_declared_world_do_not_use_rank_count_as_a_bound(tmp_path):
    from test_selected_run_report import _plant, _report as folder_report

    _plant(tmp_path, "trial", [0, 2], world=None, attempt=15)
    source = folder_report(tmp_path)
    assert source["scope"]["world_size_expected"] == 2
    assert "value" not in source["provenance"]["hardware"]["world_size"]
    selected = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"], tuple(
        offline.RankWindow(rank, "first", 15, 0, 2, "initial") for rank in (0, 2)))
    data = _export(source, selected)
    result = offline.read_summary(data, selected=selected)
    assert result["coverage"]["world_size"] is None and result["scope"] == [0, 2]
    assert result["coverage"]["missing"] == []
    _refuse_source(_changed(source, ("scope", "world_size_expected"), 1), selected)
    _refuse_summary(_changed(json.loads(data), ("coverage", "world_size"), 2), selected)


def test_an_explicit_watchdog_world_still_bounds_a_store_without_a_manifest(tmp_path):
    from tensorquill import evidence_report_store
    from test_capture_stopped_every_reader import _run

    folder = _run(tmp_path, "stopped", "Y", resumed=True)
    source, _ = evidence_report_store._store_document(folder, generated_at_utc=AT)
    selected = offline.Occurrence("stopped", source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", 1, 0, 9, "first"),))
    assert "value" not in source["provenance"]["hardware"]["world_size"]
    assert source["performance_and_system"]["carried"]["watchdog"]["world_size"] == 2
    assert json.loads(_export(source, selected))["coverage"]["world_size"] == 2
    _refuse_source(_changed(source, ("scope", "world_size_expected"), 3), selected)
    _refuse_source(_changed(source, ("performance_and_system", "carried", "watchdog", "world_size"), 3), selected)


def test_recomputing_the_last_attempt_cannot_make_a_stopped_restart_eligible(tmp_path):
    from test_capture_stopped_every_reader import _run
    from test_stored_judgment_report import _write_parts, rows, store_report

    folder = _run(tmp_path, "stopped", "Y", resumed=True)
    for rank, last in enumerate((9, 7)):
        _write_parts(folder / f"rank={rank}", [(1, rows("stopped", rank, 1, 0, last, every=1))])
    source, _ = store_report._store_document(folder, generated_at_utc=AT, recompute=True)
    assert [p["current"] for p in source["progress"]["ranks"]] == [True, True]
    assert source["scope"]["ranks_covered"] == [0]
    selected = offline.Occurrence("stopped", source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "first", 1, 0, 9, "parts"),))
    data = _export(source, selected)
    doc = offline.read_summary(offline.scope_summary(data, ranks=(0,)), selected=selected)
    assert doc["scope"] == [0] and [w["rank"] for w in doc["identity"]["ranks"]] == [0]
    assert doc["coverage"]["recomputed"] == [0, 1]
    assert doc["coverage"]["stopped"] == [1] and doc["coverage"]["missing"] == []
    assert doc["coverage"]["unjudged"] == [{"rank": 1, "state": "earlier_attempt"}]
    _refuse_source(_changed(source, ("progress", "ranks", 1, "judged_place", "attempt"), 2), selected)
    for ranks in ([0], [1], [0, 1, 2]):
        _refuse_summary(_changed(json.loads(data), ("coverage", "recomputed"), ranks), selected)


def test_recomputed_rank_count_excludes_a_peer_with_no_parts_without_inventing_a_world(tmp_path):
    from test_stored_judgment_report import A2, finished, rows, settled, store_report

    run = "mixed"
    statuses = [finished(0, A2, 12480), {"rank": 1, "state": "running", "attempt": A2, "last_step": 12480}]
    folder = settled(tmp_path, run, {0: rows(run, 0, A2, 12000, 12480)}, status_ranks=statuses, real=True)
    (folder / "run.json").rename(tmp_path / "held.json")
    source, _ = store_report._store_document(folder, generated_at_utc=AT, recompute=True)
    assert source["scope"]["world_size_expected"] == 1
    selected = offline.Occurrence(run, source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "launch", A2, 12000, 12480, "first"),))
    data = _export(source, selected)
    coverage = offline.read_summary(data, selected=selected)["coverage"]
    assert coverage["world_size"] is None and coverage["recomputed"] == [0]
    assert coverage["missing"] == [1] and coverage["unjudged"] == [{"rank": 1, "state": "nothing_stored"}]
    _refuse_source(_changed(source, ("scope", "world_size_expected"), 2), selected)
    _refuse_summary(_changed(json.loads(data), ("coverage", "recomputed"), [0, 1]), selected)


@pytest.mark.parametrize("resumed", [0, 1])
def test_repeated_writes_keep_both_original_members_when_either_resumes_at_a_lower_step(tmp_path, resumed):
    from test_selected_run_report import _manifest_of, _report as folder_report, _row, _write

    windows = []
    for rank in range(2):
        records = [_row("trial", rank, 50, 15 + rank)] * (2 + rank)
        if resumed == rank:
            records.append(_row("trial", rank, 40, 19))
            windows.append(offline.RankWindow(rank, "later", 19, 40, 40, "two-attempts"))
        else:
            windows.append(offline.RankWindow(rank, "first", 15 + rank, 50, 50, "one-attempt"))
        _write(tmp_path / f"trial.rank{rank}.jsonl", records)
    _manifest_of(tmp_path, "trial", world=2)
    source = folder_report(tmp_path)
    group, = source["incidents"]
    assert group["kind"] == "repeated_steps" and group["guidance"]["location"]["ranks"] == [0, 1]
    selected = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"], tuple(windows))
    data = _export(source, selected)
    for member in (0, 1):
        doc = offline.read_summary(offline.scope_summary(data, ranks=(member,)), selected=selected)
        event, = doc["payload"]["findings"]
        assert event["members"] == [0, 1] and event["in_scope"] == [member]
        assert (event["rank"], event["attempt"], event["step"], event["training_rows"]) == (0, "15", "50", 2)
        assert event["occurrences"] is None
        assert event["basis"] == ("earlier" if resumed == 0 else "selected")
        assert doc["coverage"]["earlier_spans"][0]["superseded_from_step"] == "40"
    _refuse_summary(_changed(json.loads(data), ("payload", "findings", 0, "step"), "51"), selected)


def test_a_missing_or_unread_rank_cannot_supply_a_place_or_a_torn_line_count(tmp_path, monkeypatch):
    from test_selected_run_report import _refuse_reading, _report as folder_report

    source, selected = _folder(tmp_path)
    rows = source["progress"]["ranks"]
    extra = {**rows[0], "rank": 2, "current": False, "lines_left_out": 5}
    _refuse_source(_changed(source, ("progress", "ranks"), [*rows, extra]), selected)
    _refuse_reading(monkeypatch, "trial.rank1.jsonl")
    failed = folder_report(tmp_path)
    selected = _occurrence(failed)
    assert json.loads(_export(failed, selected))["coverage"]["records_unreadable"] == [1]
    for field, value in (("lines_left_out", 5), ("stored_place", {"attempt": 15, "step": 7}),
                         ("judged_place", {"attempt": 15, "step": 7})):
        _refuse_source(_changed(failed, ("progress", "ranks", 1, field), value), selected)


def test_no_second_scope_or_rank_state_can_hide_a_recorded_stop(tmp_path):
    from tensorquill import sink
    from test_capture_stopped_every_reader import _local_run
    from test_selected_run_report import _report as folder_report

    _report(tmp_path)
    path = tmp_path / "trial.rank0.jsonl"
    assert sink.write_stop_notice(path, run_id="trial", rank=0, attempt=15, reason="sink_error", step=7)
    source, _ = evidence_report._rank_file_report(path, generated_at_utc=AT)
    assert json.loads(_export(source))["coverage"]["stopped"] == [0]
    _refuse_source(_changed(source, ("scope", "ranks_stopped"), []), _occurrence(source))
    _refuse_source(_changed(source, ("progress", "capture_stopped"), []), _occurrence(source))
    folder = tmp_path / "folder"
    folder.mkdir()
    _local_run(folder, "stopped", True)
    report = folder_report(folder)
    selected = offline.Occurrence("stopped", report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "first", 1, 0, 9, "train"),
                                   offline.RankWindow(1, "first", 1, 0, 7, "train")))
    assert json.loads(_export(report, selected))["coverage"]["stopped"] == [1]
    _refuse_source(_changed(report, ("scope", "rank_states", 1, "state"), "current"), selected)
    hidden = _changed(report, ("scope", "ranks_stopped"), [])
    hidden["progress"]["capture_stopped"] = []
    _refuse_source(hidden, selected)


def test_a_stored_report_cannot_supply_training_row_counts_or_move_a_run_check_to_one_rank(tmp_path):
    from test_stored_judgment_report import A2, make_case, store_report

    folder = make_case(tmp_path, "current")
    source, _ = store_report._store_document(folder, generated_at_utc=AT)
    selected = offline.Occurrence(folder.name, source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "last", A2, 12000, 12480, "parts"),))
    summary = json.loads(_export(source, selected))
    assert all(event["training_rows"] is None for event in summary["payload"]["findings"])
    _refuse_summary(_changed(summary, ("payload", "findings", 0, "training_rows"), 5), selected)
    _refuse_source(_changed(source, ("incidents", 0, "occurrences"), 5), selected)
    for kind in ("memory_imbalance", "duplicate_batches", "replica_activation_mismatch", "job_stalled", "rank_silent",
                 "collective_hang", "collective_desync", "traincheck_violation"):
        _refuse_summary(_changed(summary, ("payload", "findings", 0, "kind"), kind), selected)


def test_a_status_about_another_rank_does_not_become_a_training_finding_of_the_selected_rank(tmp_path):
    from test_stored_judgment_report import A2, rows, settled, store_report

    run = "mixed"
    folder = settled(tmp_path, run, {n: rows(run, n, A2, 0, 59, every=1) for n in (0, 1)}, real=False)
    status_path = folder / "watchdog.json"
    status = json.loads(status_path.read_bytes())
    status["incidents"] = [{"kind": "rank_silent", "severity": "critical", "step": 4, "rank": 1, "silent_seconds": 950.0}]
    status_path.write_text(json.dumps(status))
    report, _ = store_report._store_document(folder / "rank=0", generated_at_utc=AT)
    selected = offline.Occurrence(run, report["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "first", A2, 0, 59, "train"),))
    data = _export(report, selected)
    doc = offline.read_summary(data, selected=selected)
    event, = doc["payload"]["findings"]
    assert event["basis"] == "run" and event["kind"] == "rank_silent" and event["step"] == "4"
    assert event["rank"] is event["attempt"] is event["training_rows"] is None
    assert event["members"] == event["in_scope"] == []
    _refuse_summary(_changed(json.loads(data), ("payload", "findings", 0, "kind"), "non_finite"), selected)
    _refuse_source(_changed(report, ("incidents", 0, "record", "rank"), 2), selected)


def test_watchdog_target_is_bounded_by_its_world_while_the_report_window_keeps_its_owner(tmp_path):
    status = {"schema_version": 1, "world_size": 2, "summary": "active", "ranks": [],
              "incidents": [{"kind": "rank_silent", "severity": "critical", "rank": 1, "step": 7,
                             "silent_seconds": 950.0}]}
    source = _report(tmp_path, bad=False, watchdog=status)
    selected = _occurrence(source)
    result = offline.read_summary(_export(source), selected=selected)
    finding, = result["payload"]["findings"]
    assert finding["basis"] == "run" and finding["kind"] == "rank_silent"
    assert finding["rank"] is finding["attempt"] is finding["training_rows"] is None
    assert result["scope"] == [0] and result["coverage"]["world_size"] == 2
    for target in (-1, 2, True):
        _refuse_source(_changed(source, ("incidents", 0, "record", "rank"), target), selected)
    wrong_rank = selected.ranks[0]._replace(rank=1)
    with pytest.raises(ValueError):
        _export(source, selected._replace(ranks=(wrong_rank,)))


def _watchdog_report(tmp_path, incident, world=3):
    status = {"schema_version": 1, "summary": "active", "ranks": [], "incidents": [incident]}
    if world is not None:
        status["world_size"] = world
    return _report(tmp_path, bad=False, watchdog=status)


@pytest.mark.parametrize("kind", ["rank_silent", "job_stalled"])
def test_watchdog_uses_the_original_rank_entries_before_dropping_diagnostic_context(tmp_path, kind):
    event = {"kind": kind, "severity": "critical", "step": 7,
             "ranks": [{"rank": 1, "state": "lost", "last_step": 7}],
             "missing_ranks": [2], "lost_ranks": [1], "stuck_at": [{"rank": 1, "file": "private.py"}]}
    running = {"rank": 0, "state": "active", "last_step": 8}
    if kind == "rank_silent":
        event["other_ranks"] = [running]
    else:
        event["ranks"].insert(0, running)
    source = _watchdog_report(tmp_path, event)
    location = source["incidents"][0]["guidance"]["location"]
    assert location["ranks"] == [1]
    data = _export(source)
    item, = offline.read_summary(data, selected=_occurrence(source))["payload"]["findings"]
    assert item["basis"] == "run" and item["members"] == [] and item["rank"] is None
    assert b"private.py" not in data and offline.scope_summary(data, ranks=(0,)) == data
    for slot in ("ranks", "other_ranks", "stuck_at", "missing_ranks", "lost_ranks"):
        if slot not in event:
            continue
        fields = ("incidents", 0, "record", slot, 0)
        if slot in ("ranks", "other_ranks", "stuck_at"):
            fields += ("rank",)
        for value in (True, -1, 3):
            _refuse_source(_changed(source, fields, value), _occurrence(source))
    for bad in ([], [0], [1, 1], [True], [3]):
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", "ranks"), bad), _occurrence(source))
    for key, bad in (("missing_ranks", [0]), ("stuck_at", [{"rank": 0}]), ("lost_ranks", [0]),
                     ("world_size", 4), ("rank", 2), ("ranks", [1])):
        _refuse_source(_changed(source, ("incidents", 0, "record", key), bad), _occurrence(source))


def test_duplicate_batch_status_uses_integer_peers_and_compared_membership(tmp_path):
    duplicate = {"kind": "duplicate_batches", "step": 7, "ranks": [1, 2], "ranks_compared": [0, 1, 2],
                 "duplicated_steps": 1}
    source = _watchdog_report(tmp_path, duplicate)
    item, = offline.read_summary(_export(source), selected=_occurrence(source))["payload"]["findings"]
    assert item["basis"] == "run" and item["members"] == [] and item["rank"] is None
    for key, bad in (("ranks", [0, 3]), ("ranks", [0, True]), ("ranks", [{"rank": 1}]),
                     ("ranks_compared", [1, 1, 2]), ("ranks_compared", [0, 1]), ("ranks_compared", [0, 1, 2, 3])):
        _refuse_source(_changed(source, ("incidents", 0, "record", key), bad), _occurrence(source))
    _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", "ranks"), [0]), _occurrence(source))


def test_a_watchdog_without_a_declared_world_cannot_extend_the_source_inventory(tmp_path):
    event = {"kind": "rank_silent", "step": 7, "ranks": [{"rank": 0, "state": "silent", "last_step": 7}]}
    source = _watchdog_report(tmp_path, event, world=None)
    assert json.loads(_export(source))["coverage"]["world_size"] is None
    _refuse_source(_changed(source, ("incidents", 0, "record", "other_ranks"), [{"rank": 1, "state": "active"}]),
                   _occurrence(source))
    missing_only = _watchdog_report(tmp_path, {"kind": "rank_silent", "step": 7, "missing_ranks": [1]})
    assert json.loads(_export(missing_only))["payload"]["findings"][0]["basis"] == "run"


@pytest.mark.parametrize("state", ["missing", "unreadable"])
def test_recomputed_parts_are_independent_of_the_prior_report_of_an_excluded_rank(tmp_path, state):
    from test_capture_stopped_every_reader import _run
    from test_stored_judgment_report import _write_parts, rows, store_report

    folder = _run(tmp_path, "stopped", "Y", resumed=True)
    for rank, last in enumerate((9, 7)):
        _write_parts(folder / f"rank={rank}", [(1, rows("stopped", rank, 1, 0, last, every=1))])
    report = folder / "rank=1/incidents.json"
    if state == "missing":
        report.rename(tmp_path / "held.json")
    else:
        report.write_text("{")
    source, _ = store_report._store_document(folder, generated_at_utc=AT, recompute=True)
    assert source["scope"]["ranks_covered"] == [0] and source["scope"]["ranks_missing"] == []
    assert source["progress"]["ranks"][1]["current"] is True
    selected = offline.Occurrence("stopped", source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "first", 1, 0, 9, "parts"),))
    data = _export(source, selected)
    for raw in (data, offline.scope_summary(data, ranks=(0,))):
        doc = offline.read_summary(raw, selected=selected)
        assert doc["scope"] == [0] and [w["rank"] for w in doc["identity"]["ranks"]] == [0]
        coverage = doc["coverage"]
        assert coverage["recomputed"] == [0, 1] and coverage["records_unreadable"] == []
        assert coverage["stopped"] == [1] and coverage["missing"] == []
        assert coverage["unjudged"] == [coverage["stored_states"][1]] == [{"rank": 1, "state": state}]
    _refuse_source(_changed(source, ("progress", "ranks", 1, "current"), False), selected)
    _refuse_summary(_changed(json.loads(data), ("coverage", "unjudged", 0, "state"), "earlier_attempt"), selected)


@pytest.mark.parametrize("recompute", [False, True])
def test_store_coverage_cannot_count_torn_lines_or_report_a_successful_read_as_failed(tmp_path, recompute):
    from test_stored_judgment_report import A2, rows, settled, store_report

    folder = settled(tmp_path, "trial", {0: rows("trial", 0, A2, 0, 9, every=1)}, real=True)
    source, _ = store_report._store_document(folder, generated_at_utc=AT, recompute=recompute)
    selected = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"],
                                  (offline.RankWindow(0, "first", A2, 0, 9, "train"),))
    summary = json.loads(_export(source, selected))
    coverage = summary["coverage"]
    assert coverage["records"] == ("read" if recompute else "not_checked")
    assert coverage["lines_left_out"] is None and coverage["records_unreadable"] == []
    if recompute:
        assert coverage["recomputed"] == [0]
        broken = {**coverage, "records_unreadable": [0], "records": "read_error"}
        _refuse_summary({**summary, "coverage": broken}, selected)
        _refuse_source(_changed(source, ("provenance", "records_unreadable"), [0]), selected)
    _refuse_summary(_changed(summary, ("coverage", "lines_left_out"), 5), selected)
    _refuse_source(_changed(source, ("progress", "lines_left_out"), 5), selected)
    _refuse_source(_changed(source, ("progress", "ranks", 0, "lines_left_out"), 5), selected)


@pytest.mark.parametrize("rollback", [0, 1])
def test_resume_changes_keep_the_original_member_and_position_after_a_rollback(tmp_path, rollback):
    from test_selected_run_report import _manifest_of, _report as folder_report, _write

    windows = []
    for rank in (0, 1):
        attempts = [(11, 0, 59, 1e-3), (22, 40, 49, 1e-4)]
        if rank == rollback:
            attempts.append((33, 40, 59, 1e-4) if rank == 0 else (33, 30, 39, 1e-3))
        rows = []
        for attempt, first, last, lr in attempts:
            rows.extend({"schema_version": 1, "rank": rank, "run_id": "trial", "attempt": attempt,
                         "step": step, "ts": step + 1.0, "grad_norm": 1.0, "lr": [1e-4 if step == 0 else lr]}
                        for step in range(first, last + 1))
        _write(tmp_path / f"trial.rank{rank}.jsonl", rows)
        windows.append(offline.RankWindow(rank, "last", attempt, first, last, "parts"))
    _manifest_of(tmp_path, "trial", world=2)
    source = folder_report(tmp_path)
    change, = source["incidents"]
    assert (change["kind"], change["attempt"], change["step"]) == ("resume_lr_change", 22, 40)
    assert change["guidance"]["location"]["ranks"] == [0, 1]
    selected = offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"], tuple(windows))
    raw = _export(source, selected)
    for rank in (0, 1):
        doc = offline.read_summary(offline.scope_summary(raw, ranks=(rank,)), selected=selected)
        event, = doc["payload"]["findings"]
        assert (event["rank"], event["attempt"], event["step"]) == (0, "22", "40")
        assert event["basis"] == ("earlier" if rollback == 0 else "selected")
        assert event["members"] == [0, 1] and event["in_scope"] == [rank]
        assert event["training_rows"] == 1 and event["occurrences"] is None
        assert doc["omissions"]["unsupported"] == doc["omissions"]["narrowed"] == 0
    _refuse_summary(_changed(json.loads(raw), ("payload", "findings", 0, "kind"), "non_finite"), selected)


def test_original_guidance_distinguishes_an_attachment_from_its_targets(tmp_path):
    source = _report(tmp_path)
    for key in ("attempt", "step"):
        position = source["incidents"][0]["guidance"]["location"]
        missing = {k: value for k, value in position.items() if k != key}
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location"), missing), _occurrence(source))
    source = _watchdog_report(tmp_path, {"kind": "rank_silent", "step": 7, "rank": 1})
    for key, bad in (("rank", 1), ("attempt", 15)):
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", key), bad), _occurrence(source))


def test_an_undated_traincheck_violation_cannot_claim_the_attached_rank(tmp_path):
    tc = tmp_path / "violations.json"
    tc.write_text(json.dumps({"distinct_invariants_violated": 1, "first_violation_step": None, "violations": [
        {"first_step": None, "last_step": None, "display_name": "private", "occurrences": 3}]}))
    source = _report(tmp_path, bad=False, traincheck=tc)
    assert source["incidents"][0]["guidance"]["location"]["ranks"] == []
    _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", "ranks"), [0]), _occurrence(source))


def test_an_expected_world_on_a_rank_file_needs_an_independent_declaration(tmp_path):
    event = {"kind": "rank_silent", "step": 7, "rank": 1}
    unknown = _watchdog_report(tmp_path, event, world=None)
    assert unknown["scope"]["world_size_expected"] is None
    _refuse_source(_changed(unknown, ("scope", "world_size_expected"), 2), _occurrence(unknown))
    alone = _report(tmp_path)
    _refuse_source(_changed(alone, ("scope", "world_size_expected"), 1), _occurrence(alone))
    declared = _watchdog_report(tmp_path, event, world=2)
    assert offline.read_summary(_export(declared), selected=_occurrence(declared))["coverage"]["world_size"] == 2
    for size in (None, True, 2.0, 3):
        _refuse_source(_changed(declared, ("scope", "world_size_expected"), size), _occurrence(declared))


def test_a_singular_target_cannot_promote_an_active_watchdog_peer(tmp_path):
    ranks = [{"rank": 0, "state": "active", "last_step": 8}, {"rank": 1, "state": "lost", "last_step": 7}]
    event = {"kind": "job_stalled", "step": 7, "ranks": ranks, "lost_ranks": [1], "stuck_at": [{"rank": 1}]}
    source = _watchdog_report(tmp_path, event)
    record = source["incidents"][0]["record"]
    for rank in (None, 1):
        if rank is not None:
            record["rank"] = rank
            _seal(source)
        item, = offline.read_summary(_export(source), selected=_occurrence(source))["payload"]["findings"]
        assert item["basis"] == "run" and item["step"] == "7" and item["rank"] is None
    for changes in ({"rank": 0, "lost_ranks": [0], "stuck_at": [{"rank": 0}]}, {"rank": 0}, {"rank": 2},
                    {"ranks": [ranks[0], {**ranks[1], "state": "silent"}]}):
        _refuse_source(_changed(source, ("incidents", 0, "record"), {**record, **changes}), _occurrence(source))


@pytest.mark.parametrize("step,placed", [(7, 7), (8, None)])
def test_watchdog_positions_keep_the_named_readers_placed_and_unplaced_steps(tmp_path, step, placed):
    source = _watchdog_report(tmp_path, {"kind": "job_stalled", "step": step, "ranks": [
        {"rank": 0, "state": "active", "last_step": 8}, {"rank": 1, "state": "silent", "last_step": 7}]})
    location = source["incidents"][0]["guidance"]["location"]
    assert location["step"] == placed
    item, = offline.read_summary(_export(source), selected=_occurrence(source))["payload"]["findings"]
    assert item["basis"] == "run" and item["step"] == str(step)
    for bad in ({"step": 7.0}, {"step": 9}, {"step": 7 if placed is None else None}):
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location"), {**location, **bad}),
                       _occurrence(source))


def _comparison_report(folder, rows, world):
    from tensorquill import evidence_report_runs
    from test_selected_run_report import _manifest_of, _write

    windows = []
    for rank in sorted({row["rank"] for row in rows}):
        held = [{**row, "run_id": "trial"} for row in rows if row["rank"] == rank]
        _write(folder / f"trial.rank{rank}.jsonl", held)
        last = held[-1]["attempt"]
        steps = [r["step"] for r in held if r["attempt"] == last]
        windows.append(offline.RankWindow(rank, "run", last, min(steps), max(steps), f"parts-{rank}"))
    _manifest_of(folder, "trial", world=world)
    source, _ = evidence_report_runs._folder_report(folder, *evidence_report_runs._choose(folder, "trial"),
                                                   generated_at_utc=AT)
    return source, offline.Occurrence("trial", source["snapshot"]["snapshot_sha256"], tuple(windows))


def test_memory_comparison_keeps_affected_ranks_distinct_from_compared_and_missing_peers(tmp_path):
    from test_selected_run_report import _row

    rows = [{**_row("trial", rank, 7, 15 + rank),
             "system": {"cuda": {"allocated": 1 << 30, "peak_allocated": peak << 30, "total": 20 << 30}}}
            for rank, peak in enumerate((1, 10))]
    source, selected = _comparison_report(tmp_path, rows, world=3)
    item, = source["incidents"]
    assert item["kind"] == "memory_imbalance" and item["record"]["ranks"] == [1]
    data = _export(source, selected)
    doc = offline.read_summary(data, selected=selected)
    event, = doc["payload"]["findings"]
    assert event["basis"] == "run" and event["rank"] is None and event["step"] == "7"
    assert doc["coverage"]["missing"] == [2]
    scoped = offline.read_summary(offline.scope_summary(data, ranks=(1,)), selected=selected)
    assert scoped["payload"]["findings"] == [] and scoped["omissions"]["narrowed"] == 1
    location = item["guidance"]["location"]
    for change in ({"rank": 1, "scope": "rank"}, {"scope": "unknown"}, {"ranks": [0]}, {"rank": 0},
                   {"attempt": 15}, {"step": 8}, {"step": 7.0}):
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location"), {**location, **change}), selected)
    for ranks in ([0], [2], [3], [True], [1, 1]):
        _refuse_source(_changed(source, ("incidents", 0, "record", "ranks"), ranks), selected)
    for key in ("2", "3", "01", "-1"):
        _refuse_source(_changed(source, ("incidents", 0, "record", "peak_allocated", key), 10 << 30), selected)
    _refuse_source(_changed(source, ("incidents", 0, "record", "peak_allocated"), {"0": 1 << 30}), selected)
    _refuse_source(_changed(source, ("incidents", 0, "rank"), 1), selected)


def test_duplicate_batches_require_the_original_typed_cross_rank_position(tmp_path):
    source = _watchdog_report(tmp_path, {"kind": "duplicate_batches", "step": 7, "ranks": [1, 2],
                                         "ranks_compared": [0, 1, 2], "duplicated_steps": 1})
    item, = source["incidents"]
    location = item["guidance"]["location"]
    assert item["rank"] == 0 and item["attempt"] == 15
    assert location["step"] == 7 and location["rank"] is location["attempt"] is None
    assert json.loads(_export(source))["payload"]["findings"][0]["step"] == "7"
    for change in ({"step": 8}, {"step": 7.0}, {"step": None}, {"attempt_known": True}):
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location"), {**location, **change}),
                       _occurrence(source))
    for key in ("step", "attempt", "rank", "ranks", "scope"):
        missing = {k: value for k, value in location.items() if k != key}
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location"), missing), _occurrence(source))


def test_distributed_weighting_and_batch_plan_keep_their_actual_participants(tmp_path):
    from test_batch_plan_ranks import JOB, note, rank_rows
    from test_loss_weighting import _pair

    for name, rows, mutations in (
        ("weight", _pair(), [(("attempts", "0"), 2), (("attempts", "2"), 3),
                             (("step_skipped", "2"), False), (("world_size",), 3)]),
        ("units", rank_rows(0, [note(8)]) + rank_rows(1, [note(9)]),
         [(("by_rank", "2"), 9), (("by_rank",), {"0": 8})]),
        ("plans", rank_rows(0, [note()]) + rank_rows(1, [note()], plan={**JOB, "rows": 17}),
         [(("plans", 0, "ranks"), [2]), (("plans", 1, "ranks"), [0]), (("plans", 1, "ranks"), [True])]),
    ):
        folder = tmp_path / name
        folder.mkdir()
        source, selected = _comparison_report(folder, rows, world=2)
        item, = source["incidents"]
        assert item["guidance"]["location"]["ranks"] == [0, 1]
        data = _export(source, selected)
        event, = offline.read_summary(data, selected=selected)["payload"]["findings"]
        assert event["kind"] == ("loss_weighting_mismatch" if name == "weight" else "batch_plan_mismatch")
        assert event["basis"] == "run" and event["rank"] is None and event["step"] == "0"
        for path, value in mutations:
            _refuse_source(_changed(source, ("incidents", 0, "record", *path), value), selected)
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", "ranks"), [1]), selected)


def test_local_weighting_batch_and_gathered_replica_reports_keep_the_rank_that_recorded_them(tmp_path):
    from test_batch_plan_ranks import note, rank_rows
    from test_loss_weighting import _row
    from test_replica_reader_local_rank_files import CASES

    for kind, rows in (("loss_weighting_mismatch", [_row(1.25)]),
                       ("batch_plan_mismatch", rank_rows(0, [note(n=2)])),
                       ("replica_drift", dict(CASES)["legacy_replica_spread_above_tolerance"]["records"])):
        folder = tmp_path / kind
        folder.mkdir()
        source, selected = _comparison_report(folder, rows, world=1)
        data = _export(source, selected)
        event, = offline.read_summary(data, selected=selected)["payload"]["findings"]
        assert event["kind"] == kind and event["basis"] == "selected" and event["members"] == [0]
        assert event["step"] == str(rows[0]["step"]) and event["attempt"] == str(rows[0]["attempt"])
        _refuse_source(_changed(source, ("incidents", 0, "record", "ranks"), [1]), selected)


def test_the_probe_group_can_include_a_peer_absent_from_the_actual_comparison(tmp_path):
    from test_activation_compare import CASES

    rows = CASES["three_ranks_one_block_differs_rank_named"]["records"]
    source, selected = _comparison_report(tmp_path, [row for row in rows if row["rank"] != 1], world=3)
    item, = source["incidents"]
    assert item["kind"] == "replica_activation_mismatch" and item["record"]["group"] == [0, 1, 2]
    assert item["guidance"]["location"]["ranks"] == [0, 2]
    for with_numbers in (True, False):
        if not with_numbers:
            item["record"].pop("numbers")
            _seal(source)
            selected = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
        doc = offline.read_summary(_export(source, selected), selected=selected)
        event, = doc["payload"]["findings"]
        assert event["basis"] == "run" and event["rank"] is None
        assert doc["scope"] == [0, 2] and doc["coverage"]["missing"] == [1]
        for ranks in ([0], [0, 1, 2], [0, 3]):
            _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", "ranks"), ranks), selected)
        _refuse_source(_changed(source, ("incidents", 0, "record", "group"), [0, 2, 3]), selected)
        path = ("learning_and_numerics", "carried", "activation_across_ranks", "differ", "entries", 0, "compared")
        _refuse_source(_changed(source, path, [0, 1, 2]), selected)
        _refuse_source(_changed(source, ("incidents", 0, "record", "attribution", "outliers"), [1]), selected)
        if with_numbers:
            block = item["record"]["blocks"][0]
            _refuse_source(_changed(source, ("incidents", 0, "record", "numbers", block, "1"), {}), selected)


def test_a_replica_drift_belongs_to_the_group_its_fingerprints_compare(tmp_path):
    from test_replica_reader_local_rank_files import CASES

    source, selected = _comparison_report(tmp_path, dict(CASES)["drift_on_one_of_three"]["records"], world=3)
    item, = source["incidents"]
    assert item["kind"] == "replica_drift" and item["record"]["source"] == "replica"
    event, = offline.read_summary(_export(source, selected), selected=selected)["payload"]["findings"]
    assert event["basis"] == "run" and event["rank"] is None
    _refuse_source(_changed(source, ("incidents", 0, "guidance", "location", "ranks"), [0, 1]), selected)
    for fields, value in [(("group",), [0, 3]), (("attribution", 0, "group"), [0, 1]),
                          (("attribution", 0, "outliers"), [3]), (("numerical_settings", "not_recorded"), [3]),
                          (("ranks",), [3])]:
        _refuse_source(_changed(source, ("incidents", 0, "record", *fields), value), selected)


def test_an_unavailable_manifest_and_an_empty_watchdog_list_cannot_grant_new_targets(tmp_path):
    from test_selected_run_report import _manifest_of

    event = {"kind": "rank_silent", "step": 7, "rank": 1}
    _manifest_of(tmp_path, "trial", world=2)
    source = _watchdog_report(tmp_path, event, world=None)
    selected = _occurrence(source)
    doc = offline.read_summary(_export(source), selected=selected)
    assert doc["coverage"]["world_size"] == 2 and doc["payload"]["findings"][0]["basis"] == "run"
    _refuse_source(_changed(source, ("provenance", "hardware", "world_size", "state"), "unavailable"), selected)
    _refuse_source(_changed(source, ("incidents", 0, "record", "ranks"), []), selected)


def test_untyped_positions_cannot_disappear_when_the_run_finding_loses_its_attachment(tmp_path):
    source = _watchdog_report(tmp_path, {"kind": "duplicate_batches", "ranks": [0, 1], "step": 7,
                                         "duplicated_steps": 1})
    item, = source["incidents"]
    item["attempt"] = item["record"]["attempt"] = False
    _refuse_source(source, _occurrence(source))
    local = _report(tmp_path)
    _refuse_source(_changed(local, ("incidents", 0, "guidance", "location", "attempt_known"), False),
                   _occurrence(local))


def test_a_loss_window_cannot_claim_an_attempt_from_outside_its_own_world(tmp_path):
    from test_loss_weighting import _pair

    source, selected = _comparison_report(tmp_path, _pair(), world=2)
    item, = source["incidents"]
    assert item["record"]["world_size"] == 2 and item["record"]["ranks"] == [0, 1]
    assert json.loads(_export(source, selected))["payload"]["findings"][0]["basis"] == "run"
    item["record"].update(world_size=1, ranks=[1], attempts={"1": 2}, step_skipped={"1": True})
    item["guidance"]["location"]["ranks"] = [1]
    _refuse_source(source, selected)


@pytest.mark.parametrize("excluded", ["stopped", "unmeasured", "absent"])
def test_memory_uses_actual_readings_even_when_coverage_includes_other_ranks(tmp_path, excluded):
    from tensorquill import sink
    from test_selected_run_report import _manifest_of, _row, _write
    from tensorquill import evidence_report_runs

    for peer in (0, 2):
        root = tmp_path / str(peer)
        root.mkdir()
        covered = {0, 1, 2} - ({peer} if excluded == "absent" else set())
        compared = covered - {peer}
        stopped = [peer] if excluded == "stopped" else []
        windows = tuple(offline.RankWindow(n, "run", 15 + n, 7, 7, f"file-{n}") for n in sorted(covered))
        for n in reversed(sorted(covered)):
            row = _row("trial", n, 7, 15 + n)
            if n in compared or n in stopped:
                peak = 10 if n == 1 else 1
                row["system"] = {"cuda": {"allocated": 1 << 30, "peak_allocated": peak << 30, "total": 20 << 30}}
            path = root / f"trial.rank{n}.jsonl"
            _write(path, [row])
            if n in stopped:
                assert sink.write_stop_notice(path, run_id="trial", rank=n, attempt=15 + n, reason="sink_error", step=7)
        _manifest_of(root, "trial", world=3)
        src, _ = evidence_report_runs._folder_report(root, *evidence_report_runs._choose(root, "trial"),
                                                     generated_at_utc=AT)
        selected = offline.Occurrence("trial", src["snapshot"]["snapshot_sha256"], windows)
        item, = src["incidents"]
        assert set(item["record"]["peak_allocated"]) == {str(n) for n in compared}
        assert item["record"]["ranks"] == [1]
        raw = _export(src, selected)
        result = offline.read_summary(raw, selected=selected)
        event, = result["payload"]["findings"]
        assert event["kind"] == "memory_imbalance" and event["basis"] == "run" and event["rank"] is None
        assert result["scope"] == sorted(covered) and result["coverage"]["stopped"] == stopped
        narrowed = offline.read_summary(offline.scope_summary(raw, ranks=(1,)), selected=selected)
        assert narrowed["coverage"] == result["coverage"] and narrowed["payload"]["findings"] == []
        peaks = ("incidents", 0, "record", "peak_allocated")
        _refuse_source(_changed(src, (*peaks, str(peer)), 3 << 30), selected)
        _refuse_source(_changed(src, (*peaks, "1"), None), selected)


@pytest.mark.parametrize("detail", ["full", "numbers", "bounded", "not_sent"])
def test_probe_attribution_and_display_scope_are_separate_across_reader_limits(tmp_path, monkeypatch, detail):
    from tensorquill import activation_compare
    from test_activation_compare import CASES, _failed

    bounded = activation_compare.bounded
    if detail == "bounded":
        monkeypatch.setattr(activation_compare, "bounded", lambda result: bounded(result, limit=1))
    elif detail == "not_sent":
        monkeypatch.setattr(activation_compare, "bounded", activation_compare.not_sent)
    elif detail == "numbers":
        def cut_entries(result):
            return bounded(result, limit=len(json.dumps(result).encode()) - 1)

        monkeypatch.setattr(activation_compare, "bounded", cut_entries)

    for missing in ("none", "absent", "failed"):
        root = tmp_path / missing
        root.mkdir()
        declared = {0, 1, 2}
        covered = declared - ({1} if missing == "absent" else set())
        compared = covered - ({1} if missing == "failed" else set())
        expected = [2] if len(compared) == 3 else []
        labels = [] if detail == "not_sent" else sorted(declared if detail == "bounded" else compared)
        rows = [_failed(row) if row["rank"] not in compared else row
                for row in reversed(CASES["three_ranks_one_block_differs_rank_named"]["records"])
                if row["rank"] in covered]
        source, selected = _comparison_report(root, rows, world=3)
        item, = source["incidents"]
        record = item["record"]
        assert record["kind"] == "replica_activation_mismatch" and item["guidance"]["location"]["ranks"] == labels
        assert ("numbers" in record) == (detail in ("full", "numbers"))
        if detail != "not_sent":
            assert record["attribution"].get("outliers", []) == expected
        raw = _export(source, selected)
        doc = offline.read_summary(raw, selected=selected)
        event, = doc["payload"]["findings"]
        assert doc["scope"] == sorted(covered)
        assert event["kind"] == record["kind"] and event["step"] == str(record["step"])
        assert event["basis"] == "run" and event["members"] == [] and event["rank"] is None
        narrower = offline.read_summary(offline.scope_summary(raw, ranks=(0,)), selected=selected)
        assert narrower["coverage"] == doc["coverage"] and narrower["omissions"]["narrowed"] == 1
        for peer in (0, 1, 3, True):
            claimed = {"verdict": "attributed", "outliers": [peer]}
            _refuse_source(_changed(source, ("incidents", 0, "record", "attribution"), claimed), selected)


def test_a_display_group_never_supplies_missing_probe_numbers_or_an_outlier(tmp_path):
    from test_activation_compare import CASES

    rows = [row for row in CASES["three_ranks_one_block_differs_rank_named"]["records"] if row["rank"] != 1]
    source, selected = _comparison_report(tmp_path, rows, world=3)
    probe = source["learning_and_numerics"]["carried"]["activation_across_ranks"]
    probe["differ"]["entries"] = []
    item, = source["incidents"]
    item["record"].pop("numbers")
    item["guidance"]["location"]["ranks"] = [0, 1, 2]
    _seal(source)
    selected = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
    assert offline.read_summary(_export(source, selected), selected=selected)["scope"] == [0, 2]
    for peer in (0, 1, 2, 3):
        _refuse_source(_changed(source, ("incidents", 0, "record", "attribution", "outliers"), [peer]), selected)
    for hit in (item["record"], probe["incidents"][0]):
        hit["attribution"] = {"verdict": "attributed", "outliers": [1]}
    _refuse_source(source, selected)


def test_malformed_probe_containers_and_disagreeing_witnesses_are_refused_before_projection(tmp_path):
    from test_activation_compare import CASES

    source, selected = _comparison_report(tmp_path, CASES["three_ranks_one_block_differs_rank_named"]["records"], 3)
    record = ("incidents", 0, "record")
    probe = ("learning_and_numerics", "carried", "activation_across_ranks")
    entry = (*probe, "differ", "entries", 0)
    witness = (*probe, "incidents", 0)
    no_entries = _changed(source, (*probe, "differ", "entries"), [])
    for blocks in ([], None, {}, "block", [None], [[]]):
        _refuse_source(_changed(no_entries, (*record, "blocks"), blocks), selected)
    block = source["incidents"][0]["record"]["blocks"][0]
    readings = source["incidents"][0]["record"]["numbers"][block]
    subset = {rank: readings[rank] for rank in ("0", "2")}
    for holder in (record, witness):
        _refuse_source(_changed(source, (*holder, "numbers", block), subset), selected)
    other = _changed(source, ("incidents", 0, "guidance", "location", "ranks"), [0, 2])
    other["learning_and_numerics"]["carried"]["activation_across_ranks"]["differ"]["entries"][0].update(
        observed=[0, 2], compared=[0, 2], missing=[1])
    _refuse_source(other, selected)

    for fields, bad in (
        ((*record, "numbers"), {}), ((*record, "numbers"), []),
        ((*record, "numbers", block), {}), ((*record, "numbers", block, "0"), None),
        ((*record, "attribution", "by_block"), []), ((*record, "attribution", "outliers"), [True]),
        ((*witness, "step"), 8), ((*witness, "group"), [0, 2]), ((*witness, "launch"), "elsewhere"),
        ((*witness, "numbers", block, "3"), readings["0"]), ((*witness, "attribution", "outliers"), [1]),
        ((*probe, "incidents"), []), ((*probe, "differ", "entries"), {}), (entry, []),
        ((*entry, "observed"), [0, 1]), ((*entry, "compared"), []), ((*entry, "missing"), [0]),
        ((*entry, "attribution", "outliers"), [1]),
    ):
        _refuse_source(_changed(source, fields, bad), selected)


def test_drift_outliers_agree_with_the_original_replica_observation(tmp_path):
    from test_replica_reader_local_rank_files import CASES

    expected = [1]
    source, selected = _comparison_report(tmp_path, dict(CASES)["drift_on_one_of_three"]["records"], world=3)
    record = source["incidents"][0]["record"]
    assert record["attribution"][0]["outliers"] == expected
    assert json.loads(_export(source, selected))["payload"]["findings"][0]["basis"] == "run"
    for changed in ([0], [True], [2], [], "1"):
        _refuse_source(_changed(source, ("incidents", 0, "record", "attribution", 0, "outliers"), changed), selected)
    for value in (None, {}, [], [False]):
        _refuse_source(_changed(source, ("incidents", 0, "record", "attribution"), value), selected)


def test_a_complete_probe_entry_cannot_move_to_a_foreign_launch_or_contradict_its_observation(tmp_path):
    from test_activation_compare import CASES

    source, selected = _comparison_report(tmp_path, CASES["three_ranks_one_block_differs_rank_named"]["records"], 3)
    path = ("learning_and_numerics", "carried", "activation_across_ranks", "differ", "entries", 0)
    for key, bad in (("group", [0, 1, 3]), ("launch", "another"), ("step", 1000), ("result", "not_compared"),
                     ("can_raise", False), ("blocks_differ", []), ("missing_why", {"2": "not recorded"})):
        _refuse_source(_changed(source, (*path, key), bad), selected)
    _refuse_source(_changed(source, path, {}), selected)


def test_repeated_probe_blocks_keep_each_attribution_when_comparison_detail_is_bounded(tmp_path, monkeypatch):
    from test_activation_compare import CASES, _many_blocks
    from tensorquill import activation_compare

    rows = _many_blocks(CASES["three_ranks_equal"]["records"], 2, None)
    targets = {"blocks.00": 0, "blocks.01": 2}
    for row in rows:
        for block, target in targets.items():
            if row["rank"] == target:
                row["replica_probe"]["blocks"][block]["sig"] = "differs"
    bounded = activation_compare.bounded
    monkeypatch.setattr(activation_compare, "bounded", lambda result: bounded(result, limit=1))
    source, selected = _comparison_report(tmp_path, rows, world=3)
    item, = source["incidents"]
    by_block = item["record"]["attribution"]["by_block"]
    assert {block: row["outliers"] for block, row in by_block.items()} == {k: [v] for k, v in targets.items()}
    event, = offline.read_summary(_export(source, selected), selected=selected)["payload"]["findings"]
    assert event["basis"] == "run" and event["members"] == []
    _refuse_source(_changed(source, ("incidents", 0, "record", "attribution", "by_block", "blocks.00", "outliers"),
                            [2]), selected)


def test_over_cap_does_not_erase_the_reported_probe_gap_or_create_a_fresh_comparison(tmp_path, monkeypatch):
    from tensorquill import activation_compare
    from test_activation_compare import CASES

    monkeypatch.setattr(activation_compare, "bounded", activation_compare.not_sent)
    source, selected = _comparison_report(tmp_path, CASES["three_ranks_one_block_differs_rank_named"]["records"], 3)
    probe = ("learning_and_numerics", "carried", "activation_across_ranks")
    for path, value in ((("not_checked",), {}), (("differ",), {"entries": []}), (("not_sent",), "unknown")):
        _refuse_source(_changed(source, (*probe, *path), value), selected)


def test_empty_block_evidence_is_not_an_observation_even_when_both_copies_agree(tmp_path):
    from test_activation_compare import CASES

    source, selected = _comparison_report(tmp_path, CASES["three_ranks_one_block_differs_rank_named"]["records"], 3)
    probe = ("learning_and_numerics", "carried", "activation_across_ranks")
    source = _changed(source, (*probe, "differ", "entries"), [])
    block = source["incidents"][0]["record"]["blocks"][0]
    for path, bad in ((("numbers", block, "1"), {}), (("blocks",), []), (("blocks",), [block, block]),
                      (("numbers",), None), (("numbers", block), {"0": {}, "1": {}})):
        broken = _changed(source, ("incidents", 0, "record", *path), bad)
        _refuse_source(_changed(broken, (*probe, "incidents", 0, *path), bad), selected)


def test_the_first_raised_probe_can_follow_all_retained_comparison_entries(tmp_path):
    from tensorquill import activation_compare
    from test_activation_compare import CASES, _steps

    first_readable = activation_compare.FULL
    rows = _steps(CASES["three_ranks_one_block_differs_rank_named"]["records"], range(first_readable + 1))
    for row in rows:
        if row["step"] < first_readable:
            row["replica_probe"]["input"] = {"not_read": "probe= is a callable"}
    source, selected = _comparison_report(tmp_path, rows, world=3)
    differ = source["learning_and_numerics"]["carried"]["activation_across_ranks"]["differ"]
    assert differ["entries"] and all(entry["step"] < first_readable for entry in differ["entries"])
    event, = offline.read_summary(_export(source, selected), selected=selected)["payload"]["findings"]
    assert event["kind"] == "replica_activation_mismatch" and event["step"] == str(first_readable)
    assert event["basis"] == "run" and event["members"] == []


def _memory_states(report):
    measurements = report["incidents"][0]["guidance"]["supporting_measurements"]
    index, = [i for i, measurement in enumerate(measurements)
              if measurement["name"] == "kind_checks.memory_imbalance.ranks"]
    return measurements[index], ("incidents", 0, "guidance", "supporting_measurements", index)


@pytest.mark.parametrize("measured,world", [(2, 13), (9, 12), (10, 12), (11, 13)])
def test_checked_peaks_are_the_exact_numeric_prefix_even_when_other_states_are_cut(tmp_path, measured, world):
    from test_selected_run_report import _row

    contributors = {0, world - 1} | set(range(2, measured))
    excluded = set(range(world)) - contributors
    rows = []
    for rank in reversed(range(world)):
        row = _row("trial", rank, 7, 15 + rank)
        if rank in contributors:
            peak = 10 if rank == world - 1 else 1
            row["system"] = {"cuda": {"allocated": 1 << 30, "peak_allocated": peak << 30, "total": 20 << 30}}
        rows.append(row)
    source, selected = _comparison_report(tmp_path, rows, world)
    record = source["incidents"][0]["record"]
    measurement, path = _memory_states(source)
    shown = sorted(contributors)[:10]
    assert set(map(int, record["peak_allocated"])) == contributors and record["ranks"] == [world - 1]
    assert measurement["value"] == {"checked": shown, "not_configured": sorted(excluded)[:10]}
    raw = _export(source, selected)
    full = offline.read_summary(raw, selected=selected)
    assert full["payload"]["findings"][0]["basis"] == "run"
    part = offline.read_summary(offline.scope_summary(raw, ranks=(0,)), selected=selected)
    assert part["payload"]["findings"] == [] and part["coverage"] == full["coverage"]
    _refuse_source(_changed(source, ("incidents", 0, "record", "peak_allocated", str(max(excluded))), 1 << 30),
                   selected)
    for ranks in ([], shown[:-1], list(reversed(shown)), [False, *shown[1:]], [*shown, max(contributors)]):
        _refuse_source(_changed(source, (*path, "value", "checked"), ranks), selected)
    if len(contributors) > len(shown):
        _refuse_source(_changed(source, (*path, "value", "checked"), [*shown[:-1], max(contributors)]), selected)


def _stored_memory(folder, world, contributors, unavailable=(), *, older=False):
    from tensorquill import evidence_report_store
    from test_kind_checks import change_report
    from test_reader_counts_and_check_states import CUDA, HIGH, NO_CUDA, hand_store, steps

    records = {n: steps(2, **(HIGH if n == 1 else CUDA if n in contributors else {}))
               for n in reversed(range(world))}
    windows = tuple(offline.RankWindow(n, "run", 1, 0, 1, f"file-{n}") for n in range(world))
    run = hand_store(folder, records, not_checked={n: [NO_CUDA] for n in unavailable})
    if older:
        change_report(run, world - 1, lambda report: report.pop("kind_checks"))
    report, _ = evidence_report_store._store_document(run, generated_at_utc=AT)
    return report, offline.Occurrence(run.name, report["snapshot"]["snapshot_sha256"], windows)


def test_each_unmeasured_population_has_its_own_sorted_prefix_and_possible_hidden_tail(tmp_path):
    configured = [0, 1]
    unavailable = list(range(11, 22))
    absent = [*range(2, 11), 22, 23]
    src, selected = _stored_memory(tmp_path, 24, configured, unavailable)
    measurement, path = _memory_states(src)
    states = measurement["value"]
    assert states == {"checked": configured, "not_configured": absent[:10], "unavailable": unavailable[:10]}
    raw = _export(src, selected)
    assert offline.read_summary(raw, selected=selected)["payload"]["findings"][0]["kind"] == "memory_imbalance"
    optional = {"source": "kind_checks", "check": "memory_imbalance", "detail": None}
    _refuse_source(_changed(src, ("coverage", "optional_not_configured"), [optional]), selected)
    for key, ranks in (("not_configured", absent), ("unavailable", unavailable),
                       ("not_configured", list(reversed(absent[:10]))), ("not_configured", []),
                       ("not_configured", absent[1:10]), ("not_configured", [*absent[:9], 20]),
                       ("unavailable", [*unavailable[:9], 21]), ("unavailable", [1, *unavailable[:9]])):
        _refuse_source(_changed(src, (*path, "value", key), ranks), selected)
    for bad in ({"checked": configured}, {"not_configured": absent[:10], "unavailable": unavailable[:10]},
                {**states, "unknown": [23]}, {}, [], None):
        _refuse_source(_changed(src, (*path, "value"), bad), selected)


def test_unreported_rank_states_do_not_prove_or_erase_a_memory_reading(tmp_path):
    for variant, ranks, older in (("legacy", [0, 1], True), ("all", [0, 1, 2], False)):
        source, selected = _stored_memory(tmp_path / variant, 3, ranks, older=older)
        measured, path = _memory_states(source)
        assert measured["status"] == "missing" and measured["value"] is None
        raw = _export(source, selected)
        assert offline.read_summary(raw, selected=selected)["payload"]["findings"][0]["basis"] == "run"
        _refuse_source(_changed(source, (*path, "value"), {"checked": ranks}), selected)
        forged = {**measured, "status": "present", "value": {"checked": ranks}}
        _refuse_source(_changed(source, path, forged), selected)
    mixed, selected = _stored_memory(tmp_path / "mixed", 3, [0, 1])
    measured, path = _memory_states(mixed)
    for state in ("missing", "unknown"):
        _refuse_source(_changed(mixed, (*path, "status"), state), selected)
    _refuse_source(_changed(mixed, path[:-1], [measured, measured]), selected)
    failed, selected = _stored_memory(tmp_path / "failed", 3, [0, 1], [2])
    _, path = _memory_states(failed)
    _refuse_source(_changed(failed, (*path, "value", "not_configured"), []), selected)


def test_a_memory_measurement_cannot_conflict_with_its_own_reported_check_state(tmp_path):
    optional, selected = _stored_memory(tmp_path, 3, [0, 1])
    measurement, path = _memory_states(optional)
    assert measurement["value"] == {"checked": [0, 1], "not_configured": [2]}
    assert any(row["check"] == "memory_imbalance" for row in optional["coverage"]["optional_not_configured"])
    _refuse_source(_changed(optional, (*path, "value"), {"checked": [0, 1], "unavailable": [2]}), selected)
    conflicting = {"source": "kind_checks", "check": "memory_imbalance", "reason": "unavailable", "detail": None}
    degraded = _changed(optional, ("coverage", "degraded_required_checks"), [conflicting])
    remaining = [row for row in optional["coverage"]["optional_not_configured"] if row["check"] != "memory_imbalance"]
    _refuse_source(_changed(degraded, ("coverage", "optional_not_configured"), remaining), selected)


def test_two_distinct_physical_histories_can_have_the_same_visible_memory_prefixes(tmp_path):
    tails = []
    for extra in (False, True):
        compared = [*range(10), *([20] if extra else [])]
        source, selected = _stored_memory(tmp_path / str(extra), 21, compared)
        measurement, _ = _memory_states(source)
        tails.append(measurement["value"])
        event, = source["incidents"]
        assert set(map(int, event["record"]["peak_allocated"])) == set(compared)
        data = _export(source, selected)
        assert offline.read_summary(data, selected=selected)["payload"]["findings"][0]["basis"] == "run"
    assert tails[0] == tails[1] == {"checked": list(range(10)), "not_configured": list(range(10, 20))}


def test_a_shown_peak_must_belong_to_the_original_readings_even_when_its_list_is_shortened(tmp_path):
    first, selected = _stored_memory(tmp_path / "first", 13, [*range(10), 12])
    other, alternate = _stored_memory(tmp_path / "other", 13, [*range(1, 12)])
    path = ("incidents", 0, "guidance", "observed", "facts")
    facts = other["incidents"][0]["guidance"]["observed"]["facts"]
    assert any(fact["source_field"] == "peak_allocated.10" for fact in facts)
    for source, selection in ((first, selected), (other, alternate)):
        assert offline.read_summary(_export(source, selection), selected=selection)["scope"] == list(range(13))
    _refuse_source(_changed(first, path, facts), selected)
    affected = next(i for i, fact in enumerate(facts) if fact["source_field"] == "ranks")
    _refuse_source(_changed(other, (*path, affected, "value"), [0]), alternate)
    for field, value in (("observed", {"facts": []}), ("supporting_measurements", []),
                         ("observed", None), ("supporting_measurements", None)):
        partial = _changed(first, ("incidents", 0, "guidance", field), value)
        if value is None:
            del partial["incidents"][0]["guidance"][field]
        _seal(partial)
        selection = selected._replace(revision=partial["snapshot"]["snapshot_sha256"])
        assert offline.read_summary(_export(partial, selection), selected=selection)["scope"] == list(range(13))


def test_the_high_rank_prefix_has_its_own_bound_independent_of_the_measured_ranks(tmp_path):
    from test_selected_run_report import _row

    high = list(range(12, 23))
    rows = []
    for n in reversed(range(25)):
        row = _row("trial", n, 7, 15 + n)
        if n < 23:
            peak = 10 if n in high else 1
            row["system"] = {"cuda": {"allocated": 1 << 30, "peak_allocated": peak << 30, "total": 20 << 30}}
        rows.append(row)
    source, selected = _comparison_report(tmp_path, rows, 25)
    incident, = source["incidents"]
    assert incident["record"]["ranks"] == incident["guidance"]["location"]["ranks"] == high
    facts = incident["guidance"]["observed"]["facts"]
    i = next(i for i, fact in enumerate(facts) if fact["source_field"] == "ranks")
    assert facts[i]["value"] == high[:10]
    measured, path = _memory_states(source)
    assert measured["value"] == {"checked": list(range(10)), "not_configured": [23, 24]}
    raw = _export(source, selected)
    full = offline.read_summary(raw, selected=selected)
    assert full["payload"]["findings"][0]["basis"] == "run"
    part = offline.read_summary(offline.scope_summary(raw, ranks=tuple(high)), selected=selected)
    assert part["coverage"] == full["coverage"] and part["payload"]["findings"] == []
    for shown in (high[1:], high, [], list(reversed(high[:10]))):
        _refuse_source(_changed(source, ("incidents", 0, "guidance", "observed", "facts", i, "value"), shown), selected)
    _refuse_source(_changed(source, (*path, "value", "not_configured"), [23]), selected)


@pytest.mark.parametrize("detail", ["missing", "omitted", "retained"])
def test_a_run_memory_declaration_survives_an_omitted_rank_breakdown(tmp_path, detail):
    source, selected = _stored_memory(tmp_path, 3, [0, 1])
    assert any(row["check"] == "memory_imbalance" for row in source["coverage"]["optional_not_configured"])
    measurement, _ = _memory_states(source)
    if detail == "missing":
        measurement.update(status="missing", value=None)
    if detail == "omitted":
        del source["incidents"][0]["guidance"]["supporting_measurements"]
    _seal(source)
    selected = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
    raw = _export(source, selected)
    full = offline.read_summary(raw, selected=selected)
    assert full["payload"]["findings"][0]["basis"] == "run"
    part = offline.read_summary(offline.scope_summary(raw, ranks=(2,)), selected=selected)
    assert part["payload"]["findings"] == [] and part["coverage"] == full["coverage"]
    _refuse_source(_changed(source, ("incidents", 0, "record", "peak_allocated", "2"), 1 << 30), selected)


@pytest.mark.parametrize("bucket", ["optional_not_configured", "degraded_required_checks"])
def test_a_memory_check_can_have_only_one_run_state_even_without_guidance(tmp_path, bucket):
    from tensorquill import evidence_report_store
    from test_kind_checks import change_report
    from test_reader_counts_and_check_states import CUDA, HIGH, NO_CUDA, hand_store, steps

    unavailable = bucket == "degraded_required_checks"
    run = hand_store(tmp_path, {0: steps(2, **CUDA), 1: steps(2, **HIGH), 2: steps(2)},
                     not_checked={2: [NO_CUDA]} if unavailable else {})
    if unavailable:
        # With no shared check name the reader lists this kind independently of CUDA.
        change_report(run, 2, lambda doc: doc["kind_checks"]["memory_pressure"].pop("check"))
    source, _ = evidence_report_store._store_document(run, generated_at_utc=AT)
    claims = source["coverage"][bucket]
    claim, = (row for row in claims if row["check"] == "memory_imbalance")
    assert claim["source"] == "kind_checks"
    del source["incidents"][0]["guidance"]["supporting_measurements"]
    _seal(source)
    windows = tuple(offline.RankWindow(n, "run", 1, 0, 1, f"part-{n}") for n in range(3))
    selected = offline.Occurrence(run.name, source["snapshot"]["snapshot_sha256"], windows)
    full = offline.read_summary(_export(source, selected), selected=selected)
    assert full["payload"]["findings"][0]["kind"] == "memory_imbalance"
    _refuse_source(_changed(source, ("incidents", 0, "record", "peak_allocated", "2"), 1 << 30), selected)
    _refuse_source(_changed(source, ("coverage", bucket), [claim, claim]), selected)
    other = "optional_not_configured" if unavailable else "degraded_required_checks"
    _refuse_source(_changed(source, ("coverage", other), [claim]), selected)


def test_only_a_declared_run_kind_constrains_memory_when_the_rank_checks_are_unknown(tmp_path):
    source, selected = _stored_memory(tmp_path, 3, [0, 1, 2], older=True)
    assert _memory_states(source)[0]["status"] == "missing"
    independent = {"source": "not_checked", "check": "memory_imbalance", "reason": "no check", "detail": None}
    unrelated = {"source": "kind_checks", "check": "memory_pressure", "reason": "unavailable", "detail": None}
    source["coverage"]["degraded_required_checks"] = [independent, unrelated]
    _seal(source)
    selected = selected._replace(revision=source["snapshot"]["snapshot_sha256"])
    raw = _export(source, selected)
    assert offline.read_summary(raw, selected=selected)["payload"]["findings"][0]["basis"] == "run"
    assert not offline.read_summary(offline.scope_summary(raw, ranks=(0,)), selected=selected)["payload"]["findings"]
    declared = {**independent, "source": "kind_checks"}
    for bucket in ("optional_not_configured", "degraded_required_checks", "warming_up_or_pending"):
        _refuse_source(_changed(source, ("coverage", bucket), [declared]), selected)
    for invalid in ({"check": "memory_imbalance"}, {**independent, "source": []}, None):
        _refuse_source(_changed(source, ("coverage", "degraded_required_checks"), [invalid]), selected)


def test_an_independent_cuda_failure_cannot_supply_an_omitted_run_declaration(tmp_path):
    source, selected = _stored_memory(tmp_path, 3, [0, 1], [2])
    failures = source["coverage"]["degraded_required_checks"]
    assert any(row["source"] == "not_checked" and row["check"] == "cuda" for row in failures)
    assert all(row["check"] != "memory_imbalance" for row in failures)
    complete = _changed(source, ("incidents", 0, "record", "peak_allocated", "2"), 1 << 30)
    _refuse_source(complete, selected)
    for variant in (source, complete):
        measurement, _ = _memory_states(variant)
        measurement.update(status="missing", value=None)
        _seal(variant)
        selection = selected._replace(revision=variant["snapshot"]["snapshot_sha256"])
        raw = _export(variant, selection)
        full = offline.read_summary(raw, selected=selection)
        scoped = offline.read_summary(offline.scope_summary(raw, ranks=(0, 1)), selected=selection)
        assert full["coverage"] == scoped["coverage"] and scoped["omissions"]["narrowed"] == 1
