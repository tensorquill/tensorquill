"""Physical columns and target slots are counted independently in these examples."""
import copy
import json
import warnings

import pytest
import torch

import tensorquill as tq

POSITION = "packed_position_mismatch"
FIRST = "packed_first_token_supervised"
PAD = "packed_padding_supervised"
RESET = {"lengths": [[3, 2]], "position_policy": "reset"}
X = -100


def note(positions=(0, 1, 2, 0, 1), labels=(7, 8, 9, X, 2), packed=RESET, **fields):
    batch = {"input_ids": torch.tensor([[7, 8, 9, 10, 2] + [2] * (len(positions) - 5)]),
             "position_ids": torch.tensor([positions])}
    if labels is not None:
        batch["labels"] = torch.tensor([labels])
    batch.update({key: torch.tensor([value]) for key, value in fields.items()})
    return dict(batch=batch, packed=packed)


def record(tmp_path, *notes):
    path = tmp_path / f"packed{len(list(tmp_path.glob('*.jsonl')))}.jsonl"
    model = torch.nn.Linear(2, 1)
    session = tq.init(model, sink=tq.JsonlSink(path), run_id="packed", every=2, auto_step=False,
                      quiet=True, system=False, heartbeat_seconds=None, stack_seconds=None)
    try:
        for i, kwargs in enumerate(notes):
            session.data([i], **kwargs)
        session.step()
    finally:
        session.close()
    [row] = tq.load_records(path)
    return row


def hits(evidence):
    return {i["kind"]: i for i in evidence["incidents"] if i["kind"].startswith("packed_")}


def gaps(evidence):
    return {g["check"] for g in evidence.get("not_checked", []) if g["check"].startswith("packed_")}


def test_missing_reset_uses_original_lengths(tmp_path):
    row = record(tmp_path, note(), note(range(5)))
    clean, bad = row["data"]["packed"]
    assert clean["position"] == {"checked": 5, "violations": 0, "reasons": []}
    assert bad["position"] == {"checked": 5, "violations": 2, "reasons": []}
    result = tq.build_evidence([row])
    assert set(hits(result)) == {POSITION}
    hit = hits(result)[POSITION]
    assert (hit["step"], hit["attempt"], hit["rank"], hit["mb"], hit["train_mb"]) == (0, row["attempt"], 0, 1, 1)
    assert hit["class"] == "invariant" and hit["violations"] == 2
    assert "reset" in hit["reason"] and result["run_state"]["state"] == "unhealthy"


def test_position_offsets_need_independent_origin(tmp_path):
    policy = {"position_policy": "continuous"}
    independent = dict(policy, offsets=[[0, 3, 5]], offset_source="independent")
    row = record(tmp_path, note(range(5), packed=independent), note(packed=independent),
                 note(range(5), packed=dict(policy, offsets=[[0, 5]], offset_source="positions")),
                 note(packed=policy), note(packed=dict(RESET, lengths=[[3, 0]])),
                 note(packed={"lengths": [[3, 2]]}))
    assert [n["position"]["violations"] for n in row["data"]["packed"]] == [0, 2, 0, 0, 0, 0]
    result = tq.build_evidence([row])
    assert hits(result)[POSITION]["mb"] == 1
    assert result["kind_checks"][POSITION]["value"] == "unavailable"
    assert {"packed_layout_untrusted", "packed_layout_invalid", "packed_layout_missing",
            "packed_policy_unknown"} <= gaps(result)
    discovered = note(range(5), packed=policy)
    discovered["batch"]["seq_lengths"] = [[3, 2]]
    control = tq.build_evidence([record(tmp_path, discovered)])
    assert not hits(control) and not gaps(control)


def test_first_token_is_ineligible(tmp_path):
    control = note()
    bad = note(labels=[7, 8, 9, 10, 2])
    bad["batch"].pop("position_ids")
    result = tq.build_evidence([record(tmp_path, control, bad)])
    assert set(hits(result)) == {FIRST}
    assert hits(result)[FIRST]["mb"] == 1
    assert gaps(result) == {"packed_positions_missing"}
    assert result["kind_checks"][FIRST]["value"] == "checked"


def test_shifted_targets_are_read_once(tmp_path):
    control = note(labels=[7, 8, 9, 10, 2], shift_labels=[8, 9, X, 2, X])
    bad = note(shift_labels=[8, 9, 10, X, X])
    shorter = dict(note(labels=[8, 9, 10, X]), shift_labels=False)
    row = record(tmp_path, control, bad, shorter)
    assert [n["first_token"]["violations"] for n in row["data"]["packed"]] == [0, 1, 1]
    hit = hits(tq.build_evidence([row]))[FIRST]
    assert hit["train_mb"] == 1 and hit["alignment"] == "caller"
    assert hit["total_violations"] == hit["affected_microbatches"] == 2


def padded(labels, side="right", **fields):
    pos = [0, 1, 2, 0, 1, 0, 1] if side == "right" else [9, 9, 0, 1, 2, 0, 1]
    return note(pos, labels, dict(RESET, padding_side=side), **fields)


def test_padding_uses_real_extent(tmp_path):
    normal = padded([7, 8, 9, X, 2, X, X])
    bad = padded([7, 8, 9, X, 2, 2, X])
    left = padded([7, 2, X, 8, 9, X, 2], "left")
    first = padded([7, X, 7, 8, 9, X, 2], "left")
    shifted = padded(None, shift_labels=[8, 9, X, 2, 2, X])
    terminal = note(shift_labels=[8, 9, X, 2, 2])
    row = record(tmp_path, normal, bad, left, first, shifted, terminal)
    assert [(n["padding"]["violations"], n["padding"]["checked"]) for n in row["data"]["packed"]] == [
        (0, 2), (1, 2), (1, 1), (0, 1), (1, 2), (1, 1)]
    result = tq.build_evidence([row])
    assert not gaps(result) and set(hits(result)) == {PAD, FIRST}
    assert hits(result)[PAD]["mb"] == 1 and hits(result)[PAD]["total_violations"] == 4
    assert hits(result)[FIRST]["mb"] == 3 and hits(result)[FIRST]["checked"] == 2


def test_mask_conflict_is_local(tmp_path):
    labels = [7, 8, 9, X, 2, X, X]
    row = record(tmp_path, padded(labels, loss_mask=[1] * 5 + [0, 0]),
                 padded(labels, loss_mask=[1, 1, 1, 0, 1, 1, 0]),
                 padded([*labels[:5], 2, X], attention_mask=[1] * 6 + [0]),
                 padded(None, loss_mask=[1] * 7, attention_mask=[1, 1, 1, 2, 2, 0, 0]))
    a, b, c, d = row["data"]["packed"]
    assert a["first_token"] == dict(checked=0, violations=0, reasons=["packed_target_conflict"])
    assert a["padding"] == dict(checked=2, violations=0, reasons=[])
    assert b["padding"] == dict(checked=1, violations=0, reasons=["packed_target_conflict"])
    assert c["padding"] == dict(checked=1, violations=0, reasons=["packed_padding_conflict"])
    assert d["padding"] == dict(checked=2, violations=2, reasons=[])
    result = tq.build_evidence([row])
    assert {i["mb"] for i in hits(result).values()} == {3}
    assert result["kind_checks"][POSITION]["value"] == "checked"
    assert all(result["kind_checks"][k]["value"] == "unavailable" for k in (FIRST, PAD))


def test_packed_capture_isolated(tmp_path):
    class Broken(dict):
        def get(self, key, default=None):
            if key == "position_policy":
                raise RuntimeError("secret sample")
            return super().get(key, default)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = record(tmp_path, note(packed=Broken()), note(range(5)))
    assert "secret sample" not in json.dumps(row)
    result = tq.build_evidence([row])
    assert hits(result)[POSITION]["mb"] == 1
    assert gaps(result) == {"packed_capture_unavailable"}
    # A device with no readable storage must still be able to construct every reduction.
    from tensorquill import _packed
    from tensorquill.data import DataStep

    device = torch.device("meta")
    batch = note(loss_mask=[1, 1, 1, 0, 1], attention_mask=[1] * 5)["batch"]
    step = DataStep()
    step.add(None, {})
    step.packed.append(_packed.measure({k: v.to(device) for k, v in batch.items()}, RESET, True, X, 0, 0,
                                       device, lambda error: False))
    assert step.snapshot() is step
    pending = step.deferred_tensors()
    assert pending and all(t.device == device and t.ndim == 0 for _, _, t in pending)
    assert step.finalize({})["packed"][0]["position"]["reasons"] == ["packed_capture_unavailable"]
    resolved = {(mb, key): 0 for mb, key, _ in pending}
    resolved[0, "packed.position.violations"] = 2
    resolved[0, "packed.first_token.checked"] = 1
    for _ in range(2):
        [saved] = step.finalize(resolved)["packed"]
        assert saved["position"] == dict(checked=5, violations=2, reasons=[])
        assert saved["first_token"] == dict(checked=1, violations=0, reasons=[])
        saved["position"].clear()


def test_partial_note_keeps_other_findings(tmp_path):
    unknown = note(packed={"position_policy": "reset"})
    bad = note(range(5), labels=[7, 8, 9, 10, 2])
    row = record(tmp_path, note(packed=None), unknown, bad)
    result = tq.build_evidence([row])
    assert gaps(result) == {"packed_layout_missing", "packed_padding_unknown", "packed_note_missing"}
    missing = [g for g in result["not_checked"] if g["check"] == "packed_note_missing"]
    assert {(g["mb"], g["train_mb"]) for g in missing} == {(0, 0)}
    mixed = copy.deepcopy(row)
    mixed["data"]["batches"] += 1
    for saved in mixed["data"]["packed"]:
        saved["mb"] += 1
    mixed_gaps = tq.build_evidence([mixed])["not_checked"]
    assert {g["mb"] for g in mixed_gaps if g["check"] == "packed_note_missing"} == {None}
    assert set(hits(result)) == {POSITION, FIRST}
    assert all(hit["train_mb"] == 2 for hit in hits(result).values())
    assert all(result["kind_checks"][kind]["records"] == 1 for kind in (POSITION, FIRST, PAD))
    partial = padded([7, 8, 9, X, 2, 2, X], attention_mask=[1] * 5 + [0, 0])
    partial["packed"] = {"position_policy": "reset"}
    assert set(hits(tq.build_evidence([record(tmp_path, partial, unknown)]))) == {PAD}
    result = tq.build_evidence([dict(row, microbatches=4, microbatches_noted=3)])
    assert set(hits(result)) == {POSITION, FIRST}
    assert {g["occurrences"] for g in result["not_checked"] if g["check"] == "packed_note_missing"} == {2}


def test_corrupt_counts_cannot_hide_independent_checks(tmp_path):
    row = record(tmp_path, note(range(5)), note(shift_labels=[8, 9, 10, X, X]))
    notes = row["data"]["packed"]
    for malformed in ({"reasons": ["packed_targets_missing"]}, {"unexpected": 1},
                      {"reasons": ["packed_capture_unavailable", "packed_layout_missing"]}):
        damaged = copy.deepcopy(row)
        damaged["data"]["packed"][0]["position"].update(malformed)
        result = tq.build_evidence([damaged])
        assert gaps(result) == {"packed_record_invalid"} and set(hits(result)) == {FIRST}
    damaged = copy.deepcopy(row)
    damaged["data"]["packed"] = [None, None]
    malformed = tq.build_evidence([damaged])
    assert gaps(malformed) == {"packed_record_invalid"}
    assert {g["occurrences"] for g in malformed["not_checked"] if g["check"] == "packed_record_invalid"} == {1}
    notes[0]["padding"]["checked"] = True
    notes[1]["position"]["reasons"] = ["untrusted text"]
    result = tq.build_evidence([row])
    assert gaps(result) == {"packed_record_invalid"}
    assert set(hits(result)) == {POSITION, FIRST}
    assert "untrusted text" not in json.dumps(result)
    partial = copy.deepcopy(row)
    del partial["data"]["packed"][1]["position_policy"]
    result = tq.build_evidence([partial])
    assert hits(result)[FIRST]["position_policy"] is None
    assert gaps(result) == {"packed_record_invalid"}
    notes[0]["train_mb"] = 1
    result = tq.build_evidence([row])
    assert "packed_identity_invalid" in gaps(result) and not hits(result)


def test_packed_batch_read_failure_does_not_escape(tmp_path):
    class BrokenBatch(dict):
        def get(self, key, default=None):
            if key == "labels":
                raise RuntimeError("private data")
            return super().get(key, default)

    value = note(range(5))
    value["batch"] = BrokenBatch(value["batch"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = record(tmp_path, value, note())
    result = tq.build_evidence([row])
    assert "private data" not in json.dumps(row)
    assert gaps(result) == {"packed_capture_unavailable"}
    assert hits(result)[POSITION]["violations"] == 2


def test_packed_prefixes_and_rollback(tmp_path):
    from tensorquill import evidence as ev

    clean = record(tmp_path, note())
    bad = record(tmp_path, note(range(5)), note(labels=None))
    rows = [dict(clean, attempt=101, step=0), dict(bad, attempt=101, step=1, step_skipped=True),
            dict(bad, attempt=101, step=900, schema_version=2, record="scalars", seq=0, scalars={"x": 1.}),
            dict(clean, attempt=77, step=1)]
    judge = ev.RankJudge()
    for end, row in enumerate(rows, 1):
        if judge.feed([row]) == "start_over":
            judge = ev.RankJudge()
            judge.feed(rows[:end])
        expected = tq.build_evidence(rows[:end])
        assert judge.evidence() == expected
        replay = ev.RankJudge()
        replay.feed_all(lambda: iter([rows[:1], rows[1:end]]))
        assert replay.evidence() == expected
        if end in (2, 3):
            hit = hits(expected)[POSITION]
            assert hit["step"] == 1 and hit["attempt"] == 101 and hit["step_skipped"]
            hits(judge.evidence())[POSITION].clear()
            assert hits(judge.evidence())[POSITION]["violations"] == 2
    assert not hits(expected) and not gaps(expected)
    old = dict(clean, data={"batches": 1})
    assert all(tq.build_evidence([old])["kind_checks"][k]["value"] == "not_configured" for k in (POSITION, FIRST, PAD))


def test_packed_readers_keep_the_affected_note(tmp_path):
    from tensorquill import evidence as ev, judge, mcp_server

    row = record(tmp_path, note(), note(range(5)))
    path = tmp_path / "packed.rank0.jsonl"
    path.write_text(json.dumps(row) + "\n")
    result = tq.build_evidence(path)
    report = judge.report_from_evidence(result, attempt=row["attempt"], last_step=0, steps=1)
    for text in (report["incidents"][0]["sentence"], ev.incident_summary(result)):
        assert all(word in text for word in ("rank 0", "step 0", "microbatch 1", str(row["attempt"]), "reset"))
    target = tmp_path / "packed.evidence.json"
    updates = []
    ev.watch(path, target, polls=1, on_update=lambda fresh, _: updates.append(fresh))
    assert hits(updates[0]) == hits(result)
    source = mcp_server.Source(target)
    detail = mcp_server.get_incident(source, {"id": POSITION + "@0"})
    assert detail["incident"] == hits(result)[POSITION]
    from tensorquill import compare

    later = tq.build_evidence([record(tmp_path, note(range(5)))])
    later["incidents"][0].update(attempt=202, step=4)
    compared = compare.compare_incidents([{"evidence": e, "read_from": {}} for e in (result, later)], ["A", "B"])
    [entry] = compared["entries"]
    assert entry["kind"] == POSITION and entry["in"] == ["A", "B"]
    assert entry["first_step"] == {"A": 0, "B": 4}
    assert entry["where"]["A"]["train_mb"] == 1 and entry["where"]["B"]["train_mb"] == 0
    assert entry["where"]["B"]["attempt"] == 202
    [listed] = mcp_server.list_incidents(source, {})["incidents"]
    assert listed["where"]["mb"] == listed["where"]["train_mb"] == 1
    assert listed["where"]["attempt"] == row["attempt"]
    for kind in (POSITION, FIRST, PAD):
        incident = dict(hits(result)[POSITION], kind=kind)
        assert compare.incident_identity(incident) == compare.incident_identity(
            dict(incident, rank=7, attempt=202, step=4, mb=3, train_mb=2, violations=1))
    folder = tmp_path / "packed" / "rank=0"
    part = folder / f"attempt={row['attempt']}"
    part.mkdir(parents=True)
    (part / "part-00000000-00000000.parquet").touch()
    report["checked"].remove(POSITION)
    (folder / "incidents.json").write_bytes(judge.report_body(report))
    assert ev.read_server_report(folder)["state"] == "unusable"


def test_packed_real_store_and_duplicate_delivery(tmp_path, monkeypatch):
    from _judge_harness import HAS_BINARY, HAS_PYARROW, Served, judged
    from tensorquill import flight
    from test_scalar_store_seams import _Server
    from test_judge_worker import _rank_differences

    if not (HAS_BINARY and HAS_PYARROW):
        pytest.skip("needs the server binary and pyarrow")
    monkeypatch.delenv("TENSORQUILL_TOKEN", raising=False)
    records = tmp_path / "records"
    records.mkdir()
    faulty = padded([7, 8, 9, 10, 2, 2, X])
    faulty["batch"]["position_ids"] = torch.arange(7).view(1, 7)
    row = record(records, note(), faulty, note(packed={"position_policy": "reset"}))
    path = next(records.glob("*.jsonl")).rename(records / "packed.rank0.jsonl")
    store = tmp_path / "flight"
    server = _Server(store)
    try:
        for delivery in range(2):
            if delivery:
                flight.offset_path(path).unlink()
            assert flight.send_file(path, server.endpoint, "packed", 0, timeout=60)
    finally:
        server.close()
    empty = tmp_path / "empty"
    empty.mkdir()
    for origin, destination in ((empty, store), (records, tmp_path / "folder")):
        served = Served(tmp_path, origin, destination)
        try:
            served.wait_for(lambda: judged(served.store, "packed", {0: 0}), "packed note judged")
            [stored] = tq.load_records(destination / "runs/packed", all_attempts=True)
            assert stored["data"] == row["data"]
            assert _rank_differences(served, "packed", 0, path) == []
            report = served.get("/v1/runs/packed/ranks/0/report")[1]
            assert set(hits(report)) == {POSITION, FIRST, PAD}
            assert all(i["mb"] == i["train_mb"] == 1 for i in hits(report).values())
            assert gaps(report) == {"packed_layout_missing", "packed_padding_unknown"}
        finally:
            assert served.stop() == 0, served.said()


def test_phase_rank_and_attempt_are_local(tmp_path):
    from tensorquill import evidence as ev
    from tensorquill.trigger import Trigger

    sinks = [tq.MemorySink(), tq.MemorySink()]
    with tq.init(torch.nn.Linear(2, 1), run_id="packed", sink=sinks[0], auto_step=False) as a, \
            tq.init(torch.nn.Linear(2, 1), run_id="packed", sink=sinks[1], auto_step=False) as b:
        a.data([1], **note())
        with a.phase("eval"):
            a.data([2], **note(range(5)))
        with b.not_a_step():
            b.data([0], **note(range(5)))
        b.data([0], **note())
        a.data([3], **note(packed={"position_policy": "reset"}))
        a.data([4], **note(range(5), labels=[7, 8, 9, 10, 2]))
        b.step()
        a.step(skipped=True)
    one = tq.build_evidence([dict(sinks[0].records[0], rank=1, attempt=101)])
    other = tq.build_evidence([dict(sinks[1].records[0], rank=0, attempt=202)])
    assert not hits(other) and not gaps(other)
    assert set(hits(one)) == {POSITION, FIRST}
    assert all((i["mb"], i["train_mb"], i["step_skipped"]) == (3, 2, True) for i in hits(one).values())
    groups = ev.combine_rank_evidence({0: other, 1: one})["incident_groups"]
    assert {(g["incident"]["attempt"], g["incident_rank"]) for g in groups if g["kind"] in hits(one)} == {(101, 1)}
    assert {u["kind"] for u in Trigger(command="unused")._collect(one, None)} >= {POSITION, FIRST}


def test_unavailable_inputs_do_not_override_other_comparisons(tmp_path):
    class NoFallback(dict):
        def get(self, key, default=None):
            if key == "tokens":
                raise AssertionError("fallback is unnecessary")
            return super().get(key, default)

    direct, fallback = note(range(5)), note(range(5))
    direct["batch"] = NoFallback(direct["batch"])
    fallback["batch"].update(input_ids=None, tokens=fallback["batch"]["input_ids"])
    for saved in record(tmp_path, direct, fallback)["data"]["packed"]:
        assert saved["position"] == dict(checked=5, violations=2, reasons=[])
    wrong = note(labels=[7, 8, 9, 10, 2])
    wrong["batch"]["position_ids"] = torch.ones(1, 5)
    mask = note(loss_mask=[1, 1, 1, 2, 1])
    no_shift = note(shift_labels=[8, 9, 10, 2, X])
    no_shift["batch"]["shift_labels"] = None
    unknown = dict(note(), shift_labels=None)
    row = record(tmp_path, wrong, mask, no_shift, unknown, note(attention_mask=[0., 0., 0., 0., 0.]))
    a, b, c, d, e = row["data"]["packed"]
    assert a["position"]["reasons"] == ["packed_positions_invalid"]
    assert a["first_token"]["violations"] == 1
    for item in b, c, d:
        assert item["first_token"]["reasons"] == ["packed_targets_invalid"]
        assert item["position"]["checked"] == 5
    assert e["padding"]["reasons"] == ["packed_attention_invalid"]
    assert set(hits(tq.build_evidence([row]))) == {FIRST}


def test_partial_rows_keep_measurable_sites(tmp_path):
    value = note(range(5), labels=[7, 8, 9, 10, 2])
    value["batch"] = {k: v.repeat(2, 1) for k, v in value["batch"].items()}
    row = record(tmp_path, value)
    [item] = row["data"]["packed"]
    assert item["position"] == dict(checked=5, violations=2, reasons=["packed_layout_missing"])
    assert item["first_token"] == dict(checked=1, violations=1, reasons=["packed_layout_missing"])
    assert item["padding"]["reasons"] == ["packed_padding_unknown"]
    assert set(hits(tq.build_evidence([row]))) == {POSITION, FIRST}


def test_only_the_planted_slot_adds_cross_entropy(tmp_path):
    logits = torch.zeros(1, 5, 16)
    control = note()
    fn = torch.nn.functional.cross_entropy
    for labels, started in (([7, 8, 9, X, 2], False), ([7, 8, 9, 10, 2], True)):
        batch = note(labels=labels)
        losses = fn(logits[:, :-1].flatten(0, 1), batch["batch"]["labels"][0, 1:], reduction="none")
        assert (losses > 0).tolist() == [True, True, started, True]
        result = tq.build_evidence([record(tmp_path, control, batch)])
        assert (FIRST in hits(result)) == started


def test_failed_pinned_copy_skips_packed_device_counts(monkeypatch):
    from tensorquill import capture, capture_transfer
    from test_pinned_flush import FakeCopies

    # The stand-in exposes one ordinary and one packed device reduction to the same flush.
    class Note:
        def deferred_tensors(self):
            return [(0, "loss_tokens", torch.tensor(3)), (0, "packed.position.violations", torch.tensor(101))]

        def finalize(self, resolved):
            return resolved

    original = capture._cpu_copy
    reads = []

    def blocking(part):
        reads.extend(part.tolist())
        return original(part)

    monkeypatch.setattr(capture, "_cpu_copy", blocking)
    for failure in ("fail_buffer", "fail_copy"):
        copier = FakeCopies(**{failure: lambda _: True})
        monkeypatch.setattr(capture, "_pinned_backend", lambda device: copier)
        with tq.init(torch.nn.Linear(1, 1), pinned_flush=True, quiet=True, sink=tq.MemorySink()) as session:
            moves = capture_transfer._Moves()
            gathered = capture_transfer._data_gather([Note()], moves)
            with pytest.warns(RuntimeWarning, match="pinned"):
                transferred = session._launch(moves)
            assert reads == [3]
            reads.clear()
            assert capture_transfer._data_settle(gathered, transferred.take(None)) == [{(0, "loss_tokens"): 3}]


def test_corrupt_metadata_is_local_to_the_dependent_comparison(tmp_path):
    faulty = padded([7, 8, 9, 10, 2, 2, X])
    faulty["batch"]["position_ids"] = torch.arange(7).view(1, 7)
    row = record(tmp_path, faulty)
    skipped = hits(tq.build_evidence([dict(row, step_skipped="false")]))
    assert all(i["step_skipped"] is None for i in skipped.values())
    for key, kept in (("position_policy", {FIRST, PAD}), ("alignment", {POSITION})):
        broken = copy.deepcopy(row)
        broken["data"]["packed"][0][key] = "malformed"
        result = tq.build_evidence([broken])
        assert set(hits(result)) == kept and gaps(result) == {"packed_record_invalid"}
        assert "malformed" not in json.dumps(hits(result))


def test_ambiguous_note_order_does_not_invent_missing_notes(tmp_path):
    row = record(tmp_path, *[note(range(5)) for _ in range(4)])
    notes = row["data"]["packed"]
    for order in ([2, 3, 0, 1], [0, 0, 1, 2, 3]):
        row["data"]["packed"] = [notes[i] for i in order]
        result = tq.build_evidence([row])
        assert gaps(result) == {"packed_identity_invalid"}
        assert all(g["occurrences"] == 1 for g in result["not_checked"] if g["check"] == "packed_identity_invalid")
        if order[0] == 2:
            assert not hits(result)
        else:
            assert hits(result)[POSITION]["mb"] == 1


def test_reading_occupancy_is_independent_of_labels(tmp_path):
    class NoAttention(dict):
        def get(self, key, default=None):
            if key == "attention_mask":
                raise ValueError
            return super().get(key, default)

    first = note(labels=[7, 8, 9, 10, 2])
    first["batch"] = NoAttention(first["batch"])
    missing = note(labels=None, attention_mask=[0, 1, 1, 0, 1])
    row = record(tmp_path, first, missing)
    a, b = row["data"]["packed"]
    assert a["first_token"] == dict(checked=1, violations=1, reasons=[])
    assert a["padding"]["reasons"] == ["packed_capture_unavailable"]
    assert b["padding"]["reasons"] == ["packed_targets_missing", "packed_attention_invalid"]


def test_surviving_layout_source_still_proves_the_second_row(tmp_path):
    batch = note()["batch"]
    batch = {k: v.repeat(2, 1) for k, v in batch.items()}
    batch["position_ids"][1] = torch.arange(5)
    for lengths, offsets in (([[3, 2]] * 2, [[0, 3, 5]]), ([[3, 2]], [[0, 3, 5]] * 2)):
        packed = dict(RESET, lengths=lengths, offsets=offsets, offset_source="independent")
        row = record(tmp_path, dict(batch=batch, packed=packed))
        [note_data] = row["data"]["packed"]
        assert note_data["position"] == dict(checked=10, violations=2, reasons=[])
        assert note_data["source"] == "both"
    packed = dict(RESET, offsets=[[0, 2, 5]], offset_source="independent")
    result = tq.build_evidence([record(tmp_path, note(packed=packed))])
    assert "packed_layout_invalid" in gaps(result) and not hits(result)


def test_disabled_and_stopped_sessions_ignore_packed_declarations():
    reads = []

    class Trap(dict):
        def get(self, key, default=None):
            reads.append(key)
            raise AssertionError

    for enabled in (False, True):
        session = tq.init(torch.nn.Linear(1, 1), enabled=enabled, sink=tq.MemorySink(), quiet=True)
        if enabled:
            with pytest.warns(RuntimeWarning):
                session._stop(RuntimeError("sink stopped"), "write", "sink_error")
        try:
            session.data(batch=Trap(), packed=Trap())
        finally:
            session.close()
        session.data(batch=Trap(), packed=Trap())
    assert reads == []


def test_batch_capture_preserves_job_signal_exceptions():
    import signal

    def timeout(*_):
        raise TimeoutError("training deadline")

    class Interrupt(dict):
        def get(self, name, default=None):
            if name == key:
                signal.raise_signal(signal.SIGUSR1)
            return super().get(name, default)

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True) as session:
        previous = signal.signal(signal.SIGUSR1, timeout)
        try:
            for key in ("labels", "position_policy", "position_ids", "loss_mask", "attention_mask"):
                with pytest.raises(TimeoutError, match="training deadline"):
                    session.data([0], batch=Interrupt(note()["batch"]), packed=Interrupt(RESET),
                                 input_tokens=None if key == "labels" else 5)
            key = "revision"
            for metadata in ({"dataset": Interrupt(revision="r")},
                             {"batch_ref": {"dataset": Interrupt(revision="r")}}):
                with pytest.raises(TimeoutError, match="training deadline"):
                    session.data([0], **metadata)
        finally:
            signal.signal(signal.SIGUSR1, previous)
        session.data([1], **note())
        session.step()
    [row] = sink.records
    assert row["data"]["batches"] == row["data"]["train_batches"] == 1
    assert row["data"]["packed"][0]["mb"] == 0


def test_missing_inputs_report_independent_gaps(tmp_path):
    item = note(packed={}, labels=None)
    del item["batch"]["position_ids"]
    [saved] = record(tmp_path, item)["data"]["packed"]
    assert saved["position"]["reasons"] == ["packed_layout_missing", "packed_policy_unknown",
                                              "packed_positions_missing"]
    assert saved["first_token"]["reasons"] == ["packed_layout_missing", "packed_targets_missing"]
    assert saved["padding"]["reasons"] == ["packed_targets_missing", "packed_padding_unknown"]


def test_unsafe_devices_leave_only_the_dependent_comparisons_unavailable(tmp_path):
    for key in ("loss_mask", "attention_mask"):
        item = dict(note(), input_tokens=5)
        item["batch"][key] = torch.ones(1, 5, device="meta", dtype=torch.long)
        [saved] = record(tmp_path, item)["data"]["packed"]
        assert saved["padding"]["reasons"] == ["packed_capture_unavailable"]
        assert saved["first_token"]["reasons"] == (["packed_capture_unavailable"] if key == "loss_mask" else [])
        assert saved["position"]["checked"] == 5


def test_unread_note_ownership_and_gap_summaries(tmp_path):
    from tensorquill import evidence as ev
    from tensorquill.flight_rows import COLUMNS_NOT_READ, ColumnsNotRead

    row = record(tmp_path, note(range(5)), note(packed=None))
    bad = dict(row)
    bad[COLUMNS_NOT_READ] = ColumnsNotRead(extra_json="invalid")
    result = tq.build_evidence([bad])
    assert not hits(result) and not gaps(result)
    assert all(result["kind_checks"][kind]["value"] == "unavailable" for kind in (POSITION, FIRST, PAD))
    summary = ev.incident_summary(tq.build_evidence([row]))
    for kind in (POSITION, FIRST, PAD):
        assert f"Not checked (packed_note_missing, {kind})" in summary


def test_failed_layout_or_occupancy_read_keeps_independent_padding_sites(tmp_path):
    class Broken(dict):
        def get(self, key, default=None):
            if key == unavailable:
                raise ValueError
            return super().get(key, default)

    for unavailable in ("attention_mask", "seq_lengths"):
        if unavailable == "attention_mask":
            item = note(shift_labels=[8, 9, X, 2, 7])
        else:
            item = note(labels=[7, 8, 9, X, 2], packed={"position_policy": "reset"},
                        attention_mask=[1, 1, 1, 1, 0])
        item.update(input_tokens=5, batch=Broken(item["batch"]))
        row = record(tmp_path, item)
        saved = row["data"]["packed"][0]
        expected = ["packed_capture_unavailable"]
        if unavailable == "seq_lengths":
            assert saved["first_token"]["reasons"] == saved["position"]["reasons"] == expected
            expected = []
        assert saved["padding"] == dict(checked=1, violations=1, reasons=expected)
        assert set(hits(tq.build_evidence([row]))) == {PAD}
