"""Occurrence and restoration facts supplied by the checkpoint owner."""

from __future__ import annotations

import pytest


def _session():
    import torch

    import tensorquill as tq
    from tensorquill.capture_continuity import CheckpointRecorder

    sink = tq.MemorySink()
    session = tq.init(torch.nn.Linear(1, 1), run_id="resume", layers=(), auto_step=False, sink=sink)
    return session, CheckpointRecorder(session), sink


def test_receipts_keep_producer_order_and_save_position_across_a_later_load():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with session:
        checkpoints.save(11, ordinal=0, group=3, after_step=None)
        checkpoints.save(8, ordinal=1, group=3, after_step=4)
        checkpoints.save(2, ordinal=2, group=3, after_step=4)
        checkpoints.receipt(2, success=False)
        checkpoints.receipt(8, success=True)
        checkpoints.load(9, ordinal=3, group=3, after_step=9, saved_after_step=4,
                         parent=(session.attempt, 0, 8))
        session.step()
    result = read_continuity(sink.records)
    assert not result.omissions and not result.overflow
    assert [(e.event_id, e.ordinal, e.kind, e.after_step, e.receipt) for e in result.events] == [
        (11, 0, "save", None, "pending"), (8, 1, "save", 4, "completed"),
        (2, 2, "save", 4, "failed"), (9, 3, "load", 9, None),
    ]
    load = result.events[-1]
    assert load.saved_after_step == 4
    assert load.parent == (session.attempt, 0, 8)
    assert load.link == "confirmed"


@pytest.mark.parametrize("published", [True, False])
def test_a_receipt_racing_close_can_only_complete_its_own_save(published):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    offered, resume = Event(), Event()
    record = session.record_measurement

    def competing(name, data):
        if published:
            record(name, data)
        offered.set()
        assert resume.wait(10)
        if not published:
            record(name, data)

    with ThreadPoolExecutor(1) as pool, session:
        checkpoints.save(1, ordinal=1, after_step=0, group=3)
        checkpoints.save(2, ordinal=2, after_step=0, group=3)
        status = checkpoints.receipt(2, success=True)
        session.step()
        session.record_measurement = competing
        future = pool.submit(checkpoints.receipt, 1, success=True)
        try:
            assert offered.wait(10)
            session.close()
        finally:
            resume.set()
        assert future.result(timeout=10) == "unconfirmed"
        assert pool.submit(checkpoints.receipt, 1, success=True).result(timeout=10) == "closed"
    assert status == "pending"
    assert [e.receipt for e in read_continuity(sink.records).events] == [
        "completed" if published else "pending", "completed",
    ]


def test_only_an_identified_completed_parent_at_the_saved_position_is_confirmed():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with session:
        checkpoints.save(1, ordinal=0, after_step=None, group=0)
        checkpoints.receipt(1, success=True)
        checkpoints.save(2, ordinal=1, after_step=0, group=0)
        checkpoints.save(3, ordinal=2, after_step=0, group=0)
        checkpoints.receipt(3, success=False)
        for i, (parent, position) in enumerate([
            (1, dict(saved_before_first=True)), (1, dict(saved_after_step=0)), (1, {}),
            (2, dict(saved_after_step=0)), (3, {}), (4, {}), (None, dict(saved_after_step=0)),
        ], start=4):
            checkpoints.load(i, ordinal=i, group=0, after_step=3,
                             parent=None if parent is None else (session.attempt, 0, parent), **position)
        checkpoints.load(11, ordinal=11, group=0, after_step=3, parent=(session.attempt, 0, 12))
        checkpoints.save(12, ordinal=12, after_step=3, group=0)
        checkpoints.receipt(12, success=True)
        session.step()
    loads = [e for e in read_continuity(sink.records).events if e.kind == "load"]
    assert [e.saved_before_first for e in loads] == [True] + [False] * 7
    assert [e.link for e in loads] == [
        "confirmed", "conflict", "confirmed", "pending", "failed", "conflict", "unknown", "conflict",
    ]


def test_conflicts_in_either_identifier_or_receipt_never_choose_a_winner():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with session:
        for event_id, ordinal in [(1, 1), (1, 2), (2, 2), (3, 3), (4, 4), (4, 4)]:
            checkpoints.save(event_id, ordinal=ordinal, after_step=0, group=0)
        for event_id, success in [(3, True), (3, False), (4, True), (4, True), (5, True)]:
            checkpoints.receipt(event_id, success=success)
        session.step()
    result = read_continuity(sink.records)
    assert [(e.event_id, e.receipt) for e in result.events] == [(3, "conflict"), (4, "completed")]
    assert sorted(result.omissions) == ["conflict", "conflict", "conflict", "orphan"]
    assert result == read_continuity(sink.records * 2)


def _matched_pair(session, recorder, *, group=3, remapped=False, parent=True):
    recorder.save(5, ordinal=2, after_step=4, group=3)
    recorder.receipt(5, success=True)
    recorder.load(6, ordinal=3, after_step=9, group=group, saved_after_step=4,
                  parent=(session.attempt, 0, 5) if parent else None, remapped=remapped)


def _observed(**values):
    return dict(source_id=4, boundary_id=19, before_use=True, observed=True, **values)


def test_loaded_is_distinct_from_independently_verified_post_load_content():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with session:
        _matched_pair(session, checkpoints)
        saved = _observed(name_id=15, shape_id=21, dtype_id=1, shard_id=3, algorithm_id=2, fingerprint_id=57)
        for slot in range(4):
            checkpoints.observe(5, "model", saved, slot=slot)
            checkpoints.observe(6, "model", dict(declared=True, present=True, inspected=True, loaded=True), slot=slot)
        for slot, patch in enumerate([{}, dict(fingerprint_id=12), dict(shape_id=20)]):
            checkpoints.observe(6, "model", {**saved, **patch}, slot=slot, post_load=True)
        session.step()
    result = read_continuity(sink.records)
    assert not result.omissions
    save, load = result.events
    assert save.components[0].facts == saved
    assert [(c.component, c.slot, c.result) for c in load.components] == [
        ("model", 0, "verified"), ("model", 1, "mismatch"),
        ("model", 2, "incompatible"), ("model", 3, "unverified"),
    ]
    assert load.components[1].post_load["fingerprint_id"] == 12
    assert load.components[3].facts == dict(declared=True, present=True, inspected=True, loaded=True)
    assert load.components[3].post_load is None


def test_each_reading_requires_its_own_compatible_scope_and_observed_value():
    from tensorquill.evidence_continuity import read_continuity

    tensor = dict(name_id=7, shape_id=3, dtype_id=2, shard_id=7, algorithm_id=4, fingerprint_id=3)
    cases = {
        "model": tensor, "trainable": tensor, "optimizer": dict(tensor, group_id=6),
        "scheduler": tensor, "scaler": tensor, "rng": dict(stream_id=9, algorithm_id=4, fingerprint_id=0),
        "cursor": dict(dataset_id=8, sampler_id=2, epoch=3, partition_id=1, unit_id=5, next_position=42),
        "counter": dict(name_id=6, unit_id=3, value=0), "rate": dict(group_id=6, value=0.003),
        "loss_scale": dict(value=1024.0), "next_step": dict(value=5),
        "settings": dict(name_id=7, algorithm_id=4, fingerprint_id=100),
    }
    session, checkpoints, sink = _session()
    expected = {}
    with session:
        _matched_pair(session, checkpoints)
        for name, values in cases.items():
            saved = _observed(**values)
            for slot, key in enumerate([None, *values]):
                after = saved.copy()
                if key:
                    after[key] += 1
                checkpoints.observe(5, name, saved, slot=slot)
                checkpoints.observe(6, name, {"loaded": True}, slot=slot)
                checkpoints.observe(6, name, after, slot=slot, post_load=True)
                if not key:
                    expected[name, slot] = "verified"
                elif key in ("fingerprint_id", "value", "next_position"):
                    expected[name, slot] = "mismatch"
                else:
                    expected[name, slot] = "incompatible"
        session.step()
    result = read_continuity(sink.records)
    assert not result.omissions
    assert {(c.component, c.slot): c.result for c in result.events[-1].components} == expected


def test_late_unobserved_or_withheld_facts_never_verify_even_equal_readings():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    saved = _observed(stream_id=9, algorithm_id=4, fingerprint_id=0)
    with session:
        _matched_pair(session, checkpoints)
        for slot, change in enumerate([
            {"before_use": False}, {"source_id": 1}, {"boundary_id": 8}, {"observed": False},
            {"redacted": True}, {"refused": True}, {"missing": True}, {"present": False},
            {"inspected": False}, {"algorithm_id": None}, {"stream_id": None}, {"fingerprint_id": None},
        ]):
            checkpoints.observe(5, "rng", saved, slot=slot)
            checkpoints.observe(6, "rng", {"loaded": True}, slot=slot)
            after = {k: v for k, v in {**saved, **change}.items() if v is not None}
            checkpoints.observe(6, "rng", after, slot=slot, post_load=True)
        for slot, field in enumerate(["missing", "refused", "redacted", "unavailable"], start=12):
            checkpoints.observe(5, "rng", saved, slot=slot)
            checkpoints.observe(6, "rng", {field: True}, slot=slot)
            checkpoints.observe(6, "rng", saved, slot=slot, post_load=True)
        session.step()
    result = read_continuity(sink.records)
    assert not result.omissions
    checks = result.events[-1].components
    assert [c.result for c in checks] == ["unverified", "incompatible", "incompatible"] + ["unverified"] * 13
    assert [c.facts for c in checks[-4:]] == [
        {"missing": True}, {"refused": True}, {"redacted": True}, {"unavailable": True},
    ]


def test_a_remap_only_verifies_the_stated_rank_pair_across_an_unreadable_gap():
    from tensorquill.evidence_continuity import read_continuity

    cursor = _observed(dataset_id=8, sampler_id=2, epoch=3, partition_id=1, unit_id=5, next_position=42)
    session, checkpoints, sink = _session()
    with session:
        checkpoints.save(5, ordinal=2, after_step=4, group=3)
        checkpoints.receipt(5, success=True)
        checkpoints.observe(5, "cursor", cursor)
        session.step()
    prior = dict(sink.records[0], attempt=1, rank=2)
    session, checkpoints, sink = _session()
    with session:
        for event_id, (rank, remapped) in enumerate([(2, True), (2, False), (1, True), (2, False)]):
            checkpoints.load(event_id, ordinal=event_id, group=3 if event_id == 3 else 4, after_step=None,
                             saved_after_step=4, parent=(1, rank, 5), remapped=remapped)
            checkpoints.observe(event_id, "cursor", {"loaded": True})
            checkpoints.observe(event_id, "cursor", cursor, post_load=True)
        session.step()
    gap = dict(prior, attempt=2, measurements={})
    result = read_continuity([prior, gap, *sink.records])
    assert result.omissions == ("unreadable",)
    assert [(e.link, e.components[0].result) for e in result.events[1:]] == [
        ("confirmed", "verified"), ("confirmed", "unverified"),
        ("missing", "unverified"), ("confirmed", "unverified"),
    ]
    independent = read_continuity([dict(prior, run_id="other"), *sink.records])
    assert not any(c.result == "verified" for e in independent.events for c in e.components)
    assert independent.omissions


def test_a_changed_group_even_at_the_same_rank_needs_explicit_remapping():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with session:
        _matched_pair(session, checkpoints, group=7)
        facts = _observed(value=5)
        checkpoints.observe(5, "next_step", facts)
        checkpoints.observe(6, "next_step", {"loaded": True})
        checkpoints.observe(6, "next_step", facts, post_load=True)
        session.step()
    assert read_continuity(sink.records).events[-1].components[0].result == "unverified"


def test_contradictory_component_evidence_is_local_to_the_contested_slot():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    good = _observed(value=42, name_id=3, unit_id=5)
    with session:
        _matched_pair(session, checkpoints)
        checkpoints.observe(404, "counter", good)
        for slot, (before, loaded, post) in enumerate([
            ([good], [{"loaded": True}], [good, good]),
            ([good], [{"loaded": False}, {"loaded": True}], [good]),
            ([dict(good, value=12), good], [{"loaded": True}], [good]),
            ([good], [{"loaded": True}], [dict(good, value=12), good]),
            ([good], [{"loaded": True, "name_id": 7}], [good]),
            ([good], [{"loaded": True}], [dict(good, loaded=False)]),
            ([good], [{"loaded": True}], [good]),
        ]):
            for item in before:
                checkpoints.observe(5, "counter", item, slot=slot)
            for item in loaded:
                checkpoints.observe(6, "counter", item, slot=slot)
            for item in post:
                checkpoints.observe(6, "counter", item, slot=slot, post_load=True)
        checkpoints.observe(5, "counter", good, slot=6, post_load=True)
        session.step()
    result = read_continuity(sink.records)
    assert sorted(result.omissions) == ["conflict"] * 3 + ["orphan", "unreadable"]
    assert [c.result for c in result.events[-1].components] == [
        "verified", "unverified", "unverified", "unverified", "incompatible", "unverified", "verified",
    ]
    assert result.events[0].components[-1].post_load is None
    assert result == read_continuity(sink.records * 2)


def test_invalid_or_private_inputs_are_omitted_without_reading_their_values():
    import json
    import warnings

    from tensorquill.evidence_continuity import read_continuity

    class Private:
        touched = False

        def access(self, *args):
            Private.touched = True
            raise AssertionError

        __int__ = __float__ = __repr__ = __bool__ = __eq__ = __hash__ = access

    session, checkpoints, sink = _session()
    with session, warnings.catch_warnings():
        warnings.simplefilter("error")
        secret = "private-checkpoint-folder"
        for reason in [
            checkpoints.observe(1, secret, {"present": True}),
            checkpoints.observe(1, "rng", {secret: 1}),
            checkpoints.observe(1, "rng", {"stream_id": Private()}),
            checkpoints.observe(1, "rng", {"fingerprint_id": secret}),
            checkpoints.observe(1, "rng", {"raw_state": [0, 1, 2]}),
            checkpoints.observe(1, "rate", {"value": float("nan")}),
            checkpoints.observe(1, "counter", {"value": True}),
            checkpoints.observe(1, "counter", {"value": -1}),
            checkpoints.observe(1, "settings", {"name_id": 2**63}),
            checkpoints.save(True, ordinal=2, group=0, after_step=None),
            checkpoints.save(1, ordinal=2, group=0, after_step=Private()),
            checkpoints.receipt(1, success=1),
            checkpoints.load(2, ordinal=1, group=0, after_step=0, parent=Private()),
            checkpoints.load(2, ordinal=1, group=0, after_step=0, parent=(1, 2**31, 3)),
            checkpoints.load(2, ordinal=1, group=0, after_step=0, remapped=True),
            checkpoints.load(2, ordinal=1, group=0, after_step=0, saved_after_step=0, saved_before_first=True),
        ]:
            assert reason == "invalid"
        checkpoints.save(1, ordinal=1, group=0, after_step=0)
        session.step()
    assert not Private.touched
    assert secret not in json.dumps(sink.records)
    result = read_continuity(sink.records)
    assert result.omissions == ("unavailable",) * 16
    assert result.events[0].receipt == "pending"


def test_declared_or_inferred_settings_cannot_supply_an_observed_match():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    facts = _observed(name_id=2, algorithm_id=4, fingerprint_id=16)
    with session:
        _matched_pair(session, checkpoints)
        for slot, item in enumerate([
            dict(facts, observed=False, declared=True),
            dict(facts, observed=False, inferred=True, basis_id=9),
            dict(facts, redacted=True),
        ]):
            checkpoints.observe(5, "settings", item, slot=slot)
            checkpoints.observe(6, "settings", {"loaded": True}, slot=slot)
            checkpoints.observe(6, "settings", item, slot=slot, post_load=True)
        assert checkpoints.observe(6, "settings", {"inferred": True}) == "invalid"
        assert checkpoints.observe(6, "settings", dict(facts, inferred=True, basis_id=7)) == "invalid"
        session.step()
    result = read_continuity(sink.records)
    assert result.omissions == ("unavailable", "unavailable")
    checks = result.events[-1].components
    assert checks[1].post_load["basis_id"] == 9
    assert [c.result for c in checks] == ["unverified"] * 3


def test_redacted_values_never_leave_the_caller_and_legacy_or_scalar_rows_add_no_proof():
    import json

    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with session:
        checkpoints.save(8, ordinal=1, group=3, after_step=4)
        checkpoints.observe(8, "settings", {"redacted": True, "fingerprint_id": 7865483123})
        session.step()
    assert "7865483123" not in json.dumps(sink.records)
    row = sink.records[0]
    save, settings = row["measurements"]["entries"]
    settings["value"][1]["fingerprint_id"] = 123
    packet = dict(row["measurements"], entries=[
        save, settings, dict(save, version=2), dict(save, kind="scalar", value=0),
        dict(save, value=[]), dict(save, value=[dict(save["value"][0], extra=1)]),
        dict(settings, value=[settings["value"][0], {"file": 7}]),
    ])
    legacy = {"step": 4, "checkpoint": {"save": {"after_step": 4}}}
    scalar = dict(row, schema_version=2, record="scalars", seq=0, scalars={})
    result = read_continuity([legacy, scalar, dict(row, measurements=packet)])
    assert result.omissions == ("unreadable",) * 5
    assert [e.event_id for e in result.events] == [8]
    assert result.events[0].components[0].facts == {"redacted": True}
    for field in ("rank", "run_id", "attempt"):
        broken = row.copy()
        del broken[field]
        withheld = read_continuity([broken])
        assert not withheld.events and withheld.omissions


def test_the_last_receipt_cannot_be_invented_after_flush_or_under_queue_pressure():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with session:
        checkpoints.save(0, ordinal=1, group=0, after_step=0)
        session.step()
        session.flush()
        assert checkpoints.receipt(0, success=True) == "pending"
    assert read_continuity(sink.records).events[0].receipt == "pending"

    session, checkpoints, sink = _session()
    with session:
        for i in range(600):
            checkpoints.save(i, ordinal=i, group=0, after_step=0)
        checkpoints.receipt(0, success=True)
        session.step()
    result = read_continuity(sink.records)
    assert result.events[0].receipt == "pending"
    assert result.overflow and len(result.events) + len(result.omissions) + result.overflow == 601


def test_cpu_restart_replays_the_next_draw_and_observations_survive_row_conversion():
    from io import BytesIO
    import json
    import zlib

    import torch

    from tensorquill.capture_continuity import CheckpointRecorder
    from tensorquill.evidence_continuity import read_continuity
    from tensorquill.flight import record_to_row, row_to_record

    def run(enabled):
        generator = torch.Generator().manual_seed(19)

        def stream():
            digest = zlib.crc32(bytes(generator.get_state().tolist()))
            return _observed(stream_id=1, algorithm_id=2, fingerprint_id=digest)

        session, _, sink = _session()
        recorder = CheckpointRecorder(session if enabled else None)
        with session:
            status = recorder.save(2, ordinal=0, group=3, after_step=None)
            assert status == ("pending" if enabled else None)
            saved = stream()
            recorder.observe(2, "rng", saved)
            saved.clear()
            buffer = BytesIO()
            torch.save(generator.get_state(), buffer)
            recorder.receipt(2, success=True)
            expected = torch.rand(4, generator=generator)
            session.step()
            session.flush()
            buffer.seek(0)
            generator.set_state(torch.load(buffer, weights_only=True))
            recorder.load(1, ordinal=1, group=3, after_step=0, saved_before_first=True,
                          parent=(session.attempt, 0, 2))
            recorder.observe(1, "rng", {"loaded": True})
            recorder.observe(1, "rng", stream(), post_load=True)
            actual = torch.rand(4, generator=generator)
            session.step()
        assert torch.equal(expected, actual)
        result = read_continuity(sink.records)
        assert result == read_continuity(row_to_record(record_to_row(row)) for row in sink.records)
        assert result == read_continuity(json.loads(json.dumps(sink.records)))
        if enabled:
            assert result.events[-1].components[0].result == "verified"
        else:
            assert not result.events
        return actual

    assert torch.equal(run(True), run(False))


def test_capture_failure_does_not_replace_training_failures_or_intercept_job_alarms():
    import signal

    from tensorquill.capture_continuity import CheckpointRecorder

    signum = getattr(signal, "SIGUSR1", signal.SIGINT)
    alarm = ValueError("job timeout")

    def interrupt(signum, frame):
        raise alarm

    class Observer:
        attempt, closed = 1, False

        def record_measurement(self, name, data):
            if name == "checkpoint":
                signal.raise_signal(signum)
            raise ValueError("private callback failure")

    observer = CheckpointRecorder(Observer())
    before = signal.signal(signum, interrupt)
    try:
        with pytest.raises(ValueError) as error:
            observer.receipt(-1, success=True)
        assert error.value is alarm
        with pytest.raises(RuntimeError, match="training"):
            try:
                raise RuntimeError("training")
            finally:
                assert observer.receipt(2, success=True) == "capture_failed"
    finally:
        signal.signal(signum, before)


def test_compilation_skips_the_traced_caller_but_keeps_the_worker_receipt():
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with ThreadPoolExecutor(1) as pool, session:
        checkpoints.save(1, ordinal=1, group=3, after_step=0)
        compiled_graphs = []

        def backend(graph, inputs):
            compiled_graphs.append(graph)
            status = pool.submit(checkpoints.receipt, 1, success=True).result(timeout=10)
            assert status == "pending"
            return graph.forward

        def operation(x):
            checkpoints.receipt(1, success=False)
            checkpoints.observe(1, "counter", {"value": x})
            return x + 1

        compiled = torch.compile(operation, backend=backend, fullgraph=True)
        for _ in range(2):
            assert compiled(torch.tensor(3)).item() == 4
        session.step()
    assert len(compiled_graphs) == 1
    result = read_continuity(sink.records)
    assert not result.omissions
    assert result.events[0].receipt == "completed"


def test_unreadable_identities_and_unconfirmed_loads_cannot_prove_restoration():
    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    values = _observed(value=0)
    with session:
        for event_id in (0, 1, 2):
            checkpoints.save(event_id, ordinal=event_id, after_step=0, group=3)
            checkpoints.observe(event_id, "next_step", values)
        checkpoints.receipt(1, success=False)
        checkpoints.receipt(2, success=True)
        for event_id, parent in enumerate([0, 1, 2, None, 33], start=3):
            checkpoints.load(event_id, ordinal=event_id, group=3, after_step=2, saved_after_step=0,
                             parent=None if parent is None else (session.attempt, 0, parent))
            checkpoints.observe(event_id, "next_step", {"loaded": True})
            checkpoints.observe(event_id, "next_step", values, post_load=True)
        session.step()
    assert [e.components[0].result for e in read_continuity(sink.records).events[3:]] == [
        "unverified", "unverified", "verified", "unverified", "unverified",
    ]
    for identity in ("é" * 86, "hidden/name", "\ud800"):
        missing = read_continuity([dict(sink.records[0], run_id=identity)])
        assert not missing.events and missing.omissions


def test_a_contested_event_never_decides_ownership_by_order_of_arrival():
    from itertools import permutations

    from tensorquill.evidence_continuity import read_continuity

    session, checkpoints, sink = _session()
    with session:
        checkpoints.save(1, ordinal=1, group=2, after_step=4)
        checkpoints.load(1, ordinal=2, group=2, after_step=5)
        checkpoints.save(2, ordinal=2, group=2, after_step=4)
        checkpoints.receipt(1, success=True)
        checkpoints.observe(1, "next_step", _observed(value=5))
        checkpoints.observe(1, "next_step", _observed(value=7))
        checkpoints.load(3, ordinal=3, group=2, after_step=6, parent=(session.attempt, 0, 1))
        checkpoints.receipt(1, success=False)
        session.step()
    row = sink.records[0]
    block = row["measurements"]
    entries = block["entries"]
    for order in permutations(entries[:4]):
        for tail, count in [(entries[4:-1], 3), (entries[:3] + entries[4:][::-1], 4)]:
            replay = dict(row, measurements=dict(block, entries=[*order, *tail]))
            result = read_continuity([replay])
            assert [(e.event_id, e.link) for e in result.events] == [(3, "conflict")]
            assert result.omissions == ("conflict",) * count


def test_the_loading_act_needs_its_own_direct_evidence_even_if_the_values_match():
    from tensorquill.evidence_continuity import read_continuity

    reports = [
        {"loaded": True}, {"loaded": True, "observed": True}, {"loaded": True, "observed": False},
        {"loaded": True, "inferred": True, "basis_id": 9},
        {"loaded": True, "observed": False, "inferred": True, "basis_id": 4},
    ]
    session, checkpoints, sink = _session()
    with session:
        _matched_pair(session, checkpoints)
        facts = _observed(stream_id=3, algorithm_id=2, fingerprint_id=28)
        for slot, report in enumerate(reports):
            checkpoints.observe(5, "rng", facts, slot=slot)
            checkpoints.observe(6, "rng", report, slot=slot)
            checkpoints.observe(6, "rng", facts, slot=slot, post_load=True)
        session.step()
    result = read_continuity(sink.records)
    assert not result.omissions
    load = result.events[-1]
    assert load.link == "confirmed"
    assert [c.facts for c in load.components] == reports
    assert [c.result for c in load.components] == [
        "verified", "verified", "unverified", "unverified", "unverified",
    ]


@pytest.mark.parametrize("timing", ["already_stopped", "before_publish", "after_publish"])
def test_a_stop_before_or_during_any_checkpoint_offer_never_promises_a_pending_row(timing):
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    offers = [
        ("save", dict(ordinal=0, group=1, after_step=0)),
        ("receipt", dict(success=True)),
        ("load", dict(ordinal=1, group=1, after_step=None)),
        ("observe", dict(component="rng", facts={"loaded": True})),
        ("observe", dict(component="rng", facts={"stream_id": -1})),
    ]
    for method, options in offers:
        session, checkpoints, sink = _session()
        offer = getattr(checkpoints, method)
        entered, resume = Event(), Event()
        publish = session.record_measurement
        cause = RuntimeError("capture stopped")

        def paused(name, packet):
            if timing == "after_publish":
                publish(name, packet)
            entered.set()
            assert resume.wait(10)
            if timing == "before_publish":
                publish(name, packet)

        with warnings.catch_warnings(record=True) as caught, ThreadPoolExecutor(1) as pool, session:
            warnings.simplefilter("always")
            session.step()
            if timing == "already_stopped":
                session.stop(cause)
                assert offer(1, **options) == "capture_failed"
            else:
                session.record_measurement = paused
                future = pool.submit(offer, 1, **options)
                try:
                    assert entered.wait(10)
                    session.stop(cause)
                finally:
                    resume.set()
                assert future.result(timeout=10) == "unconfirmed"
            assert session.writer_error is not None
            assert offer(1, **options) == "capture_failed"
        assert len(caught) == 1
        assert not sink.records
        assert offer(1, **options) == "closed"


def test_a_worker_observes_a_stop_even_while_the_failure_is_being_detached():
    import warnings
    from concurrent.futures import ThreadPoolExecutor

    offers = []

    class WriterError(RuntimeError):
        def __setattr__(self, name, value):
            if name == "__traceback__" and not offers:
                offers.append(pool.submit(checkpoints.receipt, 1, success=True).result(timeout=10))
            super().__setattr__(name, value)

    session, checkpoints, sink = _session()
    with warnings.catch_warnings(record=True) as caught, ThreadPoolExecutor(1) as pool, session:
        warnings.simplefilter("always")
        checkpoints.save(1, ordinal=0, group=1, after_step=0)
        session.step()
        session.stop(WriterError("failed"))
    assert len(caught) == 1
    assert not sink.records
    assert offers == ["capture_failed"]


def test_an_observer_can_report_a_stop_through_its_public_writer_error():
    from tensorquill.capture_continuity import CheckpointRecorder

    class Observer:
        attempt, closed, writer_error = 1, False, None

        def record_measurement(self, name, data):
            self.writer_error = RuntimeError("capture failed")

    recorder = CheckpointRecorder(Observer())
    assert recorder.receipt(1, success=True) == "unconfirmed"
    assert recorder.receipt(1, success=True) == "capture_failed"
