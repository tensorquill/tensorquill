"""Explicit training summaries alongside the actual training and scalar records."""

import json

import pytest
import torch

import tensorquill as tq


def test_only_the_consuming_update_owns_a_carried_tail():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs
    from tensorquill.flight import record_to_row, row_to_record

    model, sink = torch.nn.Linear(1, 1), tq.MemorySink()
    draw = dict(loader=3, batch=7, origin_pass=9)
    with tq.init(model, sink=sink, run_id="carry", every=8, auto_step=False, quiet=True) as session:
        inputs = TrainingInputs(session.record_measurement)
        inputs.microbatch(dict(draw, consumed=False, pending=True))
        inputs.microbatch(dict(draw, batch=8, consumed=False, dropped=True))
        session.step()
        inputs.microbatch(dict(draw, observed_step=1, group=12, mb=0, epoch=10,
                               consumed=True, carried=True, rows=1, examples=2))
        for mb in range(1, 4):
            inputs.microbatch(dict(loader=3, batch=mb - 1, origin_pass=10, epoch=10, observed_step=1,
                                   group=12, mb=mb, consumed=True, rows=2))
        session.step(microbatches=4)
    attached = [read_training_inputs(row_to_record(record_to_row(row))) for row in sink.records]
    trained = [mb for facts in attached for mb in facts.microbatches]
    assert [(m["observed_step"], m["group"], m["mb"], m["origin_pass"], m["batch"], m["rows"])
            for m in trained] == [(1, 12, 0, 9, 7, 1), (1, 12, 1, 10, 0, 2),
                                  (1, 12, 2, 10, 1, 2), (1, 12, 3, 10, 2, 2)]
    assert trained[0]["carried"] is True and trained[0]["examples"] == 2
    assert [tail for facts in attached for tail in facts.tails] == [
        dict(draw, consumed=False, pending=True), dict(draw, batch=8, consumed=False, dropped=True)]
    assert not any(facts.omissions for facts in attached)


def test_packed_supervision_and_source_mass_survive_buffer_reuse(tmp_path):
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    path = tmp_path / "counts.jsonl"
    model = torch.nn.Linear(1, 1)
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]]),
             "position_ids": torch.tensor([[0, 1, 2, 0, 1, 2, 0, 0]]),
             "labels": torch.tensor([[-100, 2, 3, -100, -100, 6, -100, -100]]),
             "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]])}
    base = dict(consumed=True, dataset=5, split=1, revision=3, partition=2, window=10, plan=1,
                observed_step=0, group=2, rows=1, packed=True, shifted=True, boundaries=True,
                ignore_index=-100, slots=8)
    with tq.init(model, sink=tq.JsonlSink(path), auto_step=False, run_id="counts", quiet=True) as session:
        inputs = TrainingInputs(session.record_measurement)
        session.data(batch=batch, packed=dict(lengths=[[3, 3]], position_policy="reset", padding_side="right"))
        facts = dict(base, mb=0, examples=2, sequences=2, padding=2, non_padding=6,
                     eligible=4, supervised=3, unknown_source=0, weight=0.5)
        sources, lengths = {8: 6}, {3: 2}
        assert inputs.microbatch(facts, sources=sources, lengths=lengths) is None
        sources.clear()
        lengths.clear()
        facts.clear()
        batch["labels"].fill_(-100)
        inputs.microbatch(dict(base, mb=1, padding=5, non_padding=3, sequences=1,
                               eligible=2, supervised=0, unknown_source=3), lengths={3: 1})
        inputs.microbatch(dict(base, mb=2, padding=4, non_padding=4, eligible=0))
        session.step(microbatches=3)
    row, = tq.load_records(path)
    result = read_training_inputs(row)
    assert not result.omissions
    first, empty, missing = result.microbatches
    assert first == dict(base, mb=0, examples=2, sequences=2, padding=2, non_padding=6, eligible=4,
                         supervised=3, unknown_source=0, weight=0.5, sources={8: 6}, lengths={3: 2})
    assert row["data"]["loss_tokens"] == first["supervised"]
    packed, = row["data"]["packed"]
    assert packed["train_mb"] == first["mb"] and packed["position"]["checked"] == 6
    assert empty["supervised"] == 0 and empty["unknown_source"] == 3
    assert missing["eligible"] == 0 and "supervised" not in missing


def test_an_optimizer_report_cannot_fill_a_missing_skip_or_backward_contribution():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    sink, model = tq.MemorySink(), torch.nn.Linear(1, 1)
    rates = [dict(rate_index=0, group_id=7, optimizer=3), dict(rate_index=1, group_id=8, optimizer=4)]
    with tq.init(model, sink=sink, run_id="objective", auto_step=False, quiet=True) as session:
        inputs = TrainingInputs(session.record_measurement)
        for step, skipped in enumerate(((False, False), (True, True), (False, True), (False, None))):
            reports = [dict(optimizer=3 + i, reporter=2, skipped=flag) for i, flag in enumerate(skipped)
                       if flag is not None]
            for contribution in ([.75, 1.25] if step != 3 else [.75]):
                session.record_training_loss(contribution)
            assert inputs.update(dict(observed_step=step, group=step + 1, expected_optimizers=2,
                                      expected_contributions=2, scale_before=True, flushed=False),
                                 outcomes=reports, rates=rates) is None
            reports.clear()
            session.step(microbatches=2, lr=[.01, .02])
        session.log({"train/loss": 3.0}, step=0)

    steps = [row for row in sink.records if "seq" not in row]
    scalar, = [row for row in sink.records if "seq" in row]
    assert not read_training_inputs(scalar).updates and scalar["scalars"]["train/loss"] == 3
    assert [(r["training_loss"]["value"], r["training_loss"]["contributions"]) for r in steps] == [
        (2., 2), (2., 2), (2., 2), (.75, 1)]
    updates = [u for row in steps for u in read_training_inputs(row).updates]
    assert [u["observed_step"] for u in updates] == [0, 1, 2, 3]
    assert [tuple(outcome["skipped"] for outcome in u["outcomes"]) for u in updates] == [
        (False, False), (True, True), (False, True), (False,)]
    for row, update in zip(steps, updates, strict=True):
        assert update["expected_optimizers"] == update["expected_contributions"] == 2
        assert update["rates"] == rates and row["lr"] == pytest.approx([.01, .02])
        assert "step_skipped" not in row


def test_only_authorized_summaries_identify_a_coverage_population():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    sink = tq.MemorySink()
    population = dict(authorized=True, stable=True, dataset=4, split=3, revision=1, window=8)
    shard = dict(population, shard=0, unique=2, examples=3)
    combined = dict(population, equivalence_id=9, unique=2, examples=4, universe=5)
    approximate = dict(combined, revision=2, algorithm_id=7, uncertainty=.125)
    with tq.init(torch.nn.Linear(1, 1), sink=sink, quiet=True, auto_step=False) as session:
        inputs = TrainingInputs(session.record_measurement)
        session.data([1, 2, 1])
        session.step()
        session.flush()
        for facts in (shard, dict(population, shard=1, unique=1, examples=1), combined, approximate):
            assert inputs.coverage(facts) is None
        for facts in (dict(shard, authorized=False), dict(shard, stable=False),
                      dict(shard, batch_hash=4), dict(shard, sample_ids=[1, 2, 1]),
                      dict(population, unique=2, examples=4), dict(combined, universe=1),
                      dict(combined, unique=5), dict(combined, algorithm_id=7),
                      {k: v for k, v in shard.items() if k != "revision"}):
            assert inputs.coverage(facts) == "invalid"
        session.step()

    repeated, scoped = sink.records
    assert repeated["data"]["batch_hash"] and not read_training_inputs(repeated).coverage
    evidence = read_training_inputs(scoped)
    assert evidence.coverage == (shard, dict(population, shard=1, unique=1, examples=1), combined, approximate)
    assert evidence.omissions == ("unavailable",) * 9
    assert "sample_ids" not in json.dumps(scoped)


def test_retries_and_conflicts_are_scoped_to_the_observed_identity():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    sink = tq.MemorySink()
    draw = dict(consumed=True, mb=0, observed_step=1, group=2, loader=1, batch=0, origin_pass=7, rows=2)
    tail = dict(consumed=False, loader=1, batch=2, origin_pass=7, dropped=True)
    coverage = dict(authorized=True, stable=True, dataset=1, split=2, revision=3,
                    window=5, shard=6, unique=1, examples=2)
    with tq.init(torch.nn.Linear(1, 1), sink=sink, quiet=True, auto_step=False) as session:
        inputs = TrainingInputs(session.record_measurement)
        for _ in range(2):
            inputs.microbatch(draw)
            inputs.microbatch(tail)
            inputs.update(dict(observed_step=1, group=2))
            inputs.coverage(coverage)
        inputs.microbatch(dict(draw, mb=1, batch=1))
        inputs.microbatch(dict(draw, mb=1, batch=1, rows=3))
        inputs.microbatch(dict(draw, mb=1, batch=1))
        inputs.update(dict(observed_step=1, group=2, flushed=True))
        inputs.microbatch(dict(draw, mb=2, batch=2))
        inputs.coverage(dict(coverage, unique=2))
        inputs.coverage(dict(coverage, shard=7))
        session.step(step=1)
    found = read_training_inputs(sink.records[0])
    assert found.microbatches == (draw,)
    assert not found.updates and not found.tails
    assert found.coverage == (dict(coverage, shard=7),)
    assert set(found.omissions) == {"conflict"}


def test_distinct_groups_at_one_step_cannot_both_own_the_same_carried_draw():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    sink = tq.MemorySink()
    carried = dict(observed_step=0, mb=0, loader=1, origin_pass=9, epoch=10, batch=1,
                   consumed=True, carried=True, examples=5)
    with tq.init(torch.nn.Linear(1, 1), sink=sink, quiet=True, auto_step=False) as session:
        inputs = TrainingInputs(session.record_measurement)
        for group in (3, 4):
            inputs.update(dict(observed_step=0, group=group, expected_contributions=1))
            inputs.microbatch(dict(carried, group=group))
            inputs.microbatch(dict(carried, group=group, mb=1, batch=group))
        session.step()
    found = read_training_inputs(sink.records[0])
    assert [u["group"] for u in found.updates] == [3, 4]
    assert [(m["group"], m["batch"]) for m in found.microbatches] == [(3, 3), (4, 4)]
    assert found.omissions == ("conflict",)


def test_impossible_mask_summaries_leave_actual_packed_violations_intact():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    sink = tq.MemorySink()
    facts = dict(group=0, observed_step=0, mb=0, consumed=True, slots=5, padding=1, non_padding=4,
                 supervised=2, eligible=2, shifted=True, boundaries=True, packed=True, sequences=2)
    with tq.init(torch.nn.Linear(1, 1), sink=sink, quiet=True, auto_step=False) as session:
        inputs = TrainingInputs(session.record_measurement)
        session.data(batch=dict(input_ids=torch.tensor([[1, 2, 3, 4, 0]]), labels=torch.tensor([[1, 2, 3, 4, 0]])),
                     packed=dict(lengths=[[2, 2]], padding_side="right", position_policy="reset"))
        for wrong in (dict(supervised=4), dict(masked=1), dict(eligible=5), dict(non_padding=5),
                      dict(masked=2, supervised=1, eligible=4), dict(slots=4), dict(supervised=True)):
            assert inputs.microbatch({**facts, **wrong}) == "invalid"
        assert inputs.microbatch(dict(facts, masked=0)) is None
        inputs.microbatch(dict(group=0, observed_step=0, mb=1, consumed=True, eligible=4, masked=0))
        session.step()
    row, = sink.records
    assert row["data"]["loss_tokens"] == 4
    packed, = row["data"]["packed"]
    assert packed["first_token"]["violations"] == packed["padding"]["violations"] == 1
    evidence = read_training_inputs(row)
    assert evidence.omissions == ("unavailable",) * 7
    first, incomplete = evidence.microbatches
    assert first["masked"] == 0 and first["supervised"] == 2
    assert "supervised" not in incomplete and "shifted" not in incomplete


def test_prefetch_and_sampler_padding_do_not_establish_unique_coverage():
    from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    class OnePass:
        draws = 0

        def __iter__(self):
            assert self.draws == 0
            for rank in range(4):
                sampler = DistributedSampler(range(9), num_replicas=4, rank=rank, shuffle=False)
                for indices in BatchSampler(sampler, 2, drop_last=False):
                    self.draws += 1
                    yield indices

    class Once:
        reads = 0

        def __init__(self, values):
            self.values = values

        def __iter__(self):
            self.reads += 1
            assert self.reads == 1
            return iter(self.values)

    source = OnePass()
    loader = DataLoader(range(9), batch_sampler=source, collate_fn=list, num_workers=1, prefetch_factor=3)
    sink = tq.MemorySink()
    drawn = []
    with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="shards", quiet=True, every=8,
                 batch_plan={"microbatches": 1, "tail": "drop"}, auto_step=False) as session:
        inputs = TrainingInputs(session.record_measurement)
        for batch, values in enumerate(loader):
            drawn.extend(values)
            rank = batch // 2
            if batch == 0:
                assert source.draws > 1
            draw = dict(origin_pass=1, batch=batch, loader=1)
            if len(values) == 1:
                inputs.microbatch(dict(draw, consumed=False, dropped=True))
                continue
            indices = Once(values)
            session.data(indices, batch_units={"rows": len(values), "examples": len(values)})
            assert indices.reads == 1
            inputs.microbatch(dict(draw, consumed=True, partition=rank, group=batch,
                                   observed_step=rank, mb=0, rows=len(values), examples=len(values)))
            session.step()
    assert drawn == [0, 4, 8, 1, 5, 0, 2, 6, 1, 3, 7, 2] and source.draws == 8
    results = [read_training_inputs(r) for r in sink.records]
    assert [m["partition"] for r in results for m in r.microbatches] == [0, 1, 2, 3]
    assert sum(m["examples"] for r in results for m in r.microbatches) == 8
    assert [m["batch"] for r in results for m in r.tails] == [1, 3, 5, 7]
    assert not any(r.coverage for r in results)
    assert all(r["data"]["batch_hash"] for r in sink.records)


def test_invalid_and_oversized_facts_are_omitted_without_inspecting_values():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    touched = []

    class Unreadable:
        def __getattribute__(self, key):
            touched.append(key)
            raise AssertionError

        def access(self, *args):
            touched.append("conversion")
            raise AssertionError

        __hash__ = __str__ = __repr__ = __iter__ = __float__ = __bool__ = __int__ = __eq__ = access

    sink = tq.MemorySink()
    bad = Unreadable()
    base = dict(consumed=True, observed_step=0, group=0, mb=0, non_padding=31, unknown_source=0)
    valid = dict(observed_step=0, group=0, expected_optimizers=1)
    partial = dict(base, unknown_source=31)
    submitted = []

    def forward(name, measurement):
        submitted.append(measurement)
        session.record_measurement(name, measurement)

    with tq.init(torch.nn.Linear(1, 1), sink=sink, quiet=True, auto_step=False) as session:
        inputs = TrainingInputs(forward)
        for facts in (dict(partial, sample_id=4), dict(partial, rows=bad), dict(partial, mb=1 << 63),
                      dict(partial, dataset="/home/private"), dict(partial, weight=float("inf")),
                      dict(partial, eligible=torch.tensor(3)), bad):
            assert inputs.microbatch(facts) == "invalid"
        sources = dict.fromkeys(range(31), 1)
        assert inputs.microbatch(base, sources=sources) is None
        assert inputs.microbatch(dict(base, mb=1, non_padding=32), sources={**sources, 31: 1}) == "invalid"
        assert inputs.microbatch(dict(base, mb=1, non_padding=32), sources=sources) == "invalid"
        assert inputs.microbatch(dict(base, sequences=1), sources={0: 31}, lengths={31: 1}) == "invalid"
        assert inputs.microbatch(dict(partial, boundaries=True, sequences=1), lengths={30: 1}) == "invalid"
        assert inputs.update(valid, outcomes=[{"optimizer": 1, "skipped": bad}]) == "invalid"
        assert inputs.update(valid, outcomes=[{"optimizer": 1}, {"optimizer": 2}]) == "invalid"
        assert inputs.update(valid, outcomes=[{"optimizer": 1}, {"optimizer": 1}]) == "invalid"
        assert inputs.update(valid, outcomes=[dict(rate_index=1, optimizer=0, group_id=0)],
                             rates=[dict(optimizer=0, skipped=True)]) == "invalid"
        assert inputs.update(valid, outcomes=[dict(optimizer=0, reporter=3)]) == "invalid"
        assert inputs.update(valid, outcomes=[dict(optimizer=0, skipped=True, cause_id=2)]) is None
        session.step()
    assert not touched
    assert all(m["value"] is None for m in submitted[:7])
    row, = sink.records
    assert "/home/private" not in json.dumps(row) and "sample_id" not in json.dumps(row)
    found = read_training_inputs(row)
    assert found.omissions == ("unavailable",) * 16
    assert found.microbatches == (dict(base, sources=sources),)
    assert found.updates[0]["outcomes"] == [dict(optimizer=0, skipped=True, cause_id=2)]


def test_host_summaries_never_change_compiled_training_or_optimizer_skips():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    def run(record):
        torch.manual_seed(43)
        model = torch.nn.Linear(1, 1)
        optimizers = [torch.optim.SGD([p], lr=lr) for p, lr in zip(model.parameters(), (.01, .02), strict=True)]
        scaler, sink = torch.amp.GradScaler("cpu", init_scale=1024.), tq.MemorySink()
        graphs, gradients = [], []

        def backend(graph, inputs):
            graphs.append(graph)
            return graph.forward

        with tq.init(model, sink=sink, quiet=True, scaler=scaler) as session:
            published = []

            def publish(name, measurement):
                published.append(measurement["value"][0]["observed_step"])
                session.record_measurement(name, measurement)

            inputs = TrainingInputs(publish if record else None)

            def forward(x):
                inputs.update(dict(observed_step=999, group=999))
                return model(x).sum()

            compiled = torch.compile(forward, backend=backend, fullgraph=True)
            for step, skip in enumerate(((False, False), (True, True), (False, True), (False, False))):
                loss = compiled(torch.randn(2, 1))
                scaler.scale(loss).backward()
                session.record_training_loss(loss)
                for p, skipped in zip(model.parameters(), skip, strict=True):
                    if skipped:
                        p.grad.fill_(float("inf"))
                    gradients.append(p.grad.clone())
                for opt in optimizers:
                    scaler.step(opt)
                outcomes = [dict(optimizer=i, skipped=s, reporter=2) for i, s in enumerate(skip) if i == 0 or step < 3]
                inputs.update(dict(observed_step=step, group=step, expected_optimizers=2), outcomes=outcomes)
                scaler.update()
                for opt in optimizers:
                    opt.zero_grad()
        assert len(graphs) == 1
        assert published == ([0, 1, 2, 3] if record else [])
        return (model.state_dict(), gradients, torch.get_rng_state()), sink.records

    control, plain = run(False)
    measured, rows = run(True)
    torch.testing.assert_close(control, measured, rtol=0, atol=0)
    for key in ("training_loss", "step_skipped", "step_skipped_part", "grad_scale", "lr"):
        assert [row.get(key) for row in rows] == [row.get(key) for row in plain]
    assert [row["step_skipped"] for row in rows] == [False, True, True, False]
    assert rows[2]["step_skipped_part"] == {"skipped": 1, "of": 2}
    assert not any(read_training_inputs(row).updates for row in plain)
    reports = [u for row in rows for u in read_training_inputs(row).updates]
    assert [u["observed_step"] for u in reports] == [0, 1, 2, 3]
    assert reports[-1]["outcomes"] == [dict(optimizer=0, skipped=False, reporter=2)]


def test_callback_failure_stays_local_and_an_installed_job_alarm_still_propagates():
    import signal
    import warnings

    from tensorquill.capture_inputs import TrainingInputs

    alarm = RuntimeError("alarm")
    signum = getattr(signal, "SIGUSR1", signal.SIGINT)

    def interrupt(number, frame):
        raise alarm

    def callback(name, measurement):
        if name == "update":
            signal.raise_signal(signum)
        warnings.warn("failed", stacklevel=2)

    original = signal.signal(signum, interrupt)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            recorder = TrainingInputs(callback)
            assert recorder.coverage({}) == "capture_failed"
            with pytest.raises(RuntimeError) as caught:
                recorder.update(dict(observed_step=0, group=1))
            assert caught.value is alarm
            assert TrainingInputs(None).coverage({}) is None
    finally:
        signal.signal(signum, original)


def test_an_unreadable_sibling_and_a_late_scalar_cannot_change_an_observation():
    import threading

    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    sink = tq.MemorySink()
    sent, release = threading.Event(), threading.Event()
    old = dict(observed_step=0, group=3, expected_contributions=2)
    later = dict(observed_step=1, group=4, expected_contributions=1)
    with tq.init(torch.nn.Linear(1, 1), sink=sink, quiet=True, auto_step=False) as session:
        def publish(name, measurement):
            sent.set()
            release.wait(10)
            session.record_measurement(name, measurement)

        inputs = TrainingInputs(session.record_measurement)
        supplied = dict(later)
        worker = threading.Thread(target=TrainingInputs(publish).update, args=(supplied,))
        inputs.update(old)
        session.step()
        worker.start()
        try:
            assert sent.wait(10)
            supplied.clear()
            session.flush()
        finally:
            release.set()
            worker.join(10)
        assert not worker.is_alive()
        session.record_measurement("update", dict(source="training", kind="calls", value=[later], version=2))
        session.record_measurement("microbatch", dict(source="training", kind="calls", value=[dict(rows=9)]))
        session.record_measurement("train/loss", dict(source="training", kind="scalar", value=42), step=999)
        session.step()
    first, second = [row for row in sink.records if "seq" not in row]
    scalar, = [row for row in sink.records if "seq" in row]
    assert read_training_inputs(first).updates == (dict(old, outcomes=[], rates=[]),)
    evidence = read_training_inputs(second)
    assert evidence.updates == (dict(later, outcomes=[], rates=[]),)
    assert set(evidence.omissions) == {"unsupported_version", "unreadable"}
    assert read_training_inputs({"step": 1}) == read_training_inputs(scalar)


def test_competing_identities_cannot_become_unambiguous_by_discarding_a_conflict():
    from itertools import permutations

    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    a = dict(consumed=True, observed_step=3, mb=1, group=1, batch=2, loader=7, origin_pass=0, carried=True)
    b = dict(a, group=2)
    c = dict(b, batch=3)
    for order in permutations((a, b, c)):
        entries = []
        inputs = TrainingInputs(lambda name, value: entries.append(dict(value, name=name)))
        for facts in order:
            inputs.microbatch(facts)
        evidence = read_training_inputs(dict(step=4, measurements=dict(version=1, entries=entries,
                                                                       omissions=[], overflow=0)))
        assert not evidence.microbatches and "conflict" in evidence.omissions


def test_shifted_counts_respect_declared_independent_sequences():
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    entries = []
    inputs = TrainingInputs(lambda name, value: entries.append(dict(value, name=name)))
    facts = dict(consumed=True, group=3, observed_step=1, mb=0, non_padding=6,
                 sequences=2, boundaries=True, shifted=True)
    assert inputs.microbatch(dict(facts, eligible=5), lengths={3: 2}) == "invalid"
    assert inputs.microbatch(dict(facts, supervised=5)) == "invalid"
    assert inputs.microbatch(dict(facts, eligible=4), lengths={3: 2}) is None
    assert inputs.microbatch(dict(facts, mb=1, shifted=False, eligible=6)) is None
    valid = [e for e in entries if e["value"] is not None]
    result = read_training_inputs(dict(step=1, measurements=dict(version=1, entries=valid, omissions=[], overflow=0)))
    assert [m["eligible"] for m in result.microbatches] == [4, 6]

def _observations(name, facts, *, external=False):
    from tensorquill.capture_inputs import TrainingInputs
    from tensorquill.evidence_inputs import read_training_inputs

    entries = []

    def publish(key, measurement):
        if measurement["value"] is not None:
            entries.append(dict(measurement, name=key))

    if external:
        for item in facts:
            publish(name, dict(source="training", version=1, kind="calls", value=[item]))
        statuses = []
    else:
        emit = getattr(TrainingInputs(publish), name)
        statuses = [emit(item) for item in facts]
    row = dict(step=3, measurements=dict(version=1, entries=entries, omissions=[], overflow=0))
    return statuses, read_training_inputs(row)


def test_a_carried_draw_can_feed_several_pieces_of_one_group():
    first = dict(loader=2, batch=8, origin_pass=9, consumed=True, carried=True, group=7,
                 observed_step=3, mb=0, rows=2)
    second = dict(first, mb=1, rows=1)
    statuses, result = _observations("microbatch", [first, second, first])
    assert statuses == [None] * 3
    assert result.microbatches == (first, second) and not result.omissions
    for competing in (dict(second, group=8), dict(second, observed_step=4)):
        _, result = _observations("microbatch", [competing, first, second, first])
        assert not result.microbatches and result.omissions == ("conflict",)


def test_tail_status_and_provenance_are_independent_of_false_flags():
    link = dict(loader=0, batch=7, origin_pass=1, dataset=2, revision=3, partition=4,
                shard=5, split=6, window=8, epoch=1, plan=9)
    pending = dict(link, consumed=False, pending=True)
    dropped = dict(link, consumed=False, dropped=True)
    unknown = dict(link, batch=8, consumed=False)
    trained = dict(link, epoch=2, consumed=True, carried=True, observed_step=2, group=3, mb=0)
    for external in (False, True):
        _, result = _observations("microbatch", [
            dict(pending, dropped=False), pending, dropped, dict(dropped, pending=False),
            dict(unknown, pending=False, dropped=False), unknown,
        ], external=external)
        assert result.tails == (pending, dropped, unknown) and not result.omissions
        _, result = _observations("microbatch", [pending, trained], external=external)
        assert result.tails == (pending,) and result.microbatches == (trained,)
        _, result = _observations("microbatch", [dropped, dict(dropped, plan=8, pending=False), unknown],
                                  external=external)
        assert result.tails == (unknown,) and result.omissions == ("conflict",)
        _, result = _observations("microbatch", [dropped, dict(dropped, pending=True),
                                  dict(dropped, origin_pass=True), dict(dropped, partition=-1),
                                  {k: v for k, v in dropped.items() if k != "loader"}], external=external)
        assert result.tails == (dropped,)
        if external:
            assert result.omissions == ("unreadable",) * 4


def test_equal_loader_positions_in_different_shards_do_not_cancel_each_other():
    draw = dict(loader=0, batch=8, origin_pass=1, dataset=2, revision=3, partition=4)
    dropped = dict(draw, shard=1, consumed=False, dropped=True)
    first = dict(draw, shard=2, consumed=True, observed_step=2, group=4, mb=0, carried=True)
    other = dict(first, partition=5, group=5)
    second = dict(dropped, shard=3)
    for external in (False, True):
        _, result = _observations("microbatch", [dropped, first, second, other], external=external)
        assert result.microbatches == (first, other) and result.tails == (dropped, second)
        assert not result.omissions
        _, result = _observations("microbatch", [dropped, first, dict(first, group=7), other], external=external)
        assert result.microbatches == (other,) and result.tails == (dropped,)
        assert result.omissions == ("conflict",)
        _, result = _observations("microbatch", [dict(draw, consumed=False, dropped=True), first, other],
                                  external=external)
        assert result.microbatches == (other,) and not result.tails and result.omissions


def test_shifted_targets_are_bounded_even_without_a_sequence_count():
    base = dict(consumed=True, observed_step=1, group=2, boundaries=True, shifted=True)
    bad, good = [], []
    for n in (1, 6):
        for size in (dict(non_padding=n), dict(slots=n), dict(slots=n+1, padding=1)):
            for population in (dict(eligible=n), dict(supervised=n), dict(masked=n),
                               dict(supervised=n-1, masked=1)):
                bad.append(dict(base, **size, **population))
            good.extend([dict(base, **size, eligible=n-1), dict(base, **size, supervised=n-1),
                         dict(base, **size, eligible=n, shifted=False)])
    bad.extend([dict(base, non_padding=1, sequences=0, eligible=0),
                dict(base, slots=2, padding=1, sequences=0),
                dict(base, sequences=0, supervised=1),
                dict(base, rows=0, non_padding=1), dict(base, rows=0, masked=1)])
    good.extend([dict(base, non_padding=0, sequences=0, eligible=0),
                 dict(base, slots=8, padding=8, sequences=0, supervised=0),
                 dict(base, slots=8, sequences=0), dict(base, rows=0),
                 dict(base, non_padding=6, shifted=False, eligible=6),
                 dict(base, non_padding=6, boundaries=False, supervised=6),
                 dict(base, eligible=3), dict(base, sequences=1)])
    good = [dict(item, mb=mb) for mb, item in enumerate(good)]
    packets = [dict(item, mb=100+i) for i, item in enumerate(bad)] + good
    statuses, captured = _observations("microbatch", packets)
    assert statuses == ["invalid"] * len(bad) + [None] * len(good)
    assert captured.microbatches == tuple(good)
    _, external = _observations("microbatch", packets, external=True)
    assert external.microbatches == tuple(good)
    assert external.omissions == ("unreadable",) * len(bad)


def test_exact_and_estimated_counts_require_a_possible_universe():
    for namespace in (dict(shard=2), dict(equivalence_id=4)):
        known = dict(dataset=1, split=0, revision=5, authorized=True, stable=True, **namespace)
        exact = dict(known, examples=3, unique=0)
        estimated = dict(exact, algorithm_id=4, uncertainty=2)
        bad = [exact, dict(exact, universe=5), dict(exact, universe=0),
               dict(estimated, universe=0), dict(estimated, uncertainty=-1),
               dict(known, unique=1), dict(known, examples=0),
               dict(known, examples=0, unique=1), dict(known, examples=2, unique=3)]
        good = [dict(exact, unique=1), dict(exact, unique=2, universe=2),
                dict(exact, examples=0, universe=0), dict(exact, examples=0),
                estimated, dict(estimated, universe=5), dict(estimated, examples=0, universe=0)]
        packets = [dict(item, window=w) for w, item in enumerate(bad + good)]
        statuses, captured = _observations("coverage", packets)
        assert statuses == ["invalid"] * len(bad) + [None] * len(good)
        assert captured.coverage == tuple(packets[len(bad):])
        _, external = _observations("coverage", packets, external=True)
        assert external.coverage == captured.coverage and external.omissions == ("unreadable",) * len(bad)

def test_uncertain_tail_history_cannot_erase_a_confirmed_outcome_or_an_independent_notice():
    from itertools import permutations

    base = dict(loader=2, batch=8, origin_pass=9)
    drop = dict(base, consumed=False, dropped=True, shard=1)
    first = dict(base, consumed=True, carried=True, shard=1, observed_step=3, group=7, mb=0)
    second = dict(first, mb=1)
    for external in (False, True):
        for flags in (dict(pending=True), {}):
            sparse = dict(base, consumed=False, **flags)
            scoped = dict(sparse, shard=1)
            for terminal in ([drop], [first], [first, second]):
                for order in permutations([sparse, scoped, *terminal]):
                    _, result = _observations("microbatch", order, external=external)
                    assert result.microbatches == tuple(m for m in order if m["consumed"])
                    assert result.tails == ((drop,) if drop in order else ())
                    assert set(result.omissions) == {"conflict"}
            for disputed in ([drop, first], [first, dict(second, group=8)]):
                _, result = _observations("microbatch", [scoped, *disputed, scoped], external=external)
                assert result.tails == (scoped,) and not result.microbatches
                assert set(result.omissions) == {"conflict"}

        pending = dict(base, consumed=False, pending=True, shard=1)
        unknown = dict(base, consumed=False)
        _, result = _observations("microbatch", [unknown, pending, dict(unknown, shard=1)], external=external)
        assert result.tails == (pending,) and set(result.omissions) == {"conflict"}
