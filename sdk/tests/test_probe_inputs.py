"""Optional fixed-input probes preserve the actual observation and its support."""

import math

import pytest
import torch

import tensorquill as tq


def _facts(**extra):
    return dict(dict(observed_step=0, order=0, layer="block1", fingerprint=71, mask_id=3, cohort=78, mode="eval"), **extra)


def test_a_sample_keeps_the_final_edge_and_exact_mass_after_a_delayed_flush(tmp_path):
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs
    from tensorquill.flight import record_to_row, row_to_record

    path = tmp_path / "probe.jsonl"
    values = torch.tensor([-3., -1., -0., 0., 1., 2., 4., math.nan, math.inf, -math.inf])
    with tq.init(torch.nn.Linear(1, 1), sink=tq.JsonlSink(path), run_id="sample", every=4,
                 quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        assert inputs.sample("activation", _facts(), values, edges=[-1, 0, 1, 2]) is None
        values.zero_()
        session.step()
        session.step()
    first, last = tq.load_records(path)
    assert not read_probe_inputs(first).observations
    evidence = read_probe_inputs(row_to_record(record_to_row(last)))
    assert not evidence.omissions and evidence == read_probe_inputs(last)
    item, = evidence.observations
    assert last["step"] == 1 and (item.step, item.order) == (0, 0)
    assert item.stage == "activation" and item.layer == "block1"
    assert item.settings["shape"] == (10,) and item.settings["dtype"] == "float32"
    summary = item.summary
    assert summary["distribution"] == dict(edges=[-1, 0, 1, 2], counts=[1, 2, 2],
                                            underflow=1, overflow=1, finite=7, nan=1, posinf=1, neginf=1)
    assert summary["zeros"] == 2 and summary["zero_fraction"] == 2 / 7
    assert [summary[k] for k in ("p01", "p50", "p99")] == [-3, 0, 4]
    assert summary["mean"] == pytest.approx(3 / 7)
    assert summary["std"] == pytest.approx(math.sqrt(31 / 7 - (3 / 7)**2))
    assert summary["abs_max"] == 4 and summary["rms"] == pytest.approx(math.sqrt(31 / 7))


def test_exponent_counts_exclude_both_signs_of_zero_and_all_nonfinites():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    values = torch.tensor([-8., -1., -0., 0., .25, .5, 1., 2., 4., 8., math.nan, math.inf, -math.inf])
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="powers", quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        assert inputs.sample("logits", _facts(), values, exponent=True, edges=[-1, 0, 1, 2]) is None
        session.step()
    item, = read_probe_inputs(sink.records[0]).observations
    assert item.settings["exponent"] is True
    assert item.summary["distribution"] == dict(edges=[-1, 0, 1, 2], counts=[1, 2, 2],
                                                 underflow=1, overflow=2, finite=8, nan=1, posinf=1, neginf=1)
    assert item.summary["zeros"] == 2 and item.summary["zero_fraction"] == .2
    assert item.summary["p50"] == .25


def test_fixed_positions_compare_only_on_the_same_input_mask_scope_and_edges():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    # 4097 positions select 0..4094 and 4096. Mask before gathering, never refill.
    positions = torch.arange(8194, dtype=torch.float64)[::2]
    positions[4095] = math.inf
    keep = torch.ones(4097, dtype=torch.bool)
    keep[0] = False

    def replay(rank, mask, *, stage="gradient_before_clip", edges=None, **settings):
        sink = tq.MemorySink()
        with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="paired", quiet=True,
                     auto_step=False) as session:
            inputs = ProbeInputs(session.record_measurement)
            assert inputs.sample(stage, _facts(**settings), positions, mask=mask, edges=edges or [0, 8192]) is None
            session.step()
        item, = read_probe_inputs(dict(sink.records[0], rank=rank, attempt=12 + rank)).observations
        return item

    a = replay(0, keep)
    assert a.summary["distribution"]["counts"] == [4095]
    assert a.summary["sampled"] == 4096 and a.summary["masked"] == 1
    assert a.summary["abs_max"] == 8192
    assert a.comparable(replay(1, keep))
    assert not a.comparable(replay(1, keep, cohort=79))
    assert a.comparable(replay(0, keep, observed_step=1))
    assert not a.comparable(replay(1, keep, observed_step=1))
    assert not a.comparable(replay(1, keep, fingerprint=72))
    assert not a.comparable(replay(1, keep, mask_id=4))
    assert not a.comparable(replay(1, keep.roll(1)))
    assert not a.comparable(replay(1, keep, stage="gradient_after_clip"))
    assert not a.comparable(replay(1, keep, edges=[0, 8193]))
    assert not a.comparable(replay(1, keep, mode="train"))
    assert not a.comparable(replay(1, keep, layer="block2"))
    assert not a.comparable(replay(1, keep, mapping=2))
    assert not a.comparable(replay(1, keep, order=1))
    assert not a.comparable(a._replace(attempt=1))
    assert not a.comparable(a._replace(run_id="other"))


def test_a_matched_residual_requires_positive_input_and_a_normalizer_has_two_moments():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="block", quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        before = torch.tensor([3., 4.])
        assert inputs.sample("residual", _facts(), 2 * before, before=before) is None
        assert inputs.sample("residual", _facts(order=1), before, before=torch.zeros(2)) is None
        source = torch.tensor([1., 3.])
        normalized = torch.nn.functional.layer_norm(source, (2,), eps=3.)
        assert inputs.sample("normalization", _facts(order=2), normalized, before=source, epsilon=3.) is None
        assert inputs.sample("residual", _facts(order=3), torch.tensor([0., math.nan]), before=before) is None
        assert inputs.sample("activation", _facts(order=4), before, edges=[0, 5]) is None
        session.step()
    good, zero, norm, incomplete, generic = read_probe_inputs(sink.records[0]).observations
    assert good.summary["rms_ratio"] == pytest.approx(2.)
    assert zero.summary["rms_ratio"] is None and incomplete.summary["rms_ratio"] is None
    assert incomplete.summary["output"]["nan"] == 1
    assert norm.summary["input"]["mean"] == 2 and norm.summary["input"]["std"] == 1
    assert norm.summary["output"]["mean"] == 0 and norm.summary["output"]["std"] == .5
    assert norm.settings["epsilon"] == 3 and "rms_ratio" not in generic.summary


def _supplied(**kwargs):
    return _facts(**dict(dict(shape=(1, 4, 2), dtype="float16", device="cuda", reader=3, reader_version=1,
                              sampling=8, mapping=2, reduction="float32", mode="train", replay=False), **kwargs))


def test_fused_attention_keeps_observed_support_without_inventing_logits_or_entropy():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    base = dict(rows=4, head=1, query_len=4, key_len=2, invalid_rows=1, masked_rows=1,
                valid_rows=2, rich_rows=2, entropy=math.log(2), entropy_share=1., q_stage=2, k_stage=3,
                scale=.5, q_rms=1., k_rms=1., head_dim=4)
    single = dict(base, rich_rows=0, entropy=0., max_logit=2.)
    del single["entropy_share"]
    masked = dict(single, valid_rows=0, masked_rows=4, invalid_rows=0)
    del masked["entropy"], masked["max_logit"]
    with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="masked", quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, summary in enumerate((base, single, masked)):
            assert inputs.summary("attention", _supplied(order=i), summary) is None
            summary.clear()
        session.step()
    rich, one, none = read_probe_inputs(sink.records[0]).observations
    assert rich.settings["head"] == 1 and rich.settings["mapping"] == 2 and not rich.settings["replay"]
    assert rich.settings["scale"] == .5 and rich.settings["head_dim"] == 4
    assert [rich.settings[key] for key in ("q_stage", "k_stage")] == [2, 3]
    assert rich.summary["q_rms"] == rich.summary["k_rms"] == 1
    assert rich.summary["entropy"] == math.log(2) and rich.summary["entropy_share"] == 1
    assert "max_logit" not in rich.summary
    assert one.summary["entropy"] == 0 and "entropy_share" not in one.summary and one.summary["max_logit"] == 2
    assert none.summary["masked_rows"] == 4 and "entropy" not in none.summary
    assert "entropy_share" not in none.summary


def test_head_precision_keeps_its_reference_and_only_divides_by_a_positive_scale():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    supplied = dict(vocab=2, positions=2, overflow_positions=1, nonfinite_positions=1, calls=2,
                    norm=4., mean=-2., log_z=3., gap=.1, reference="float32", reference_rms=2.)
    with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="head", quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        assert inputs.summary("head", _supplied(), supplied) is None
        assert inputs.summary("head", _supplied(order=1), dict(supplied, reference_rms=0.)) is None
        session.step()
    item, zero = read_probe_inputs(sink.records[0]).observations
    assert item.settings["reference"] == "float32" and item.settings["dtype"] == "float16"
    assert item.summary["gap_relative"] == .05 and zero.summary["gap_relative"] is None
    assert {k: item.summary[k] for k in supplied if k != "reference"} == {
        k: v for k, v in supplied.items() if k != "reference"}


def test_bucket_only_inputs_retain_ranges_tails_and_missing_percentiles():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    data = dict(edges=[-2., 0., 2.], counts=[2, 1], finite=5, underflow=1, overflow=1, nan=1, posinf=0, neginf=0)
    summary = dict(sampled=7, masked=1, zeros=1, distribution=data)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="hist", quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        assert inputs.summary("supervised_loss", _supplied(), summary) is None
        assert inputs.summary("logits", _supplied(order=1), dict(summary, exponent=True, zeros=0)) is None
        assert inputs.sample("activation", _facts(order=2), torch.arange(101.), edges=[0, 100]) is None
        assert inputs.sample("activation", _facts(order=3), torch.ones(2), mask=torch.zeros(2, dtype=torch.bool),
                             edges=[0, 1]) is None
        assert inputs.sample("activation", _facts(order=4), torch.empty(0), edges=[0, 1]) is None
        session.step()
    buckets, exponent, exact, empty, absent = read_probe_inputs(sink.records[0]).observations
    assert buckets.summary["intervals"] == {"p01": (None, -2.), "p50": (-2., 0.), "p99": (2., None)}
    assert "p50" not in buckets.summary and "intervals" not in exponent.summary
    assert [exact.summary[k] for k in ("p01", "p50", "p99")] == [1, 50, 99]
    assert empty.summary["masked"] == 2 and absent.summary["sampled"] == 0
    for observation in empty, absent:
        assert observation.summary["zero_fraction"] is None
        assert "p50" not in observation.summary and "mean" not in observation.summary


def test_refusal_and_close_during_delivery_do_not_create_zero_or_a_completed_probe():
    import threading
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    entered, release = threading.Event(), threading.Event()
    session = tq.init(torch.nn.Linear(1, 1), run_id="late", sink=sink, quiet=True, auto_step=False)

    def delayed(*args):
        entered.set()
        assert release.wait(5)
        session.record_measurement(*args)

    inputs = ProbeInputs(session.record_measurement)
    late = ProbeInputs(delayed)
    worker = threading.Thread(target=late.sample, args=("activation", _facts(order=3), torch.ones(3)),
                              kwargs={"edges": [0, 1]})
    try:
        for order, status in enumerate(("refused", "skipped", "incompatible")):
            assert inputs.omit("head", {"observed_step": 0, "order": order, "layer": "fused"},
                               status=status, reason="fused") is None
        worker.start()
        assert entered.wait(5)
        session.step()
        session.close()
    finally:
        release.set()
        if worker.ident is not None:
            worker.join(5)
        session.close()
    assert not worker.is_alive()
    item, = sink.records
    evidence = read_probe_inputs(item, expected=[(0, i) for i in range(4)])
    assert not evidence.observations
    assert [(o.step, o.order, o.status, o.reason, o.layer) for o in evidence.omissions] == [
        (0, 0, "refused", "fused", "fused"), (0, 1, "skipped", "fused", "fused"),
        (0, 2, "incompatible", "fused", "fused"), (0, 3, "unknown", "missing", None)]


def test_bad_or_unsupported_inputs_are_refused_without_observing_another_device_or_leaking_text():
    import json
    import warnings
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    hidden = "prompt/remember-this"
    with tq.init(torch.nn.Linear(1, 1), sink=sink, run_id="bad", quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        values = torch.ones(3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for i, (stage, sample, options) in enumerate((
                ("activation", torch.empty(2, device="meta"), dict(edges=[0, 1])),
                ("activation", values.long(), dict(edges=[0, 1])),
                ("activation", values, dict(mask=torch.ones(2, dtype=torch.bool), edges=[0, 1])),
                ("activation", values, dict(edges=list(range(130)))),
                ("normalization", values, dict(before=values)),
                ("residual", values, dict(before=torch.ones(4))),
                ("activation", values, dict(edges=[0, 0])),
            )):
                assert inputs.sample(stage, _facts(order=i), sample, **options) == "invalid"
            assert inputs.sample(hidden, _facts(order=7), values, edges=[0, 1]) == "invalid"
            assert inputs.summary("head", _supplied(order=8, layer=hidden), {"raw": hidden}) == "invalid"
            assert inputs.sample("activation", _facts(order=9), values, edges=list(range(129))) is None
        session.step()
    row, = sink.records
    assert hidden not in json.dumps(row)
    evidence = read_probe_inputs(row)
    good, = evidence.observations
    assert good.order == 9 and good.summary["std"] == 0 and good.summary["mean"] == 1
    known = [o for o in evidence.omissions if o.order is not None]
    assert [o.status for o in known] == ["refused"] * 7
    assert [o.reason for o in known] == ["device", "dtype", "mask", "limit", "invalid", "invalid", "invalid"]
    assert len(evidence.omissions) == 9


def test_conflicts_are_local_to_the_requested_occurrence_and_unknown_versions_stay_unknown():
    import copy
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="retried", sink=sink, auto_step=False, quiet=True) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, value in enumerate((1., 1., 2., 3., 4., 5.)):
            order = (0, 0, 1, 1, 2, 3)[i]
            assert inputs.sample("activation", _facts(order=order), torch.tensor([value]), edges=[0, 6]) is None
        session.step()
    row = copy.deepcopy(sink.records[0])
    entries = row["measurements"]["entries"]
    entries[-2]["version"] = 8
    evidence = read_probe_inputs(row)
    assert [item.order for item in evidence.observations] == [0, 3]
    assert sorted(o.reason for o in evidence.omissions) == ["conflict", "unreadable"]
    entries[-1]["metadata"]["std"] = -1
    entries[0]["metadata"]["p50"] = 90
    entries[1]["dimensions"]["d3"] = entries[1]["dimensions"].pop("d0")
    assert not read_probe_inputs(row).observations
    assert read_probe_inputs({"step": 9, "measurements": None}).omissions[0].reason == "unreadable"
    scalar = dict(row, schema_version=2, seq=42, record="scalars")
    assert not read_probe_inputs(scalar).observations


def test_supplied_paired_moments_preserve_precision_without_comparing_partial_support():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    before = dict(finite=2, zeros=0, posinf=0, neginf=0, nan=0, abs_max=2, mean=2, std=0., rms=2.)
    after = dict(before, abs_max=4, mean=4, rms=4.)
    facts = _supplied(shape=(2,))
    paired = dict(input=before, output=after, sampled=2, masked=0, input_dtype="float32")
    with tq.init(torch.nn.Linear(1, 1), run_id="matched", sink=sink, auto_step=False, quiet=True) as session:
        inputs = ProbeInputs(session.record_measurement)
        assert inputs.summary("residual", facts, paired) is None
        assert inputs.summary("normalization", dict(facts, order=1), dict(paired, epsilon=1e-6)) is None
        assert inputs.summary("residual", dict(facts, order=2), dict(paired, sampled=1)) == "invalid"
        assert inputs.summary("residual", dict(facts, order=3), dict(paired, input={})) == "invalid"
        session.step()
    evidence = read_probe_inputs(sink.records[0])
    residual, norm = evidence.observations
    assert residual.summary["rms_ratio"] == 2 and norm.settings["epsilon"] == 1e-6
    assert residual.settings["input_dtype"] == "float32" and residual.settings["dtype"] == "float16"
    assert [o.order for o in evidence.omissions] == [2, 3]


def test_a_real_selected_probe_adds_no_graph_or_change_to_training_and_keeps_the_original_histogram():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    def run(enabled):
        torch.manual_seed(35)
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        fixed = torch.tensor([[.5, -1.]])
        sink = tq.MemorySink()
        gradients, graphs = [], []

        def replay(module):
            output = module(fixed)
            inputs.sample("activation", _facts(layer=session.layer_names[0], observed_step=step),
                          output, edges=[-10, 0, 10])

        def backend(graph, examples):
            graphs.append(graph)
            return graph.forward

        with tq.init(model, run_id="compiled", sink=sink, quiet=True, every=2,
                     probe=replay, probe_every=2, probe_head=False) as session:
            inputs = ProbeInputs(session.record_measurement if enabled else None)

            def forward(x):
                inputs.sample("activation", {}, x, edges=[0, 1])
                return model(x).sum()

            compiled = torch.compile(forward, backend=backend, fullgraph=True)
            for step in range(4):
                compiled(torch.randn(3, 2)).backward()
                gradients.extend(p.grad.clone() for p in model.parameters())
                optimizer.step()
                optimizer.zero_grad()
        assert len(graphs) == 1
        probes = [r["probe"] for r in sink.records if "probe" in r]
        assert len(probes) == 2 and all(sum(p["histograms"]["0"]["counts"]) == 2 for p in probes)
        readings = [read_probe_inputs(row) for row in sink.records]
        assert not any(e.omissions for e in readings)
        assert [p.step for e in readings for p in e.observations] == ([1, 3] if enabled else [])
        return [*gradients, *model.parameters(), torch.random.get_rng_state()], probes

    control, existing = run(False)
    observed, paired = run(True)
    assert all(torch.equal(a, b) for a, b in zip(control, observed, strict=True))
    assert paired == existing


def test_caller_facts_never_materialize_a_tensor_and_invalid_counts_cannot_hide_siblings():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    touched = []

    class Trap:
        def __radd__(self, value):
            touched.append(1)
            raise AssertionError

    data = dict(edges=[-1, 1], counts=[2], finite=2, underflow=0, overflow=0, nan=0, posinf=0, neginf=0)
    supplied = dict(sampled=2, masked=0, zeros=0, distribution=data)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="guard", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        assert inputs.summary("activation", _supplied(), dict(supplied, zeros=Trap(), exponent=True)) == "invalid"
        assert not touched
        assert inputs.summary("activation", _supplied(order=1), dict(supplied, zeros=1,
                              distribution=dict(data, edges=[2, 4]))) == "invalid"
        assert inputs.summary("activation", _supplied(order=2),
                              dict(supplied, p01=-2, p50=0, p99=1)) == "invalid"
        assert inputs.summary("activation", _supplied(order=3), supplied) is None
        session.step()
    row, = sink.records
    found = read_probe_inputs(row)
    assert [o.order for o in found.omissions] == [0, 1, 2]
    assert [o.order for o in found.observations] == [3]

    def broken(*args):
        raise RuntimeError("callback failed")

    assert ProbeInputs(broken).summary("activation", _supplied(), supplied) == "capture_failed"
    assert ProbeInputs(None).summary("activation", _supplied(), supplied) is None


def test_incomplete_identity_changed_coverage_and_foreign_descriptors_cannot_align():
    import copy
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    data = dict(edges=[-1, 1], counts=[2], finite=2, underflow=0, overflow=0, nan=0, posinf=0, neginf=0)
    supplied = dict(sampled=2, masked=0, zeros=0, distribution=data)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="supplied", sink=sink, quiet=True, auto_step=False) as session:
        assert ProbeInputs(session.record_measurement).summary("activation", _supplied(), supplied) is None
        session.step()
    original, = sink.records
    current, = read_probe_inputs(original).observations

    def modified(**fields):
        row = copy.deepcopy(original)
        entry, = row["measurements"]["entries"]
        entry.update(fields)
        return row, entry

    assert not read_probe_inputs(modified(population="other")[0]).observations
    for key in "attempt", "rank", "run_id":
        assert not read_probe_inputs({k: v for k, v in original.items() if k != key}).observations
    changed, entry = modified()
    entry["metadata"].update(sampled=3, masked=1)
    other, = read_probe_inputs(changed).observations
    assert not current.comparable(other)
    anonymous, entry = modified()
    del entry["metadata"]["cohort"]
    local, = read_probe_inputs(anonymous).observations
    peer, = read_probe_inputs(dict(anonymous, rank=1)).observations
    assert not local.comparable(peer)
    for key, value in (("axis", 1), ("device", 0), ("dtype", 3), ("sampling", 9), ("reader_version", 2),
                       ("reader", 1), ("replay", 1), ("d0", 4)):
        changed, entry = modified()
        entry["dimensions"][key] = value
        other, = read_probe_inputs(changed).observations
        assert not current.comparable(other)


def test_impossible_attention_and_head_populations_keep_their_omissions():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    attention = dict(head=0, rows=4, query_len=4, key_len=2, invalid_rows=0, masked_rows=0, valid_rows=4,
                     rich_rows=4, entropy=math.log(2), entropy_share=1.)
    head = dict(positions=0, overflow_positions=3, nonfinite_positions=1, calls=1, vocab=2, reference="float32")
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="counts", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, bad in enumerate((dict(attention, entropy=2.), dict(attention, masked_rows=1),
                                 dict(attention, entropy_share=1.1), dict(attention, q_rms=1.),
                                 dict(attention, rich_rows=0), dict(attention, rows=4097))):
            assert inputs.summary("attention", _supplied(order=i), bad) == "invalid"
        for i, bad in enumerate((dict(head, reference="float16"), dict(head, vocab=4),
                                 dict(head, positions=1), dict(head, gap=.5)), 6):
            assert inputs.summary("head", _supplied(order=i), bad) == "invalid"
        assert inputs.summary("head", _supplied(order=10), head) is None
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [o.order for o in result.omissions] == list(range(10))
    overflow, = result.observations
    assert overflow.summary["overflow_positions"] == 3 and "gap" not in overflow.summary


def test_lazy_math_views_are_refused_before_sampling_both_sides_and_the_mask():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    lazy = torch.tensor([1+2j]).conj().imag.expand(65537)
    plain = torch.ones(1).expand_as(lazy)
    keep = torch.ones(1, dtype=torch.bool).expand_as(lazy)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="views", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        assert inputs.sample("activation", _facts(), lazy, edges=[0, 1]) == "invalid"
        assert inputs.sample("residual", _facts(order=1), plain, before=lazy) == "invalid"
        assert inputs.sample("normalization", _facts(order=2), lazy, before=plain, epsilon=1e-5) == "invalid"
        assert inputs.sample("activation", _facts(order=3), plain, edges=[0, 1], mask=lazy) == "invalid"
        assert inputs.sample("residual", _facts(order=4), plain, before=plain, mask=keep) is None
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [o.reason for o in result.omissions] == ["unsupported", "unsupported", "unsupported", "mask"]
    good, = result.observations
    assert good.summary["sampled"] == 4096 and good.summary["rms_ratio"] == 1


def test_replay_moments_preserve_cancellation_adjacent_values_and_float64_extremes():
    import sys
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    peak = sys.float_info.max
    lower = math.nextafter(peak, 0.)
    a = 2**60
    values = (torch.tensor([-3*a, a, 2*a, 1], dtype=torch.float32),
              torch.tensor([-3*a, 1, a, 2*a], dtype=torch.float64),
              torch.tensor([2**53-1, 2**53], dtype=torch.float64),
              torch.tensor([lower, peak], dtype=torch.float64),
              torch.tensor([-peak, peak], dtype=torch.float64),
              torch.tensor([peak, peak], dtype=torch.float64))
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="exact", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for order, tensor in enumerate(values):
            assert inputs.sample("activation", _facts(order=order), tensor, edges=[-1., 1.]) is None
        session.step()
    fp32, fp64, adjacent, high, opposite, constant = (
        o.summary for o in read_probe_inputs(sink.records[0]).observations)
    assert fp32["mean"] == fp64["mean"] == .25
    assert adjacent["mean"] == 2**53 and adjacent["std"] == .5
    assert high["mean"] == lower and high["std"] == (peak - lower) / 2
    assert opposite["mean"] == 0 and opposite["std"] == opposite["rms"] == peak
    assert constant["mean"] == constant["rms"] == peak and constant["std"] == 0


def test_ratios_withhold_underflow_but_keep_a_measured_zero():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    tiny = math.ulp(0.)
    sink = tq.MemorySink()
    head = dict(vocab=2, positions=4, overflow_positions=0, nonfinite_positions=0, calls=1,
                norm=4., mean=-2., log_z=3., reference="float64", reference_rms=1e200)
    with tq.init(torch.nn.Linear(1, 1), run_id="ratios", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for order, (after, before) in enumerate(((tiny, 4*tiny), (0., 4*tiny), (4*tiny, tiny),
                                                 (1e-200, 1e200), (1e200, 1e-200), (2e-200, 1e-200))):
            x, y = [torch.tensor([v, 0., 0., 0.], dtype=torch.float64) for v in (before, after)]
            assert inputs.sample("residual", _facts(order=order), y, before=x) is None
        for order, gap in enumerate((1e-200, 0.), 6):
            assert inputs.summary("head", _supplied(order=order, reduction="float64"), dict(head, gap=gap)) is None
        session.step()
    observations = read_probe_inputs(sink.records[0]).observations
    assert [o.summary["rms_ratio"] for o in observations[:6]] == [None, 0., None, None, None, 2.]
    assert [o.summary["gap_relative"] for o in observations[6:]] == [None, 0.]


def test_comparison_tracks_selected_positions_and_attention_denominators_on_both_axes():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    head = dict(vocab=2, positions=4, overflow_positions=0, nonfinite_positions=0, calls=1,
                norm=4., mean=-2., log_z=3., gap=.1, reference="float32", reference_rms=2.)
    attention = dict(head=0, rows=4, query_len=4, key_len=2, invalid_rows=0, masked_rows=0, valid_rows=4,
                     rich_rows=3, entropy=math.log(2)*.75, entropy_share=1.)

    def measure(stage, data, **changes):
        sink = tq.MemorySink()
        with tq.init(torch.nn.Linear(1, 1), run_id="support", sink=sink, quiet=True, auto_step=False) as session:
            inputs = ProbeInputs(session.record_measurement)
            assert inputs.summary(stage, _supplied(**changes), data) is None
            session.step()
        reading, = read_probe_inputs(sink.records[0]).observations
        return reading

    def check(a, b, expected):
        assert a.comparable(b._replace(step=2, attempt=a.attempt)) is expected
        assert a.comparable(b._replace(rank=1)) is expected

    full = measure("head", head)
    check(full, measure("head", dict(head, positions=1)), False)
    check(full, measure("head", dict(head, positions=1, overflow_positions=2, nonfinite_positions=1)), True)
    check(full, measure("head", head, sampling=99), False)
    mixed = measure("attention", attention)
    check(mixed, measure("attention", dict(attention, rich_rows=2, entropy=math.log(2)/2)), False)
    check(mixed, measure("attention", dict(attention, valid_rows=3, invalid_rows=1, entropy=math.log(2))), False)
    check(mixed, measure("attention", dict(attention, entropy_share=.5, entropy=math.log(2)*.375)), True)
    check(mixed, measure("attention", attention, mask_id=9), False)


def test_supplied_population_identities_and_order_statistics_must_be_possible():
    import copy
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    counts = dict(finite=2, nan=0, posinf=0, neginf=0)
    moments = dict(counts, zeros=0, abs_max=2., mean=2., std=0., rms=2.)
    pair = dict(sampled=2, masked=0, input_dtype="float32", input=moments, output=moments)
    data = dict(counts, edges=[-1., 1.], counts=[2], underflow=0, overflow=0)
    mixed = dict(sampled=2, masked=0, zeros=1, distribution=data, p01=0., p50=0., p99=1.,
                 abs_max=1., mean=.5, std=.5, rms=.70710677)
    single = dict(sampled=1, masked=0, zeros=1, distribution=dict(data, finite=1, counts=[1]),
                  p01=1., p50=1., p99=1.)
    bad = (
        ("residual", dict(pair, output=dict(moments, rms=0.))),
        ("normalization", dict(pair, input=dict(moments, mean=1.), epsilon=1e-5)),
        ("activation", single),
        ("activation", dict(single, zeros=0, p01=.5)),
        ("activation", dict(mixed, zeros=0)),
        ("activation", dict(mixed, p01=-1., p50=-1.)),
        ("activation", dict(mixed, rms=.8)),
        ("activation", dict(mixed, mean=.1, std=0., rms=.1)),
        ("activation", dict(mixed, zeros=0, p01=1., p50=1., mean=0., std=1., rms=1.)),
    )
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="consistent", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, (stage, summary) in enumerate(bad):
            assert inputs.summary(stage, _supplied(order=i), summary) == "invalid", i
        assert inputs.summary("activation", _supplied(order=9), mixed) is None
        assert inputs.summary("residual", _supplied(order=10), pair) is None
        session.step()
    row, = sink.records
    result = read_probe_inputs(row)
    assert [x.order for x in result.observations] == [9, 10]
    assert [o.order for o in result.omissions] == list(range(9))
    for i in (9, 10):
        damaged = copy.deepcopy(row)
        entry = damaged["measurements"]["entries"][i]
        if i == 9:
            entry["metadata"]["zeros"] = 2
        else:
            entry["value"][0]["rms"] = 0.
        read = read_probe_inputs(damaged)
        assert [o.order for o in read.observations] == [19 - i]
        assert any(o.reason == "unreadable" for o in read.omissions)


def test_entropy_share_is_bounded_by_the_numbers_of_visible_keys_and_choice_rows():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    # Two rich rows out of four valid rows. Their lengths can be 2 through 8.
    base = dict(head=0, rows=4, query_len=4, key_len=8, invalid_rows=0, masked_rows=0,
                valid_rows=4, rich_rows=2, entropy_share=.5)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="entropy", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, entropy in enumerate((0., .17, .53, .1732868, .25, .5198604)):
            facts = _supplied(order=i, shape=(1, 4, 8))
            status = inputs.summary("attention", facts, dict(base, entropy=entropy))
            assert status == ("invalid" if i < 3 else None)
        two = dict(base, key_len=2, rich_rows=4, entropy=0., entropy_share=1.)
        assert inputs.summary("attention", _supplied(order=6), two) == "invalid"
        assert inputs.summary("attention", _supplied(order=7), dict(two, entropy=.5, entropy_share=0.)) == "invalid"
        for i, dtype in enumerate(("float16", "bfloat16", "float32", "float64"), 8):
            entropy = float(torch.tensor(math.log(2), dtype=getattr(torch, dtype)))
            assert inputs.summary("attention", _supplied(order=i, reduction=dtype), dict(two, entropy=entropy)) is None
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [item.order for item in result.observations] == [3, 4, 5, 8, 9, 10, 11]
    assert [o.order for o in result.omissions] == [0, 1, 2, 6, 7]


def test_subnormal_rms_rounding_cannot_turn_a_half_ratio_into_one():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    tiny = math.ulp(0.)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="scale", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for order, values in enumerate(([tiny, 0., 0.], [tiny])):
            x = torch.tensor(values, dtype=torch.float64)
            assert inputs.sample("residual", _facts(order=order), x, before=2*x) is None
        session.step()
    rounded, exact = read_probe_inputs(sink.records[0]).observations
    assert rounded.summary["rms_ratio"] is None and exact.summary["rms_ratio"] == .5


def test_quantile_signs_agree_with_zero_mass_and_the_final_right_edge():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    data = dict(edges=[-2., 0., 2.], counts=[49, 51], finite=100, underflow=0, overflow=0, nan=0, posinf=0, neginf=0)
    valid = dict(sampled=100, masked=0, zeros=1, distribution=data, p01=-1., p50=0., p99=1.)
    last = dict(valid, distribution=dict(data, edges=[-2., 0.], counts=[50], overflow=50))
    single = dict(sampled=1, masked=0, zeros=0, distribution=dict(data, finite=1, counts=[0, 1]),
                  mean=1., abs_max=1., std=.00001, rms=1.)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="signs", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, info in enumerate((valid, last, dict(valid, p50=.5), dict(last, p50=-.5), single)):
            status = inputs.summary("activation", _supplied(shape=(100,), order=i), info)
            assert status == (None if i < 2 else "invalid"), i
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [o.order for o in result.observations] == [0, 1]
    assert [o.order for o in result.omissions] == [2, 3, 4]


def test_a_recorded_extreme_bounds_the_peak_only_when_its_rank_is_in_the_sample():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="support", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, n in enumerate((99, 100)):
            counts = dict(edges=[-2., 2.], counts=[n], finite=n, underflow=0, overflow=0, nan=0, posinf=0, neginf=0)
            mean = (n - 99) / n
            facts = dict(sampled=n, masked=0, zeros=0, distribution=counts, abs_max=2., mean=mean,
                         std=math.sqrt(1+3/n - mean**2), rms=math.sqrt(1+3/n), p01=-1., p50=-1., p99=1.)
            status = inputs.summary("activation", _supplied(order=i, shape=(n,)), facts)
            assert status == ("invalid" if n == 99 else None)
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [o.order for o in result.observations] == [1]


def test_a_rounded_population_std_stays_with_its_observed_rms():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    # The population counts at -2,-1,0,1,2 are 68,66,128,69,69. A running
    # float64 variance on sorted rows rounds differently from a direct RMS.
    counts = dict(finite=400, nan=0, posinf=0, neginf=0)
    summary = dict(counts, zeros=128, mean=.0125, abs_max=2., std=1.3066536457684537, rms=1.306713434537198)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="rounded", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        assert inputs.summary("residual", _supplied(shape=(400,), reduction="float64", dtype="float64"),
                              dict(input=summary, output=summary, input_dtype="float64", sampled=400, masked=0)) is None
        session.step()
    good, = read_probe_inputs(sink.records[0]).observations
    assert good.summary["rms_ratio"] == 1 and good.summary["input"]["std"] == summary["std"]


def test_derived_summaries_allow_sequential_float32_accumulation_but_keep_zero_and_point_support_exact():
    import struct
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    def average(x, n):
        total = 0.
        for _ in range(n):
            total = f32(total + x)
        return f32(total / n)

    sink = tq.MemorySink()
    peak = f32(.1)
    with tq.init(torch.nn.Linear(1, 1), run_id="rounded", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, n in enumerate((1, 10, 4096)):
            attention = dict(rows=n, head=0, query_len=n, key_len=2, valid_rows=n, rich_rows=n, invalid_rows=0,
                             masked_rows=0, entropy=average(f32(math.log(2)), n), entropy_share=1.)
            assert inputs.summary("attention", _supplied(order=2*i, shape=(1, n, 2)), attention) is None
            average_x = average(peak, n)
            stats = dict(finite=n, zeros=0, neginf=0, posinf=0, nan=0,
                         abs_max=peak, mean=average_x, std=0., rms=average_x)
            pair = dict(sampled=n, masked=0, input=stats, output=stats, input_dtype="float32")
            assert inputs.summary("residual", _supplied(order=2*i+1, shape=(n,), dtype="float32"), pair) is None
        shifted = dict(pair, output=dict(stats, mean=peak*1.001))
        assert inputs.summary("residual", _supplied(order=6, shape=(n,)), shifted) == "invalid"
        assert inputs.summary("attention", _supplied(order=7, shape=(1, n, 2)),
                              dict(attention, entropy=.69)) == "invalid"
        zeros = dict(stats, zeros=n, abs_max=0., mean=1e-30, rms=0.)
        assert inputs.summary("residual", _supplied(order=8, shape=(n,)), dict(pair, output=zeros)) == "invalid"
        spread = dict(stats, mean=0., std=average_x)
        assert inputs.summary("residual", _supplied(order=9, shape=(n,)), dict(pair, output=spread)) is None
        assert inputs.summary("attention", _supplied(order=10, shape=(1, n, 2)),
                              dict(attention, entropy_share=1.00003)) is None
        assert inputs.summary("attention", _supplied(order=11, shape=(1, n, 2)),
                              dict(attention, entropy_share=1.001)) == "invalid"
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [r.order for r in result.observations] == [0, 1, 2, 3, 4, 5, 9, 10]
    assert [r.order for r in result.omissions] == [6, 7, 8, 11]
    assert result.observations[4].summary["entropy"] == .6931318044662476
    assert result.observations[5].summary["input"]["mean"] == .10000385344028473


@pytest.mark.parametrize("exponent", [False, True])
def test_a_supplied_peak_requires_occupied_support_even_without_percentiles(exponent):
    import copy
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    cases = (
        ([4., 5.], [1], 0, 0), ([-7., -6.], [1], 0, 0),
        ([4., 5.], [0], 0, 1), ([-7., -6.], [0], 1, 0),
        ([0., 1.], [1], 0, 0), ([4., 5.], [0], 1, 0), ([-7., -6.], [0], 0, 1),
    )
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="bucket", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, (edges, counts, low, high) in enumerate(cases):
            histogram = dict(edges=edges, counts=counts, underflow=low, overflow=high,
                             finite=1, nan=0, posinf=0, neginf=0)
            summary = dict(sampled=1, masked=0, zeros=0, exponent=exponent, distribution=histogram)
            stats = dict(summary, mean=1., abs_max=1., std=0., rms=1.)
            assert inputs.summary("activation", _supplied(order=2*i), stats) == ("invalid" if i < 4 else None)
            assert inputs.summary("activation", _supplied(order=2*i+1), summary) is None
        session.step()
    row = copy.deepcopy(sink.records[0])
    good = read_probe_inputs(row)
    assert [o.order for o in good.omissions] == [0, 2, 4, 6]
    assert len(good.observations) == 10
    assert all(("intervals" in o.summary) == (not exponent) for o in good.observations)
    row["measurements"]["entries"][8]["value"]["edges"] = [4., 5.]
    damaged = read_probe_inputs(row)
    assert len(damaged.observations) == 9 and any(o.reason == "unreadable" for o in damaged.omissions)


def test_exponent_support_counts_only_nonzero_positions_and_must_include_the_true_power():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    # One -8 among fifteen zeros. The final edge and the low/high tails are distinct.
    hist = dict(edges=[1., 2., 3.], counts=[0, 1], finite=1, underflow=0, overflow=0, nan=0, posinf=0, neginf=0)
    base = dict(sampled=16, masked=0, zeros=15, exponent=True, distribution=hist,
                mean=-.5, abs_max=8., std=math.sqrt(3.75), rms=2.)
    facts = _supplied(shape=(16,))
    valid = (base, dict(base, distribution=dict(hist, edges=[1., 3., 4.])),
             dict(base, distribution=dict(hist, edges=[4., 5., 6.], counts=[0, 0], underflow=1)),
             dict(base, distribution=dict(hist, edges=[0., 1., 2.], counts=[0, 0], overflow=1)))
    invalid = (dict(base, distribution=dict(hist, counts=[1, 0])),
               dict(base, distribution=dict(hist, counts=[0, 0], overflow=1)),
               dict(base, distribution=dict(hist, counts=[0, 0], underflow=1)),
               dict(base, distribution=dict(hist, edges=[1., 3., 4.], counts=[1, 0])),
               dict(base, distribution=dict(hist, edges=[2., 3., 4.], counts=[1, 0])))
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="power", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, summary in enumerate(valid + invalid):
            status = inputs.summary("activation", dict(facts, order=i), summary)
            assert status == (None if i < len(valid) else "invalid")
        bucket = dict(sampled=2, masked=0, zeros=0, exponent=True, p01=-1., p50=-1., p99=8.)
        for i, bins in enumerate(([1, 1], [2, 0], [0, 2])):
            data = dict(hist, finite=2, edges=[0., 1., 3.], counts=bins)
            assert inputs.summary("logits", dict(facts, order=10+i), dict(bucket, distribution=data)) == (
                None if i == 0 else "invalid")
        fractional = dict(hist, edges=[0., 1.2, 1.8])
        assert inputs.summary("logits", dict(facts, order=13),
                              dict(sampled=1, masked=0, zeros=0, exponent=True, distribution=fractional)) == "invalid"
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [o.order for o in result.observations] == [0, 1, 2, 3, 10]
    assert result.observations[0].summary["zero_fraction"] == 15/16


def test_mass_on_both_sides_of_zero_limits_signed_and_absolute_moments():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    # Only one sampled point is nonzero. Zero mass cannot witness the peak.
    counts = dict(nan=0, posinf=0, neginf=0)
    hist = dict(counts, finite=2, underflow=0, overflow=0, edges=[-1., 0., 1.], counts=[0, 2])
    sample = dict(sampled=2, masked=0, zeros=1, mean=.5, std=.5, abs_max=1., rms=math.sqrt(.5))
    mixed = dict(sample, distribution=dict(hist, counts=[1, 1]))
    positive = dict(sample, distribution=hist)
    negative = dict(mixed, mean=-.5)
    missing_peak = dict(sample, distribution=dict(hist, edges=[-.5, 0., .5]))
    hidden_peak = dict(sample, distribution=dict(hist, edges=[0., .25, .5], counts=[1, 1]))
    open_edge = dict(sample, distribution=dict(hist, edges=[-1., 1., 2.], counts=[2, 0]))
    far = dict(sample, distribution=dict(hist, edges=[-2., -1., 1.], counts=[1, 1]))

    # Both signs can produce the peak, but the RMS cannot be below .9.
    bands = dict(counts, finite=4, underflow=2, overflow=2, edges=[-.9, .9], counts=[0])
    outside = dict(distribution=bands, sampled=4, masked=0, zeros=0, mean=0., std=.7, abs_max=1., rms=.7)
    # Only one of four magnitudes can have exponent 0. The others are < 1/8.
    powers = dict(counts, finite=4, underflow=0, overflow=0, edges=[-8., -3., 0., 1.], counts=[3, 0, 1])
    incompatible = dict(outside, exponent=True, distribution=powers, rms=1., std=1.)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="bounds", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, data in enumerate((positive, negative, mixed, missing_peak, hidden_peak, open_edge, far,
                                  outside, incompatible)):
            status = inputs.summary("activation", _supplied(order=i), data)
            assert status == (None if i < 2 else "invalid"), i
        session.step()
    observed = read_probe_inputs(sink.records[0])
    assert [o.summary["mean"] for o in observed.observations] == [.5, -.5]


def test_one_point_must_reach_the_reported_peak_within_the_occupied_ranges():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    # +1 is excluded by the interior edge. The peak would have to be -1.
    data = dict(finite=4, nan=0, posinf=0, neginf=0, underflow=0, overflow=0, edges=[-1., 1., 2.], counts=[4, 0])
    constant = dict(sampled=4, masked=0, zeros=0, abs_max=1., mean=1., std=0., rms=1., distribution=data)
    # With one magnitude 1 and three at least .25, the RMS is at least sqrt(19/64).
    powers = dict(data, edges=[-2., -1., 1.], counts=[3, 1])
    too_small = dict(constant, exponent=True, distribution=powers, rms=.53, mean=.265, std=.265*math.sqrt(3))
    minimum = math.sqrt(19/64)
    sure = dict(too_small, rms=minimum, mean=7/16, std=math.sqrt(19/64 - (7/16)**2))
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="peak", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, summary in enumerate((constant, too_small, dict(constant, mean=-1.), sure)):
            assert inputs.summary("logits", _supplied(order=i), summary) == ("invalid" if i < 2 else None)
        session.step()
    assert [i.order for i in read_probe_inputs(sink.records[0]).observations] == [2, 3]


def test_exponent_buckets_must_support_the_signed_interval_between_known_ranks_without_a_peak():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    hist = dict(edges=[0., 1., 2.], counts=[2, 1], finite=4, underflow=0, overflow=1, nan=0, posinf=0, neginf=0)
    span = dict(sampled=4, masked=0, zeros=0, exponent=True, p01=1., p50=1., p99=2.)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="span", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, data in enumerate((hist, dict(hist, underflow=1, overflow=0), dict(hist, counts=[2, 2], overflow=0))):
            status = inputs.summary("activation", _supplied(order=i), dict(span, distribution=data))
            assert status == (None if i == 2 else "invalid")
        part = dict(hist, finite=2, counts=[0, 1])
        zero = dict(span, zeros=2, p01=0., p50=0., distribution=part)
        assert inputs.summary("activation", _supplied(order=3), zero) == "invalid"
        session.step()
    result, = read_probe_inputs(sink.records[0]).observations
    assert "abs_max" not in result.summary


def test_the_peak_and_measured_minimum_must_be_possible_in_the_same_occupied_bins():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="endpoints", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, (n, edges, counts) in enumerate((
            (100, [-2, 2], [100]), (100, [-2, 2, 3], [99, 1]), (100, [-2, 2, 3], [100, 0]),
            (99, [-2, 2], [99]), (99, [-2, 2, 3], [99, 0]),
        )):
            data = dict(edges=edges, counts=counts, underflow=0, overflow=0, finite=n, nan=0, posinf=0, neginf=0)
            mean = (n - 99)/n
            sample = dict(sampled=n, masked=0, distribution=data, zeros=0, abs_max=2., mean=mean,
                          std=math.sqrt(1+3/n - mean**2), rms=math.sqrt(1+3/n), p01=-1., p50=-1., p99=1.)
            status = inputs.summary("activation", _supplied(order=i, shape=(n,)), sample)
            assert status == (None if i < 2 else "invalid"), i
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [o.order for o in result.observations] == [0, 1]
    assert [o.order for o in result.omissions] == [2, 3, 4]


@pytest.mark.parametrize("exponent", [False, True])
def test_signed_order_statistics_respect_the_declared_dtype_even_without_moments(exponent):
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    hist = dict(edges=[-25, 16] if exponent else [-65536, 65536], counts=[1], underflow=0, overflow=0,
                finite=1, nan=0, posinf=0, neginf=0)
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="physical", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, value in enumerate((65504., -65504., 2.**-24, -2.**-24, 65536., -65536., 2.**-25, -2.**-25)):
            sample = dict(sampled=1, masked=0, zeros=0, exponent=exponent, distribution=hist,
                          p01=value, p50=value, p99=value)
            for j, dtype in enumerate(("float16", "float32")):
                status = inputs.summary("activation", _supplied(order=2*i+j, shape=(1,), dtype=dtype), sample)
                assert status == (None if i < 4 or j else "invalid")
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [o.order for o in result.omissions] == [8, 10, 12, 14]


def test_signed_gaps_share_one_exponent_budget_and_repeated_ranks_spend_a_point_once():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    def submit(order, n, zeros, tails, low, middle):
        data = dict(edges=[0., 1.], counts=[n-zeros-tails], underflow=0, overflow=tails, finite=n-zeros,
                    nan=0, posinf=0, neginf=0)
        item = dict(sampled=n, masked=0, zeros=zeros, exponent=True, distribution=data, p01=low, p50=middle, p99=1.)
        return inputs.summary("activation", _supplied(order=order, shape=(n,)), item)

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="gaps", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        # At 101 values, only ranks 0 and 100 can exceed the magnitude of both observed endpoints.
        assert submit(0, 101, 0, 2, -1., 1.) is None
        assert submit(1, 101, 0, 3, -1., 1.) == "invalid"
        assert submit(2, 2, 1, 0, 0., 0.) is None
        assert submit(3, 4, 1, 0, 0., 0.) == "invalid"
        assert submit(4, 4, 2, 0, 0., 0.) is None
        assert submit(5, 4, 2, 0, -1., -1.) == "invalid"
        assert submit(6, 4, 1, 0, -1., -1.) is None
        session.step()
    result = read_probe_inputs(sink.records[0])
    assert [o.order for o in result.observations] == [0, 2, 4, 6]
    assert [o.order for o in result.omissions] == [1, 3, 5]


def test_paired_support_uses_each_sides_own_dtype_and_empty_bins_do_not_supply_extremes():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    def fixed(x):
        return dict(finite=1, zeros=0, nan=0, posinf=0, neginf=0, std=0., mean=x, abs_max=abs(x), rms=abs(x))

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="limits", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, (before, after) in enumerate((("float32", "float16"), ("float16", "float32"))):
            facts = _supplied(order=i, dtype=after, shape=(1,))
            pair = dict(sampled=1, masked=0, input=fixed(-65536.), output=fixed(2.**-25), input_dtype=before)
            assert inputs.summary("residual", facts, pair) == "invalid"
        assert inputs.summary("residual", _supplied(order=2, dtype="float32", shape=(1,)),
                              dict(pair, input_dtype="float32")) is None
        for i, (edges, counts, low, high) in enumerate((
            ([0., 65504.], [0], 0, 1), ([-65504., 0.], [0], 1, 0),
            ([-2.**-25, 2.**-25], [1], 0, 0), ([65504., 65536.], [1], 0, 0),
        ), 3):
            hist = dict(finite=1, nan=0, posinf=0, neginf=0, edges=edges, counts=counts, underflow=low, overflow=high)
            item = dict(sampled=1, masked=0, zeros=0, distribution=hist)
            assert inputs.summary("logits", _supplied(order=i), item) == (None if i == 6 else "invalid")
        session.step()
    assert [r.order for r in read_probe_inputs(sink.records[0]).observations] == [2, 6]


def test_integer_edges_retain_their_side_of_a_large_float_during_sampling_and_readback():
    from tensorquill.capture_probes import ProbeInputs
    from tensorquill.evidence_probes import read_probe_inputs

    x = 2**60
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), run_id="edge", sink=sink, quiet=True, auto_step=False) as session:
        inputs = ProbeInputs(session.record_measurement)
        for i, value in enumerate((x, -x)):
            tensor = torch.tensor([value], dtype=torch.float64)
            assert inputs.sample("activation", _facts(order=i*2), tensor, edges=[-2*x, value+1, 2*x]) is None
            assert inputs.sample("activation", _facts(order=i*2+1), tensor, edges=[-2*x, value-1]) is None
        session.step()
    items = read_probe_inputs(sink.records[0]).observations
    assert [p.summary["distribution"]["counts"] for p in items] == [[1, 0], [0], [1, 0], [0]]
    assert [p.summary["distribution"]["overflow"] for p in items] == [0, 1, 0, 1]
