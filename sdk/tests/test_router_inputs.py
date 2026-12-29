"""Per-call observations on the public router path, independent of the training judgment."""

import math

import pytest
import torch

import tensorquill as tq
from tensorquill.flight import record_to_row, row_to_record


def _facts(**changes):
    return dict(dict(observed_step=0, call=0, router_id=2, config_id=4, expert_set=6, mask_id=8,
                     experts=3, top_k=2, stage=0, scoring=0), **changes)


def _capture(report):
    from tensorquill.capture_routing import RouterInputs
    from tensorquill.evidence_routing import read_router_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, every=8, auto_step=False, quiet=True) as session:
        report(RouterInputs(session.record_measurement))
        session.step(microbatches=2)
        session.step(step=257)
    rows = [read_router_inputs(row_to_record(record_to_row(row))) for row in sink.records]
    assert not rows[0].segments
    return rows[1]


def test_a_change_within_one_update_preserves_both_populations_and_zero_steps():
    def report(inputs):
        counts = [1, 1, 0]
        assert inputs.record(_facts(eligible=1, shard_id=3, replica_id=5), counts) is None
        counts.clear()
        inputs.record(_facts(call=1, config_id=9, top_k=1, eligible=2), [1, 1, 0])
        inputs.record(_facts(observed_step=257, top_k=1, eligible=0), [0, 0, 0])

    evidence = _capture(report)
    assert not evidence.omissions and not evidence.overflow
    first, second, empty = evidence.segments
    assert first == dict(_facts(eligible=1, shard_id=3, replica_id=5), counts=[1, 1, 0], assignments=2,
                         excluded_experts=[False] * 3)
    assert (second["call"], second["config_id"], second["top_k"], second["eligible"]) == (1, 9, 1, 2)
    assert second["counts"] == first["counts"]
    assert empty["observed_step"] == 257 and empty["assignments"] == empty["eligible"] == 0


def test_drops_unassigned_and_excluded_inputs_do_not_fill_missing_experts():
    def report(inputs):
        facts = _facts(stage=1, eligible=3, dropped=2, unassigned=1, excluded=9, unrouted=1, experts=4)
        inputs.record(facts, [1, 2, 0, None], excluded=[False, False, False, True])
        inputs.record(dict(facts, call=1), [1, None, 0, None], excluded=[False, False, False, True])
        inputs.record(dict(facts, call=2, unassigned=-1), [1, 2, 0, 0])
        inputs.record(dict(facts, call=3, dropped=1), [1, 2, 0, 0])
        inputs.record(dict(facts, call=4), [1, 2, 0, 0], excluded=[False, False, False, True])

    evidence = _capture(report)
    whole, partial, invalid = evidence.segments
    assert whole["assignments"] == 3 and whole["excluded"] == 9
    assert (whole["dropped"], whole["unassigned"], whole["unrouted"]) == (2, 1, 1)
    assert partial["counts"] == [1, None, 0, None] and partial["assignments"] is None
    assert partial["excluded_experts"] == [False, False, False, True]
    assert invalid["assignments"] == 3 and invalid["dropped"] == 2
    assert invalid["invalid"] == ("unassigned",) and "unassigned" not in invalid
    assert evidence.omissions == ("invalid", "invalid")


def test_only_supplied_losses_have_a_router_owner_reduction_and_real_support():
    auxiliary = dict(router_id=2, loss_id=17, reduction=1, sum=6, support=2)
    expert = dict(router_id=2, loss_id=18, reduction=1, sums=[8, -2, None], support=[4, 1, None])

    def report(inputs):
        for i, (losses, aux) in enumerate([
            (None, auxiliary), (expert, dict(auxiliary, sum=4, support=8)),
            (dict(expert, router_id=3), None), (None, dict(auxiliary, reduction=None)),
            (None, dict(auxiliary, support=0)), (dict(expert, support=[4, None, None]), None),
            (None, dict(auxiliary, support=0, sum=0)), (None, {"sum": 9, "support": 3}),
        ]):
            inputs.record(_facts(call=i, eligible=5), [4, 3, 3], losses=losses, auxiliary=aux)

    evidence = _capture(report)
    first, second, empty = evidence.segments
    assert "losses" not in first and first["auxiliary"] == auxiliary
    assert second["losses"] == expert
    assert second["auxiliary"] == dict(auxiliary, sum=4, support=8)
    assert empty["auxiliary"]["support"] == 0 and "losses" not in empty
    assert evidence.omissions == ("invalid",) * 5


def test_actual_choices_preserve_drops_ties_and_the_original_entropy_population():
    def report(inputs):
        facts = _facts(experts=2, stage=1)
        inputs.choices(facts, [[0, 1]], applied=[[True, False]], logits=[[0., -1000.]], scores=[[1., 0.]])
        inputs.choices(dict(facts, call=1), [[1, 0], [0, 1], [1, 0], [0, 1]],
                       applied=[[True, False], [True, True], [False, False], [True, True]],
                       eligible=[True, True, True, False], scores=[[.5, .5]] * 4,
                       logits=[[0., 0.]] * 3 + [[1., 1000.]])
        inputs.choices(_facts(call=2), [[-1, 0], [-1, -1]])
        inputs.choices(_facts(call=3), [])

    first, second, third, empty = _capture(report).segments
    assert first["counts"] == [1, 0] and first["scores"] == [1., 0.]
    assert first["entropy_sum"] == 0 and first["entropy_support"] == 1 and first["max_abs_logit"] == 1000.
    assert second["counts"] == [1, 2] and second["scores"] == [.5, 1.]
    assert (second["eligible"], second["excluded"], second["dropped"], second["unrouted"]) == (3, 1, 3, 1)
    assert second["entropy_support"] == 3 and second["entropy_sum"] == pytest.approx(3 * math.log(2))
    assert second["z_loss_sum"] == pytest.approx(3 * math.log(2)**2) and second["max_abs_logit"] == 0
    assert (third["assignments"], third["unassigned"], third["unrouted"]) == (1, 3, 1)
    assert not third.keys() & {"entropy_sum", "max_abs_logit", "scores"}
    assert empty["counts"] == [0, 0, 0] and empty["eligible"] == empty["unrouted"] == 0


def test_sigmoid_entropy_and_shifted_softmax_keep_different_evidence():
    def report(inputs):
        for i, (mode, logits) in enumerate([(1, [[0., math.log(3)]]), (1, [[-1e30, -1e30]]),
                                            (0, [[0., 0.]]), (0, [[7., 7.]])]):
            inputs.choices(_facts(experts=2, top_k=1, scoring=mode, call=i), [[1]], logits=logits)
        inputs.record(_facts(scoring=1, eligible=2, entropy_sum=.5, entropy_support=1,
                             max_abs_logit=10., z_loss_sum=1.), [2, 1, 1])

    result = _capture(report)
    sigmoid, large, a, b = result.segments
    assert sigmoid["entropy_sum"] == pytest.approx(-.4 * math.log(.4) - .6 * math.log(.6))
    assert large["entropy_sum"] == pytest.approx(math.log(2))
    assert all("z_loss_sum" not in sample for sample in (sigmoid, large))
    assert a["entropy_sum"] == b["entropy_sum"] == pytest.approx(math.log(2))
    assert a["z_loss_sum"] != b["z_loss_sum"] and b["max_abs_logit"] == 7
    assert result.omissions == ("invalid",)


def test_mixtral_gate_triple_matches_plain_choices_with_and_without_padding():
    pytest.importorskip("transformers", minversion="5.6.0")
    from transformers.models.mixtral import modeling_mixtral as mixtral
    if not hasattr(mixtral, "MixtralTopKRouter"):
        pytest.skip("The linear gate does not expose choices")
    from tensorquill.readers.huggingface import MixtralRouterReader

    config = mixtral.MixtralConfig(hidden_size=3, num_local_experts=3, num_experts_per_tok=2)
    gate = mixtral.MixtralTopKRouter(config)
    with torch.no_grad():
        gate.weight.copy_(torch.eye(3))
    x = torch.tensor([[101., 42., -70.], [2., 0., 1.], [0., 3., 1.]], requires_grad=True)
    output = gate(x)
    before = [t.detach().clone() for t in output]

    def report(inputs, named):
        for i, mask in enumerate(([False, True, True], None, [False] * 3)):
            selected = [[True, True], [True, False], [True, True]] if i == 0 else None
            facts = _facts(call=i, stage=int(selected is not None), mask_id=i)
            if named:
                assert MixtralRouterReader.record(inputs, facts, output, eligible=mask, applied=selected) is None
            else:
                logits, scores, indices = (t.detach().tolist() for t in output)
                inputs.choices(facts, indices, eligible=mask, applied=selected, logits=logits, scores=scores)

        for shard, replica, row in [(4, 8, 1), (4, 9, 1), (5, 10, 2)]:
            selected = tuple(value[row:row+1] for value in output)
            facts = _facts(call=3, shard_id=shard, replica_id=replica)
            excluded = [row == 2, row == 1, False]
            if named:
                MixtralRouterReader.record(inputs, facts, selected, excluded=excluded)
            else:
                logits, scores, indices = (t.detach().tolist() for t in selected)
                inputs.choices(facts, indices, logits=logits, scores=scores, excluded=excluded)

    plain = _capture(lambda inputs: report(inputs, False))
    assert _capture(lambda inputs: report(inputs, True)) == plain
    masked, unmasked, empty, *copies = plain.segments
    assert [(s["observed_step"], s["shard_id"], s["replica_id"], s["counts"]) for s in copies] == [
        (0, 4, 8, [1, None, 1]), (0, 4, 9, [1, None, 1]), (0, 5, 10, [None, 1, 1])]
    assert masked["counts"] == [1, 1, 1] and masked["dropped"] == 1
    assert masked["scores"] == pytest.approx([.7310586, .880797, .1192029])
    assert (masked["eligible"], masked["excluded"], masked["max_abs_logit"]) == (2, 1, 3.)
    assert unmasked["counts"] == [2, 2, 2] and unmasked["max_abs_logit"] == 101.
    assert empty["counts"] == [0, 0, 0] and "entropy_sum" not in empty
    for actual, expected in zip(output, before):
        torch.testing.assert_close(actual, expected)
    output[0].sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_a_linear_gate_does_not_identify_selected_experts():
    from tensorquill.readers.huggingface import MixtralRouterReader

    def report(inputs):
        assert MixtralRouterReader.record(inputs, _facts(), torch.zeros(2, 3)) == "unsupported"

    result = _capture(report)
    assert not result.segments and result.omissions == ("unsupported",)


def test_a_probability_tuple_keeps_its_choices_but_has_no_logit_statistics(monkeypatch):
    import sys
    from types import SimpleNamespace
    from tensorquill.readers.huggingface import MixtralRouterReader

    def report(inputs):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="5.5.4"))
            MixtralRouterReader.record(inputs, _facts(), ([[.25, .5, .25]], [[2/3, 1/3]], [[1, 2]]))

    segment, = _capture(report).segments
    assert segment["counts"] == [0, 1, 1] and segment["scores"] == [0., 2/3, 1/3]
    assert not segment.keys() & {"max_abs_logit", "entropy_sum", "z_loss_sum"}


def test_retries_have_one_owner_and_contradictions_withhold_the_call(tmp_path):
    import json
    from tensorquill.capture_routing import RouterInputs
    from tensorquill.evidence_routing import read_router_inputs

    path = tmp_path / "choices.jsonl"
    with tq.init(torch.nn.Linear(1, 1), sink=tq.JsonlSink(path), auto_step=False, every=1, quiet=True) as session:
        inputs = RouterInputs(session.record_measurement)
        for i in [0, 0, 1, 2, 1]:
            inputs.record(_facts(eligible=1, call=i), [1, 1, 0])
        inputs.record(_facts(eligible=1, call=1), [1, 0, 1])
        inputs.record(_facts(eligible=1, call=3), [1, 1, 0])
        session.step()
    row, = [json.loads(line) for line in path.read_text().splitlines()]
    row["measurements"]["entries"][-1]["metadata"]["eligible"] = 0
    result = read_router_inputs(row)
    assert [seg["call"] for seg in result.segments] == [0, 2]
    assert sorted(result.omissions) == ["conflict", "unreadable"]
    scalar = read_router_inputs(dict(row, schema_version=2, record="scalars", seq=1))
    assert not scalar.segments and not scalar.omissions


def test_bad_and_over_budget_calls_leave_the_complete_wide_sibling_intact():
    def report(inputs):
        inputs.record(_facts(experts=4096, eligible=2), [0] * 128 + [2, 2] + [0] * 3966)
        inputs.record(_facts(call=1, experts=4097, eligible=0), [0] * 4097)
        inputs.record(_facts(call=2, eligible=1, prompt="hidden"), [1, 0, 1])
        inputs.record(_facts(call=3, eligible=2), [1, True, 1])
        inputs.choices(_facts(call=4), [[0, 0], [1, 1]])
        inputs.choices(_facts(call=5), [[0, 3]])
        inputs.choices(_facts(call=6), [[0, 1]], logits=[[0., 0.]])
        inputs.choices(_facts(call=7), [[0, 1]], scores=[[.2, .3]])
        inputs.choices(_facts(call=8), [[0, 1]], applied=[[True, True]])
        inputs.choices(_facts(call=9, stage=1), [[1, 2]])
        inputs.record(_facts(call=10, eligible=1), [0, 1, 1], scores=[0., .85, .85])
        inputs.record(_facts(call=11, eligible=1, unrouted=0, stage=1, dropped=2), [None, 0, 0])

    evidence = _capture(report)
    wide, = evidence.segments
    assert wide["counts"][128:130] == [2, 2] and wide["assignments"] == 4
    assert evidence.omissions == ("unsupported",) + ("invalid",) * 10


def test_device_and_oversize_inputs_are_refused_before_materialization(monkeypatch):
    from tensorquill.capture_routing import RouterInputs

    attempts, entries = [], []
    inputs = RouterInputs(lambda name, entry: entries.append(entry))
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", lambda t: attempts.append(t))
        patch.setattr(torch.Tensor, "cpu", lambda t: attempts.append(t))
        patch.setattr(torch.Tensor, "item", lambda t: attempts.append(t))
        assert inputs.choices(_facts(), torch.empty(3, 2, device="meta")) == "unsupported"
        assert inputs.choices(_facts(), torch.empty(2049, 2)) == "unsupported"
        assert inputs.record(_facts(eligible=1, router_id=torch.tensor(2)), [1, 1, 0]) == "invalid"
        assert inputs.choices(_facts(), [[1, 2]], logits=[[0., object(), 2.]]) == "invalid"
    assert not attempts
    assert all(entry["value"] is None for entry in entries)


def test_the_shared_row_budget_omits_a_whole_observation_and_keeps_the_next_call():
    def report(inputs):
        inputs.record(_facts(eligible=2**62, experts=4096, top_k=4096), [2**62] * 4096)
        inputs.choices(_facts(call=1), [[0, 2]])

    evidence = _capture(report)
    segment, = evidence.segments
    assert evidence.omissions == ("byte_limit",) and segment["counts"] == [1, 0, 1]


def test_compiled_observations_are_inert_and_callbacks_do_not_affect_training():
    import warnings
    from tensorquill.capture_routing import RouterInputs
    from tensorquill.readers.huggingface import MixtralRouterReader

    graphs, entries = [], []
    inputs = RouterInputs(lambda name, item: entries.append(item))
    facts = _facts()

    def backend(graph, args):
        graphs.append(graph)
        return graph.forward

    def forward(x):
        inputs.record(facts, [1, 0, 1])
        inputs.choices(facts, [[0, 2]])
        MixtralRouterReader.record(inputs, facts, (x, x, x))
        return x.square().sum()

    compiled = torch.compile(forward, fullgraph=True, backend=backend)
    for _ in range(2):
        x = torch.tensor([[2., 3.]], requires_grad=True)
        compiled(x).backward()
        torch.testing.assert_close(x.grad, torch.tensor([[4., 6.]]))
    assert len(graphs) == 1 and not entries

    def fail(name, item):
        warnings.warn("unavailable", stacklevel=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert RouterInputs(None).choices(facts, None) is None
        assert RouterInputs(fail).choices(facts, [[1, 2]]) == "capture_failed"
        assert RouterInputs(fail).record({}, []) == "capture_failed"


def test_a_job_interrupt_propagates_and_does_not_publish_a_partial_choice():
    import signal
    from tensorquill.capture_routing import RouterInputs

    alarm = ValueError("stop")
    signum = getattr(signal, "SIGUSR1", signal.SIGINT)

    def interrupt(number, frame):
        raise alarm

    def publish(name, entry):
        signal.raise_signal(signum)

    previous = signal.signal(signum, interrupt)
    try:
        with pytest.raises(ValueError) as exc:
            RouterInputs(publish).choices(_facts(), [[0, 1]])
        assert exc.value is alarm
    finally:
        signal.signal(signum, previous)


def test_score_and_loss_support_follow_expert_membership_and_replica_identity():
    losses = dict(router_id=2, loss_id=5, reduction=2, sums=[1., 0., None], support=[.25, 0., None])
    auxiliary = dict(router_id=2, loss_id=7, reduction=0, sum=2., support=1)
    facts = _facts(eligible=1, shard_id=10, replica_id=11, entropy_sum=math.log(2), entropy_support=1,
                   max_abs_logit=1., z_loss_sum=1., excluded=0, dropped=0, unassigned=0, unrouted=0)

    def report(inputs):
        for shard, replica in [(10, 11), (20, 21), (10, 12)]:
            inputs.record(dict(facts, shard_id=shard, replica_id=replica), [1, 1, None],
                          excluded=[False, False, True], scores=[.8, .2, None], losses=losses, auxiliary=auxiliary)
        inputs.record(dict(facts, call=1, entropy_sum=math.log(3)), [1, 1, None], excluded=[False, False, True])
        inputs.record(dict(facts, call=2), [1, 1, None], excluded=[False, False, True], scores=[.3, .4, None])
        inputs.record(dict(facts, call=3), [1, 1, None], excluded=[False, False, True],
                      losses=dict(losses, sums=[1., 0., 1.], support=[.25, 0., 2.]))

    evidence = _capture(report)
    assert [(s["shard_id"], s["replica_id"]) for s in evidence.segments] == [(10, 11), (20, 21), (10, 12)]
    first = evidence.segments[0]
    assert first["scores"] == [.8, .2, None] and first["losses"] == losses and first["auxiliary"] == auxiliary
    assert first["assignments"] == 2 and first["eligible"] == first["entropy_support"] == 1
    assert evidence.omissions == ("invalid",) * 3


def test_unavailable_or_incompatible_gate_fields_cannot_escape_into_training():
    from tensorquill.readers.huggingface import MixtralRouterReader

    class Alias:
        def __hash__(self):
            return hash("scoring")

        def __eq__(self, other):
            raise RuntimeError("private")

    def report(inputs):
        output = (None, [[.25, .75]], [[2, 0]])
        assert MixtralRouterReader.record(inputs, {Alias(): 0}, output) == "unsupported"
        assert MixtralRouterReader.record(inputs, _facts(scoring=1), output) == "unsupported"
        assert MixtralRouterReader.record(inputs, _facts(), output) is None

    evidence = _capture(report)
    segment, = evidence.segments
    assert segment["counts"] == [1, 0, 1] and segment["scores"] == [.75, 0., .25]
    assert "entropy_support" not in segment
    assert evidence.omissions == ("unsupported", "unsupported")


def test_a_flush_during_publication_keeps_the_original_observation_intact():
    from threading import Event, Thread
    from tensorquill.capture_routing import RouterInputs
    from tensorquill.evidence_routing import read_router_inputs

    ready, resume = Event(), Event()
    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, every=1, auto_step=False, quiet=True) as session:
        def delayed(name, entry):
            ready.set()
            if resume.wait(10):
                session.record_measurement(name, entry)

        facts = _facts(eligible=1)
        counts = [0, 1, 1]
        thread = Thread(target=RouterInputs(delayed).record, args=(facts, counts))
        thread.start()
        try:
            assert ready.wait(10)
            session.step()
            session.flush()
            facts.clear()
            counts.clear()
        finally:
            resume.set()
            thread.join(10)
        assert not thread.is_alive()
        session.step()
    before, after = map(read_router_inputs, sink.records)
    assert not before.segments
    segment, = after.segments
    assert segment["observed_step"] == 0 and segment["counts"] == [0, 1, 1]


def test_score_precision_survives_normalization_without_rescaling_the_recording():
    cast = [torch.tensor([[.8, .2]], dtype=torch.bfloat16),
            torch.tensor([[1/3, 2/3]], dtype=torch.float16),
            torch.tensor([[1/3, 2/3]], dtype=torch.float32),
            torch.tensor([[1/3, 2/3]], dtype=torch.float64)]

    def report(inputs):
        for i, scores in enumerate(cast):
            inputs.choices(_facts(call=i), [[0, 1]], scores=scores)
        inputs.record(_facts(call=4, score_bits=8, eligible=1), [1, 1, 0], scores=[*cast[0].tolist()[0], 0.])
        inputs.choices(_facts(call=5, score_bits=53), [[0, 1]], scores=cast[0])
        inputs.record(_facts(call=6, score_bits=7, eligible=1), [1, 1, 0], scores=[.2, .8, 0.])
        inputs.record(_facts(call=7, score_bits=8, eligible=1), [1, 1, 0])
        inputs.choices(_facts(call=8), [[0, 1]], scores=torch.tensor([[.8, .18]], dtype=torch.bfloat16))

    result = _capture(report)
    assert [s["call"] for s in result.segments] == [0, 1, 2, 3, 4]
    assert [s["score_bits"] for s in result.segments] == [8, 11, 24, 53, 8]
    for segment, scores in zip(result.segments, [*cast, cast[0]]):
        assert segment["scores"] == [*scores.tolist()[0], 0.]
    assert result.omissions == ("invalid",) * 4


def test_unassigned_slots_own_no_mass_and_drops_do_not_renormalize_the_survivor():
    def report(inputs):
        inputs.choices(_facts(), [[0, -1]], scores=[[.2, .8]])
        inputs.choices(_facts(call=1), [[-1, -1]], scores=[[0., 0.]])
        inputs.choices(_facts(call=2), [[1, -1]], scores=[[1., 0.]])
        inputs.choices(_facts(stage=1, call=3), [[0, 2]], applied=[[True, False]], scores=[[.3, .7]])
        inputs.choices(_facts(stage=1, call=4), [[0, 2]], applied=[[False, False]], scores=[[.3, .7]])
        inputs.choices(_facts(call=5, top_k=1, score_bits=8), [[1]], scores=[[.996]])
        inputs.choices(_facts(call=6, stage=1), [[0, -1]], applied=[[False, False]], scores=[[.2, .8]])

    evidence = _capture(report)
    assert [s["call"] for s in evidence.segments] == [1, 2, 3, 4]
    empty, one, dropped, all_dropped = evidence.segments
    assert empty["scores"] == all_dropped["scores"] == [0., 0., 0.]
    assert empty["unassigned"] == all_dropped["dropped"] == 2
    assert one["scores"] == [0., 1., 0.] and dropped["scores"] == [.3, 0., 0.]
    assert evidence.omissions == ("invalid",) * 3


def test_measured_scores_must_fit_the_unobserved_assignment_support():
    def report(inputs):
        def record(i, counts, scores, **facts):
            inputs.record(_facts(call=i, **facts), counts, scores=scores)

        record(0, [1, 0, 0], [0., 0., 0.], top_k=1, stage=1, eligible=2, dropped=1, unassigned=0, unrouted=1)
        record(1, [1, 1, 0], [.3, .4, None], eligible=1)
        record(2, [1, 1, 0], [.3, None, 0.], eligible=1)
        record(3, [1, 1, 0], [.3, .4, 0.], stage=1, eligible=2, dropped=2, unrouted=0, unassigned=0)
        record(4, [1, 1, 0], [.3, .4, 0.], stage=1, eligible=2, dropped=1, unrouted=0, unassigned=1)
        record(5, [1, 1, 0], [.3, .4, 0.], stage=1, eligible=2, dropped=1, unrouted=1, unassigned=1)
        record(6, [1, 1, 0], [.3, .9, 0.], eligible=2)
        record(7, [1, None, 0], [.3, None, None], eligible=1)
        record(8, [1, None, 0], [.3, None, None], eligible=1, unassigned=1)
        record(9, [1, 0, 0], [1., 0., None], top_k=1, stage=1, eligible=2, dropped=1, unrouted=1)
        record(10, [1, 0, None], [.8, None, None], top_k=1, eligible=2)
        record(11, [1, 0, 0], [0., None, None], stage=1, eligible=1, dropped=1)
        record(12, [2, 1, 0], [1., .5, 0.], stage=1, eligible=3, dropped=0)

    result = _capture(report)
    assert [s["call"] for s in result.segments] == [2, 3, 7, 9, 11]
    assert result.omissions == ("invalid",) * 8


def test_an_early_gate_probability_slot_still_establishes_row_and_expert_counts(monkeypatch):
    import sys
    from types import SimpleNamespace
    from tensorquill.readers.huggingface import MixtralRouterReader

    def report(inputs):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="5.5.4"))
            for i, gate in enumerate(([[.75, .25]], [[.75, .25, 0.]] * 2, torch.zeros(1, 4),
                                      torch.empty(1, 3, device="meta"), None)):
                MixtralRouterReader.record(inputs, _facts(call=i), (gate, [[.75, .25]], [[0, 1]]))

    evidence = _capture(report)
    assert [s["call"] for s in evidence.segments] == [3, 4]
    assert all("max_abs_logit" not in s for s in evidence.segments)
    assert evidence.omissions == ("unsupported",) * 3


def test_effective_logits_omit_token_masks_but_preserve_traffic_and_its_support():
    masked = -math.inf

    def report(inputs):
        for scoring in (0, 1):
            inputs.choices(_facts(call=scoring, scoring=scoring), [[0, 1], [-1, -1]],
                           logits=[[0., 0., masked], [masked] * 3])
        inputs.choices(_facts(call=2), [[-1, -1]], logits=[[masked] * 3])
        inputs.choices(_facts(call=3), [[0, 1]], logits=[[masked, 0., 0.]], scores=[[.5, .5]])
        inputs.choices(_facts(call=4), [[1, 2]], logits=[[masked, 0., 0.]])

    evidence = _capture(report)
    softmax, sigmoid, unavailable, other = evidence.segments
    for segment in (softmax, sigmoid):
        assert segment["counts"] == [1, 1, 0] and segment["eligible"] == 2
        assert segment["entropy_sum"] == pytest.approx(math.log(2))
        assert segment["max_abs_logit"] == 0. and segment["entropy_support"] == 1
        assert segment["masked_logits"] == 4 and not any(segment["excluded_experts"])
    assert softmax["z_loss_sum"] == pytest.approx(math.log(2)**2) and "z_loss_sum" not in sigmoid
    assert unavailable["assignments"] == unavailable["entropy_support"] == 0
    assert unavailable["masked_logits"] == 3
    assert not unavailable.keys() & {"z_loss_sum", "entropy_sum", "max_abs_logit"}
    assert other["counts"] == [0, 1, 1] and other["masked_logits"] == 1
    assert evidence.omissions == ("invalid",)


def test_expert_exclusion_does_not_require_logits_or_mean_observed_zero():
    def report(inputs):
        excluded = [False, True, False, False]
        inputs.choices(_facts(experts=4), [[0, 2]], excluded=excluded)
        inputs.choices(_facts(experts=4, call=1), [[0, 2]], excluded=excluded,
                       logits=[[0., 1000., 0., -math.inf]], scores=[[.5, .5]])
        inputs.choices(_facts(experts=4, call=2), [[1, 2]], excluded=excluded)
        inputs.choices(_facts(experts=4, call=3), [[0, 2]], excluded=excluded[:-1])
        inputs.choices(_facts(experts=4, call=4, stage=1), [[1, 2]], excluded=excluded, applied=[[False, True]])

    result = _capture(report)
    absent, measured = result.segments
    assert absent["counts"] == measured["counts"] == [1, None, 1, 0]
    assert absent["excluded_experts"] == measured["excluded_experts"] == [False, True, False, False]
    assert absent["assignments"] == measured["assignments"] == 2
    assert measured["scores"] == [.5, None, .5, 0.]
    assert measured["max_abs_logit"] == 0. and measured["entropy_sum"] == pytest.approx(math.log(2))
    assert measured["masked_logits"] == 1 and "max_abs_logit" not in absent
    assert result.omissions == ("invalid",) * 3


def test_refusals_retain_only_their_valid_coordinates_beside_other_calls():
    from tensorquill.readers.huggingface import MixtralRouterReader

    limit = 2**63 - 1

    def report(inputs):
        for router in (0, 9):
            MixtralRouterReader.record(inputs, _facts(router_id=router, observed_step=99, call=7), None)
        inputs.record(_facts(router_id=limit, observed_step=limit, call=limit, experts=4097), [])
        inputs.record(_facts(router_id="hidden", observed_step=True, call=8), [])
        inputs.record(_facts(router_id=7, observed_step=10, call=limit+1, eligible=1), [1, 1, 0])
        inputs.choices(_facts(router_id=9, observed_step=99, call=7), [[0, 1]])
        inputs.choices(_facts(router_id=9, observed_step=99, call=3), [[0, 1]])
        inputs.choices(_facts(router_id=9, observed_step=99, call=3), [[2, 1]])

    evidence = _capture(report)
    assert [(s["router_id"], s["call"]) for s in evidence.segments] == [(9, 7)]
    assert [tuple(g[k] for k in ("reason", "router_id", "observed_step", "call")) for g in evidence.refusals] == [
        ("unsupported", 0, 99, 7), ("unsupported", 9, 99, 7), ("unsupported", limit, limit, limit),
        ("invalid", None, None, 8), ("invalid", 7, 10, None), ("conflict", 9, 99, 3)]
    assert evidence.omissions == tuple(g["reason"] for g in evidence.refusals)


def test_shared_pressure_keeps_the_known_router_and_no_guessed_attachment_coordinates():
    def report(inputs):
        for i in range(6):
            inputs.record(_facts(router_id=i, call=i, observed_step=111, experts=4096, eligible=1), [0] * 4096)

    evidence = _capture(report)
    assert evidence.segments and {"byte_limit", "buffer_limit"} <= set(evidence.omissions)
    routers = [s["router_id"] for s in evidence.segments] + [g["router_id"] for g in evidence.refusals]
    assert routers == list(range(6))
    assert all(r["observed_step"] is r["call"] is None for r in evidence.refusals)

    def flood(inputs):
        for i in range(516):
            inputs.choices(_facts(call=i), None)

    refused = _capture(flood)
    assert refused.overflow > 0 and len(refused.refusals) + refused.overflow == 516
    assert [r["call"] for r in refused.refusals] == list(range(len(refused.refusals)))


def test_bad_omission_locators_and_another_routers_key_never_claim_ownership():
    from tensorquill.capture_routing import RouterInputs
    from tensorquill.evidence_routing import read_router_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True) as session:
        inputs = RouterInputs(session.record_measurement)
        inputs.choices(_facts(), [[0, 1]])
        for i in range(4):
            inputs.choices(_facts(call=i), None)
        session.step()
    row, = sink.records
    entry, = row["measurements"]["entries"]
    entry["name"] = "assignments/7"
    for omission, name in zip(row["measurements"]["omissions"],
                              ("r/01/0/1", "r/0/0/9223372036854775808", "r/x/3", "assignments/23x")):
        omission["name"] = name
    evidence = read_router_inputs(row)
    assert not evidence.segments and evidence.omissions == ("unreadable",) * 5
    assert all(g["router_id"] is g["observed_step"] is g["call"] is None for g in evidence.refusals)
    entry["name"] = "assignments"
    historical, = read_router_inputs(row).segments
    assert historical["router_id"] == 2 and historical["counts"] == [1, 1, 0]


def test_excluded_experts_and_masked_logits_limit_the_missing_support():
    def report(inputs):
        single = [False, True, True]
        for i, (dropped, scores) in enumerate([(1, [.4, None, None]), (0, [1., None, None])]):
            inputs.record(_facts(call=i, eligible=1, stage=1, dropped=dropped, unassigned=1-dropped),
                          [1, None, None], excluded=single, scores=scores)
        inputs.record(_facts(call=2, eligible=1, stage=1), [1, None, None], excluded=single, scores=[.8, None, None])
        inputs.record(_facts(call=5, eligible=1, stage=1, dropped=1, unassigned=0),
                      [1, None, None], excluded=single, scores=[1., None, None])
        for i, entropy in enumerate([0., math.log(2)], 3):
            inputs.record(_facts(call=i, eligible=2, top_k=1, masked_logits=4, entropy_support=2,
                                 max_abs_logit=1., entropy_sum=entropy), [1, 1, 0])

    result = _capture(report)
    assert [segment["call"] for segment in result.segments] == [1, 3]
    assert result.omissions == ("invalid",) * 4


def test_only_multi_choice_rows_can_split_mass_and_masked_slots_carry_none():
    def report(inputs):
        for call, scores in enumerate(([.7, .7, .6], [1., .4, .6])):
            inputs.record(_facts(call=call, eligible=2, unrouted=0), [1, 1, 1], scores=scores)
        for call, scores in enumerate(([.7, .3, 0.], [1., 0., 0.]), 2):
            inputs.record(_facts(call=call, eligible=1, masked_logits=2, entropy_support=1,
                                 max_abs_logit=1., entropy_sum=0.), [1, 1, 0], scores=scores)

    evidence = _capture(report)
    assert [s["call"] for s in evidence.segments] == [1, 3]
    assert evidence.omissions == ("invalid", "invalid")


def test_a_partial_score_requires_another_visible_choice_for_its_remaining_mass():
    def report(inputs):
        for i, score in enumerate((.7, 1.)):
            inputs.record(_facts(call=i, eligible=1, masked_logits=2, entropy_support=1,
                                 entropy_sum=0., max_abs_logit=1.), [1, 1, 0], scores=[score, None, 0.])
        for i, masked in enumerate((3, 2), 2):
            inputs.record(_facts(call=i, eligible=2, stage=1, dropped=1, unassigned=0, unrouted=0,
                                 masked_logits=masked, entropy_support=2, entropy_sum=0., max_abs_logit=1.),
                          [1, 1, 1], scores=[.7, .7, None])
        inputs.record(_facts(call=4, eligible=2, stage=1, dropped=2, unassigned=0, unrouted=1,
                             masked_logits=4, entropy_support=1, entropy_sum=0., max_abs_logit=1.),
                      [1, 1, 0], scores=[.7, .3, None])
        inputs.choices(_facts(call=5), [[0, 1], [-1, -1]], scores=[[.7, .3], [0., 0.]],
                       logits=[[0., 0., -math.inf], [-math.inf] * 3])

    evidence = _capture(report)
    assert [s["call"] for s in evidence.segments] == [1, 3, 5]
    assert [g["call"] for g in evidence.refusals] == [0, 2, 4]


def test_unassigned_slots_cannot_supply_mass_but_post_selection_drops_can():
    def report(inputs):
        for stage in (0, 1):
            for i, second in enumerate((.7, .3, 1.)):
                inputs.record(_facts(call=i * 2 + stage, eligible=2, stage=stage, dropped=stage,
                                     unassigned=1-stage, unrouted=0), [1, 1, 1], scores=[.7, second, None])
        inputs.choices(_facts(call=6, stage=1), [[0, 2], [1, 2]], scores=[[.7, .3], [.7, .3]],
                       applied=[[True, True], [True, False]])

    evidence = _capture(report)
    assert [s["call"] for s in evidence.segments] == [2, 4, 1, 3, 5, 6]
    partial, full = evidence.segments[2], evidence.segments[-1]
    assert partial["counts"] == full["counts"] == [1, 1, 1]
    assert partial["scores"] == [.7, .7, None] and full["scores"] == [.7, .7, .3]
    assert evidence.omissions == ("invalid",)


def test_damaged_populations_keep_verified_coordinates_but_not_conflicting_ones():
    from tensorquill.capture_routing import RouterInputs
    from tensorquill.evidence_routing import read_router_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True) as session:
        inputs = RouterInputs(session.record_measurement)
        for i in range(7):
            inputs.record(_facts(router_id=i, observed_step=12, call=i+1, eligible=1), [1, 1, 0])
        session.step(step=19)
    row, = sink.records
    entries = row["measurements"]["entries"]
    for entry in entries[:-1]:
        entry["metadata"]["eligible"] = 0
    entries[2]["metadata"]["call"] = -1
    entries[3]["name"] = "assignments/9"
    entries[4]["dimensions"]["observed_step"] = 5
    entries[5]["metadata"]["router_id"] = 2
    evidence = read_router_inputs(row)
    survivor, = evidence.segments
    assert survivor["router_id"] == 6 and survivor["observed_step"] == 12
    assert evidence.omissions == ("unreadable",) * 6
    assert [(g["router_id"], g["observed_step"], g["call"]) for g in evidence.refusals] == [
        (0, 12, 1), (1, 12, 2), *[(None, None, None)] * 4]


def test_only_complementary_known_scores_can_share_a_top_two_token():
    def report(inputs):
        for call, scores in enumerate(([.25, .5, 1.], [0., .5, .75], [.25, .75, .4],
                                       [.7, .7, None], [.25, .25, .5], [1., 0., .7])):
            inputs.record(_facts(call=call, eligible=2, stage=1, dropped=1, unassigned=0, unrouted=0),
                          [1, 1, 1], scores=list(scores))
        inputs.record(_facts(call=6, eligible=2, stage=1, dropped=1, unassigned=0, unrouted=0),
                      [2, 1, 0], scores=[1.25, .5, 0.])
        inputs.record(_facts(call=7, eligible=2, stage=1, dropped=1, unassigned=0, unrouted=0),
                      [2, 1, 0], scores=[2., .5, 0.])
        inputs.record(_facts(call=8, eligible=1, top_k=3, unassigned=0), [1, 1, 1], scores=[.25, .25, .5])

        inputs.record(_facts(call=9, eligible=2**31, unassigned=0), [2**31, 2**31, 0], scores=[0, 2**31, 0])

    result = _capture(report)
    assert [s["call"] for s in result.segments] == [2, 3, 5, 6, 8, 9]
    assert [g["call"] for g in result.refusals] == [0, 1, 4, 7]


def test_forced_distinct_tokens_need_their_own_remaining_score_capacity():
    def report(inputs):
        for i, drops in enumerate((1, 2)):
            inputs.record(_facts(call=i, eligible=2, stage=1, dropped=drops, unassigned=2-drops, unrouted=0),
                          [1, 1, 0], scores=[.25, .75, None])
        for i, masked in enumerate((3, 2), 2):
            facts = _facts(call=i, eligible=2, unrouted=0, unassigned=0, entropy_support=2,
                           masked_logits=masked, entropy_sum=0., max_abs_logit=1.)
            inputs.record(facts, [2, 1, 1], scores=[None, .25, .75])
            inputs.record(dict(facts, stage=1, dropped=1), [2, 1, 0], scores=[1., .25, None])

    result = _capture(report)
    assert [s["call"] for s in result.segments] == [1, 3, 3]
    assert [g["call"] for g in result.refusals] == [0, 2, 2]


def test_partial_scores_must_fit_the_normalized_token_capacity_at_every_top_k():
    def report(inputs):
        for group, (k, weight, tail) in enumerate(((3, .625, .125), (4, .375, .125),
                                                   (5, .28125, .03125), (6, .21875, .03125))):
            facts = _facts(eligible=2, unassigned=0, unrouted=0, top_k=k, experts=2*k)
            incompatible = [weight] * (2*k-3) + [tail/2, tail/4, tail/4]
            for i in range(2):
                inputs.record(dict(facts, call=group*3+i), [1] * (2*k), scores=incompatible)
                incompatible[-1] = None
            row = [.625, .25] + [.125 / (k-2)] * (k-2)
            inputs.record(dict(facts, call=group*3+2), [1] * (2*k), scores=row*2)

    result = _capture(report)
    assert [s["top_k"] for s in result.segments] == [3, 4, 5, 6]
    assert [s["call"] for s in result.segments] == [2, 5, 8, 11]
    assert [g["call"] for g in result.refusals] == [0, 1, 3, 4, 6, 7, 9, 10]


def test_repeated_expert_sums_bound_heavy_slots_without_expanding_the_counts():
    many = 2**61

    def report(inputs):
        for i, total in enumerate((2.6, 2.2)):
            inputs.record(_facts(call=i, eligible=6, experts=7, top_k=3, unassigned=7, unrouted=0),
                          [4, 1, 1, 1, 1, 1, 2], scores=[total, .6, .6, .6, .6, .6, None])
        for i, second in enumerate((.625, 0.), 2):
            inputs.record(_facts(call=i, eligible=many, top_k=3), [many, 1, 1], scores=[many, second, 0.])

    result = _capture(report)
    assert [s["call"] for s in result.segments] == [1, 3]
    assert result.segments[-1]["assignments"] == many + 2
    assert [r["call"] for r in result.refusals] == [0, 2]


def test_rounded_ties_at_the_capacity_boundary_fit_but_the_next_weight_does_not():
    def report(inputs):
        for group, (bits, tolerance) in enumerate(((8, 2**-7), (11, 2**-10), (24, 1e-6), (53, 1e-12))):
            edge = (1 + tolerance) / 2
            for j, weight in enumerate((edge, math.nextafter(edge, math.inf))):
                facts = _facts(call=2*group+j, eligible=2, experts=6, top_k=3, score_bits=bits)
                inputs.record(facts, [1] * 6, scores=[weight, weight, 0., weight, 1-weight, 0.])

    result = _capture(report)
    assert [s["call"] for s in result.segments] == [0, 2, 4, 6]
    assert [r["call"] for r in result.refusals] == [1, 3, 5, 7]


def test_drops_and_hidden_cells_do_not_create_more_tokens_for_observed_scores():
    def report(inputs):
        facts = _facts(eligible=3, experts=6, top_k=3, stage=1, dropped=3, unassigned=3, unrouted=1,
                       entropy_support=2, entropy_sum=1., max_abs_logit=15., masked_logits=6)
        inputs.record(facts, [1, 1, 1, None, 0, 0], scores=[.625, .625, .625, None, None, None])
        inputs.record(dict(facts, call=1), [1, 1, 1, None, 0, 0], scores=[.625, .375, .625, None, None, None])

    result = _capture(report)
    segment, = result.segments
    assert segment["call"] == 1 and segment["assignments"] is None
    assert result.omissions == ("invalid",)


def test_a_repeated_expert_does_not_push_valid_boundary_rows_over_capacity():
    def report(inputs):
        cases = ((7, 24, 1e-6), (31, 24, 1e-6), (56, 53, 1e-12), (129, 53, 1e-12))
        for i, (n, bits, tolerance) in enumerate(cases):
            half = (1 + tolerance) / 2
            first = math.nextafter(half, math.inf)
            shared = math.nextafter(half, 0.)
            inputs.choices(_facts(call=i, experts=n+2, top_k=3, score_bits=bits),
                           [[j, n, n+1] for j in range(n)], scores=[[first, shared, 0.]] * n)

    result = _capture(report)
    assert not result.omissions
    assert [s["counts"][-2] for s in result.segments] == [7, 31, 56, 129]
    for segment, tolerance in zip(result.segments, [1e-6, 1e-6, 1e-12, 1e-12]):
        shared = math.nextafter((1 + tolerance) / 2, 0.)
        assert segment["scores"][-2] == shared * segment["eligible"]


def test_each_expert_must_fit_its_own_large_choices_on_distinct_tokens():
    def report(inputs):
        for offset, repeat in ((0, 1), (3, 3)):
            for call, scores in enumerate(([1.5625, 1.5625, .625, .125, .125],
                                           [1.5625, 1.5625, .625, .125, None],
                                           [1.5, 1.5, .625, .375, 0.])):
                facts = _facts(call=call + offset, experts=5 * repeat, top_k=3,
                               eligible=4 * repeat, unassigned=0, unrouted=0)
                inputs.record(facts, [2, 2, 1, 3, 4] * repeat, scores=scores * repeat)

        # The first two experts need two weights each above one third.
        # With 21 more, they exceed 12 tokens even if the last expert
        # never crosses that threshold.
        for call, (tail, dropped) in enumerate(((1.40625, 0), (None, 0), (None, 9)), 6):
            facts = _facts(call=call, experts=24, top_k=3, eligible=12, unassigned=0,
                           unrouted=0, stage=1, dropped=dropped)
            inputs.record(facts, [3, 3] + [1] * 21 + [9 - dropped],
                          scores=[1.6875, 1.6875] + [.34375] * 21 + [tail])

    result = _capture(report)
    assert [s["call"] for s in result.segments] == [2, 5]
    assert [r["call"] for r in result.refusals] == [0, 1, 3, 4, 6, 7, 8]
