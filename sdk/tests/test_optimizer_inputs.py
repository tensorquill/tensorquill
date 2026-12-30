"""Observations bracketing a selected optimizer update in a plain loop."""

import math

import pytest
import torch

import tensorquill as tq
from tensorquill.flight import record_to_row, row_to_record


def _facts(**changes):
    facts = dict(observed_step=0, group=2, optimizer=3, group_id=0, revision=1,
                 shard=0, trainable=True, dtype=32, count=2, size=2)
    return {**facts, **changes}


def _record(observe):
    from tensorquill.capture_optimizer import OptimizerInputs
    from tensorquill.evidence_optimizer import read_optimizer_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True) as session:
        session.step()
        observe(OptimizerInputs(session.record_measurement))
        session.step()
    record = sink.records[-1]
    answer = read_optimizer_inputs(record)
    assert answer == read_optimizer_inputs(row_to_record(record_to_row(record)))
    return answer


def test_observed_displacement_has_its_own_positive_pre_update_reference():
    def submit(inputs):
        for i, norm in enumerate([5, 0]):
            facts = _facts(pre_l2=norm, post_l2=norm + 1, applied=True, count=100, size=100,
                           displacement_rms=0.1, predicted_rms=0.25)
            assert inputs.parameter(f"p{i}", facts, aliases=[i]) is None
            facts.clear()

    answer = _record(submit)
    assert not answer.omissions
    positive, zero = answer.parameters
    assert positive["observed_step"] == 0
    assert positive["aliases"] == (0,)
    assert positive["relative_displacement"] == pytest.approx(0.2)
    assert positive["predicted_rms"] == 0.25
    assert "relative_displacement" not in zero


def test_alias_and_ownership_conflicts_withhold_only_the_disputed_observation():
    def submit(inputs):
        for aliases in [[2, 1], [1, 2]]:
            inputs.parameter("tied", _facts(pre_l2=5), aliases=aliases)
        inputs.parameter("left", _facts(pre_l2=5), aliases=[3, 4])
        inputs.parameter("right", _facts(optimizer=4, pre_l2=5), aliases=[4, 5])
        inputs.parameter("other", _facts(shard=1, pre_l2=3), aliases=[3, 4])
        inputs.parameter("skip", _facts(applied=False, predicted_rms=1), aliases=[6])
        inputs.parameter("unknown", _facts(pre_l2=3), aliases=[7])
        for invalid in (dict(applied=False, displacement_rms=0, pre_l2=1),
                        dict(applied=True, displacement_rms=1), dict(trainable=0, applied=True),
                        dict(count=3), dict(count=4097, size=5000), dict(pre_l2=torch.tensor(5.0))):
            assert inputs.parameter("invalid", _facts(**invalid), aliases=[8]) == "invalid"

    answer = _record(submit)
    assert [p["entity"] for p in answer.parameters] == ["tied", "other", "skip", "unknown"]
    assert answer.parameters[0]["aliases"] == (1, 2)
    assert answer.parameters[1]["pre_l2"] == 3 and answer.parameters[1]["shard"] == 1
    assert answer.parameters[2]["applied"] is False
    assert "applied" not in answer.parameters[3]
    assert all("displacement_rms" not in p for p in answer.parameters)
    assert "conflict" in answer.omissions and answer.omissions.count("unavailable") == 6


def _boundary(mb, values):
    return _facts(mb=mb, values=values, pre_clip=True, scale=2, positions_id=14,
                  reduction_id=0, decomposed=True)


def test_accumulation_needs_consecutive_matched_proven_pre_clip_samples():
    def submit(inputs):
        start = _boundary(0, [2, 4])
        end = _boundary(1, [6, 2])
        assert inputs.increment("layer", start, end, aliases=[3]) is None
        for changed in (dict(scale=1), dict(mb=2), dict(reduction_id=2), dict(pre_clip=False),
                        dict(count=1), dict(values=[1]), dict(dtype=16), dict(shard=1), dict(optimizer=1),
                        dict(observed_step=2), dict(revision=2), dict(positions_id=4), dict(decomposed=False),
                        dict(scale=None), dict(scale=0), dict(values=[math.nan, 1])):
            assert inputs.increment("layer", start, end | changed, aliases=[3]) == "invalid"

        for invalid in (dict(pre_clip=False), dict(decomposed=False), dict(scale=0)):
            assert inputs.increment("layer", start | invalid, end | invalid, aliases=[3]) == "invalid"

    answer = _record(submit)
    increment, = answer.increments
    assert increment["mb"] == 1 and increment["scale"] == 2
    assert increment["increment_rms"] == pytest.approx(math.sqrt(2.5))
    assert increment["increment_mean"] == 0.5
    assert increment["count"] == 2 and increment["pre_clip"] and increment["decomposed"]
    assert "values" not in increment
    assert answer.omissions == ("unavailable",) * 19


def _replay(model, owners, *, name="weight", **options):
    from tensorquill.readers.optimizer import OptimizerReplay

    sink = tq.MemorySink()
    session = tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True)
    replay = OptimizerReplay(session.record_measurement, model, name, owners, entity="selected", **options)
    return session, replay, sink


def _read(sink):
    from tensorquill.evidence_optimizer import read_optimizer_inputs

    return read_optimizer_inputs(row_to_record(record_to_row(sink.records[-1])))


def _model():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([3., 4.]))
    return model


def test_a_tied_parameter_has_one_pre_update_norm_and_a_distinct_gradient():
    model = _model()
    model.tie = model.weight
    opt = torch.optim.SGD(model.parameters(), lr=1)
    model.weight.grad = torch.tensor([-3., -4.])
    session, replay, sink = _replay(model, {7: opt})
    with session:
        assert replay.before(observed_step=0, group=0, shard=1, pre_clip=True, scale=1) is None
        opt.step()
        assert replay.after(observed_step=0, applied=True, predicted_rms=2) is None
        session.step()
    item, = _read(sink).parameters
    assert item["pre_l2"] == 5 and item["post_l2"] == 10
    assert item["grad_l2"] == 5 and item["pre_clip"] and item["scale"] == 1
    assert (item["optimizer"], item["group_id"], item["shard"]) == (7, 0, 1)
    assert item["aliases"] == (0, 1) and item["count"] == 2
    assert item["displacement_rms"] == pytest.approx(math.sqrt(12.5))
    assert item["relative_displacement"] == pytest.approx(1)
    assert item["predicted_rms"] == 2 and item["changed"] == 2 and item["compared"] == 2
    assert model.weight.tolist() == [6, 8] and model.weight.grad.tolist() == [-3, -4]


def test_lazy_adam_moments_use_the_parameter_step_and_survive_a_confirmed_skip():
    model = _model()
    opt = torch.optim.AdamW(model.parameters(), betas=(0.5, 0.75), lr=0.01)
    session, replay, sink = _replay(model, {0: opt})
    with session:
        for i, applied in enumerate([None, True, False, True]):
            replay.before(observed_step=i, group=i, shard=0)
            if i == 1:
                assert not opt.state
                model.weight.grad = torch.tensor([2., 2.])
            if applied:
                opt.step()
            assert replay.after(observed_step=i, applied=applied) is None
            session.step()
    lazy, measured, skip, second = _read(sink).parameters
    assert lazy["moment_status"] == "unavailable" and "state_step" not in lazy
    for item in (measured, skip):
        assert item["moment_status"] == "observed" and item["state_step"] == 1
        assert item["first_rms"] == 1 and item["second_rms"] == 1
        assert item["bias1"] == 0.5 and item["bias2"] == 0.25
        assert item["moment_dtype"] == 32 and item["count"] == 2
    assert "displacement_rms" not in skip and skip["applied"] is False
    assert measured["displacement_rms"] > 0
    assert second["state_step"] == 2 and second["first_rms"] == 1.5 and second["second_rms"] == 1.75
    assert second["bias1"] == 0.75 and second["bias2"] == 0.4375


def test_late_materialization_retries_and_a_swap_or_transition_breaks_the_pair():
    model = torch.nn.LazyLinear(1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=1)
    owners = {0: opt}
    session, replay, sink = _replay(model, owners)

    def start(i):
        return replay.before(observed_step=i, group=i, shard=0)

    with session, torch.no_grad():
        assert start(0) == "unavailable"
        model(torch.ones(1, 2))
        assert start(1) is None
        model.weight = torch.nn.Parameter(model.weight.clone())
        opt.param_groups[0]["params"] = [model.weight]
        assert replay.after(observed_step=1, applied=True) == "unavailable"
        assert start(2) is None
        model.weight.requires_grad_(False)
        assert replay.after(observed_step=2, applied=None) == "unavailable"
        assert start(3) is None
        model.weight.requires_grad_(True)
        assert replay.after(observed_step=3, applied=None) == "unavailable"
        assert start(4) is None
        opt.param_groups[0] = dict(opt.param_groups[0])
        assert replay.after(observed_step=4, applied=True) == "unavailable"
        assert start(5) is None
        assert replay.after(observed_step=5, applied=True) is None
        owners[0] = torch.optim.SGD(model.parameters(), lr=1)
        assert start(6) is None
        assert replay.after(observed_step=6, applied=None) is None
        session.step()
    first, last = _read(sink).parameters
    assert first["observed_step"] == 5 and first["revision"] < last["revision"]
    assert first["displacement_rms"] == 0 and "displacement_rms" not in last
    assert len(_read(sink).omissions) == 5


def test_frozen_equal_norm_is_a_position_comparison_even_in_low_precision():
    model = _model().bfloat16().requires_grad_(False)
    model.tied = torch.nn.Parameter(model.weight.detach(), requires_grad=False)
    session, replay, sink = _replay(model, {})
    with session:
        for step in range(2):
            replay.before(observed_step=step, group=step, shard=0)
            if step == 0:
                model.weight.copy_(torch.tensor([4, 3]))
            else:
                model.weight.add_(1e-6)
            replay.after(observed_step=step, applied=None)
            session.step()
    changed, unchanged = _read(sink).parameters
    assert changed["post_l2"] == changed["pre_l2"] == 5
    assert changed["aliases"] == (0, 1) and changed["compared"] == changed["changed"] == 2
    assert unchanged["changed"] == 0 and unchanged["dtype"] == 17
    assert not unchanged["trainable"] and "displacement_rms" not in unchanged


def test_only_the_applied_optimizer_has_displacement_and_shared_ownership_is_refused():
    model = _model()
    model.bias = torch.nn.Parameter(torch.zeros(2))
    first = torch.optim.SGD([model.weight], lr=1)
    second = torch.optim.SGD([model.bias], lr=1)
    owners = {0: first, 1: second}
    session, replay, sink = _replay(model, owners)
    from tensorquill.readers.optimizer import OptimizerReplay

    other = OptimizerReplay(session.record_measurement, model, "bias", owners, entity="bias")
    with session:
        scaler = torch.amp.GradScaler("cpu", init_scale=4)
        scaler.scale(model.weight.sum() + model.bias.sum() * math.inf).backward()
        scaler.unscale_(first)
        replay.before(observed_step=0, group=0, shard=0, pre_clip=True, scale=1)
        other.before(observed_step=0, group=0, shard=0)
        scaler.step(first)
        scaler.step(second)
        scaler.update()
        assert scaler.get_scale() == 2
        replay.after(observed_step=0, applied=True)
        other.after(observed_step=0, applied=False)
        second.add_param_group({"params": [model.weight]})
        assert replay.before(observed_step=1, group=1, shard=0) == "unavailable"
        session.step()
    result = _read(sink)
    applied, skipped = result.parameters
    assert model.weight.tolist() == [2, 3] and model.bias.tolist() == [0, 0]
    assert applied["displacement_rms"] == 1 and applied["grad_l2"] == math.sqrt(2)
    assert skipped["applied"] is False and "displacement_rms" not in skipped
    assert skipped["moment_status"] == "unsupported" and result.omissions == ("unavailable",)


def test_the_same_sampled_positions_support_the_reference_delta_and_count():
    model = _model()
    model.weight = torch.nn.Parameter(torch.arange(10000.).view(100, 100).T)
    opt = torch.optim.SGD(model.parameters(), lr=1)
    session, replay, sink = _replay(model, {0: opt})
    with session, torch.no_grad():
        replay.before(observed_step=0, group=0, shard=0)
        model.weight.mul_(2)
        replay.after(observed_step=0, applied=True)
        session.step()
    item, = _read(sink).parameters
    assert item["size"] == 10000 and item["count"] == item["compared"] == 4096
    assert item["relative_displacement"] == pytest.approx(1)
    assert item["sampled"] is True and item["positions_id"] >= 0


def test_a_nonfinite_gradient_does_not_erase_the_weight_or_establish_application():
    model = _model()
    opt = torch.optim.Adam(model.parameters())
    model.weight.grad = torch.tensor([math.inf, 1])
    session, replay, sink = _replay(model, {0: opt})
    with session:
        assert replay.before(observed_step=1, group=0, shard=0, pre_clip=True, scale=2) is None
        assert replay.after(observed_step=1, applied=False) is None
        session.step()
    item, = _read(sink).parameters
    assert item["grad_unavailable"] and "grad_l2" not in item and item["scale"] == 2
    assert item["pre_l2"] == 5 and "displacement_rms" not in item


def test_a_plain_tensor_alias_owned_by_another_optimizer_also_prevents_attribution():
    model = _model()
    owners = {0: torch.optim.SGD(model.parameters(), lr=1), 1: torch.optim.SGD([model.weight.detach()], lr=1)}
    session, replay, sink = _replay(model, owners)
    with session:
        assert replay.before(observed_step=0, group=0, shard=0) == "unavailable"
        session.step()
    assert not _read(sink).parameters and _read(sink).omissions == ("unavailable",)


def test_replay_never_pairs_a_lost_boundary_or_different_threads():
    import threading

    model = _model()
    owners = {0: torch.optim.SGD(model.parameters(), lr=1)}
    session, replay, sink = _replay(model, owners)
    other = []
    with session:
        assert replay.before(observed_step=0, group=0, shard=0) is None
        assert replay.after(observed_step=1, applied=True) == "unavailable"
        assert replay.after(observed_step=0, applied=True) == "unavailable"

        assert replay.before(observed_step=2, group=0, shard=0) is None
        thread = threading.Thread(target=lambda: other.append(replay.after(observed_step=2, applied=True)))
        thread.start()
        thread.join()
        assert other == ["unavailable"]
        assert replay.after(observed_step=2, applied=True) == "unavailable"

        assert replay.before(observed_step=3, group=0, shard=0) is None
        assert replay.before(observed_step=3, group=1, shard=0) == "unavailable"
        for _ in range(2):
            assert replay.after(observed_step=3, applied=True) == "unavailable"
        assert replay.before(observed_step=4, group=0, shard=0) is None
        assert replay.after(observed_step=4, applied=True) is None
        session.step()
    assert [item["observed_step"] for item in _read(sink).parameters] == [4]
    assert len(_read(sink).omissions) == 7


def test_the_named_reader_withholds_bad_moments_and_ignores_scalars(tmp_path):
    from tensorquill.capture_optimizer import OptimizerInputs
    from tensorquill.evidence_optimizer import read_optimizer_inputs

    sink = tq.JsonlSink(tmp_path / "supplied.rank0.jsonl")
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True) as session:
        inputs = OptimizerInputs(session.record_measurement)
        facts = _facts(state_step=3, first_rms=0., second_rms=1., bias1=0.25, bias2=0.5, moment_dtype=32)
        assert inputs.parameter("plain", facts, aliases=[1]) is None
        assert inputs.parameter("bad", facts | {"bias1": 0}, aliases=[2]) == "invalid"
        session.step()
    record, = tq.load_records(tmp_path / "supplied.rank0.jsonl")
    result = read_optimizer_inputs(record)
    assert result.parameters[0]["first_rms"] == 0 and result.omissions == ("unavailable",)
    scalar = read_optimizer_inputs(dict(record, schema_version=2, record="scalars", seq=0))
    assert not scalar.parameters and not scalar.omissions
    assert not read_optimizer_inputs({"step": 0}).parameters
    del record["measurements"]["entries"][0]["value"][0]["state_step"]
    broken = read_optimizer_inputs(record)
    assert not broken.parameters and "unreadable" in broken.omissions


def test_disabled_failed_and_compiled_observation_leaves_the_training_loop_alone():
    from tensorquill.capture_optimizer import OptimizerInputs
    from tensorquill.readers.optimizer import OptimizerReplay

    def failed(*args):
        raise RuntimeError("sink unavailable")

    assert OptimizerInputs(None).parameter(None, None, aliases=[]) is None
    assert OptimizerInputs(failed).parameter("safe", _facts(), aliases=[0]) == "capture_failed"
    assert OptimizerReplay(None, None, None, {}, entity="safe").before(observed_step=0, group=0, shard=0) is None

    sent = []
    inputs = OptimizerInputs(lambda *args: sent.append(args))
    replay = OptimizerReplay(lambda *args: sent.append(args), _model(), "weight", {}, entity="safe")
    facts = _facts()

    @torch.compile(backend="eager", fullgraph=True)
    def forward(value):
        inputs.parameter("safe", facts, aliases=[0])
        replay.before(observed_step=0, group=0, shard=0)
        replay.after(observed_step=0, applied=None)
        return value.square()

    assert forward(torch.tensor(2.)) == 4 and not sent


def test_extreme_differences_use_the_common_scale_before_summarizing():
    def submit(inputs):
        start = _boundary(0, [-1e308, -1e308])
        end = _boundary(1, [1e308, 1e308])
        assert inputs.increment("layer", start, end, aliases=[4]) is None

    increment, = _record(submit).increments
    assert increment["increment_mean"] == increment["increment_rms"] == 1e308


def test_an_unsupported_frozen_read_has_no_comparison_and_cannot_reuse_a_pair():
    from tensorquill.readers.optimizer import OptimizerReplay

    model = _model().requires_grad_(False)
    entries = []
    replay = OptimizerReplay(lambda *args: entries.append(args), model, "weight", {}, entity="safe")
    assert replay.before(observed_step=0, group=2, shard=0) is None
    model.to("meta")
    assert replay.after(observed_step=0, applied=None) == "unavailable"
    assert replay.before(observed_step=1, group=3, shard=0) == "unavailable"
    assert all(not data["value"] and data["reason"] == "unavailable" for _, data in entries)


def test_invalid_comparison_or_unknown_alias_cannot_establish_an_unchanged_sample():
    def submit(inputs):
        for invalid in (dict(compared=1, changed=0), dict(changed=1),
                        dict(compared=2, changed=0, pre_l2=2, post_l2=3),
                        dict(compared=2, changed=0, pre_l2=1, applied=True, displacement_rms=1)):
            assert inputs.parameter("weight", _facts(**invalid), aliases=[0]) == "invalid"
        assert inputs.parameter("weight", _facts(), aliases=[]) == "invalid"
        assert inputs.parameter("weight", _facts(), aliases=[0, 0]) == "invalid"

    answer = _record(submit)
    assert not answer.parameters and len(answer.omissions) == 6


def test_replay_observation_has_no_effect_on_training_or_rng():
    from tensorquill.readers.optimizer import OptimizerReplay

    def train(record):
        torch.manual_seed(17)
        model = torch.nn.Linear(4, 2)
        opt = torch.optim.Adam(model.parameters())
        replay = OptimizerReplay(record, model, "weight", {0: opt}, entity="selected")
        for i in range(3):
            opt.zero_grad()
            loss = model(torch.randn(8, 4)).square().mean()
            loss.backward()
            replay.before(observed_step=i, group=i, shard=0, scale=1, pre_clip=True)
            opt.step()
            replay.after(observed_step=i, applied=True)
        return [loss.detach(), *model.parameters(), model.weight.grad, torch.get_rng_state()]

    observed = []
    control = train(None)
    enabled = train(lambda *row: observed.append(row))
    assert len(observed) == 3 and all(row["value"] for _, row in observed)
    assert all(torch.equal(a, b) for a, b in zip(control, enabled))


def test_sampled_summary_requires_identified_support_and_exact_aliases():
    def submit(inputs):
        data = _facts(size=1000, applied=True, pre_l2=5, displacement_rms=1)
        assert inputs.parameter("sample", data, aliases=[0]) == "invalid"
        assert inputs.parameter("sample", dict(data, positions_id=17), aliases=[0]) is None
        assert inputs.parameter("secret", dict(data, positions_id=17), aliases=[1]) == "invalid"

    answer = _record(submit)
    item, = answer.parameters
    assert item["positions_id"] == 17 and item["sampled"]
    assert len(answer.omissions) == 2


def test_positive_ratio_cannot_turn_into_a_measured_zero_or_infinity():
    tiny = math.ulp(0.)
    cases = [(2., tiny), (4e307, tiny), (tiny, 1e300), (1e308, 1e308), (tiny, 0.), (2.**1023, 2.**-52)]

    def submit(inputs):
        for i, (pre, change) in enumerate(cases):
            facts = _facts(count=4, size=4, applied=True, pre_l2=pre, displacement_rms=change)
            inputs.parameter(f"p{i}", facts, aliases=[i])

    results = _record(submit).parameters
    assert [p.get("relative_displacement") for p in results] == [None, None, None, 2., 0., tiny]


def test_a_storage_replacement_breaks_a_pair_even_with_the_same_parameter_and_values():
    model = _model()
    session, replay, sink = _replay(model, {})
    with session, torch.no_grad():
        replay.before(observed_step=0, group=1, shard=0)
        model.weight.set_(model.weight.detach().clone())
        assert replay.after(observed_step=0, applied=None) == "unavailable"
        session.step()
    assert not _read(sink).parameters and _read(sink).omissions == ("unavailable",)


def test_a_difference_below_the_supported_precision_is_not_a_zero_increment():
    def submit(inputs):
        before = _boundary(0, [0., 0.])
        after = _boundary(1, [math.ulp(0.), 0.])
        assert inputs.increment("p", before, after, aliases=[0]) == "invalid"

    result = _record(submit)
    assert not result.increments and result.omissions == ("unavailable",)


def test_successive_group_replacements_cannot_recover_a_stale_pair():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=1)
    session, replay, sink = _replay(model, {0: opt})
    with session:
        replay.before(observed_step=0, group=1, shard=0)
        for _ in range(2):
            opt.param_groups[0] = {**opt.param_groups[0]}
        assert replay.after(observed_step=0, applied=True) == "unavailable"
        session.step()
    assert _read(sink).omissions == ("unavailable",)


def test_parametrized_weight_lookup_leaves_power_iteration_and_the_next_forward_untouched():
    import copy
    from tensorquill.readers.optimizer import OptimizerReplay

    model = torch.nn.utils.parametrizations.spectral_norm(torch.nn.Linear(8, 8))
    with torch.no_grad():
        model.parametrizations.weight.original.copy_(torch.randn(8, 8))
    control = copy.deepcopy(model)
    replay = OptimizerReplay(lambda *args: None, model, "weight", {}, entity="safe")
    state = torch.get_rng_state()
    assert replay.before(observed_step=0, group=1, shard=0) == "unavailable"
    assert torch.equal(state, torch.get_rng_state())
    for key, value in model.named_buffers():
        assert torch.equal(value, control.get_buffer(key))
    assert torch.equal(model(torch.eye(8)), control(torch.eye(8)))


def test_an_installed_deadline_reaches_the_job_during_selected_and_sibling_storage_reads(monkeypatch):
    import signal
    from tensorquill.readers.optimizer import OptimizerReplay

    model = _model()
    model.sibling = torch.nn.Parameter(torch.ones(2))
    replay = OptimizerReplay(lambda *args: None, model, "weight", {}, entity="safe")

    def deadline(signum, frame):
        raise TimeoutError("deadline")

    storage = torch.Tensor.untyped_storage
    active = None

    def interrupt(tensor):
        nonlocal active
        if tensor is active:
            active = None
            signal.raise_signal(signal.SIGINT)
        return storage(tensor)

    monkeypatch.setattr(torch.Tensor, "untyped_storage", interrupt)
    previous = signal.signal(signal.SIGINT, deadline)
    try:
        for p in (model.weight, model.sibling):
            active = p
            with pytest.raises(TimeoutError, match="deadline"):
                replay.before(observed_step=1, group=1, shard=0)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert replay.before(observed_step=2, group=2, shard=0) is None
    assert replay.after(observed_step=2, applied=None) is None


def test_registration_refuses_unsupported_dispatch_and_intersecting_byte_ranges():
    from array import array
    from tensorquill.readers.optimizer import OptimizerReplay

    class Other(torch.nn.Parameter):
        pass

    def observe(model):
        owners = {0: torch.optim.SGD([model.weight], lr=1), 1: torch.optim.SGD([model.alt], lr=1)}
        replay = OptimizerReplay(lambda *args: None, model, "weight", owners, entity="p")
        return replay.before(observed_step=0, group=0, shard=0)

    model = _model()
    model.alt = Other(model.weight.detach())
    assert observe(model) == "unavailable"
    memory = array("f", [1, 2, 3, 4])
    for a, b, expected in [(0, 4, "unavailable"), (4, 0, "unavailable"), (0, 8, None)]:
        model.weight, model.alt = (torch.nn.Parameter(torch.frombuffer(memory, dtype=torch.float32, count=2,
                                                                      offset=start)) for start in (a, b))
        assert observe(model) == expected


def test_bounded_registration_covers_repeated_selected_unrelated_and_cyclic_branches():
    from tensorquill.readers.optimizer import OptimizerReplay

    model = _model()
    for _ in range(10):
        parent = torch.nn.Module()
        parent.left = parent.right = model
        model = parent
    replay = OptimizerReplay(lambda *args: None, model, "left." * 10 + "weight", {}, entity="p")
    assert replay.before(observed_step=0, group=1, shard=0) == "unavailable"
    other = _model()
    other.branch = torch.nn.Module()
    for _ in range(13):
        node = torch.nn.Module()
        node.a = node.b = other.branch
        other.branch = node
    replay = OptimizerReplay(lambda *args: None, other, "weight", {}, entity="p")
    assert replay.before(observed_step=1, group=1, shard=0) == "unavailable"
    assert replay.after(observed_step=1, applied=None) == "unavailable"
    other.branch = other
    assert replay.before(observed_step=2, group=2, shard=0) == "unavailable"


def test_complete_registration_disambiguates_independent_roots_and_counts_cross_root_ties_once():
    from tensorquill.readers.optimizer import OptimizerReplay

    a, b = _model(), _model()
    owners = {0: torch.optim.SGD(a.parameters(), lr=1), 1: torch.optim.SGD(b.parameters(), lr=1)}
    session, incomplete, sink = _replay(a, owners)
    with session:
        assert incomplete.before(observed_step=0, group=1, shard=0) == "unavailable"
        for root, entity in [(a, "a"), (b, "b")]:
            replay = OptimizerReplay(session.record_measurement, root, "weight", owners, entity=entity, roots=(a, b))
            assert replay.before(observed_step=1, group=1, shard=0) is None
            assert replay.after(observed_step=1, applied=True) is None
        b.weight = a.weight
        del owners[1]
        replay = OptimizerReplay(session.record_measurement, b, "weight", owners, entity="b", roots=(a, b))
        assert replay.before(observed_step=2, group=2, shard=0) is None
        assert replay.after(observed_step=2, applied=True) is None
        session.step()
    assert [(p["entity"], p["aliases"]) for p in _read(sink).parameters] == [
        ("a", (0,)), ("b", (1,)), ("b", (0, 1)),
    ]


@pytest.mark.parametrize("optimizer_type", [torch.optim.SGD, torch.optim.Adam])
def test_frozen_with_a_retained_gradient_can_have_a_confirmed_update(optimizer_type):
    model = _model()
    model.weight.grad = torch.ones_like(model.weight)
    model.weight.requires_grad_(False)
    opt = optimizer_type(model.parameters(), lr=1.)
    session, replay, sink = _replay(model, {0: opt})
    with session:
        replay.before(observed_step=0, group=0, shard=0, pre_clip=True, scale=1)
        opt.step()
        assert replay.after(observed_step=0, applied=True) is None
        session.step()
    item, = _read(sink).parameters
    assert not item["trainable"] and item["applied"] and item["changed"] == 2
    assert item["grad_l2"] == math.sqrt(2) and item["displacement_rms"] == pytest.approx(1)
    assert model.weight.tolist() == pytest.approx([2, 3])


def test_the_reader_rejects_a_contradictory_change_and_an_impossible_increment():
    from tensorquill.capture_optimizer import OptimizerInputs
    from tensorquill.evidence_optimizer import read_optimizer_inputs

    sink = tq.MemorySink()
    with tq.init(torch.nn.Linear(1, 1), sink=sink, auto_step=False, quiet=True) as session:
        inputs = OptimizerInputs(session.record_measurement)
        data = _facts(pre_l2=3, post_l2=5, applied=True, changed=1, compared=2, displacement_rms=math.sqrt(2))
        assert inputs.parameter("p", data, aliases=[1]) is None
        assert inputs.increment("p", _boundary(0, [2, 2]), _boundary(1, [4, 4]), aliases=[1]) is None
        session.step()
    record = sink.records[-1]
    parameter, increment = (e["value"][0] for e in record["measurements"]["entries"])
    increment["increment_rms"] = 0
    parameter["displacement_rms"] = 0
    rejected = read_optimizer_inputs(record)
    assert not rejected.increments and not rejected.parameters and rejected.omissions == ("unreadable",) * 2
    increment.update(increment_mean=3, increment_rms=2)
    parameter.update(displacement_rms=1)
    rejected = read_optimizer_inputs(record)
    assert not rejected.increments and not rejected.parameters
    parameter.update(pre_l2=5, changed=2, displacement_rms=1)
    assert len(read_optimizer_inputs(record).parameters) == 1


def test_a_supplied_zero_displacement_must_agree_with_every_known_position_and_norm():
    def submit(inputs):
        for count in [1, 2]:
            data = _facts(pre_l2=5., applied=True, count=count, size=count, displacement_rms=0.)
            for changes in (dict(changed=1, compared=count), dict(post_l2=6.), dict(post_l2=6., displacement_rms=20.)):
                assert inputs.parameter("p", data | changes, aliases=[1]) == "invalid"

    assert _record(submit).omissions == ("unavailable",) * 6


def test_increment_mean_preserves_exact_cancellation_and_a_representable_residual_in_any_order():
    huge = 2. ** 1023
    tiny = math.ulp(0.)
    samples = [[huge, huge, -huge, -0.75 * huge, -0.25 * huge], [1e308] * 2 + [-1e308] * 2 + [tiny] * 5]

    def submit(inputs):
        for i, values in enumerate(samples):
            for j, ordered in enumerate((values, values[::-1])):
                n = len(values)
                begin = dict(_boundary(0, [0.] * n), dtype=64, count=n, size=n, scale=1)
                assert inputs.increment(f"layer{i}{j}", begin, dict(begin, mb=1, values=ordered),
                                        aliases=[2 * i + j]) is None

    assert [item["increment_mean"] for item in _record(submit).increments] == [0, 0, tiny, tiny]


def test_a_second_start_cannot_silently_replace_an_unfinished_update():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=1)
    session, replay, sink = _replay(model, {0: opt})
    with session:
        model.weight.grad = torch.ones(2)
        replay.before(observed_step=0, group=1, shard=0)
        crossed = replay.before(observed_step=1, group=2, shard=0)
        opt.step()
        opt.step()
        assert replay.after(observed_step=1, applied=True) == crossed == "unavailable"
        assert replay.after(observed_step=0, applied=True) == "unavailable"
        assert replay.before(observed_step=2, group=3, shard=0) is None
        opt.step()
        assert replay.after(observed_step=2, applied=True) is None
        session.step()
    item, = _read(sink).parameters
    assert item["observed_step"] == 2 and item["displacement_rms"] == 1


@pytest.mark.parametrize("overlap", ["before", "after"])
def test_a_busy_observer_invalidates_the_in_flight_pair_and_recovers(monkeypatch, overlap):
    import threading

    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=1)
    model.weight.grad = torch.ones(2)
    session, replay, sink = _replay(model, {0: opt})
    ready = threading.Event()
    complete = threading.Event()
    calls = []

    def competing_update():
        if ready.wait(5):
            calls.append(replay.before(observed_step=1, group=1, shard=0))
            opt.step()
            calls.append(replay.after(observed_step=1, applied=True))
            complete.set()

    original = torch.Tensor.item

    def interrupt(tensor):
        value = original(tensor)
        if not ready.is_set() and tensor.untyped_storage().data_ptr() == model.weight.untyped_storage().data_ptr():
            ready.set()
            complete.wait(5)
        return value

    with session:
        if overlap == "after":
            replay.before(observed_step=0, group=0, shard=0)
            opt.step()
        worker = threading.Thread(target=competing_update)
        worker.start()
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "item", interrupt)
            if overlap == "before":
                replay.before(observed_step=0, group=0, shard=0)
                opt.step()
            outcome = replay.after(observed_step=0, applied=True)
        worker.join()
        assert calls == ["busy", "busy"] and outcome == "unavailable"
        assert replay.before(observed_step=2, group=2, shard=0) is None
        opt.step()
        assert replay.after(observed_step=2, applied=True) is None
        session.step()
    item, = _read(sink).parameters
    assert item["observed_step"] == 2 and item["displacement_rms"] == 1
    assert _read(sink).omissions


def test_unreadable_registrations_are_rejected_before_dynamic_lookup_or_hashing():
    from tensorquill.readers.optimizer import OptimizerReplay

    calls = []

    class Parameter(torch.nn.Parameter):
        def __hash__(self):
            calls.append("hash")
            return id(self)

    class Child(torch.nn.Module):
        def named_modules(self, *args, **kwargs):
            calls.append("walk")
            return super().named_modules(*args, **kwargs)

    model = _model()
    replay = OptimizerReplay(lambda *args: None, model, "weight", {}, entity="p")
    model.extra = Parameter(model.weight.detach())
    calls.clear()
    assert replay.before(observed_step=0, group=0, shard=0) == "unavailable"
    assert replay.after(observed_step=0, applied=None) == "unavailable"
    del model.extra
    model.child = Child()
    assert replay.before(observed_step=1, group=1, shard=0) == "unavailable"
    assert replay.after(observed_step=1, applied=None) == "unavailable"
    del model.child
    assert replay.before(observed_step=2, group=2, shard=0) is None
    assert replay.after(observed_step=2, applied=None) is None
    assert not calls


def test_lazy_ties_retry_at_their_materialized_positions_and_a_reused_alias_gets_a_new_revision():
    model = torch.nn.LazyLinear(1, bias=False)
    model.tied = model.weight
    owner = torch.optim.Adam(model.parameters())
    session, replay, sink = _replay(model, {0: owner})
    with session:
        assert replay.before(observed_step=0, group=0, shard=0) == "unavailable"
        model(torch.ones(1, 2))
        for i in (1, 2):
            if i == 2:
                model.weight = torch.nn.Parameter(model.weight.detach().clone())
                model.tied = model.weight
                owner.param_groups[0]["params"] = [model.weight]
            assert replay.before(observed_step=i, group=i, shard=0) is None
            assert replay.after(observed_step=i, applied=None) is None
        session.step()
    first, last = _read(sink).parameters
    assert first["aliases"] == last["aliases"] == (0, 1)
    assert first["revision"] < last["revision"]


def test_replay_rejects_multiple_occurrences_of_its_root_and_a_missing_root():
    from tensorquill.readers.optimizer import OptimizerReplay

    left, right = _model(), _model()
    for roots in ((left, left), (right,), [left]):
        replay = OptimizerReplay(lambda *args: None, left, "weight", {}, entity="p", roots=roots)
        assert replay.before(observed_step=0, group=0, shard=0) == "unavailable"


def test_repeated_optional_registrations_cost_work_even_when_none_are_named():
    from tensorquill.readers.optimizer import OptimizerReplay

    model = _model()
    leaf = torch.nn.Module()
    for i in range(65):
        leaf.register_parameter(f"optional{i}", None)
    for _ in range(10):
        parent = torch.nn.Module()
        parent.a = parent.b = leaf
        leaf = parent
    model.branch = leaf
    replay = OptimizerReplay(lambda *args: None, model, "weight", {}, entity="weight")
    assert replay.before(observed_step=0, group=0, shard=0) == "unavailable"


def test_the_displacement_bounds_keep_a_real_subnormal_sign_change():
    tiny = math.ulp(0.)
    model = _model()
    model.weight = torch.nn.Parameter(torch.tensor([tiny, 0., 0., 0.], dtype=torch.float64))
    session, replay, sink = _replay(model, {0: torch.optim.SGD(model.parameters(), lr=1)})
    with session, torch.no_grad():
        replay.before(observed_step=0, group=1, shard=0)
        model.weight.neg_()
        assert replay.after(observed_step=0, applied=True) is None
        session.step()
    item, = _read(sink).parameters
    assert item["displacement_rms"] == tiny and item["relative_displacement"] == 2.


def test_exact_removal_of_a_weight_survives_separately_rounded_norms():
    model = _model()
    model.weight = torch.nn.Parameter(torch.tensor(
        [-2.2664209329074297e-305, 1.2186665949922394e-304, 3.8446516691274056e-305], dtype=torch.float64))
    session, replay, sink = _replay(model, {0: torch.optim.SGD(model.parameters(), lr=1)})
    with session, torch.no_grad():
        replay.before(observed_step=0, group=1, shard=0)
        model.weight.zero_()
        assert replay.after(observed_step=0, applied=True) is None
        session.step()
    assert _read(sink).parameters[0]["relative_displacement"] == pytest.approx(1.)


def test_a_deadline_during_registered_parameter_enumeration_reaches_the_job(monkeypatch):
    import inspect
    import signal
    from tensorquill.readers.optimizer import OptimizerReplay

    model = _model()
    replay = OptimizerReplay(lambda *args: None, model, "weight", {}, entity="safe")
    lookup = inspect.getattr_static
    hits = []

    def alarm(signum, frame):
        raise TimeoutError("deadline in registration")

    def interrupted(obj, key, *args):
        if obj is model and key == "_parameters":
            hits.append(key)
            if len(hits) == 1:
                signal.raise_signal(signal.SIGINT)
            if len(hits) == 3:
                raise prior.value
            raise TimeoutError("ordinary inspection failure")
        return lookup(obj, key, *args)

    previous = signal.signal(signal.SIGINT, alarm)
    try:
        monkeypatch.setattr(inspect, "getattr_static", interrupted)
        with pytest.raises(TimeoutError, match="deadline in registration") as prior:
            replay.before(observed_step=0, group=0, shard=0)
        assert replay.before(observed_step=1, group=1, shard=0) == "unavailable"
        assert replay.after(observed_step=1, applied=None) == "unavailable"
        assert replay.before(observed_step=2, group=2, shard=0) == "unavailable"
        assert len(hits) == 3
    finally:
        signal.signal(signal.SIGINT, previous)


def test_no_overlapping_interval_can_be_reported_including_nested_and_reused_steps():
    model = _model()
    model.weight.grad = torch.ones(2)
    opt = torch.optim.SGD(model.parameters(), lr=1)
    session, replay, sink = _replay(model, {0: opt})
    with session:
        for order in ((1, 2, 3), (4, 3, 2, 1, 0), (2, 2, 2), (1, 4, 2, 3)):
            for step in sorted(order):
                replay.before(observed_step=step, group=0, shard=0)
            for _ in order:
                opt.step()
            for step in order:
                assert replay.after(observed_step=step, applied=True) == "unavailable"
            session.step()
        assert replay.before(observed_step=9, group=0, shard=0) is None
        opt.step()
        assert replay.after(observed_step=9, applied=True) is None
        session.step()
    item, = _read(sink).parameters
    assert item["observed_step"] == 9 and item["displacement_rms"] == 1


def test_only_corresponding_ends_resolve_overlaps_and_excess_depth_stays_unknown():
    model = _model()
    session, replay, sink = _replay(model, {})
    with session:
        for step in (1, 2):
            replay.before(observed_step=step, group=0, shard=0)
        for step in (1, 1, 3):
            assert replay.after(observed_step=step, applied=None) == "unavailable"
        assert replay.before(observed_step=4, group=0, shard=0) == "unavailable"
        assert replay.after(observed_step=4, applied=None) == "unavailable"
        assert replay.after(observed_step=2, applied=None) == "unavailable"
        assert replay.before(observed_step=5, group=0, shard=0) is None
        assert replay.after(observed_step=5, applied=None) is None
        for step in range(65):
            replay.before(observed_step=step, group=1, shard=0)
        for step in range(65):
            replay.after(observed_step=step, applied=None)
        assert replay.before(observed_step=66, group=1, shard=0) == "unavailable"
        session.step()
    assert [p["observed_step"] for p in _read(sink).parameters] == [5]


@pytest.mark.parametrize("dtype,code", [(torch.float16, 16), (torch.float32, 32), (torch.bfloat16, 17)])
def test_independently_rounded_input_summaries_obey_their_observed_precision(dtype, code):
    before = torch.tensor([0.1], dtype=dtype)
    after = torch.ones_like(before)
    delta = (after - before).square().mean().sqrt().item()

    def submit(inputs):
        facts = _facts(dtype=code, count=1, size=1, pre_l2=before.norm().item(), post_l2=after.norm().item(),
                       changed=1, compared=1, applied=True, displacement_rms=delta,
                       first_rms=before.square().mean().sqrt().item(), second_rms=after.norm().item(),
                       state_step=1, bias1=0.5, bias2=0.25, moment_dtype=code)
        assert inputs.parameter("p", facts, aliases=[0]) is None
        values = dict(_boundary(0, before.tolist()), count=1, size=1, dtype=code)
        assert inputs.increment("p", values, dict(values, mb=1, values=after.tolist()), aliases=[0]) is None

    data = _record(submit)
    assert data.parameters[0]["relative_displacement"] == pytest.approx(delta / before.item())
    assert data.parameters[0]["first_rms"] == before.square().mean().sqrt().item()
    assert data.increments[0]["increment_mean"] == (1 - before.item()) / 2


def test_a_quantization_bound_cannot_turn_one_minimum_position_into_sixty_four():
    def submit(inputs):
        for i, (dtype, tiny) in enumerate(((64, math.ulp(0.)), (32, 2.**-149), (16, 2.**-24))):
            facts = _facts(pre_l2=tiny, post_l2=0, dtype=dtype, applied=True, displacement_rms=tiny,
                           changed=1, count=1, size=1, compared=1)
            assert inputs.parameter(f"p{i}", facts, aliases=[i]) is None
            rounded = dict(facts, compared=2, count=2, size=2)
            assert inputs.parameter(f"rounded{i}", rounded, aliases=[i + 10]) is None
            for size in (16, 4096):
                invalid = dict(facts, compared=size, count=size, size=size)
                assert inputs.parameter(f"bad{i}", invalid, aliases=[i + 4]) == "invalid"
            zero = _facts(pre_l2=0, post_l2=0, changed=1, compared=2, dtype=dtype)
            assert inputs.parameter(f"bad{i}", zero, aliases=[i + 4]) == "invalid"

    assert [p.get("relative_displacement") for p in _record(submit).parameters] == [1., None] * 3


def test_signed_mean_uses_the_original_accumulators_before_subtraction_and_scaling():
    def submit(inputs):
        for i, exponent in enumerate([54, 55, 512]):
            value = 2. ** exponent
            for j, (start, end) in enumerate([([1., 0.], [value, -value]), ([0., 1.], [-value, value])]):
                scale = (1., 3., 7.)[i]
                before = dict(_boundary(0, start), dtype=64, scale=scale)
                assert inputs.increment(f"p{i}{j}", before, dict(before, mb=1, values=end),
                                        aliases=[2 * i + j]) is None

    result = _record(submit).increments
    assert [row["increment_mean"] for row in result] == [-0.5, -0.5, -1/6, -1/6, -1/14, -1/14]
    assert [row["increment_rms"] for row in result] == pytest.approx(
        [2.**54, 2.**54, 2.**55/3, 2.**55/3, 2.**512/7, 2.**512/7])


@pytest.mark.parametrize("close_first", [0, 1])
def test_a_busy_start_remains_unresolved_until_its_own_close(monkeypatch, close_first):
    import threading

    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=1.)
    model.weight.grad = torch.ones(2)
    session, replay, sink = _replay(model, {0: opt})
    ready, started, resume = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def other_update():
        if ready.wait(5):
            calls.append(replay.before(observed_step=1, group=1, shard=0))
            started.set()
            if resume.wait(5):
                opt.step()
                calls.append(replay.after(observed_step=1, applied=True))

    original = torch.Tensor.item

    def paused(tensor):
        value = original(tensor)
        if not ready.is_set():
            ready.set()
            started.wait(5)
        return value

    with session:
        worker = threading.Thread(target=other_update)
        worker.start()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "item", paused)
                assert replay.before(observed_step=0, group=0, shard=0) == "unavailable"
            if close_first:
                resume.set()
                worker.join()
            else:
                opt.step()
                assert replay.after(observed_step=0, applied=True) == "unavailable"
            assert replay.before(observed_step=2, group=2, shard=0) == "unavailable"
            assert replay.after(observed_step=2, applied=True) == "unavailable"
        finally:
            resume.set()
            worker.join()
        if close_first:
            opt.step()
            assert replay.after(observed_step=0, applied=True) == "unavailable"
        assert calls == ["busy", "unavailable"]
        assert replay.before(observed_step=3, group=3, shard=0) is None
        opt.step()
        assert replay.after(observed_step=3, applied=True) is None
        session.step()
    item, = _read(sink).parameters
    assert item["observed_step"] == 3 and item["displacement_rms"] == 1


def test_rounded_subnormal_observations_survive_without_an_unprovable_ratio():
    model = _model()
    model.weight = torch.nn.Parameter(torch.tensor([-7.16e-321, 2.0934e-320], dtype=torch.float64))
    session, replay, sink = _replay(model, {0: torch.optim.SGD(model.parameters(), lr=1)})
    with session, torch.no_grad():
        replay.before(observed_step=0, group=1, shard=0)
        model.weight.neg_()
        assert replay.after(observed_step=0, applied=True) is None
        session.step()
    item, = _read(sink).parameters
    assert item["displacement_rms"] == 3.129e-320 and item["changed"] == 2
    assert item["relative_displacement"] == pytest.approx(2.)
    submitted = _facts(dtype=64, applied=True, pre_l2=item["pre_l2"], post_l2=item["post_l2"],
                       displacement_rms=item["displacement_rms"], changed=2, compared=2)
    legacy = _record(lambda inputs: inputs.parameter("old", submitted, aliases=[1]))
    assert "relative_displacement" not in legacy.parameters[0]


@pytest.mark.parametrize("failure", ["scale", "ownership", "read"])
def test_failed_measurement_does_not_end_an_update_of_a_real_parameter(failure, monkeypatch):
    model = _model()
    model.weight.grad = torch.ones_like(model.weight)
    opt = torch.optim.SGD(model.parameters(), lr=1)
    owners = {0: opt}
    session, replay, sink = _replay(model, owners)
    with session:
        with monkeypatch.context() as change:
            if failure == "ownership":
                change.setitem(owners, 1, opt)
            if failure == "read":
                def interrupted(*args):
                    raise RuntimeError("sample not available")
                change.setattr(torch.Tensor, "item", interrupted)
            options = {"pre_clip": True} if failure == "scale" else {}
            assert replay.before(observed_step=0, group=0, shard=0, **options) == "unavailable"
        replay.before(observed_step=1, group=1, shard=0)
        opt.step()
        opt.step()
        assert replay.after(observed_step=1, applied=True) == "unavailable"
        assert replay.after(observed_step=0, applied=True) == "unavailable"
        assert replay.before(observed_step=2, group=2, shard=0) is None
        opt.step()
        assert replay.after(observed_step=2, applied=True) is None
        session.step()
    one, = _read(sink).parameters
    assert one["observed_step"] == 2 and one["displacement_rms"] == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_true_sample_ratios_distinguish_equal_rounded_norms_and_keep_underflow_explicit(dtype):
    tiny = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    cases = [([1, 0], [-1, 0]), ([1, 1], [0, 1]), ([1, 1], [-1, 1])]
    for count in (2, 4, 6, 8):
        for start, end in cases:
            model = _model()
            values = [tiny * v for v in start] + [0.] * (count - 2)
            model.weight = torch.nn.Parameter(torch.tensor(values, dtype=dtype))
            session, replay, sink = _replay(model, {0: torch.optim.SGD(model.parameters(), lr=1)})
            with session, torch.no_grad():
                replay.before(observed_step=1, group=1, shard=0)
                model.weight[0] = tiny * end[0]
                assert replay.after(observed_step=1, applied=True) is None
                session.step()
            item, = _read(sink).parameters
            assert item["relative_displacement"] == pytest.approx(math.dist(start, end) / math.hypot(*start))
            assert item["changed"] == 1
            if dtype == torch.float64 and count >= 4 and end[0] == 0:
                assert "displacement_rms" not in item


def test_supplied_subnormal_operands_alone_cannot_certify_a_ratio_even_with_a_replay_flag():
    def submit(inputs):
        for i, (dtype, tiny) in enumerate(((64, math.ulp(0.)), (32, 2.**-149), (16, 2.**-24))):
            for j, detail in enumerate(({}, {"post_l2": tiny}, {"post_l2": tiny, "replay": True})):
                facts = _facts(pre_l2=tiny, displacement_rms=tiny, applied=True, dtype=dtype, **detail)
                assert inputs.parameter(f"p{i}{j}", facts, aliases=[i * 3 + j]) is None

    rows = _record(submit).parameters
    assert len(rows) == 9 and all("relative_displacement" not in row for row in rows)


def test_mixed_large_and_tiny_positions_retain_weights_without_a_spurious_ratio():
    tiny = math.ulp(0.)
    model = _model()
    model.weight = torch.nn.Parameter(torch.tensor([1e308, tiny], dtype=torch.float64))
    session, replay, sink = _replay(model, {0: torch.optim.SGD(model.parameters(), lr=1.)})
    with session, torch.no_grad():
        replay.before(observed_step=0, group=0, shard=0)
        model.weight[1] = 0.
        replay.after(observed_step=0, applied=True)
        session.step()
    item, = _read(sink).parameters
    assert item["pre_l2"] == item["post_l2"] == 1e308 and item["changed"] == 1
    assert "relative_displacement" not in item


def test_the_normalized_pair_survives_file_conversion_and_rejects_damaged_operands(tmp_path):
    import copy
    from tensorquill.evidence_optimizer import read_optimizer_inputs
    from tensorquill.readers.optimizer import OptimizerReplay

    model = _model()
    tiny = math.ulp(0.)
    model.weight = torch.nn.Parameter(torch.tensor([tiny, tiny, 0., 0.], dtype=torch.float64))
    path = tmp_path / "paired.rank0.jsonl"
    opt = torch.optim.SGD(model.parameters(), lr=1)
    with tq.init(model, sink=tq.JsonlSink(path), auto_step=False, quiet=True) as session, torch.no_grad():
        replay = OptimizerReplay(session.record_measurement, model, "weight", {3: opt}, entity="selected")
        replay.before(observed_step=0, group=0, shard=0)
        model.weight[0].neg_()
        replay.after(observed_step=0, applied=True)
        session.step()

    record, = tq.load_records(path)
    answer = read_optimizer_inputs(record)
    assert answer == read_optimizer_inputs(row_to_record(record_to_row(record)))
    item, = answer.parameters
    assert item["relative_displacement"] == pytest.approx(math.sqrt(2.))
    assert item["pre_l2"] == item["post_l2"] == item["displacement_rms"] == tiny
    for key in ("scaled_pre_l2", "scaled_post_l2", "scaled_displacement_rms", "post_l2", "displacement_rms",
                "changed", "replay"):
        for value in (None, 0.):
            altered = copy.deepcopy(record)
            header = altered["measurements"]["entries"][0]["value"][0]
            if value is None:
                del header[key]
            else:
                header[key] = value
            damaged = read_optimizer_inputs(altered)
            assert not damaged.parameters and damaged.omissions == ("unreadable",)


def test_a_normal_operand_at_the_precision_boundary_remains_an_eligible_reference():
    def submit(inputs):
        for i, (code, dtype) in enumerate([(16, torch.float16), (32, torch.float32), (64, torch.float64)]):
            floor = torch.finfo(dtype).tiny
            data = _facts(pre_l2=floor, displacement_rms=floor, applied=True, count=4, size=4, dtype=code)
            assert inputs.parameter(f"p{i}", data, aliases=[i]) is None

    assert [row["relative_displacement"] for row in _record(submit).parameters] == [2., 2., 2.]


@pytest.mark.parametrize("phase", ["before", "after"])
@pytest.mark.parametrize("site", ["item", "untyped_storage"])
def test_a_keyboard_interrupt_propagates_and_only_its_own_interval_ends(monkeypatch, phase, site):
    model = _model()
    session, replay, sink = _replay(model, {})
    interrupt = KeyboardInterrupt("pause")

    def stop(*args):
        raise interrupt

    with session:
        if phase == "after":
            assert replay.before(observed_step=0, group=0, shard=0) is None
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, site, stop)
            with pytest.raises(KeyboardInterrupt) as caught:
                if phase == "before":
                    replay.before(observed_step=0, group=0, shard=0)
                else:
                    replay.after(observed_step=0, applied=None)
        assert caught.value is interrupt
        assert replay.before(observed_step=1, group=1, shard=0) is None
        assert replay.after(observed_step=1, applied=None) is None
        session.step()
    assert [item["observed_step"] for item in _read(sink).parameters] == [1]


def test_interrupting_an_observer_never_retires_a_busy_thread_update(monkeypatch):
    import threading

    model = _model()
    session, replay, sink = _replay(model, {})
    started, finish = threading.Event(), threading.Event()
    results = []

    def other():
        results.append(replay.before(observed_step=1, group=1, shard=0))
        started.set()
        if finish.wait(5):
            results.append(replay.after(observed_step=1, applied=None))

    worker = threading.Thread(target=other)

    def stop(tensor):
        worker.start()
        started.wait(5)
        raise KeyboardInterrupt

    with session:
        try:
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "item", stop)
                with pytest.raises(KeyboardInterrupt):
                    replay.before(observed_step=0, group=0, shard=0)
            assert replay.before(observed_step=2, group=2, shard=0) == "unavailable"
            assert replay.after(observed_step=2, applied=None) == "unavailable"
        finally:
            finish.set()
            worker.join()
        assert results == ["busy", "unavailable"]
        assert replay.before(observed_step=3, group=3, shard=0) is None
        assert replay.after(observed_step=3, applied=None) is None
        session.step()
    assert [item["observed_step"] for item in _read(sink).parameters] == [3]


def test_an_interrupt_while_reporting_a_refusal_never_leaves_an_unreturned_start():
    import signal
    from tensorquill.readers.optimizer import OptimizerReplay

    observations = []

    def record(name, data):
        observations.append(data)
        if len(observations) == 1 and data["value"] is None:
            signal.raise_signal(signal.SIGINT)

    replay = OptimizerReplay(record, _model(), "weight", {}, entity="p")
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            replay.before(observed_step=0, group=0, shard=0, pre_clip=True)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert replay.before(observed_step=1, group=1, shard=0) is None
    assert replay.after(observed_step=1, applied=None) is None
    assert observations[-1]["value"][0]["observed_step"] == 1


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_a_difference_can_overflow_while_the_real_update_rms_is_finite(count):
    magnitude = 2.**1023
    model = _model()
    model.weight = torch.nn.Parameter(torch.tensor([magnitude] + [0.] * (count - 1), dtype=torch.float64))
    session, replay, sink = _replay(model, {0: torch.optim.SGD(model.parameters(), lr=1)})
    with session, torch.no_grad():
        assert replay.before(observed_step=0, group=0, shard=0) is None
        model.weight.neg_()
        assert replay.after(observed_step=0, applied=True) is None
        session.step()
    item, = _read(sink).parameters
    assert item["pre_l2"] == item["post_l2"] == magnitude and item["changed"] == 1
    if count == 1:
        assert "displacement_rms" not in item and "relative_displacement" not in item
    else:
        assert item["displacement_rms"] == pytest.approx(magnitude * (2 / math.sqrt(count)))
        assert item["relative_displacement"] == pytest.approx(2.)


def test_tiny_positions_can_change_beside_an_unchanged_large_coordinate():
    large = 2.**1023
    tiny = math.ulp(0.)
    model = _model()
    model.weight = torch.nn.Parameter(torch.tensor([large, tiny, -tiny, 0.], dtype=torch.float64))
    session, replay, sink = _replay(model, {0: torch.optim.SGD(model.parameters(), lr=1)})
    with session, torch.no_grad():
        replay.before(observed_step=0, group=0, shard=0)
        model.weight[1:3].neg_()
        replay.after(observed_step=0, applied=True)
        session.step()
    item, = _read(sink).parameters
    assert item["changed"] == 2 and item["displacement_rms"] == tiny
    assert "relative_displacement" not in item


@pytest.mark.parametrize("code,tiny", [(16, 2.**-24), (17, 2.**-133), (32, 2.**-149), (64, math.ulp(0.))])
def test_single_position_has_only_the_sum_or_difference_of_its_own_magnitudes(code, tiny):
    def submit(inputs):
        pairs = [(tiny, 0., tiny), (0., tiny, tiny), (tiny, tiny, 2*tiny)]
        for i, (a, b, rms) in enumerate(pairs):
            data = _facts(dtype=code, count=1, size=1, compared=1, changed=1,
                          applied=True, pre_l2=a, post_l2=b, displacement_rms=rms)
            assert inputs.parameter(f"p{i}", data, aliases=[i]) is None
            invalid = dict(data, displacement_rms=tiny if i == 2 else 2*tiny)
            assert inputs.parameter(f"bad{i}", invalid, aliases=[3 + i]) == "invalid"
        normal = {16: 2.**-14, 17: 2.**-126, 32: 2.**-126, 64: 2.**-1022}[code]
        for i, endpoint in enumerate([0., normal]):
            invalid = dict(data, pre_l2=normal, post_l2=endpoint, displacement_rms=normal + endpoint - tiny)
            assert inputs.parameter("edge", invalid, aliases=[6 + i]) == "invalid"
        removal = _facts(dtype=code, count=4, size=4, compared=4, changed=1,
                         applied=True, pre_l2=tiny, post_l2=0., displacement_rms=tiny)
        assert inputs.parameter("bad", removal, aliases=[9]) == "invalid"

    result = _record(submit)
    assert [p.get("relative_displacement") for p in result.parameters] == [1., None, 2.]
    assert len(result.omissions) == 6


def test_a_damaged_scaled_summary_must_respect_the_discrete_support_of_one_change():
    from tensorquill.evidence_optimizer import read_optimizer_inputs

    model = _model()
    tiny = math.ulp(0.)
    model.weight = torch.nn.Parameter(torch.tensor([tiny, 0.], dtype=torch.float64))
    session, replay, sink = _replay(model, {0: torch.optim.SGD(model.parameters(), lr=1)})
    with session, torch.no_grad():
        replay.before(observed_step=0, group=0, shard=0)
        model.weight.neg_()
        replay.after(observed_step=0, applied=True)
        session.step()
    assert _read(sink).parameters[0]["relative_displacement"] == pytest.approx(2.)
    row = sink.records[-1]
    header = row["measurements"]["entries"][0]["value"][0]
    original = header.copy()
    unit = tiny * 2.**64
    for damage in ({"scaled_displacement_rms": unit},
                   {"scaled_displacement_rms": unit / math.sqrt(2)},
                   {"scaled_pre_l2": unit * 1.25},
                   {"scaled_pre_l2": unit * 1.125},
                   {"changed": 2, "scaled_displacement_rms": unit * math.sqrt(1.5)},
                   {"changed": 2, "scaled_pre_l2": unit * math.sqrt(2),
                    "scaled_displacement_rms": unit / math.sqrt(2)},
                   {"count": 4, "size": 4, "compared": 4, "changed": 3, "scaled_displacement_rms": unit},
                   {"scaled_pre_l2": unit * math.sqrt(2)},
                   {"post_l2": tiny * 2, "scaled_post_l2": unit * math.sqrt(3)}):
        header.update(original | damage)
        damaged = read_optimizer_inputs(row_to_record(record_to_row(row)))
        assert not damaged.parameters and damaged.omissions == ("unreadable",)


def _interrupt_observation(call, methods, position):
    """Replay the actual control flow, interrupting one dynamic line per run."""
    import signal
    import sys

    from tensorquill.readers.optimizer import OptimizerReplay

    seen = 0

    def trace(frame, event, arg):
        nonlocal seen
        if (event == "line" and frame.f_code.co_name in methods
                and frame.f_globals.get("__name__") == OptimizerReplay.__module__):
            seen += 1
            if seen == position:
                signal.raise_signal(signal.SIGINT)
        return trace

    # A generator keeps an exception interrupted by the line tracer out of the caller's exception state.
    def isolated():
        yield call()

    caller_exception = sys.exception()
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    prior = sys.gettrace()
    try:
        sys.settrace(trace)
        if position:
            with pytest.raises(KeyboardInterrupt):
                next(isolated())
        else:
            call()
    finally:
        sys.settrace(prior)
        signal.signal(signal.SIGINT, previous)
    assert sys.exception() is caller_exception, position
    assert seen
    return seen


def test_interrupted_end_never_loses_a_queued_update_or_strands_a_finished_one(monkeypatch):
    import threading

    def attempt(position):
        model = _model()
        opt = torch.optim.SGD(model.parameters(), lr=1)
        model.weight.grad = torch.ones_like(model.weight)
        session, replay, sink = _replay(model, {0: opt})
        started, run, done, finish = (threading.Event() for _ in range(4))
        results = []

        def other():
            results.append(replay.before(observed_step=1, group=1, shard=0))
            started.set()
            if run.wait(5):
                opt.step()
                done.set()
                if finish.wait(5):
                    results.append(replay.after(observed_step=1, applied=True))

        thread = threading.Thread(target=other)
        item = torch.Tensor.item

        def sample(tensor):
            if not started.is_set():
                thread.start()
                started.wait(5)
            return item(tensor)

        with session:
            try:
                with monkeypatch.context() as patch:
                    patch.setattr(torch.Tensor, "item", sample)
                    assert replay.before(observed_step=0, group=0, shard=0) == "unavailable"
                opt.step()
                count = _interrupt_observation(lambda: replay.after(observed_step=0, applied=True),
                                               ("_admit", "_process"), position)
                replay.before(observed_step=2, group=2, shard=0)
                run.set()
                assert done.wait(5)
                opt.step()
                replay.after(observed_step=2, applied=True)
            finally:
                run.set()
                finish.set()
                thread.join()
            assert results == ["busy", "unavailable"]
            replay.before(observed_step=3, group=3, shard=0)
            opt.step()
            replay.after(observed_step=3, applied=True)
            session.step()
        observations = [(row["observed_step"], row["displacement_rms"]) for row in _read(sink).parameters]
        assert observations == [(3, 1.)], position
        return count

    for site in range(1, attempt(0) + 1):
        attempt(site)


@pytest.mark.parametrize("reenter", [False, True])
def test_an_interrupt_cannot_strand_an_observer_or_release_its_caller(monkeypatch, reenter):
    def attempt(position):
        session, replay, sink = _replay(_model(), {})
        seen = []
        item = torch.Tensor.item

        def interrupt():
            return _interrupt_observation(lambda: replay.before(observed_step=0, group=0, shard=0),
                                          ("_observe", "_process"), position)

        def sample(tensor):
            if not seen:
                seen.append(interrupt())
                seen.append(replay.before(observed_step=1, group=1, shard=0))
            return item(tensor)

        with session:
            if reenter:
                with monkeypatch.context() as patch:
                    patch.setattr(torch.Tensor, "item", sample)
                    assert replay.before(observed_step=2, group=2, shard=0) == "unavailable"
                count, status = seen
                assert status == "busy"
                assert replay.after(observed_step=2, applied=None) == "unavailable"
                if not position:
                    assert replay.after(observed_step=0, applied=None) == "unavailable"
                assert replay.after(observed_step=1, applied=None) == "unavailable"
            else:
                count = interrupt()
                if not position:
                    assert replay.after(observed_step=0, applied=None) is None
            assert replay.before(observed_step=3, group=3, shard=0) is None, position
            assert replay.after(observed_step=3, applied=None) is None
            session.step()
        observed = [row["observed_step"] for row in _read(sink).parameters]
        assert observed == ([3] if position or reenter else [0, 3])
        return count

    for site in range(1, attempt(0) + 1):
        attempt(site)
