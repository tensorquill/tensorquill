"""Exercise the same dtype, comparison and update evidence that goes to the writer."""

import pytest
import torch
from torch import nn

import tensorquill as tq


def test_momentum_moves_a_weight_during_zero_gradients_and_expert_weights_use_full_output():
    sink, model = tq.MemorySink(), nn.Module()
    model.motion = nn.Parameter(torch.tensor([5.]))
    model.out = nn.Parameter(torch.tensor([[[1.]], [[2.]], [[4.]]]), requires_grad=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=.25, momentum=.8)
    options = {"numerical_health": {"output_weights": ["out"]}}
    with tq.init(model, sink=sink, layers=[], every=2, weights=1, grads=True,
                 expert_parameters={"out": tq.ExpertParameter(3)}, diagnostics=options) as session:
        options["numerical_health"]["output_weights"].clear()
        for i in range(6):
            model.motion.grad = torch.tensor([1. if i == 0 else 0.])
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            session.record_training_loss(float(i))
            old = model.motion.detach().clone()
            optimizer.step()
            assert not torch.equal(old, model.motion)
    data = tq.build_evidence(sink.records)["numerical_health"]
    assert [(s["timing"], s["first"], s["last"]) for s in data["streaks"]] == [
        ("pre_clip", "1", "5"), ("post_clip", "1", "5")]
    assert data["loss"]["change"] == 3 and data["experts"][-1]["ratio"] == .5
    assert data["weights"][-1]["share"] == 0 and data["weights"][-1]["excluded"] == 1


def test_weight_check_counts_only_exactly_comparable_trainable_tensors_once():
    sink, model = tq.MemorySink(), nn.Module()
    for name in ("same", "sign", "one", "two", "unread", "frozen"):
        setattr(model, name, nn.Parameter(torch.tensor([1.]), requires_grad=name != "frozen"))
    model.alias = model.one
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    with tq.init(model, sink=sink, layers=[], every=1, weights=1, diagnostics={"numerical_health": {}}):
        model.same.grad = torch.zeros_like(model.same)
        optimizer.step()
        model.sign.grad = torch.tensor([2.])
        model.one.grad = model.two.grad = torch.tensor([.5])
        model.unread.grad = torch.tensor([float("nan")])
        optimizer.step()
    first, second = tq.build_evidence(sink.records)["numerical_health"]["weights"]
    assert first["comparable"] == 0 and first["share"] is None
    assert second == dict(attempt=first["attempt"], step="1", unchanged=2, comparable=4,
                          excluded=1, unreadable=1, share=.5, method="equal_l2_f64")


@pytest.mark.parametrize("compiled", [False, True])
def test_peak_dtype_follows_the_largest_of_repeated_calls_and_latest_equal_peak(compiled):
    sink = tq.MemorySink()
    model = nn.Sequential(nn.Identity(), nn.Linear(1, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    with tq.init(model, sink=sink, layers=["0"], diagnostics={"numerical_health": {}}):
        layer = torch.compile(model[0], fullgraph=True, backend="aot_eager") if compiled else model[0]
        for a, b in ((65504., 1.), (65504., 65504.), (65472., 1.)):
            for n, dtype in ((a, torch.float16), (b, torch.float32)):
                x = torch.tensor([n], dtype=dtype, requires_grad=True)
                layer(x).sum().backward()
                assert x.grad.item() == 1
            model[1].weight.grad = torch.ones_like(model[1].weight)
            optimizer.step()
    result = tq.build_evidence(sink.records)["numerical_health"]
    assert [(p["peak"], p["dtype"], p["at_limit"]) for p in result["peaks"]] == [
        (65504, "float16", True), (65504, "float32", False), (65472, "float16", False)]


def test_legacy_diagnostics_remain_inert_and_malformed_declarations_fail_before_training():
    model, sink = nn.Linear(1, 1), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    with tq.init(model, sink=sink, diagnostics={}):
        model(torch.ones(1)).sum().backward()
        optimizer.step()
    assert len(sink.records) == 1 and "numerical_context" not in sink.records[0]
    assert "numerical_health" not in tq.build_evidence(sink.records)
    for invalid in ({"output_weights": ["absent"]}, {"loss_window": True}, {"loss_window": 129}, None):
        with pytest.raises(ValueError):
            tq.init(model, sink=sink, diagnostics={"numerical_health": invalid})


def test_a_zero_clip_result_without_gradients_is_not_a_zero_gradient_update():
    sink, model = tq.MemorySink(), nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    with tq.init(model, sink=sink, layers=[], grads=True, diagnostics={"numerical_health": {}}):
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        model.weight.grad = torch.zeros_like(model.weight)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    assert [r["clip_grad_norm"] for r in sink.records] == [0, 0]
    value = tq.build_evidence(sink.records)["numerical_health"]
    assert [(s["first"], s["count"]) for s in value["streaks"]] == [("1", 1), ("1", 1)]


def test_weight_metadata_failure_cannot_consume_a_training_interrupt():
    import signal
    from tensorquill.capture_health import trainability

    class Parameter:
        @property
        def requires_grad(self):
            signal.raise_signal(signal.SIGALRM)

    def interrupted(*_):
        raise TimeoutError("training alarm")

    original = signal.signal(signal.SIGALRM, interrupted)
    try:
        with pytest.raises(TimeoutError, match="training alarm"):
            trainability([Parameter()], [])
        assert trainability([object()], []) is None
    finally:
        signal.signal(signal.SIGALRM, original)


@pytest.mark.parametrize("details", [False, True])
def test_empty_or_partial_clips_cannot_establish_a_zero_total(details):
    model, sink = nn.Linear(1, 1), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    with tq.init(model, sink=sink, layers=[], grads=True, clip_details=details,
                 diagnostics={"numerical_health": {}}) as session:
        model.bias.grad = torch.ones_like(model.bias)
        torch.nn.utils.clip_grad_norm_([model.weight], 1.)
        optimizer.step()
        model.weight.grad = torch.zeros_like(model.weight)
        torch.nn.utils.clip_grad_norm_([model.weight], 1.)
        optimizer.step()
        model.bias.grad.zero_()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        torch.nn.utils.clip_grad_norm_([model.bias], 1.)
        optimizer.step()
        session.record_grad_norm(0., whole=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        session.record_grad_norm(0., whole=True)
        model.weight.grad = torch.zeros_like(model.weight)
        optimizer.step()
        group = session.clip_parameters()
        for parameter in model.parameters():
            group.add(parameter)
        session.before_clip(group, algorithm="norm", limit=1.).record(torch.tensor(0.))
        optimizer.step()
        session.before_clip([model.weight], algorithm="norm", limit=1.).record(torch.tensor(0.))
        optimizer.step()
    assert [r["clip_grad_norm"] for r in sink.records] == [0.] * 8
    value = tq.build_evidence(sink.records)["numerical_health"]
    assert [(s["first"], s["last"], s["scope"]) for s in value["streaks"] if s["timing"] == "pre_clip"] == [
        ("2", "2", "rank"), ("4", "4", "job"), ("6", "6", "rank")]


def test_repeated_refusal_never_turns_readable_subtotal_into_a_zero_post_clip_total():
    class Wrapped(torch.Tensor):
        @property
        def device(self):
            return torch.device("cpu" if self.ndim == 2 else "cuda")

    model, sink = nn.Linear(2, 1), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, foreach=False)
    with tq.init(model, sink=sink, layers=[], grads=True, weights=False, every=2,
                 diagnostics={"numerical_health": {}}):
        model.weight.grad = torch.tensor([[3., 4.]]).as_subclass(Wrapped)
        model.bias.grad = torch.zeros_like(model.bias)
        for _ in range(3):
            optimizer.step()
        model.weight.grad = torch.zeros_like(model.weight)
        optimizer.step()
    assert [r["grad_norm"] for r in sink.records] == [0.] * 4
    value = tq.build_evidence(sink.records)["numerical_health"]
    assert [(s["first"], s["last"]) for s in value["streaks"]] == [("3", "3")]
    assert value["not_checked"]["post_clip"] == 3


def test_reader_conversion_supplies_a_peak_but_cannot_certify_the_source_dtype():
    class Codes(torch.Tensor):
        pass

    class Reader:
        name = "decoded"

        def matches(self, tensor_type):
            return tensor_type is Codes

        def to_plain_float(self, x):
            return x.detach().as_subclass(torch.Tensor).float()

    model, sink = nn.Sequential(nn.Identity()), tq.MemorySink()
    with tq.init(model, sink=sink, layers=["0"], tensor_readers=[Reader()], auto_step=False,
                 diagnostics={"numerical_health": {}}) as session:
        x = torch.tensor([65504.], dtype=torch.float16)
        model(x.as_subclass(Codes))
        session.step()
        model(x)
        session.step()
    assert [r["layers"]["0"]["abs_max"] for r in sink.records] == [65504., 65504.]
    value = tq.build_evidence(sink.records)["numerical_health"]
    assert [(p["step"], p["dtype"]) for p in value["peaks"]] == [("1", "float16")]
    assert value["not_checked"]["dtype"] == 1


def test_accelerator_clipping_preserves_training_alarms_and_recovers_from_observer_errors(monkeypatch):
    import signal
    pytest.importorskip("accelerate")
    from accelerate import Accelerator
    from tensorquill.integrations.accelerator import watch_accelerator

    class InterruptedSet(set):
        def copy(self):
            signal.raise_signal(signal.SIGALRM)

    class InterruptedIndex(dict):
        def get(self, *args):
            signal.raise_signal(signal.SIGALRM)

    class Unavailable(set):
        def copy(self):
            raise TimeoutError("observer failure")

    def alarm(*_):
        raise TimeoutError("training alarm")

    accelerator = Accelerator(cpu=True)
    model, sink = nn.Linear(1, 1), tq.MemorySink()
    original = signal.signal(signal.SIGALRM, alarm)
    try:
        with tq.init(model, sink=sink, layers=[], diagnostics={"numerical_health": {}}) as session:
            watch_accelerator(session, accelerator=accelerator)
            model.weight.grad = torch.tensor([[2.]])
            for key, replacement, iterator in (
                    ("_param_ids", InterruptedSet(session._param_ids), False),
                    ("_param_index", InterruptedIndex(session._param_index), True)):
                with monkeypatch.context() as patch:
                    patch.setattr(session, key, replacement)
                    parameters = model.parameters() if iterator else list(model.parameters())
                    with pytest.raises(TimeoutError, match="training alarm"):
                        accelerator.clip_grad_norm_(parameters, 1.)
                assert model.weight.grad.item() == 2.
            with monkeypatch.context() as patch:
                patch.setattr(session, "_param_ids", Unavailable(session._param_ids))
                assert accelerator.clip_grad_norm_(list(model.parameters()), 1.).item() == 2.
            assert model.weight.grad.item() == pytest.approx(1., abs=1e-6)
    finally:
        signal.signal(signal.SIGALRM, original)


def test_excluded_gradient_observations_cannot_replace_the_active_steps_coverage():
    class Wrapped(torch.Tensor):
        @property
        def device(self):
            return torch.device("cpu" if self.ndim == 2 else "cuda")

    model, sink = nn.Linear(2, 1), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, foreach=False)
    with tq.init(model, sink=sink, layers=[], grads=True, weights=False, every=1,
                 diagnostics={"numerical_health": {}}) as session:
        with session.not_a_step(), session.not_a_step():
            model.weight.grad = torch.zeros_like(model.weight)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.zero_grad(set_to_none=True)
        model.bias.grad = torch.ones_like(model.bias)
        torch.nn.utils.clip_grad_norm_([model.weight], 1.)
        optimizer.step()
        model.weight.grad = torch.tensor([[3., 4.]]).as_subclass(Wrapped)
        optimizer.step()
        model.weight.grad = torch.zeros_like(model.weight)
        model.bias.grad.zero_()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        with session.not_a_step(), session.not_a_step():
            model.weight.grad = torch.tensor([[3., 4.]]).as_subclass(Wrapped)
            session.record_grads()
        model.weight.grad = torch.zeros_like(model.weight)
        optimizer.step()
    assert [(r["numerical_context"]["pre_complete"], r["numerical_context"]["post_complete"])
            for r in sink.records] == [(False, True), (False, False), (True, True)]
    assert [(s["timing"], s["first"]) for s in tq.build_evidence(sink.records)["numerical_health"]["streaks"]] == [
        ("pre_clip", "2"), ("post_clip", "2")]


def test_detailed_clipping_propagates_alarms_during_reservation_and_snapshot(monkeypatch):
    import signal

    def alarm(*_):
        raise TimeoutError("training alarm")

    class InterruptedIndex(dict):
        def __getitem__(self, key):
            signal.raise_signal(signal.SIGALRM)

    def interrupt(tensor):
        signal.raise_signal(signal.SIGALRM)

    def unavailable(tensor):
        raise TimeoutError("observer unavailable")

    model = nn.Linear(1, 1)
    parameters = list(model.parameters())
    original = signal.signal(signal.SIGALRM, alarm)
    try:
        with tq.init(model, sink=tq.MemorySink(), layers=[], clip_details=True,
                     diagnostics={"numerical_health": {}}) as session:
            model.weight.grad = torch.tensor([[2.]])
            with monkeypatch.context() as patch:
                patch.setattr(session, "_param_index", InterruptedIndex(session._param_index))
                with pytest.raises(TimeoutError, match="training alarm"):
                    torch.nn.utils.clip_grad_norm_(parameters, 1.)
            assert model.weight.grad.item() == 2.
            norm = torch.tensor(2.)
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "clone", interrupt)
                with pytest.raises(TimeoutError, match="training alarm"):
                    session.record_grad_norm(norm, whole=True)
                with pytest.raises(TimeoutError, match="training alarm"):
                    session.before_clip(parameters, algorithm="norm", limit=1.).record(norm)
                with pytest.raises(TimeoutError, match="training alarm"):
                    session.record_clip_call(norm)
                with pytest.raises(TimeoutError, match="training alarm"):
                    torch.nn.utils.clip_grad_norm_(parameters, 1.)
                patch.setattr(torch.Tensor, "clone", unavailable)
                model.weight.grad.fill_(2.)
                assert torch.nn.utils.clip_grad_norm_(parameters, 1.).item() == 2.
            assert model.weight.grad.item() == pytest.approx(1., abs=1e-6)
    finally:
        signal.signal(signal.SIGALRM, original)


def test_first_warmup_refusal_stays_visible_without_overriding_the_current_gradient_read():
    class Wrapped(torch.Tensor):
        @property
        def device(self):
            return torch.device("cpu" if self.ndim == 2 else "cuda")

    model, sink = nn.Linear(2, 1), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, foreach=False)
    with tq.init(model, sink=sink, layers=[], grads=True, weights=False, every=3,
                 diagnostics={"numerical_health": {}}) as session:
        with session.not_a_step():
            model.weight.grad = torch.tensor([[3., 4.]]).as_subclass(Wrapped)
            session.record_grads()
        model.bias.grad = torch.zeros_like(model.bias)
        for partial in (False, True, False):
            weight = torch.zeros_like(model.weight)
            model.weight.grad = weight.as_subclass(Wrapped) if partial else weight
            session.record_grad_norm(0., whole=True)
            optimizer.step()
    first, partial, recovered = sink.records
    assert "weight" in first["grads_not_read"] and "grads_not_read" not in partial
    assert [r["grad_norm"] for r in sink.records] == [0.] * 3
    assert [r["numerical_context"]["post_complete"] for r in sink.records] == [True, False, True]
    value = tq.build_evidence(sink.records)["numerical_health"]
    assert [(s["timing"], s["scope"], s["first"], s["last"]) for s in value["streaks"]] == [
        ("pre_clip", "job", "0", "0"), ("post_clip", "rank", "0", "0"),
        ("pre_clip", "job", "2", "2"), ("post_clip", "rank", "2", "2")]


def test_current_refusals_at_settlement_withhold_a_zero_until_recovery():
    class Codes(torch.Tensor):
        pass

    class Unavailable:
        name = "unavailable"

        def matches(self, tensor_type):
            return tensor_type is Codes

        def to_plain_float(self, tensor):
            return None

    model, sink = nn.Linear(2, 1), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, foreach=False)

    def after_capture(*_):
        if model.weight.grad is None:
            model.weight.grad = torch.ones_like(model.weight)

    hook = optimizer.register_step_pre_hook(after_capture)
    try:
        with tq.init(model, sink=sink, layers=[], grads=True, weights=1, every=2,
                     tensor_readers=[Unavailable()], diagnostics={"numerical_health": {}}) as session:
            model.bias.grad = torch.zeros_like(model.bias)
            zero = torch.zeros_like(model.weight)
            for weight in (zero.as_subclass(Codes), None, None, zero):
                if weight is zero:
                    hook.remove()
                model.weight.grad = weight
                session.record_grad_norm(0., whole=True)
                optimizer.step()
    finally:
        hook.remove()
    assert [r["grad_norm"] for r in sink.records] == [None, 0., 0., 0.]
    assert [bool(r.get("grads_not_read")) for r in sink.records] == [True, True, False, False]
    assert [r["numerical_context"]["post_complete"] for r in sink.records] == [False, False, False, True]
    assert [(s["timing"], s["first"]) for s in tq.build_evidence(sink.records)["numerical_health"]["streaks"]] == [
        ("pre_clip", "3"), ("post_clip", "3")]
