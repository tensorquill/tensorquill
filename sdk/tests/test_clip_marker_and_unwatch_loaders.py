"""A clip reported through `Session.before_clip` and its marker, and data-wait timing turned off and on again by
`unwatch_loaders()` and `watch_loaders()`, in plain loops with no framework: the public calls the Accelerate
integration makes, which a loop that wraps its own clipping or its own loader can make too. The tests that compare
with `watch_accelerator` import Accelerate inside the test and skip without it.
"""

from __future__ import annotations

import copy
import inspect
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import _BaseDataLoaderIter

import tensorquill
from tensorquill import capture, datawait
from tensorquill.disabled import DisabledSession


def _steps(records: list[dict]) -> list[dict]:
    return [r for r in records if "step" in r]


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))


def _own_clip(params: list[torch.Tensor], max_norm: float) -> torch.Tensor:
    """A clipping function of the caller's own, which torch's wrapper does not see."""
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in params]))
    scale = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
    for p in params:
        p.grad.mul_(scale)
    return norm


def _backward(model: nn.Module) -> None:
    model(torch.randn(8, 4)).pow(2).mean().backward()


def _one_step(session, model, opt, clip) -> list[dict]:
    """One step of `model`, whose gradients `clip(params)` clips, then the session's records."""
    opt.zero_grad()
    _backward(model)
    clip(list(model.parameters()))
    opt.step()
    session.close()
    return _steps(session._sink.records)


def _open(model, **kwargs):
    return tensorquill.init(model, sink=tensorquill.MemorySink(), every=1, **kwargs)


# ---- the clip marker ---------------------------------------------------------------------------------------


def _layers_clipped_one_by_one(model, clip):
    """Clip each layer's parameters on its own: two clips in a step, so `clip_calls` is written."""
    for layer in (model[0], model[2]):
        clip(list(layer.parameters()), 0.05)


def _plain_run(steps: int) -> list[dict]:
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, capture="full")

    def clip(params, max_norm):
        marker = session.before_clip(params)
        marker.record(_own_clip(params, max_norm))

    for _ in range(steps):
        opt.zero_grad()
        _backward(model)
        _layers_clipped_one_by_one(model, clip)
        opt.step()
    session.close()
    return _steps(session._sink.records)


def _accelerate_run(steps: int) -> list[dict]:
    accelerate = pytest.importorskip("accelerate")
    from tensorquill.integrations.accelerator import watch_accelerator

    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    accelerator = accelerate.Accelerator(cpu=True)
    session = _open(model, capture="full")
    watch = watch_accelerator(session, loss_name=None, data_wait=False)
    for _ in range(steps):
        opt.zero_grad()
        _backward(model)
        _layers_clipped_one_by_one(model, accelerator.clip_grad_norm_)
        opt.step()
    watch.close()
    session.close()
    return _steps(session._sink.records)


def test_a_loop_clipping_through_its_own_function_records_what_watch_accelerator_records():
    plain, accelerated = _plain_run(3), _accelerate_run(3)
    assert len(plain) == len(accelerated) == 3
    volatile = {"attempt", "run_id", "ts"}
    for mine, theirs in zip(plain, accelerated):
        assert set(mine) - volatile == set(theirs) - volatile
        assert mine["clip_grad_norm"] == pytest.approx(theirs["clip_grad_norm"], rel=1e-6)
        assert mine["clip_calls"] == theirs["clip_calls"] == 2
        assert mine["grad_norm"] == pytest.approx(theirs["grad_norm"], rel=1e-5)


def test_a_function_that_clips_through_torch_is_recorded_once():
    model = _model()
    session = _open(model)
    norms = []

    def clip(params):
        marker = session.before_clip(params)
        norm = torch.nn.utils.clip_grad_norm_(params, 0.05)  # watched: recorded inside
        norms.append(norm.item())
        marker.record(norm)

    [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    assert record["clip_grad_norm"] == pytest.approx(norms[0], rel=1e-6)
    assert "clip_calls" not in record


def test_a_clip_recorded_inside_a_compiled_region_is_not_recorded_again():
    model = _model()
    session = _open(model)
    compiled = torch.compile(lambda params: torch.nn.utils.clip_grad_norm_(params, 0.05), backend="eager")
    norms = []

    def clip(params):
        marker = session.before_clip(params)
        norm = compiled(params)
        norms.append(norm.item())
        marker.record(norm)

    [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    assert record["clip_grad_norm"] == pytest.approx(norms[0], rel=1e-6)


def test_a_clip_call_written_since_the_marker_reads_as_already_recorded():
    model = _model()
    session = _open(model)

    def clip(params):
        marker = session.before_clip(params)
        session._clip_calls = capture._ClipCall()  # what a clip recorded inside a compiled region writes
        marker.record(_own_clip(params, 0.05))

    [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    assert record.get("clip_grad_norm") is None


def test_a_marker_made_after_a_compiled_clip_still_records():
    model = _model()
    session = _open(model)
    session._clip_calls = capture._ClipCall()  # what a clip recorded inside a compiled region left
    norms = []

    def clip(params):
        marker = session.before_clip(params)
        norm = _own_clip(params, 0.05)
        norms.append(norm.item())
        marker.record(norm)

    [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    assert record["clip_grad_norm"] == pytest.approx(norms[0], rel=1e-6)


def test_a_marker_sees_a_compiled_clip_then_a_plain_one_after_a_plain_clip_before_it():
    """One plain clip already this session, then a marker around a function that clips once inside a compiled region
    and once outside: the plain clip after the compiled one must not set the count back to what the marker read."""
    model = _model()
    session = _open(model)
    compiled = torch.compile(lambda params: torch.nn.utils.clip_grad_norm_(params, 0.05), backend="eager")
    norms = []

    def clip(params):
        norms.append(torch.nn.utils.clip_grad_norm_(params, 0.05).item())
        marker = session.before_clip(params)
        norms.append(compiled(params).item())
        norm = torch.nn.utils.clip_grad_norm_(params, 0.05)
        norms.append(norm.item())
        marker.record(norm)

    [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    assert record["clip_grad_norm"] == pytest.approx(sum(n * n for n in norms) ** 0.5, rel=1e-6)


@pytest.mark.parametrize("calls", ["twice", "none_then_norm", "none", "never"])
def test_record_records_once_and_none_or_never_records_nothing(calls):
    model = _model()
    session = _open(model)
    norms = []

    def clip(params):
        marker = session.before_clip(params)
        norm = _own_clip(params, 0.05)
        norms.append(norm.item())
        if calls == "twice":
            marker.record(norm)
            marker.record(norm)
        elif calls == "none_then_norm":
            marker.record(None)
            marker.record(norm)
        elif calls == "none":
            marker.record(None)

    [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    if calls == "twice":
        assert record["clip_grad_norm"] == pytest.approx(norms[0], rel=1e-6)
        assert "clip_calls" not in record
    else:
        assert record.get("clip_grad_norm") is None


def test_another_models_parameters_are_not_recorded():
    model, other = _model(), nn.Linear(4, 1)
    session = _open(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    other(torch.randn(8, 4)).pow(2).mean().backward()

    def clip(params):
        theirs = list(other.parameters())
        session.before_clip(theirs).record(_own_clip(theirs, 0.05))

    [record] = _one_step(session, model, opt, clip)
    assert record.get("clip_grad_norm") is None


def test_frozen_parameters_are_not_recorded_unless_trainable_since_init():
    model = _model()
    for p in model[0].parameters():
        p.requires_grad_(False)
    session = _open(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    frozen = list(model[0].parameters())
    opt.zero_grad()
    _backward(model)
    for p in frozen:
        p.grad = torch.ones_like(p)
    session.before_clip(frozen).record(torch.tensor(3.0))
    opt.step()
    for p in frozen:
        p.requires_grad_(True)  # unfrozen after init: counts, as torch's wrapper counts it
    opt.zero_grad()
    _backward(model)
    session.before_clip(frozen).record(torch.tensor(4.0))
    with pytest.warns(RuntimeWarning, match="frozen when the session started"):
        opt.step()
    session.close()
    first, second = _steps(session._sink.records)
    assert first.get("clip_grad_norm") is None
    assert second["clip_grad_norm"] == pytest.approx(4.0)


@pytest.mark.parametrize(("norm_type", "recorded"), [
    (2, True), (2.0, True), ("2", True), (1, False), (float("inf"), False), ("max", False), (object(), False),
])
def test_only_an_l2_norm_is_recorded(norm_type, recorded):
    model = _model()
    session = _open(model)

    def clip(params):
        session.before_clip(params, norm_type=norm_type).record(torch.tensor(5.0))

    [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    assert record.get("clip_grad_norm") == (pytest.approx(5.0) if recorded else None)


def test_clip_norm_false_records_nothing_through_the_marker_but_record_grad_norm_still_records():
    model = _model()
    session = _open(model, clip_norm=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for by_hand in (False, True):
        opt.zero_grad()
        _backward(model)
        params = list(model.parameters())
        session.before_clip(params).record(torch.tensor(6.0))
        if by_hand:
            session.record_grad_norm(torch.tensor(7.0))
        opt.step()
    session.close()
    first, second = _steps(session._sink.records)
    assert first.get("clip_grad_norm") is None
    assert second["clip_grad_norm"] == pytest.approx(7.0)


def test_one_tensor_is_read_as_that_one_parameter():
    model = _model()
    session = _open(model)

    def clip(params):
        session.before_clip(params[0]).record(torch.tensor(2.5))

    [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    assert record["clip_grad_norm"] == pytest.approx(2.5)


@pytest.mark.parametrize("make", [
    lambda model: model.parameters(),
    lambda model: (p for p in model.parameters()),
    lambda model: iter(list(model.parameters())),
])
def test_an_iterator_that_can_be_read_once_is_not_read_and_the_marker_records_nothing(make):
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model)
    opt.zero_grad()
    _backward(model)
    params = make(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        marker = session.before_clip(params); line = inspect.currentframe().f_lineno
        assert len(list(params)) == 4  # not used up
        marker.record(torch.tensor(1.0))
        session.before_clip(make(model)).record(torch.tensor(1.0))
    [said] = [w for w in caught if "before_clip()" in str(w.message)]
    assert "pass a list" in str(said.message) and "used up" in str(said.message)
    assert (said.filename, said.lineno) == (__file__, line)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.05)
    opt.step()
    session.close()
    [record] = _steps(session._sink.records)
    assert record["clip_grad_norm"] < 1.0 and "clip_calls" not in record


class _IterRaises:
    def __iter__(self):
        raise RuntimeError("planted")


@pytest.mark.parametrize("given", [None, 3.0, _IterRaises(), lambda model: model.parameters()])
def test_before_clip_never_raises_for_what_it_cannot_read_also_with_warnings_as_errors(given):
    """What cannot be read is said once a session, by its type, and only an iterator is called one that would be
    used up; with warnings made errors nothing raises and nothing is recorded."""
    model = _model()
    make = (lambda: given(model)) if callable(given) else (lambda: given)
    session = _open(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.before_clip(make()).record(torch.tensor(1.0))
        session.before_clip(make()).record(torch.tensor(1.0))
    [said] = [str(w.message) for w in caught if "before_clip()" in str(w.message)]
    assert type(make()).__name__ in said and ("used up" in said) == callable(given)
    assert session._clip_calls == 0
    session.close()
    session = _open(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session.before_clip(make()).record(torch.tensor(1.0))
    assert session._clip_calls == 0
    session.close()


def test_a_list_tuple_or_set_of_parameters_is_read_without_being_used_up():
    model = _model()
    session = _open(model)
    for params in (list(model.parameters()), tuple(model.parameters()), set(model.parameters())):
        session.before_clip(params)
        assert len(list(params)) == 4
    session.close()


def test_a_closed_session_gives_a_marker_that_records_nothing_and_checks_nothing():
    model = _model()
    session = _open(model)
    session.close()
    marker = session.before_clip(model.parameters())  # nothing is read: no TypeError either
    marker.record(torch.tensor(1.0))
    assert session._clip_calls == 0


def test_a_session_closed_between_before_clip_and_record_records_nothing():
    model = _model()
    session = _open(model)
    marker = session.before_clip(list(model.parameters()))
    session.close()
    marker.record(torch.tensor(1.0))
    assert session._clip_calls == 0


def _stop(session):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session._stop(RuntimeError("stopped by the test"), reason="flush_error")


def test_a_stopped_session_records_nothing_through_the_marker():
    model = _model()
    session = _open(model)
    before = session.before_clip(list(model.parameters()))
    _stop(session)
    after = session.before_clip(list(model.parameters()))
    before.record(torch.tensor(1.0))
    after.record(torch.tensor(1.0))
    session.before_clip(p for p in model.parameters()).record(torch.tensor(1.0))  # nothing is read: no TypeError
    assert session._clip_calls == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.close()


def test_a_clipping_function_that_raises_records_nothing(monkeypatch):
    """The integration owns the marker and calls the clip. The same wrapper must capture a later success."""
    accelerate = pytest.importorskip("accelerate")
    from tensorquill.integrations.accelerator import watch_accelerator

    def clip(self, parameters, max_norm):
        if max_norm < 0:
            raise RuntimeError("negative maximum")
        return _own_clip(parameters, max_norm)

    monkeypatch.setattr(accelerate.Accelerator, "clip_grad_norm_", clip)
    accelerator = accelerate.Accelerator(cpu=True)
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, every=1)
    watch_accelerator(session, loss_name=None, data_wait=False)
    try:
        _backward(model)
        with pytest.raises(RuntimeError, match="negative maximum"):
            accelerator.clip_grad_norm_(model.parameters(), -1.0)
        opt.step()
        opt.zero_grad()
        _backward(model)
        norm = accelerator.clip_grad_norm_(model.parameters(), 0.05)
        opt.step()
    finally:
        session.close()
    failed, succeeded = _steps(sink.records)
    assert failed.get("clip_grad_norm") is None and "clip_calls" not in failed
    assert succeeded["clip_grad_norm"] == pytest.approx(norm.item(), rel=1e-6)


@pytest.mark.parametrize(("norm", "said"), [
    (torch.empty((), device="meta"), "on meta"), (torch.tensor([1.0, 2.0]), None),
    (torch.tensor([[0.0, 3.0]]).to_sparse(), "sparse"),
])
def test_a_norm_record_grad_norm_does_not_read_is_not_recorded(norm, said):
    model = _model()
    session = _open(model)

    def clip(params):
        session.before_clip(params).record(norm)

    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    if said is None:
        [record] = _one_step(session, model, opt, clip)
    else:
        with pytest.warns(RuntimeWarning, match=said):
            [record] = _one_step(session, model, opt, clip)
    assert record.get("clip_grad_norm") is None


@pytest.fixture
def one_rank():
    import torch.distributed as dist

    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed and no process group yet")
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_a_norm_that_is_a_dtensor_with_a_partial_placement_is_not_recorded(one_rank):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Partial

    norm = DTensor.from_local(torch.tensor(3.0), init_device_mesh("cpu", (1,)), [Partial()])
    model = _model()
    session = _open(model)

    def clip(params):
        session.before_clip(params).record(norm)

    with pytest.warns(RuntimeWarning, match="Partial placement"):
        [record] = _one_step(session, model, torch.optim.SGD(model.parameters(), lr=0.01), clip)
    assert record.get("clip_grad_norm") is None


def test_two_sessions_on_their_own_models_one_clip_records_for_the_owner_only():
    first, second = _model(), nn.Linear(4, 1)
    one, two = _open(first), _open(second)
    opts = [torch.optim.SGD(m.parameters(), lr=0.01) for m in (first, second)]
    for opt in opts:
        opt.zero_grad()
    _backward(first)
    second(torch.randn(8, 4)).pow(2).mean().backward()
    params = list(first.parameters())
    markers = [s.before_clip(params) for s in (one, two)]
    norm = _own_clip(params, 0.05)
    for marker in markers:
        marker.record(norm)
    for opt in opts:
        opt.step()
    one.close()
    two.close()
    [kept], [other] = _steps(one._sink.records), _steps(two._sink.records)
    assert kept["clip_grad_norm"] == pytest.approx(norm.item(), rel=1e-6)
    assert other.get("clip_grad_norm") is None


@pytest.mark.parametrize("through", ["torch", "own"])
def test_two_sessions_on_one_model_each_record_the_norm_once(through):
    model = _model()
    one, two = _open(model), _open(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    opt.zero_grad()
    _backward(model)
    params = list(model.parameters())
    markers = [s.before_clip(params) for s in (one, two)]
    norm = torch.nn.utils.clip_grad_norm_(params, 0.05) if through == "torch" else _own_clip(params, 0.05)
    for marker in markers:
        marker.record(norm)
    opt.step()
    one.close()
    two.close()
    for session in (one, two):
        [record] = _steps(session._sink.records)
        assert record["clip_grad_norm"] == pytest.approx(norm.item(), rel=1e-6)
        assert "clip_calls" not in record


def test_two_sessions_watched_by_accelerate_one_clip_records_for_the_owner_only():
    accelerate = pytest.importorskip("accelerate")
    from tensorquill.integrations.accelerator import watch_accelerator

    first, second = _model(), nn.Linear(4, 1)
    one, two = _open(first), _open(second)
    watches = [watch_accelerator(s, loss_name=None, data_wait=False) for s in (one, two)]
    accelerator = accelerate.Accelerator(cpu=True)
    opts = [torch.optim.SGD(m.parameters(), lr=0.01) for m in (first, second)]
    _backward(first)
    second(torch.randn(8, 4)).pow(2).mean().backward()
    norm = accelerator.clip_grad_norm_(first.parameters(), 0.05)
    for opt in opts:
        opt.step()
    for watch in watches:
        watch.close()
    one.close()
    two.close()
    [kept], [other] = _steps(one._sink.records), _steps(two._sink.records)
    assert kept["clip_grad_norm"] == pytest.approx(norm.item(), rel=1e-6)
    assert other.get("clip_grad_norm") is None


# ---- no read of a tensor's value -------------------------------------------------------------------------


class _NoRead:
    """Makes any read of a tensor's value raise inside the block: a sync on a device."""

    NAMES = ("item", "tolist", "cpu", "numpy", "__float__", "__int__", "__bool__")

    def __enter__(self):
        self.saved = {name: getattr(torch.Tensor, name) for name in self.NAMES}

        def refuse(*args, **kwargs):
            raise AssertionError("a tensor was read")

        for name in self.NAMES:
            setattr(torch.Tensor, name, refuse)
        return self

    def __exit__(self, *exc):
        for name, value in self.saved.items():
            setattr(torch.Tensor, name, value)


def test_the_calls_read_no_tensor_value():
    model = _model()
    session = _open(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    opt.zero_grad()
    _backward(model)
    params = list(model.parameters())
    norm = torch.tensor(2.0)
    with _NoRead():
        marker = session.before_clip(params)
        marker.record(norm)
        assert session.watch_loaders() is True
        session.unwatch_loaders()
    opt.step()
    session.close()
    [record] = _steps(session._sink.records)
    assert record["clip_grad_norm"] == pytest.approx(2.0)


def test_a_disabled_session_gives_a_marker_that_does_nothing_false_and_none():
    session = tensorquill.init(_model(), enabled=False)
    assert isinstance(session, DisabledSession)
    marker = session.before_clip((p for p in []))
    assert marker.record(torch.tensor(1.0)) is None
    assert session.watch_loaders() is False
    assert session.unwatch_loaders() is None


# ---- data wait off for a stretch ---------------------------------------------------------------------------


class Clock:
    """`time.perf_counter`, moved only by the test."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(time, "perf_counter", fake)
    return fake


class _Costly(Dataset):
    """Each item moves the clock by `cost`: the fetch."""

    def __init__(self, clock: Clock, cost: float, n: int = 64) -> None:
        self.clock, self.cost, self.n = clock, cost, n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        self.clock.now += self.cost
        return torch.ones(4)


def _train(session, model, opt, clock, batches) -> None:
    for _ in range(2):
        next(batches)
        clock.now += 1.0  # forward, backward and the optimizer
        opt.zero_grad()
        _backward(model)
        opt.step()


def _evaluate(model, clock, loader) -> None:
    """An evaluation in training mode with gradients on, so only the session's own state can leave it out."""
    for batch in loader:
        clock.now += 50.0
        model(batch)


def _run_with_a_stretch(clock, around) -> list[dict]:
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    assert session.watch_loaders() is True
    batches = iter(DataLoader(_Costly(clock, 0.25), batch_size=1))
    _train(session, model, opt, clock, batches)
    with around(session):
        _evaluate(model, clock, DataLoader(_Costly(clock, 100.0, n=2), batch_size=1))
    _train(session, model, opt, clock, batches)
    session.close()
    return _steps(session._sink.records)


def test_an_evaluation_under_phase_eval_is_not_counted(clock):
    steps = _run_with_a_stretch(clock, lambda session: session.phase("eval"))
    assert [r["data_wait"] for r in steps] == [0.25] * 4
    assert [r.get("step_time") for r in steps] == [None, 1.25, 1.25, 1.25]


class _Unwatched:
    def __init__(self, session) -> None:
        self.session = session

    def __enter__(self) -> None:
        self.session.unwatch_loaders()

    def __exit__(self, *exc) -> None:
        assert self.session.watch_loaders() is True


def test_unwatch_loaders_then_watch_loaders_leave_the_stretch_out(clock):
    steps = _run_with_a_stretch(clock, _Unwatched)
    assert [r["data_wait"] for r in steps] == [0.25] * 4
    assert [r.get("step_time") for r in steps] == [None, 1.25, None, 1.25]


def test_a_stretch_between_unwatch_and_watch_is_in_step_time_when_time_data_timed_before(clock):
    """Timing begun by `time_data` before `watch_loaders()` stays on through `unwatch_loaders()`, so the stretch is
    in the next step's `step_time`, while its fetches are not in `data_wait`: the timer is off for them."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    session.time_data(())
    assert session.watch_loaders() is True
    batches = iter(DataLoader(_Costly(clock, 0.25), batch_size=1))
    _train(session, model, opt, clock, batches)
    with _Unwatched(session):
        _evaluate(model, clock, DataLoader(_Costly(clock, 100.0, n=2), batch_size=1))
    _train(session, model, opt, clock, batches)
    session.close()
    steps = _steps(session._sink.records)
    assert [r["data_wait"] for r in steps] == [0.25] * 4
    assert [r.get("step_time") for r in steps] == [None, 1.25, 301.25, 1.25]


def test_a_clip_reported_from_another_thread_goes_on_the_step_under_way():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model)
    opt.zero_grad()
    _backward(model)
    params = list(model.parameters())
    raised = []

    def clip():
        try:
            session.before_clip(params).record(_own_clip(params, 0.05))
        except BaseException as error:  # noqa: BLE001
            raised.append(error)

    thread = threading.Thread(target=clip)
    thread.start()
    thread.join(10)
    opt.step()
    session.close()
    [record] = _steps(session._sink.records)
    assert not raised and record["clip_grad_norm"] > 0


def test_steps_while_unwatched_carry_no_data_wait_and_the_timer_is_taken_out(clock):
    original = _BaseDataLoaderIter.__dict__["__next__"]
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    session.watch_loaders()
    batches = iter(DataLoader(_Costly(clock, 0.25), batch_size=1))
    next(batches)  # counted, then dropped with the step under way
    session.unwatch_loaders()
    assert session not in datawait._watching
    assert _BaseDataLoaderIter.__dict__["__next__"] is original
    _train(session, model, opt, clock, batches)
    session.close()
    assert all("data_wait" not in r and "step_time" not in r for r in _steps(session._sink.records))


def test_watch_loaders_answers_whether_this_call_started_the_timing():
    session = _open(_model())
    assert session.watch_loaders() is True
    assert session.watch_loaders() is False
    session.unwatch_loaders()
    assert session.watch_loaders() is True
    session.close()
    assert session.watch_loaders() is False
    started_by_init = _open(_model(), data_wait=True)
    assert started_by_init.watch_loaders() is False
    started_by_init.close()


def test_a_stopped_session_answers_false_and_is_out_of_the_timer():
    original = _BaseDataLoaderIter.__dict__["__next__"]
    session = _open(_model())
    session.watch_loaders()
    _stop(session)
    assert session.watch_loaders() is False
    datawait.watch(session)  # still in the timer, as if the stop had not taken it out
    session.unwatch_loaders()
    assert session not in datawait._watching
    assert _BaseDataLoaderIter.__dict__["__next__"] is original
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.close()


def test_unwatch_loaders_on_a_closed_session_returns_at_once():
    session = _open(_model())
    session.watch_loaders()
    session.close()
    assert session not in datawait._watching
    session.unwatch_loaders()
    assert session._data_timing  # closing left the flag as it was; nothing touched it


def test_unwatch_loaders_never_watched_or_twice_leaves_time_data_timing(clock):
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    batches = iter(session.time_data(_Costly(clock, 0.5, n=8)))
    session.unwatch_loaders()  # never watched
    _train(session, model, opt, clock, batches)
    session.watch_loaders()
    session.unwatch_loaders()
    session.unwatch_loaders()  # a second time
    _train(session, model, opt, clock, batches)
    session.close()
    assert [r["data_wait"] for r in _steps(session._sink.records)] == [0.5] * 4


def test_watch_loaders_then_time_data_then_unwatch_loaders_stops_data_wait(clock):
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    session.watch_loaders()
    batches = iter(session.time_data(_Costly(clock, 0.5, n=8)))
    _train(session, model, opt, clock, batches)
    session.unwatch_loaders()
    _train(session, model, opt, clock, batches)
    session.close()
    assert ["data_wait" in r for r in _steps(session._sink.records)] == [True, True, False, False]


@pytest.mark.parametrize("action, expected", [("keep", 4.25), ("stop", 0.25), ("restart", 0.25)])
def test_unwatching_from_another_thread_during_a_timed_fetch_preserves_only_completed_waits(clock, action, expected):
    """Fetch on the session's own thread so it really enters the timer. The first fetch finished before
    unwatching, and the second finishes after it, even if watching has already started again."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, grads=False, weights=False)
    session.time_data(())
    assert session.watch_loaders()
    next(iter(DataLoader(_Costly(clock, 0.25), batch_size=1)))

    class DuringFetch(_Costly):
        def __getitem__(self, i):
            if action != "keep":
                worker.submit(session.unwatch_loaders).result(timeout=10)
            if action == "restart":
                assert session.watch_loaders()
            return super().__getitem__(i)

    with ThreadPoolExecutor(max_workers=1) as worker:
        next(iter(DataLoader(DuringFetch(clock, 4.0), batch_size=1)))
    _backward(model)
    opt.step()
    session.close()
    [record] = _steps(sink.records)
    assert record["data_wait"] == expected


@pytest.mark.parametrize("independent, expected", [(False, 0.0), (True, 4.0)])
def test_a_wrapped_loader_counts_only_fetches_whose_time_data_timer_stayed_on(clock, independent, expected):
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, sink=sink, grads=False, weights=False)

    class Restart(_Costly):
        def __getitem__(self, i):
            if i == 0:
                session.unwatch_loaders()
                assert session.watch_loaders()
            return super().__getitem__(i)

    if not independent:
        session.watch_loaders()
    batches = iter(session.time_data(DataLoader(Restart(clock, 4.0), batch_size=1)))
    if independent:
        session.watch_loaders()
    _train(session, model, opt, clock, batches)
    session.close()
    assert [r["data_wait"] for r in _steps(sink.records)] == [expected, 4.0]


@pytest.mark.parametrize("stop", ["unwatch", "close"])
def test_a_cached_loader_next_still_fetches_after_the_timer_is_removed(stop):
    session = _open(_model(), data_wait=True)
    batches = iter(DataLoader([11, 12, 13], batch_size=1))
    fetch = batches.__next__
    assert fetch().item() == 11
    if stop == "unwatch":
        session.unwatch_loaders()
    else:
        session.close()
    assert fetch().item() == 12
    assert next(batches).item() == 13
    session.close()


def _fetched(*fetches):
    """An iterator whose items are what each of `fetches` returns when called, for `_train`."""
    for fetch in fetches:
        yield fetch()


@pytest.mark.parametrize("gap", ["unwatch", "close"])
def test_a_loader_next_bound_before_the_timer_went_out_and_in_again_counts_once(clock, gap):
    """A caller that kept an iterator's bound `__next__` across `unwatch_loaders()` and `watch_loaders()`, or across
    `close()` and a new session's watch, fetches through the timer it was bound to, which is no longer the one
    installed: the session now watching on that thread counts the fetch once, as it counts one through the iterator."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    assert session.watch_loaders()
    batches = iter(DataLoader(_Costly(clock, 2.0), batch_size=1))
    fetch = batches.__next__
    if gap == "unwatch":
        session.unwatch_loaders()
        assert session.watch_loaders()
    else:
        session.close()
        session = _open(model, grads=False, weights=False)
        assert session.watch_loaders()
    assert fetch.__func__ is not _BaseDataLoaderIter.__dict__["__next__"]
    _train(session, model, opt, clock, _fetched(fetch, batches.__next__))
    session.close()
    assert [r["data_wait"] for r in _steps(session._sink.records)] == [2.0, 2.0]


def test_a_loader_next_bound_before_the_timer_went_out_counts_nothing_on_another_thread(clock):
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    assert session.watch_loaders()
    batches = iter(DataLoader(_Costly(clock, 2.0), batch_size=1))
    fetch = batches.__next__
    session.unwatch_loaders()
    assert session.watch_loaders()
    with ThreadPoolExecutor(max_workers=1) as worker:
        _train(session, model, opt, clock, _fetched(lambda: worker.submit(fetch).result(timeout=10), fetch))
    session.close()
    assert [r["data_wait"] for r in _steps(session._sink.records)] == [0.0, 2.0]


class _Failing(_Costly):
    """Its first item takes `cost` and raises; the others are `_Costly`'s."""

    def __getitem__(self, i: int) -> torch.Tensor:
        if i == 0:
            self.clock.now += self.cost
            raise RuntimeError("unreadable sample")
        return super().__getitem__(i)


@pytest.mark.parametrize("bound", ["before the timer went out", "to the timer installed"])
def test_a_fetch_that_raises_puts_the_mark_down_and_its_time_counts_as_before(clock, bound):
    """A fetch that raises, through a bound `__next__` of either timer: the session's fetching mark is down after it,
    its time is in the wait as the timer counted a fetch that raised before, and the next fetch counts; an exhausted
    loader's `StopIteration` leaves the mark down too."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    assert session.watch_loaders()
    batches = iter(DataLoader(_Failing(clock, 2.0, n=2), batch_size=1))
    if bound == "before the timer went out":
        fetch = batches.__next__
        session.unwatch_loaders()
        assert session.watch_loaders()
    else:
        fetch = batches.__next__
    with pytest.raises(RuntimeError, match="unreadable sample"):
        fetch()
    assert session._fetching is False
    _train(session, model, opt, clock, _fetched(fetch, lambda: next(iter(DataLoader(_Costly(clock, 2.0, n=1))))))
    with pytest.raises(StopIteration):
        fetch()
    assert session._fetching is False
    session.close()
    assert [r["data_wait"] for r in _steps(session._sink.records)] == [4.0, 2.0]


@pytest.mark.parametrize("chain", ["over the timer", "under a new timer"])
def test_a_fetch_through_a_chain_another_library_wrapped_counts_once(clock, chain):
    """A library's wrapper over the timer, which `unwatch_loaders()` cannot take out, so the timer stays installed
    under it and counts again once watched; or a wrapper a library put in after the timer went out, over the timer it
    had kept, under which the next `watch_loaders()` installs a new timer. Either way a fetch counts once."""
    original = _BaseDataLoaderIter.__dict__["__next__"]
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    assert session.watch_loaders()
    kept = _BaseDataLoaderIter.__dict__["__next__"]
    seen = []

    def theirs(self):
        seen.append(1)
        return kept(self)

    try:
        if chain == "over the timer":
            _BaseDataLoaderIter.__next__ = theirs
            session.unwatch_loaders()
        else:
            session.unwatch_loaders()
            assert _BaseDataLoaderIter.__dict__["__next__"] is original
            _BaseDataLoaderIter.__next__ = theirs
        assert session.watch_loaders()
        _train(session, model, opt, clock, iter(DataLoader(_Costly(clock, 2.0), batch_size=1)))
        session.close()
    finally:
        _BaseDataLoaderIter.__next__ = original
    assert len(seen) == 2
    assert [r["data_wait"] for r in _steps(session._sink.records)] == [2.0, 2.0]


@pytest.mark.parametrize("stop", ["unwatch_loaders", "close"])
def test_one_of_two_sessions_stopping_during_a_fetch_leaves_the_others_wait_counted_once(clock, stop):
    """Two sessions on one thread watch; from another thread one stops watching (or closes) while the fetch is under
    way. The other counts the fetch once; the one that stopped counts nothing of it."""
    original = _BaseDataLoaderIter.__dict__["__next__"]
    models = [_model(), _model()]
    opts = [torch.optim.SGD(m.parameters(), lr=0.01) for m in models]
    stopping, staying = [_open(m, grads=False, weights=False, run_id=name) for m, name in zip(models, "ab")]
    assert stopping.watch_loaders() and staying.watch_loaders()

    class DuringFetch(_Costly):
        def __getitem__(self, i):
            worker.submit(getattr(stopping, stop)).result(timeout=10)
            return super().__getitem__(i)

    with ThreadPoolExecutor(max_workers=1) as worker:
        batch = next(iter(DataLoader(DuringFetch(clock, 4.0), batch_size=1)))
    assert batch.shape == (1, 4) and not stopping._fetching and not staying._fetching
    for model, opt in zip(models, opts):
        _backward(model)
        opt.step()
    stopping.close()
    staying.close()
    assert _BaseDataLoaderIter.__dict__["__next__"] is original
    assert [r["data_wait"] for r in _steps(staying._sink.records)] == [4.0]
    assert ["data_wait" in r for r in _steps(stopping._sink.records)] == ([False] if stop == "unwatch_loaders" else [])


class _CountedClock(Clock):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.now


@pytest.mark.parametrize("fetch", ["a loader's on another thread", "time_data's once its timing stopped",
                                   "time_data's once the session closed"])
def test_a_fetch_no_timer_counts_reads_no_clock(monkeypatch, fetch):
    """A fetch no session counts is passed through untimed: the clock is not read for it."""
    counted = _CountedClock()
    monkeypatch.setattr(time, "perf_counter", counted)
    session = _open(_model(), grads=False, weights=False)
    assert session.watch_loaders()
    if fetch == "a loader's on another thread":
        loader = DataLoader(_Costly(counted, 2.0), batch_size=1)
        with ThreadPoolExecutor(max_workers=1) as worker:
            before = counted.calls
            assert worker.submit(lambda: next(iter(loader))).result(timeout=10).shape == (1, 4)
    else:
        batches = iter(session.time_data([1, 2]))
        session.unwatch_loaders() if fetch == "time_data's once its timing stopped" else session.close()
        before = counted.calls
        assert next(batches) == 1
    assert counted.calls == before
    session.close()


def test_a_fetch_under_no_grad_with_the_model_training_still_counts(clock):
    """Only the model in eval mode with gradients off reads as an evaluation that is not marked: a loop that fetches
    its batch inside `torch.no_grad()` with the model training is waiting on its data."""
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    assert session.watch_loaders()
    batches = iter(DataLoader(_Costly(clock, 2.0), batch_size=1))

    def without_grad():
        with torch.no_grad():
            return next(batches)

    _train(session, model, opt, clock, _fetched(without_grad, without_grad))
    session.close()
    assert [r["data_wait"] for r in _steps(session._sink.records)] == [2.0, 2.0]


def test_a_time_data_iterator_is_its_own_iterator_and_the_wrapper_copies():
    session = _open(_model(), grads=False, weights=False)
    batches = iter(session.time_data([1, 2, 3]))
    assert iter(batches) is batches and list(batches) == [1, 2, 3]
    copied = copy.copy(session.time_data([4, 5]))
    assert len(copied) == 2 and list(copied) == [4, 5]
    session.close()


def test_another_wrapper_over_the_timer_keeps_working_after_unwatch_loaders(clock):
    """A library that wraps `__next__` over the timer keeps its wrapper; the timer stays under it, passing through."""
    original = _BaseDataLoaderIter.__dict__["__next__"]
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    session.watch_loaders()
    below = _BaseDataLoaderIter.__dict__["__next__"]
    seen = []

    def theirs(self):
        seen.append(1)
        return below(self)

    _BaseDataLoaderIter.__next__ = theirs
    try:
        session.unwatch_loaders()
        assert _BaseDataLoaderIter.__dict__["__next__"] is theirs
        _train(session, model, opt, clock, iter(DataLoader(_Costly(clock, 0.25), batch_size=1)))
        assert len(seen) == 2
        session.close()
        assert all("data_wait" not in r for r in _steps(session._sink.records))
    finally:
        _BaseDataLoaderIter.__next__ = original


def _accelerate_watch():
    pytest.importorskip("accelerate")
    from tensorquill.integrations.accelerator import watch_accelerator

    return watch_accelerator


def test_two_watches_on_one_session_the_first_one_closed_stops_the_timing(clock):
    watch_accelerator = _accelerate_watch()
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    session = _open(model, grads=False, weights=False)
    first = watch_accelerator(session, loss_name=None)
    second = watch_accelerator(session, loss_name=None)
    batches = iter(DataLoader(_Costly(clock, 0.25), batch_size=1))
    _train(session, model, opt, clock, batches)
    first.close()
    _train(session, model, opt, clock, batches)
    second.close()
    session.close()
    assert ["data_wait" in r for r in _steps(session._sink.records)] == [True, True, False, False]


@pytest.mark.parametrize("order", ["session_first", "watch_first"])
def test_closing_the_session_and_the_watch_in_either_order_takes_the_timer_off_once(order):
    watch_accelerator = _accelerate_watch()
    original = _BaseDataLoaderIter.__dict__["__next__"]
    session = _open(_model())
    watch = watch_accelerator(session, loss_name=None)
    assert session in datawait._watching
    for close in ((session.close, watch.close) if order == "session_first" else (watch.close, session.close)):
        close()
    watch.close()
    session.close()
    assert session not in datawait._watching
    assert _BaseDataLoaderIter.__dict__["__next__"] is original


def test_streamed_clip_parameters_belong_to_one_session_and_step():
    model = nn.Linear(1, 1)
    sink = tensorquill.MemorySink()
    other = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, auto_step=False) as session, tensorquill.init(
            model, sink=other, auto_step=False) as second:
        params = session.clip_parameters()
        params.add(model.weight)
        second.before_clip(params).record(7)
        second.step()
        session.before_clip(params).record(3)
        session.step()
        params.add(model.bias)
        session.before_clip(params).record(4)
        session.step()
    assert [row.get("clip_grad_norm") for row in sink.records] == [3., None]
    assert "clip_grad_norm" not in other.records[0]
    params.add(model.weight)
    session.clip_parameters().add(model.bias)
    with tensorquill.init(model, enabled=False) as disabled:
        params = disabled.clip_parameters()
        params.add(model.weight)
        disabled.before_clip(params).record(3)


def test_streamed_frozen_inputs_do_not_rescan_the_model_before_the_first_match():
    class Counted(nn.Parameter):
        visits = 0

        @property
        def requires_grad(self):
            type(self).visits += 1
            return super().requires_grad

    width = 64
    frozen = [Counted(torch.ones(1), requires_grad=False) for _ in range(width)]
    model = nn.ParameterList([*frozen, nn.Parameter(torch.ones(1))])
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, sink=sink, auto_step=False, layers=(), weights=False, grads=False) as session:
        Counted.visits = 0
        params = session.clip_parameters()
        for parameter in model.parameters():
            params.add(parameter)
        session.before_clip(params).record(3.)
        assert Counted.visits <= 2 * width
        session.step()
        frozen[-1].requires_grad_(True)
        params = session.clip_parameters()
        for parameter in frozen:
            params.add(parameter)
        session.before_clip(params).record(4.)
        session.step()
    assert [r["clip_grad_norm"] for r in sink.records] == [3., 4.]
