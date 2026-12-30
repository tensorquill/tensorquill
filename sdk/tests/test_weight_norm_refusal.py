"""Isolate failed weight reductions without changing training or dropping good measurements."""

import math
import warnings
from collections import OrderedDict

import pytest
import torch
from torch import nn

import tensorquill as tq
from tensorquill import evidence as ev

from test_pinned_flush import FakeCopies, use_fake  # noqa: F401
from test_rank_judge import _hold_the_prefix_rule
from test_update_readers_contract import _reference_71589701
from test_whole_norms import held, two_ranks, whole


REASON = "weight norm reduction raised NotImplementedError"


def _model():
    torch.manual_seed(42)
    return nn.Sequential(OrderedDict(up=nn.Linear(2, 3, bias=False), down=nn.Linear(3, 1, bias=False)))


def _fault(monkeypatch):
    """Fail both batched and individual norms for precisely the selected CPU storage."""
    blocked = set()
    foreach, single = torch._foreach_norm, torch.linalg.vector_norm

    def batch(items, *args, **kwargs):
        if any(t.data_ptr() in blocked for t in items):
            raise RuntimeError("cannot reduce the batch")
        return foreach(items, *args, **kwargs)

    def one(tensor, *args, **kwargs):
        if tensor.data_ptr() in blocked:
            raise NotImplementedError(tensor)
        return single(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_norm", batch)
    monkeypatch.setattr(torch.linalg, "vector_norm", one)
    return blocked


def test_failed_weight_norm_keeps_its_neighbors(monkeypatch):
    blocked = _fault(monkeypatch)

    def train(fault):
        model = _model()
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        sink = tq.MemorySink()
        with tq.init(model, layers=["up", "down"], weights=1, grads=True, updates=True,
                     every=4, sink=sink) as session:
            for step in range(6):
                opt.zero_grad()
                loss = model(torch.ones(4, 2)).square().mean()
                loss.backward()
                session.record_training_loss(loss)
                if fault and step == 3:
                    blocked.add(model.up.weight.data_ptr())
                opt.step()
                blocked.clear()
        return sink.records, model.state_dict()

    clean, expected = train(False)
    records, actual = train(True)
    assert [r["step"] for r in records] == list(range(6))
    for name in expected:
        assert torch.equal(expected[name], actual[name])
    for i, (row, control) in enumerate(zip(records, clean)):
        for key in ("grad_norms", "layers", "update_rms", "training_loss"):
            assert row[key] == control[key] and row[key]
        if i == 3:
            assert row["weight_norms"] == {"down.weight": control["weight_norms"]["down.weight"]}
            assert row["weights_not_read"] == {"up.weight": REASON}
        else:
            assert row["weight_norms"] == control["weight_norms"]
            assert "weights_not_read" not in row


def test_failed_and_recovered_slots_need_no_index_or_unchanged_comparison(monkeypatch):
    blocked = _fault(monkeypatch)
    model, sink = _model(), tq.MemorySink()
    indices = []
    with tq.init(model, auto_step=False, layers=(), weights=1, sink=sink) as session:
        index = session._index
        monkeypatch.setattr(session, "_index", lambda key: indices.append(key) or index(key))
        for failed in ((), (model.up.weight,), (), (), tuple(model.parameters()), ()):
            blocked.update(p.data_ptr() for p in failed)
            session.step()
            blocked.clear()
    assert not indices
    first, failed, recovery, steady, blind, resumed = sink.records
    assert failed["weights_unchanged"] == recovery["weights_unchanged"] == ["down.weight"]
    assert set(steady["weights_unchanged"]) == set(first["weight_norms"])
    assert blind["weight_norms"] == {}
    assert blind["weights_not_read"] == dict.fromkeys(first["weight_norms"], REASON)
    assert "weights_unchanged" not in blind and "weights_unchanged" not in resumed
    assert resumed["weight_norms"] == first["weight_norms"]
    _assert_refused(tq.build_evidence([blind]), 4, ["down.weight", "up.weight"])


def test_a_cold_mixed_dtype_group_recovers_without_a_new_index(monkeypatch):
    """Each dtype is a group written through a device index of its own. A group refused at the first check must not
    make that index when it recovers: on CUDA it is a blocking copy."""
    blocked = _fault(monkeypatch)
    create, made = torch.tensor, []

    def tensor(data, *args, **kwargs):
        if kwargs.get("dtype") is torch.int64:
            made.append(data)
        return create(data, *args, **kwargs)

    monkeypatch.setattr(torch, "tensor", tensor)

    def observe(fault):
        model, sink, indices = _model(), tq.MemorySink(), []
        model.down.double()
        with tq.init(model, auto_step=False, layers=(), weights=1, sink=sink) as session:
            for step in range(5):
                if fault and step == 0:
                    blocked.add(model.up.weight.data_ptr())
                if step == 3:
                    with torch.no_grad():
                        model.up.weight.mul_(2)
                made.clear()
                session.step()
                blocked.clear()
                indices.append(list(made))
            made.clear()
            session._index((0, 1))
            assert made == [(0, 1)]  # an index made now is seen
        return sink.records, model.state_dict(), indices

    clean, clean_state, clean_indices = observe(False)
    records, state, indices = observe(True)
    both, down = ["up.weight", "down.weight"], ["down.weight"]
    assert [r.get("weights_unchanged") for r in clean] == [None, both, both, down, both]
    assert [r.get("weights_unchanged") for r in records] == [None, down, both, down, both]
    assert [r.get("weights_not_read") for r in records] == [{"up.weight": REASON}, None, None, None, None]
    assert records[0]["weight_norms"] == {"down.weight": clean[0]["weight_norms"]["down.weight"]}
    assert [r["weight_norms"] for r in records[1:]] == [r["weight_norms"] for r in clean[1:]]
    assert all(r["weight_dtypes"] == {"float32": 1, "float64": 1} for r in (*clean, *records))
    start = _model()
    expected = {"up.weight": start.up.weight.detach() * 2, "down.weight": start.down.weight.detach().double()}
    for found in (clean_state, state):  # the weights hold the one change made above and no other
        assert all(torch.equal(found[name], value) for name, value in expected.items())
    norms = {name: value.double().norm().item() for name, value in expected.items()}
    assert records[-1]["weight_norms"] == pytest.approx(norms, rel=1e-6)
    assert indices[1:] == clean_indices[1:] == [[]] * 4


def test_retried_weight_norm_keeps_inexact_precision(monkeypatch):
    model, sink = _model(), tq.MemorySink()
    _fault(monkeypatch).add(model.up.weight.data_ptr())
    with tq.init(model, auto_step=False, layers=(), weights=1, sink=sink) as session:
        session._exact_weights = False
        session.step()
        assert 1 in session._weights_not_exact  # the successful float32 retry
    assert list(sink.records[0]["weight_norms"]) == ["down.weight"]


def test_a_weight_retry_never_reads_an_unfinished_device_copy_on_cpu(monkeypatch):
    from tensorquill import capture
    from test_nf4_lora import PackedNF4

    transfers, sizes = [], []

    class DeviceNorm(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda")

        def to(self, *args, **kwargs):
            transfers.append(args)
            return self.as_subclass(torch.Tensor).to(*args, **kwargs)

    def retry(items, dtype):
        if any(isinstance(t, PackedNF4) for t in items):
            raise NotImplementedError
        sizes.append(len(items))
        return [t.norm().as_subclass(DeviceNorm) for t in items]

    monkeypatch.setattr(capture, "_foreach_norm", retry)
    model, sink = _model(), tq.MemorySink()
    model.packed = nn.Parameter(PackedNF4.pack(torch.ones(8, 8)))
    with tq.init(model, auto_step=False, layers=(), weights=1, sink=sink) as session:
        session.step()
        session.step()
    assert sizes == [1, 1, 2] and not transfers
    assert len(sink.records) == 2
    for row in sink.records:
        assert row["weight_norms"] == {}
        assert row["weights_not_read"] == {
            "up.weight": "weight norm reduction would require a host wait",
            "down.weight": "weight norm reduction would require a host wait",
            "packed": REASON,
        }


def test_a_cached_refusal_does_not_turn_an_upload_into_a_blocking_copy(monkeypatch):
    from test_nf4_lora import PackedNF4

    class DeviceBuffer(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda")

        def copy_(self, source, non_blocking=False):
            if source.device.type == "cpu":
                uploads.append((source.shape, non_blocking))
            return super().copy_(source, non_blocking=non_blocking)

    uploads, indices = [], []
    zeros, to = torch.zeros, torch.Tensor.to

    def allocate(*args, **kwargs):
        result = zeros(*args, **kwargs)
        if args == (3,) and result.dtype == torch.float64:
            return result.as_subclass(DeviceBuffer)
        return result

    def transfer(t, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            uploads.append((t.shape, kwargs.get("non_blocking", False)))
            return t.as_subclass(DeviceBuffer)
        return to(t, *args, **kwargs)

    model, sink = _model(), tq.MemorySink()
    model.packed = nn.Parameter(PackedNF4.pack(torch.ones(8, 8)))
    with tq.init(model, auto_step=False, layers=(), weights=1, sink=sink) as session:
        index = session._index
        monkeypatch.setattr(session, "_index", lambda key: indices.append(key) or index(key))
        monkeypatch.setattr(torch, "zeros", allocate)
        monkeypatch.setattr(torch.Tensor, "to", transfer)
        session.step()
        assert uploads == [((), True), ((), True)] and not indices
        uploads.clear()
        session.step()
    assert uploads == [((2,), True)] and not indices
    first, second = sink.records
    assert first["weights_not_read"] == second["weights_not_read"] == {"packed": REASON}
    assert first["weight_norms"] == second["weight_norms"]
    assert set(second["weights_unchanged"]) == {"up.weight", "down.weight"}


def test_an_actual_nan_is_not_a_refusal(monkeypatch):
    model, sink = _model(), tq.MemorySink()
    _fault(monkeypatch).add(model.up.weight.data_ptr())
    with torch.no_grad():
        model.down.weight.fill_(math.nan)
    with tq.init(model, auto_step=False, layers=(), weights=1, sink=sink) as session:
        session.step()
    row, = sink.records
    assert math.isnan(row["weight_norms"]["down.weight"])
    assert row["weights_not_read"] == {"up.weight": REASON}
    old = {**row, "weight_norms": {"down.weight": "nan"}}
    del old["weights_not_read"]
    assert not any(item["check"] == "weight_norms" for item in tq.build_evidence([old]).get("not_checked", []))


@pytest.mark.parametrize("fault", ["gradient", "activation"])
def test_independent_observation_failures_preserve_weights(monkeypatch, fault):
    model, sink = _model(), tq.MemorySink()
    opt = torch.optim.Adam(model.parameters())
    blocked = _fault(monkeypatch)
    mean = torch.std_mean

    def stats(x, *args, **kwargs):
        if fault == "activation" and x.shape == (4, 3):
            raise NotImplementedError("refused statistic")
        return mean(x, *args, **kwargs)

    monkeypatch.setattr(torch, "std_mean", stats)
    with tq.init(model, layers=["up", "down"], weights=1, updates=True, sink=sink):
        model(torch.ones(4, 2)).sum().backward()
        if fault == "gradient":
            blocked.add(model.up.weight.grad.data_ptr())
        opt.step()
    row, = sink.records
    assert set(row["weight_norms"]) == set(row["update_rms"]) == {"up.weight", "down.weight"}
    assert "weights_not_read" not in row
    if fault == "gradient":
        assert list(row["grads_not_read"]) == ["up.weight"] and list(row["grad_norms"]) == ["down.weight"]
        assert set(row["layers"]) == {"up", "down"}
    else:
        assert list(row["layers_not_read"]) == ["up"] and list(row["layers"]) == ["down"]
        assert set(row["grad_norms"]) == {"up.weight", "down.weight"}


def test_an_interrupted_follower_restores_the_leads_refusal(monkeypatch):
    from test_session_reads import _Cut

    blocked = _fault(monkeypatch)
    model, sink = _model(), tq.MemorySink()
    lead = torch.optim.SGD(model.up.parameters(), lr=0.1)
    follower = torch.optim.SGD(model.down.parameters(), lr=0.1)

    def interrupt(optimizer):
        raise _Cut()

    with tq.init(model, weights=1, layers=(), sink=sink) as session:
        model(torch.ones(4, 2)).sum().backward()
        blocked.add(model.up.weight.data_ptr())
        lead.step()
        blocked.clear()
        blocked.add(model.down.weight.data_ptr())
        monkeypatch.setattr(session, "_observe_again", interrupt)
        with pytest.raises(_Cut):
            follower.step()
    row, = sink.records
    assert row["weights_not_read"] == {"up.weight": REASON}
    assert list(row["weight_norms"]) == ["down.weight"]


@pytest.mark.parametrize("auto_step", [True, False], ids=["automatic", "manual"])
@pytest.mark.parametrize("cut_at", [0, 1])
def test_an_interrupted_lead_step_restores_the_weight_baseline(monkeypatch, cut_at, auto_step):
    """A step end cut short after its weight check writes no record. The next check compares with the last one
    recorded, so neither a norm the lost check read nor one it refused may stay as the baseline."""
    from test_session_reads import _Cut

    blocked = _fault(monkeypatch)

    def observe(cut_at):
        model, sink, refused = _model(), tq.MemorySink(), []
        opt = torch.optim.SGD(model.parameters(), lr=1e-15)  # every update rounds away
        for p in model.parameters():
            p.grad = torch.ones_like(p)

        def interrupt(not_read):
            refused.append(tuple(not_read))
            raise _Cut()

        with tq.init(model, auto_step=auto_step, layers=(), weights=1, grads=1, sink=sink) as session:
            def train():
                opt.step()
                if not auto_step:
                    session.step()

            for step in range(4):
                if step == 1:
                    with torch.no_grad():
                        model.down.weight.mul_(2)
                if step == cut_at:
                    blocked.add(model.up.weight.data_ptr())
                    with monkeypatch.context() as patch:
                        patch.setattr(session, "_weight_seen_now", interrupt)
                        with pytest.raises(_Cut):
                            train()
                    blocked.clear()
                    assert refused == [("up.weight",)]
                train()
        return sink.records

    def judged(records):
        hit, = [item for item in tq.build_evidence(records)["incidents"] if item["kind"] == "stalled_weights"]
        return [r.get("weights_unchanged") for r in records], hit["step"], hit["parameters"]

    control, records = observe(None), observe(cut_at)
    both = ["up.weight", "down.weight"]
    assert judged(control) == ([None, ["up.weight"], both, both], 3, ["up.weight"])
    assert [r["step"] for r in records] == [r["step"] for r in control] == [0, 1, 2, 3]
    assert [r["weight_norms"] for r in records] == [r["weight_norms"] for r in control]
    assert not any("weights_not_read" in r for r in (*control, *records))
    assert judged(records) == judged(control)


def test_weight_refusal_is_local_to_committed_step(monkeypatch, use_fake):  # noqa: F811
    blocked = _fault(monkeypatch)
    copies = use_fake(FakeCopies("late", wait_seconds=0.01))
    model = _model()
    first = torch.optim.SGD(model.up.parameters(), lr=0.1)
    other = torch.optim.SGD(model.down.parameters(), lr=0.1)
    sink, parallel = tq.MemorySink(), tq.MemorySink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tq.init(model, every=2, layers=["up"], sink=sink, weights=1, pinned_flush=True) as session:
            with tq.init(_model(), sink=parallel, auto_step=False, weights=1, layers=()) as second:
                for step in range(4):
                    first.zero_grad()
                    other.zero_grad()
                    model(torch.ones(2, 2)).sum().backward()
                    if step == 0:
                        def interrupted():
                            raise ValueError("original training failure")
                        with pytest.raises(ValueError, match="original training failure"):
                            first.step(interrupted)
                    if step == 1:
                        blocked.add(model.up.weight.data_ptr())
                    first.step()
                    blocked.clear()  # the follower replaces the provisional weight check
                    if step == 2:
                        blocked.add(model.down.weight.data_ptr())
                    other.step()
                    second.step()
                    blocked.clear()
    assert session.pinned_flush and copies.copies > 0 and session.writer_error is None
    assert [r["step"] for r in sink.records] == [0, 1, 2, 3]
    assert [r.get("weights_not_read") for r in sink.records] == [None, None, {"down.weight": REASON}, None]
    assert len(parallel.records) == 4 and all("weights_not_read" not in r for r in parallel.records)
    reused = tq.MemorySink()
    with tq.init(model, layers=["up"], auto_step=False, weights=1, sink=reused) as fresh:
        model(torch.ones(2, 2))
        fresh.step()
    assert reused.records[0]["layers"] and "weights_not_read" not in reused.records[0]
    disabled = tq.MemorySink()
    with tq.init(model, sink=disabled, enabled=False, weights=1) as off:
        off.step()
    assert not disabled.records


def _assert_refused(evidence, step, names):
    entry, = [item for item in evidence.get("not_checked", []) if item["check"] == "weight_norms"]
    assert entry["parameters"] == names and entry["step"] == step
    assert entry["kinds"] == ["stalled_weights"] and REASON in entry["reason"]
    check = evidence["kind_checks"]["stalled_weights"]
    assert check["value"] == "unavailable" and check["check"] == "weight_norms"
    assert evidence["run_state"]["state"] == "degraded"


def test_weight_refusal_survives_replay():
    records = two_ranks(range(4), weights={3: {0: {"w": 6.0}, 1: {"b": 2.0}}},
                        extra={(1, 3): {"weights_not_read": {"w": REASON}}})
    rows = records[1]
    _assert_refused(tq.build_evidence(rows), 3, ["w"])
    scalar = {"schema_version": 2, "record": "scalars", "seq": 0, "step": 99, "ts": 7.0,
              "attempt": 101, "rank": 1, "run_id": "r", "scalars": {"eval/loss": 3.0}}
    delivered = [*rows, scalar]
    judged = tq.build_evidence(delivered)
    live = ev.RankJudge()
    assert live.feed(delivered) == "ok" and live.max_step == 3
    assert live.evidence() == judged
    _assert_refused(judged, 3, ["w"])
    duplicate = tq.build_evidence([*delivered, rows[-1]])
    assert duplicate["kind_checks"]["stalled_weights"] == judged["kind_checks"]["stalled_weights"]
    assert "repeated_steps" in {item["kind"] for item in duplicate["incidents"]}
    restart = {**rows[2], "attempt": 202, "weight_norms": {"w": 8.0}}
    rolled = [*delivered, rows[-1], restart, {**rows[-1], "step": 4}]
    _hold_the_prefix_rule("weight refusal", rolled, sizes=(1, 2, 3, "all"))
    for split in range(1, len(rolled)):
        judge = ev.RankJudge()
        assert judge.feed_all(lambda: [rolled[:split], rolled[split:]]) == "ok"
        assert judge.evidence() == tq.build_evidence(rolled)
    assert not any(gap["check"] == "weight_norms" for gap in judge.evidence().get("not_checked", []))


def test_a_failed_slice_never_becomes_a_whole_weight():
    ranks = two_ranks(range(4), weights={3: {0: {"w": 6.0}, 1: {}}},
                      extra={(1, 3): {"weights_not_read": {"w": REASON}}})
    entry, group = whole(ev.whole_series(ranks), 3)
    assert group["params"]["w"]["grad_norm"]["whole"] == 5.0
    assert "weight_norm" not in group["params"]["w"]
    for block in (entry, ev.newest_whole(held(ranks))):
        gap, = block["not_checked"]
        assert gap["why"] == "weights_not_read" and gap["step"] == 3
        assert gap["ranks"] == [1] and gap["parameters"] == ["w"]
    missing = ev.newest_whole(held({0: ranks[0]}))
    assert missing["not_checked"][0]["ranks"] == [1] and not missing["groups"][0]["params"]


def test_an_independent_stall_survives_a_refusal():
    rows = two_ranks(range(5))[1]
    for row in rows:
        row.update(weight_norms={"b": 1.0}, weights_unchanged=["b"], lr=[0.01])
    rows[1]["weights_not_read"] = {"w": REASON}
    judged = tq.build_evidence(rows)
    hit, = [item for item in judged["incidents"] if item["kind"] == "stalled_weights"]
    assert hit["parameters"] == ["b"]
    assert judged["kind_checks"]["stalled_weights"]["value"] == "unavailable"


@pytest.mark.parametrize("optimizer", [torch.optim.Adam, torch.optim.AdamW])
@pytest.mark.parametrize("order", ["dense", "reversed", "partial"])
def test_dense_adam_needs_no_host_index(monkeypatch, optimizer, order):
    model, sink = _model(), tq.MemorySink()
    params = list(model.parameters())
    names = {id(p): name for name, p in model.named_parameters()}
    ordered = params[::-1] if order == "reversed" else params
    opt = optimizer([{"params": [p], "lr": 0.01 * (i + 1)} for i, p in enumerate(ordered)], foreach=True)
    indices, expected = [], []
    with tq.init(model, layers=(), grads=False, updates=True, weights=False, sink=sink) as session:
        tracker = session._updates_tracker
        index = tracker._index
        monkeypatch.setattr(tracker, "_index", lambda key: indices.append(key) or index(key))
        for _ in range(3):
            opt.zero_grad()
            model(torch.ones(2, 2)).sum().backward()
            if order == "partial":
                model.up.weight.grad = None
            opt.step()
            expected.append(_reference_71589701(opt, names))
    assert [r["update_rms"] for r in sink.records] == expected
    if order == "dense":
        assert not indices
    else:
        assert indices == [(1, 0) if order == "reversed" else (1,)] * 3


class _SecondDevice(torch.Tensor):
    """A weight held by the CPU that reports a second device, as does all that is computed from it. As between two real
    devices, `to` carries a value across and a stack of values from both is refused."""

    @property
    def device(self):
        return torch.device("cuda", 1)

    def to(self, *args, **kwargs):
        return self.as_subclass(torch.Tensor).to(*args, **kwargs)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.stack and any(type(value) is not cls for value in args[0]):
            raise RuntimeError("Expected all tensors to be on the same device")
        return super().__torch_function__(func, types, args, kwargs or {})


@pytest.mark.parametrize("optimizer", [torch.optim.Adam, torch.optim.AdamW])
@pytest.mark.parametrize("order", ["dense", "reversed"])
def test_adam_over_two_devices_is_not_copied_as_a_whole_step(monkeypatch, optimizer, order):
    """PyTorch's Adam steps the weights of each device as a group of their own. Neither group holds every weight, so
    each is written to its own rows: copied over the whole buffer, one weight's size would replace the other's."""

    def train(split):
        model, sink = _model(), tq.MemorySink()
        if split:
            model.down.weight = nn.Parameter(model.down.weight.detach().as_subclass(_SecondDevice))
        params = list(model.parameters())
        assert len({p.device for p in params}) == 1 + split
        names = {id(p): name for name, p in model.named_parameters()}
        ordered = params[::-1] if order == "reversed" else params
        opt = optimizer([{"params": [p], "lr": 0.01 * (i + 1)} for i, p in enumerate(ordered)], foreach=True)
        indices, expected = [], []
        with tq.init(model, layers=(), grads=False, updates=True, weights=False, sink=sink) as session:
            tracker = session._updates_tracker
            index = tracker._index
            monkeypatch.setattr(tracker, "_index", lambda key: indices.append(key) or index(key))
            for _ in range(3):
                opt.zero_grad()
                model(torch.ones(2, 2)).sum().backward()
                opt.step()
                expected.append(_reference_71589701(opt, names))
        assert [r["update_rms"] for r in sink.records] == expected
        return [list(r["update_rms"].items()) for r in sink.records], indices

    sizes, indices = train(split=False)
    assert indices == ([] if order == "dense" else [(1, 0)] * 3)
    for (up, up_size), (down, down_size) in sizes:
        assert (up, down) == ("up.weight", "down.weight") and up_size != down_size
    # The same sizes in the same order, each device's written through an index of its own.
    assert train(split=True) == (sizes, [(0,), (1,)] * 3 if order == "dense" else [(1,), (0,)] * 3)
