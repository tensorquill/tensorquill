"""Per-expert measurements at the optimizer call, independently sliced."""

import math

import pytest
import torch
from torch import nn

import tensorquill as tq


def _reference(before, gradient, after, slices):
    grad, weight, update = [], [], []
    for x, g, y in zip(slices(before.double()), slices(gradient.double()), slices(after.double()), strict=True):
        grad.append(g.norm().item())
        weight.append(y.norm().item())
        update.append((y - x).square().mean().sqrt().item())
    return grad, weight, update


def _assert_metrics(reading, expected):
    for metric, vector in zip(("grad_l2", "weight_l2", "update_rms"), expected, strict=True):
        assert reading[metric] == pytest.approx(vector, rel=2e-6)


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.arange(768).view(128, 2, 3).float() / 100)

    def forward(self, x):
        return (x * self.w).sum()


def test_stacked_outlier_after_accumulation_and_clipping_matches_actual_changes():
    model, sink = Stack(), tq.MemorySink()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.013, weight_decay=.1)
    session = tq.init(model, sink=sink, expert_parameters={"w": tq.ExpertParameter(128)}, every=2)
    expected = []
    try:
        for peak in (82, 71, 126):
            optimizer.zero_grad(set_to_none=True)
            x = torch.ones_like(model.w)
            x[peak] = 1000
            x[5] = 0
            model(x).backward()
            model(2 * x).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            before, gradient = model.w.detach().clone(), model.w.grad.clone()
            optimizer.step()
            expected.append(_reference(before, gradient, model.w.detach(), iter))
    finally:
        session.close()
    for row, metrics, peak in zip(sink.records, expected, (82, 71, 126), strict=True):
        sample = row["expert_parameters"]["parameters"]["w"]
        assert sample["expert_ids"] == list(range(128)) and sample["elements"] == 6
        assert sample["missing"] == {} and sample["source"] == "explicit"
        _assert_metrics(sample, metrics)
        assert sample["grad_l2"][peak] > .49 and sample["grad_l2"][5] == 0
        assert sample["update_rms"][5] > 0


def test_declared_shard_and_unsupported_layouts_preserve_missing_and_zero():
    model = nn.Module()
    model.owned = nn.Parameter(torch.tensor([[[1.]], [[4.]]]))
    model.shared = nn.Parameter(torch.ones(2, 2))
    model.frozen = nn.Parameter(torch.ones(2, 2, 1), requires_grad=False)
    model.no_gradient = nn.Parameter(torch.ones(2, 2, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    sink = tq.MemorySink()
    choices = {name: tq.ExpertParameter(8, expert_ids=(7, 3)) for name, _ in model.named_parameters()}
    session = tq.init(model, sink=sink, layers=[], expert_parameters=choices)
    try:
        model.owned.grad = torch.tensor([[[0.]], [[-3.]]])
        optimizer.step()
    finally:
        session.close()
    row, = sink.records
    table = row["expert_parameters"]["parameters"]
    assert table["shared"] == {"reason": "unsupported"}
    assert table["owned"]["expert_ids"] == [7, 3]
    assert table["owned"]["grad_l2"] == [0., 3.]
    assert table["frozen"]["missing"] == {"grad_l2": "frozen", "update_rms": "frozen"}
    assert table["frozen"]["weight_l2"] == pytest.approx([math.sqrt(2)] * 2)
    assert table["no_gradient"]["grad_l2"] == [None] * 2
    assert table["no_gradient"]["missing"] == {"grad_l2": "missing_gradient"}
    assert table["no_gradient"]["update_rms"] == [0., 0.]


def test_invalid_ownership_budget_and_replaced_weight_do_not_fabricate_slices():
    model = Stack()
    model.bad = nn.Parameter(torch.ones(2, 1, 1))
    model.budget = nn.Parameter(torch.ones(1025, 1, 1))
    model.old = nn.Parameter(torch.ones(2, 1, 1))
    sink = tq.MemorySink()
    session = tq.init(model, sink=sink, auto_step=False, expert_parameters={
        "w": tq.ExpertParameter(128), "bad": tq.ExpertParameter(8, expert_ids=(3, 3)),
        "budget": tq.ExpertParameter(1025), "old": tq.ExpertParameter(2)})
    try:
        model.old = nn.Parameter(torch.zeros(2, 1, 1))
        session.step(skipped=True)
        session.step()
    finally:
        session.close()
    for row, why in zip(sink.records, ("skipped", "optimizer_not_observed"), strict=True):
        block = row["expert_parameters"]
        assert block["omitted"] == 1
        table = block["parameters"]
        assert table["w"]["missing"]["update_rms"] == why
        assert table["w"]["update_rms"] == [None] * 128
        assert table["bad"] == table["old"] == {"reason": "unsupported"}


def test_projection_rejects_bad_evidence_without_converting_whole_norms_to_experts():
    from tensorquill.evidence_experts import expert_parameters

    assert expert_parameters({"weight_norms": {"w": 4.0}})["reason"] == "absent"
    sample = {"source": "explicit", "layout": "stacked", "expert_ids": [0, 1], "n_experts": 2,
              "elements": 3, "grad_l2": [1., 2.], "weight_l2": [3., 4.], "update_rms": [0., .15], "missing": {}}

    def read(**fields):
        block = {"scope": "rank", "v": 1, "parameters": {"w": {**sample, **fields}}, "omitted": 0}
        return expert_parameters({"expert_parameters": block})

    valid = read()
    assert valid["status"] == "measured" and valid["parameters"]["w"] == sample
    assert valid["timing"]["grad_l2"] == "optimizer_pre"
    assert valid["units"]["update_rms"] == "parameter_rms"
    assert read(n_experts=5)["reason"] == "incomplete_shard"
    for change in (dict(grad_l2=[0]), dict(update_rms=[None, 0.]), dict(expert_ids=[0, 0]),
                   dict(weight_l2=[True, 0]), dict(weight_l2=[1, math.inf]), dict(elements=-1),
                   dict(layout="unknown"), dict(missing={"update_rms": "skipped"})):
        declined = read(**change)
        assert declined["status"] == "not_checked" and declined["reason"] == "invalid"
        assert declined["parameters"] == {}


def test_settled_projection_preserves_skip_uncertainty_and_rejects_forged_claims():
    from tensorquill.evidence_experts import checked_experts

    model = Stack()
    model.fixed = nn.Parameter(torch.ones(2, 1, 1), requires_grad=False)
    sink = tq.MemorySink()
    session = tq.init(model, sink=sink, layers=[], auto_step=False,
                      expert_parameters={"w": tq.ExpertParameter(128), "fixed": tq.ExpertParameter(2)})
    try:
        session.step(skip_flag_not_read="missing")
    finally:
        session.close()
    assert session.manifest["capture"]["expert_parameters"] == {
        "mode": "explicit", "eligible": 2, "selected": 2, "omitted": 0, "refused": 0}
    row, = sink.records
    result = tq.expert_parameters(row)
    assert result["parameters"]["w"]["missing"]["update_rms"] == "optimizer_not_observed"
    fixed = result["parameters"]["fixed"]
    assert fixed["missing"] == {"grad_l2": "frozen", "update_rms": "optimizer_not_observed"}
    assert fixed["weight_l2"] == [1., 1.]
    assert checked_experts(result) == result
    observed = dict(result["parameters"]["w"], update_rms=[0.] * 128, missing={"grad_l2": "optimizer_not_observed"})
    assert checked_experts(dict(result, parameters={"fixed": fixed, "w": observed})) is None
    assert checked_experts(dict(result, status="measured")) is None
    assert checked_experts(dict(result, parameters={"a@b": result["parameters"]["w"]})) is None
    assert checked_experts(dict(result, units={"weight_l2": "bad"})) is None
    assert checked_experts(dict(result, unknown=1)) is None


def test_finite_extremes_do_not_hide_beside_nonfinite_slices():
    model = nn.Module()
    model.w = nn.Parameter(torch.tensor([[[1.e30, 0.]], [[1.e-30, 0.]], [[math.nan, 0.]]]))
    sink = tq.MemorySink()
    session = tq.init(model, sink=sink, layers=[], auto_step=False, expert_parameters={"w": tq.ExpertParameter(3)})
    try:
        session.step()
    finally:
        session.close()
    row, = sink.records
    w = row["expert_parameters"]["parameters"]["w"]
    assert w["weight_l2"][:2] == pytest.approx([1.e30, 1.e-30], rel=2e-6, abs=0)
    assert w["weight_l2"][2] is None
    assert w["missing"]["weight_l2"] == "nonfinite"


def test_scaler_overflow_does_not_reuse_the_previous_update():
    model, sink = Stack(), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.25)
    scaler = torch.amp.GradScaler("cpu", init_scale=4)
    session = tq.init(model, sink=sink, expert_parameters={"w": tq.ExpertParameter(128)}, every=1, scaler=scaler)
    try:
        for value in (1., math.inf, 2.):
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(model(torch.full_like(model.w, value))).backward()
            scaler.step(optimizer)
            scaler.update()
    finally:
        session.close()
    for row, expected in zip(sink.records, (.25, None, .5), strict=True):
        table = tq.expert_parameters(row)
        item = table["parameters"]["w"]
        if expected is None:
            assert table["status"] == "not_checked"
            assert item["missing"]["update_rms"] == "skipped" and item["update_rms"] == [None] * 128
        else:
            assert table["status"] == "measured"
            assert item["update_rms"] == pytest.approx([expected] * 128)


def test_local_hook_and_failed_step_never_relabel_stale_values():
    model, sink = Stack(), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.25)
    session = tq.init(model, sink=sink, expert_parameters={"w": tq.ExpertParameter(128)}, every=1, layers=[])
    try:
        model.w.grad = torch.ones_like(model.w)
        def failed(*args):
            raise RuntimeError("optimizer interrupted")

        handle = optimizer.register_step_post_hook(failed)
        try:
            with pytest.raises(RuntimeError, match="optimizer interrupted"):
                optimizer.step()
        finally:
            handle.remove()

        def change_grad(*args):
            model.w.grad.mul_(3)

        handle = optimizer.register_step_pre_hook(change_grad)
        try:
            optimizer.step()
        finally:
            handle.remove()
        model.w.grad.fill_(4)
        optimizer.step()
    finally:
        session.close()
    first, second = sink.records
    assert tq.expert_parameters(first)["parameters"]["w"]["missing"]["grad_l2"] == "optimizer_not_observed"
    assert tq.expert_parameters(second)["parameters"]["w"]["update_rms"] == pytest.approx([1.] * 128)


def test_fused_optimizer_does_not_label_scaled_gradients_as_unscaled():
    model = Stack()
    sink = tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.25, fused=True)
    scaler = torch.amp.GradScaler("cpu", init_scale=4)
    with tq.init(model, sink=sink, scaler=scaler, layers=[], expert_parameters={"w": tq.ExpertParameter(128)}):
        scaler.scale(model.w.sum()).backward()
        scaler.step(optimizer)
        scaler.update()
    row, = sink.records
    sample = tq.expert_parameters(row)["parameters"]["w"]
    assert sample["missing"] == {"grad_l2": "unsupported"}
    assert sample["grad_l2"] == [None] * 128
    assert sample["update_rms"] == pytest.approx([.25] * 128)


def test_a_long_ring_omits_details_before_the_buffer_budget_is_exceeded():
    model = Stack()
    sink = tq.MemorySink()
    with tq.init(model, every=12000, sink=sink, auto_step=False, layers=[], weights=False, grads=False,
                 expert_parameters={"w": tq.ExpertParameter(128)}) as session:
        session.step()
    row, = sink.records
    result = tq.expert_parameters(row)
    assert result["reason"] == "omitted" and result["omitted"] == 1
    assert result["parameters"] == {}


def test_distinct_column_packings_match_optimizer_owned_factors():
    model = nn.Linear(12, 5, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
    with torch.no_grad():
        model.weight.copy_(torch.arange(60).reshape(5, 12))
    for layout in ("lora_b_grouped", "lora_b"):
        sink = tq.MemorySink()
        with tq.init(model, sink=sink, expert_parameters={"weight": tq.ExpertParameter(4, layout)}):
            optimizer.zero_grad(set_to_none=True)
            before = model.weight.detach().clone()
            model(torch.arange(12).float()).sum().backward()
            gradient = model.weight.grad.clone()
            optimizer.step()
        sample = sink.records[0]["expert_parameters"]["parameters"]["weight"]

        def slices(x):
            if layout == "lora_b_grouped":
                return x.split(3, dim=1)
            return [x[:, e::4] for e in range(4)]

        _assert_metrics(sample, _reference(before, gradient, model.weight.detach(), slices))
        assert sample["layout"] == layout


@pytest.mark.parametrize("place", ["parameter", "ownership", "gradient", "update", "weight"])
def test_expert_reads_propagate_job_alarms_and_recover_from_local_failures(place, monkeypatch):
    import signal

    from tensorquill import capture_experts

    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("no SIGUSR1 on this platform")
    model, sink = Stack(), tq.MemorySink()
    optimizer = torch.optim.SGD(model.parameters(), lr=.25)
    model.w.grad = torch.ones_like(model.w)
    alarm = TimeoutError("job deadline")

    def handler(signum, frame):
        raise alarm

    def inject(patch, send):
        if place == "parameter":
            owner, name, at = model, "get_parameter", 1
        elif place == "ownership":
            owner, name, at = capture_experts, "getattr", 1
        else:
            owner, name = capture_experts, "_scaled_l2"
            at = {"gradient": 1, "update": 2, "weight": 3}[place]
        original = getattr(owner, name, getattr)
        calls = 0

        def read(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == at:
                if send:
                    signal.raise_signal(signal.SIGUSR1)
                else:
                    raise alarm
            return original(*args, **kwargs)

        patch.setattr(owner, name, read, raising=False)

    previous = signal.signal(signal.SIGUSR1, handler)
    try:
        with tq.init(model, sink=sink, layers=[], expert_parameters={"w": tq.ExpertParameter(128)}):
            initial = model.w.detach().clone()
            with monkeypatch.context() as patch, pytest.raises(TimeoutError) as raised:
                inject(patch, True)
                optimizer.step()
            assert raised.value is alarm
            torch.testing.assert_close(model.w, initial - (.25 if place in ("update", "weight") else 0.))
            before = model.w.detach().clone()
            with monkeypatch.context() as patch:
                inject(patch, False)
                optimizer.step()
            torch.testing.assert_close(model.w, before - .25)
            model.w.grad.fill_(4)
            optimizer.step()
    finally:
        signal.signal(signal.SIGUSR1, previous)

    failed, retry = sink.records
    partial = tq.expert_parameters(failed)
    assert partial["status"] == "not_checked"
    item = partial["parameters"]["w"]
    if place == "weight":
        assert item == {"reason": "unsupported"}
    else:
        assert item["missing"] == {"grad_l2": "optimizer_not_observed", "update_rms": "optimizer_not_observed"}
    assert tq.expert_parameters(retry)["parameters"]["w"]["update_rms"] == pytest.approx([1.] * 128)
