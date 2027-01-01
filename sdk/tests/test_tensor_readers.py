"""A subclass's stored values need not be the numbers it represents."""

import sys
from types import ModuleType

import pytest
import torch
from torch import nn

import tensorquill
from test_capture_tensors import one_gloo_rank  # noqa: F401


class Codes(torch.Tensor):
    pass


class Reader:
    name = "scaled"

    def matches(self, tensor_type):
        return tensor_type is Codes

    def to_plain_float(self, tensor):
        return tensor.detach().as_subclass(torch.Tensor) / 2


def test_one_tensor_reader_supplies_activations_gradients_weights_and_frozen_values():
    model = nn.Sequential(nn.Identity())
    model.weight = nn.Parameter(torch.tensor([6., 8.]).as_subclass(Codes))
    model.other = nn.Parameter(torch.ones(1))
    model.frozen = nn.Parameter(torch.tensor([6., 8.]).as_subclass(Codes), requires_grad=False)
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, layers=["0"], sink=sink, auto_step=False, capture="full",
                               every=1, weights=1, frozen_check=True, tensor_readers=[Reader()])
    try:
        for step in range(2):
            model(torch.tensor([20.]).as_subclass(Codes))
            x = (torch.tensor([99]), torch.tensor([6, 0]).as_subclass(Codes), torch.zeros(1))
            assert model(x) is x
            model.weight.grad = torch.tensor([10., 24.]).as_subclass(Codes)
            model.other.grad = torch.full((1,), 2.)
            if step:
                model.frozen[0] = 0
            session.record_grads()
            session.step()
    finally:
        session.close()
    first, last = sink.records
    assert first["layers"]["0"] == pytest.approx(
        {"mean": 1.5, "std": 3 / 2**0.5, "abs_max": 10., "zero_frac": 0.5})
    assert first["grad_norms"] == {"weight": 13., "other": 2.}
    assert first["weight_norms"] == {"weight": 5., "other": 1.}
    assert last["frozen_weights"]["parameters"]["frozen"]["max_abs_diff"] == 3.


def test_a_reader_cannot_pass_bad_conversions_to_reductions():
    from tensorquill.capture_tensors import plan_tensors, tensor_values

    x = torch.ones(2).as_subclass(Codes)

    class Bad(Reader):
        def to_plain_float(self, tensor):
            if isinstance(result, Exception):
                raise result
            return result

    readers = plan_tensors(nn.Identity(), [Bad()])
    for result in (None, x, x.clone(), torch.ones(3), torch.ones(2, device="meta"), torch.ones(2).long(),
                   torch.ones(2, requires_grad=True), torch.ones(2).to_sparse(), RuntimeError("private")):
        assert tensor_values(x, readers) is None
    result = torch.ones(2)
    torch.testing.assert_close(tensor_values(x, readers), result)


def test_float8_uses_original_precision_and_refuses_bad_scales_even_if_storage_looks_healthy(monkeypatch):
    from tensorquill.capture_tensors import plan_tensors, tensor_values

    package = ModuleType("torchao")
    package.__version__ = "0.19.0"
    module = ModuleType("torchao.float8.float8_training_tensor")

    class Float8TrainingTensor(Codes):
        def to_original_precision(self, *, allow_in_graph):
            assert allow_in_graph
            return self._data.to(self._orig_dtype) / self._scale

    Float8TrainingTensor.__module__ = module.__name__
    module.Float8TrainingTensor = Float8TrainingTensor
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    x = torch.zeros(2, 2).as_subclass(Float8TrainingTensor)
    x._data = torch.tensor([[2., 4.], [6., 0.]]).to(torch.float8_e4m3fn)
    x._orig_dtype = torch.float32
    x._axiswise_dim = -1
    x._scale = torch.tensor([[2.], [3.]])
    readers = plan_tensors(nn.Identity(), None)
    torch.testing.assert_close(tensor_values(x, readers), torch.tensor([[1., 2.], [2., 0.]]))
    assert tensor_values(x, ()) is None
    for invalid in (0., -1., float("nan"), float("inf")):
        x._scale[0] = invalid
        assert tensor_values(x, readers) is None
    x._scale[0] = 2.
    package.__version__ = "unknown"
    assert tensor_values(x, readers) is None


def test_a_failed_conversion_invalidates_its_window_and_preserves_the_neighbor():
    class Fails(Reader):
        def to_plain_float(self, tensor):
            if tensor.numel() == 2:
                raise RuntimeError("private")
            return super().to_plain_float(tensor)

    model = nn.Sequential(nn.Identity(), nn.Identity())
    model.weight = nn.Parameter(torch.ones(2))
    model.peer = nn.Parameter(torch.ones(1))
    sink = tensorquill.MemorySink()
    session = tensorquill.init(model, layers=["0", "1"], sink=sink, auto_step=False,
                               every=1, tensor_readers=[Fails()])
    try:
        for step in range(3):
            model[0](torch.tensor([4.]).as_subclass(Codes))
            if step == 1:
                model[0](torch.ones(2).as_subclass(Codes))
                model[0](torch.ones(1).as_subclass(Codes))
            model[1](torch.ones(1))
            grad = torch.tensor([3., 4.])
            model.weight.grad = grad.as_subclass(Codes) if step == 1 else grad
            model.peer.grad = torch.tensor([12.])
            session.record_grads()
            session.step()
    finally:
        session.close()
    first, bad, good = sink.records
    assert first["layers"]["0"] == good["layers"]["0"] == {
        "mean": 2., "std": 0., "abs_max": 2., "zero_frac": 0.}
    for row in (first, good):
        assert row["grad_norm"] == 13. and "grads_not_read" not in row
    assert bad["grad_norm"] is None and bad["grad_norms"] == {"peer": 12.}
    assert set(bad["grads_not_read"]) == {"weight"} and "private" not in repr(bad)
    assert bad["layers"] == {"1": first["layers"]["1"]}
    assert bad["layers_not_read"] == {"0": "its output tensor conversion is unavailable"}


def test_replaying_a_compiled_block_does_not_replace_the_last_activation():
    from torch.utils.checkpoint import checkpoint

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 2, bias=False)

        def forward(self, x):
            return self.linear(x).sigmoid()

    torch._dynamo.reset()
    block = Block()
    with torch.no_grad():
        block.linear.weight.copy_(torch.eye(2))
    sink = tensorquill.MemorySink()
    calls = []

    def run(x):
        calls.append(x[0, 0].item())
        return block(x)

    first = torch.full((2, 2), 5., requires_grad=True)
    second = torch.ones(2, 2, requires_grad=True)
    try:
        with tensorquill.init(block, layers=["linear"], sink=sink, auto_step=False, every=1) as session:
            block.compile(backend="aot_eager", fullgraph=True)
            a = checkpoint(run, first, use_reentrant=False)
            b = checkpoint(run, second, use_reentrant=False)
            (a + b).sum().backward()
            session.step()
    finally:
        torch._dynamo.reset()
    assert calls == [5., 1., 1., 5.]
    for x in (first, second):
        y = x.detach().sigmoid()
        torch.testing.assert_close(x.grad, y * (1 - y))
    record, = sink.records
    assert record["layers"]["linear"] == {"mean": 1., "std": 0., "abs_max": 5., "zero_frac": 0.}


def test_partial_values_invalidate_the_observation_but_not_the_next_one(one_gloo_rank):  # noqa: F811
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Partial

    model = nn.Sequential(nn.Identity())
    model.weight = nn.Parameter(torch.ones(2))
    model.peer = nn.Parameter(torch.ones(1))
    data = torch.tensor([6., 8.])
    partial = DTensor.from_local(data, init_device_mesh("cpu", (1,)), [Partial()], run_check=False)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, layers=["0"], every=1, auto_step=False, sink=sink, tensor_readers=[Reader()]) as s:
        for value in (partial, data.int().as_subclass(Codes)):
            model(data)
            model(value)
            model(data)
            model.weight.main_grad = value
            model.peer.grad = torch.tensor([12.])
            s.step()
    bad, good = sink.records
    assert bad["layers"] == {} and set(bad["layers_not_read"]) == {"0"}
    assert bad["grad_norm"] is None and bad["grad_norms"] == {"peer": 12.}
    assert set(bad["grads_not_read"]) == {"weight"}
    assert good["grad_norms"] == {"peer": 12., "weight": 5.} and good["grad_norm"] == 13.
    assert good["layers"]["0"]["mean"] == 7.


def test_frozen_preflight_checks_reader_eligibility_without_converting():
    from test_capture_compiled_subclasses import Strict

    class Wrapped(Reader):
        calls = 0

        def matches(self, tensor_type):
            return tensor_type is Strict

        def to_plain_float(self, tensor):
            self.calls += 1
            return tensor.elem.detach()

    reader = Wrapped()
    model = nn.Linear(2, 1)
    model.extra = nn.Parameter(Strict(torch.ones(2)), requires_grad=False)

    def scope(readers):
        findings = tensorquill.scan(model, frozen_check=True, tensor_readers=readers)
        return next(f for f in findings if f["check"] == "frozen_check_scope")

    assert scope([])["status"] == "found"
    eligible = scope([reader])
    assert eligible["status"] == "not_checked" and eligible["names"] == ["extra"]
    assert reader.calls == 0

    class Broken(Wrapped):
        def matches(self, tensor_type):
            raise RuntimeError("private payload")

    refused = scope([Broken()])
    assert refused["names"] == ["extra"] and "private payload" not in repr(refused)


def test_local_shards_stay_batched_beside_converted_values(one_gloo_rank, monkeypatch):  # noqa: F811
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard

    mesh = init_device_mesh("cpu", (1,))
    model = nn.Module()
    for name, placement in (("left", Shard(0)), ("right", Replicate())):
        weight = DTensor.from_local(torch.tensor([3., 4.]), mesh, [placement], run_check=False)
        param = nn.Parameter(weight)
        setattr(model, name, param)
        grad = DTensor.from_local(torch.tensor([5., 12.]), mesh, [placement], run_check=False)
        if name == "left":
            param.grad = grad
        else:
            param.main_grad = grad
    model.packed = nn.Parameter(torch.tensor([16., 30.]).as_subclass(Codes))
    model.packed.grad = torch.tensor([16., 30.]).as_subclass(Codes)
    batches = []
    foreach = torch._foreach_norm

    def observe(tensors, *args, **kwargs):
        batches.append(len(tensors))
        return foreach(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_norm", observe)
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, weights=1, every=1, auto_step=False, sink=sink, tensor_readers=[Reader()]) as s:
        s.step()
    record, = sink.records
    assert record["weight_norms"] == {"left": 5., "right": 5., "packed": 17.}
    assert record["grad_norms"] == {"left": 13., "right": 13., "packed": 17.}
    assert sorted(batches) == [1, 2, 2]
