"""A frozen NF4 base under a trainable LoRA adapter, on the CPU, with a stand-in for the packed base.

What is held: capture on and off train alike (losses, each update's adapter gradients, the final adapters) and capture
never operates on the base, from `init` to `close`; the representation is checked before training and after every
update; the frozen-parameter check refuses the packed base by name and still compares the plain frozen layers, while
a Python subclass of `nn.Parameter` with no dispatch of its own is read as a `Parameter`; a base that requires a
gradient is named under `weights_not_read` with the adapters still read; a training error on the base reaches the
caller unchanged, also with warnings as errors; compiled with capture on and off, the model traces alike; the plain
loop and the Accelerate integration observe the stand-in base alike; an ordinary frozen floating layer with the same
values, or an optimizer that keeps 8-bit state over it, fails the representation check though the losses agree.

`PackedNF4` stands in for TorchAO's `NF4Tensor`: a wrapper subclass whose values live in packed uint8 codes, whose
dispatch implements detach and the conversion that dequantizes and raises NotImplementedError for any other op, and
whose `Tensor.to` with a dtype dequantizes, as NF4Tensor's do. It is not TorchAO's code, kernels, CUDA dispatch or
BF16 arithmetic. The `torchao` cases run the real class where torchao can be imported and skip elsewhere; the
hardware check, which nothing here runs, is `tests/_nf4_lora_run.py`.
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import tensorquill
from _nf4_lora_run import BASE, BREAK_RTOL, BaseTouches, Net, assert_nf4_base, base_bytes, train

FROZEN = "frozen_weights_changed"
FROZEN_RECORD = "frozen_weights"
ADAPTERS = {f"blocks.{i}.lora_{x}.weight" for i in (0, 1) for x in "ab"}


class PackedNF4(torch.Tensor):
    """Values as 4-bit codes, two to a byte, with one scale per block of 64 elements."""

    LEVELS = torch.linspace(-1.0, 1.0, 16)

    @staticmethod
    def __new__(cls, quantized_data, scales, shape, dtype):
        t = torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=quantized_data.device)
        t.quantized_data, t.scales = quantized_data, scales
        return t

    @classmethod
    def pack(cls, weight):
        blocks = weight.detach().reshape(-1, 64)
        scales = blocks.abs().amax(dim=1, keepdim=True)
        codes = ((blocks / scales + 1.0) * 7.5).round().clamp(0, 15).to(torch.uint8).reshape(-1)
        return cls(codes[0::2] << 4 | codes[1::2], scales, weight.shape, weight.dtype)

    def dequantize(self):
        codes = torch.stack([self.quantized_data >> 4, self.quantized_data & 15], -1).reshape(-1, 64).long()
        return (self.LEVELS[codes] * self.scales).reshape(self.shape).to(self.dtype)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.detach.default:
            t = args[0]
            return cls(t.quantized_data, t.scales, t.shape, t.dtype)
        if func is torch.ops.aten._to_copy.default:
            return args[0].dequantize().to((kwargs or {}).get("dtype") or args[0].dtype)
        raise NotImplementedError(f"PackedNF4 dispatch: attempting to run {func}, this is not supported")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.to and torch._C._nn._parse_to(*args[1:], **kwargs)[1] is not None:
            return args[0].dequantize().to(*args[1:], **kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)


class _LinearPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(weight)
        return F.linear(x, weight.dequantize())

    @staticmethod
    def backward(ctx, grad):
        weight, = ctx.saved_tensors
        return grad @ weight.dequantize(), None


@pytest.fixture(params=["stand-in", "torchao"])
def nf4(request):
    """(type, pack, linear, the method that dequantizes, a plain copy of a packed weight)."""
    if request.param == "stand-in":
        return PackedNF4, PackedNF4.pack, _LinearPacked.apply, "dequantize", PackedNF4.dequantize
    module = pytest.importorskip("torchao.quantization.quantize_.workflows.nf4.nf4_tensor",
                                 reason="TorchAO's NF4Tensor module (torchao.quantization.quantize_.workflows.nf4."
                                        "nf4_tensor) cannot be imported")
    return (module.NF4Tensor, module.to_nf4, module.linear_nf4, "get_original_weight",
            module.NF4Tensor.get_original_weight)


def _plain_twin(nf4):
    """The same model with each packed base replaced by an ordinary frozen floating weight of the same values."""
    model = Net(*nf4[1:3])
    for block in model.blocks:
        block.weight, block.linear = nn.Parameter(nf4[4](block.weight), requires_grad=False), F.linear
    return model


def _run(tmp_path, name, nf4, base_grad=False, check=None, before=None, **options):
    cls, pack, linear, dequantize, _ = nf4
    model = Net(pack, linear, base_grad=base_grad)
    start = base_bytes(model)
    session = None
    with BaseTouches(cls, dequantize) as touches:
        if options:
            session = tensorquill.init(model, run_id=name, sink=tensorquill.JsonlSink(tmp_path / f"{name}.jsonl"),
                                       **options)
        out = train(model, session, check=check, before=before)
        if session is not None:
            session.close()
    if session is not None:
        out["records"] = tensorquill.load_records(tmp_path / f"{name}.jsonl")
        out["session"] = session
    out.update(base_unchanged=base_bytes(model) == start, touches=touches.seen, model=model)
    return out


def test_capture_on_and_off_train_alike_and_capture_never_operates_on_the_base(tmp_path, nf4):
    def check(model):
        assert_nf4_base(model, nf4[0])

    off = _run(tmp_path, "off", nf4, check=check)
    on = _run(tmp_path, "on", nf4, check=check, capture="full", every=1, weights=1, frozen_check=True)
    assert len(off["grads"]) == len(on["grads"]) == 6
    for a, b in zip(off["grads"], on["grads"]):
        assert a.keys() == b.keys() == ADAPTERS and all(torch.equal(a[n], b[n]) for n in a)
    assert all(off["grads"][0][f"blocks.{i}.lora_b.weight"].abs().max() > 0 for i in (0, 1))
    assert all(math.isfinite(v) for v in off["losses"]) and off["losses"] == on["losses"]
    assert all(torch.equal(off["adapters"][n], on["adapters"][n]) for n in ADAPTERS)
    assert all(off["adapters"][f"blocks.{i}.lora_b.weight"].abs().max() > 0 for i in (0, 1))
    assert off["base_unchanged"] and on["base_unchanged"] and on["touches"] == []
    last = on["records"][-1]
    assert set(last["grad_norms"]) == set(last["weight_norms"]) == ADAPTERS and "weights_not_read" not in last


def test_the_frozen_check_refuses_the_packed_base_by_name_and_compares_the_plain_frozen_layers(tmp_path, nf4):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        on = _run(tmp_path, "frozen", nf4, capture="full", every=1, weights=1, frozen_check=True)
    name = nf4[0].__name__
    assert on["session"]._frozen_watch.refused == {
        n: f"a tensor subclass ({name}) with its own dispatch, whose elements the check does not read" for n in BASE}
    rows = [r["frozen_weights"] for r in on["records"] if "frozen_weights" in r]
    assert rows[-1]["compared"] == 4 and "unavailable" not in rows[-1]
    check = tensorquill.build_evidence(on["records"])["kind_checks"][FROZEN]
    assert check["value"] == "unavailable" and check["coverage"]["refused_count"] == 2
    assert check["reason"] == "some frozen weights could not be checked"
    assert on["touches"] == [] and on["base_unchanged"]


class _CodesParameter(nn.Parameter):
    """A Python subclass of `nn.Parameter` with no dispatch of its own: its elements are its stored bytes, as for a
    parameter class that keeps a weight's packed codes as the tensor's own elements."""


class _Codes(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.codes = _CodesParameter(torch.randint(0, 256, (64, 32), dtype=torch.uint8), requires_grad=False)
        self.head = nn.Linear(8, 8)

    def forward(self, x):
        return self.head(x)


def test_a_parameter_subclass_without_its_own_dispatch_is_read_and_compared_as_a_parameter(tmp_path):
    model = _Codes()
    path = tmp_path / "codes.jsonl"
    session = tensorquill.init(model, run_id="codes", capture="full", every=1, weights=1, frozen_check=True,
                               sink=tensorquill.JsonlSink(path))
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    for step in range(6):
        if step == 3:
            model.codes.data.bitwise_xor_(255)
        optimizer.zero_grad()
        model(torch.randn(4, 8)).square().mean().backward()
        optimizer.step()
    session.close()
    assert session._frozen_watch.refused == {}
    rows = [r["frozen_weights"] for r in tensorquill.load_records(path) if "frozen_weights" in r]
    assert rows[1]["compared"] == 1 and rows[1]["changed"] == 0
    assert rows[-1]["compared"] == 1 and rows[-1]["changed"] == 1


def test_a_base_that_requires_a_gradient_is_named_under_weights_not_read_and_the_adapters_are_still_read(
        tmp_path, nf4):
    on = _run(tmp_path, "grad", nf4, base_grad=True, capture="full", every=1, weights=1)
    last = on["records"][-1]
    assert last["weights_not_read"] == {n: "weight norm reduction raised NotImplementedError" for n in BASE}
    assert set(last["weight_norms"]) == ADAPTERS
    entry, = [e for e in tensorquill.build_evidence(on["records"])["not_checked"] if e["check"] == "weight_norms"]
    assert entry["parameters"] == list(BASE)
    assert on["touches"] and nf4[3] not in on["touches"]
    assert not [t for t in on["touches"] if "copy" in t or "clone" in t] and on["base_unchanged"]


def test_an_unsupported_trainable_base_is_not_probed_again_on_each_step(nf4):
    cls, pack, linear, dequantize, _ = nf4
    model = Net(pack, linear, base_grad=True)
    sink = tensorquill.MemorySink()
    counts = []
    with BaseTouches(cls, dequantize) as touches:
        with tensorquill.init(model, capture="full", every=1, weights=1, sink=sink) as session:
            train(model, session, check=lambda _: counts.append(len(touches.seen)))
    assert len(counts) == 6 and counts == [counts[0]] * 6
    assert all(set(r["weights_not_read"]) == set(BASE) and set(r["weight_norms"]) == ADAPTERS
               for r in sink.records)


def test_a_packed_weight_with_a_supported_norm_stays_readable_beside_a_refused_peer():
    class Packed(PackedNF4):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if (func is torch.ops.aten.linalg_vector_norm.default and args[0].numel() == 64
                    and args[0].scales.dtype == torch.float32):
                return torch.linalg.vector_norm(args[0].dequantize(), **(kwargs or {}))
            return super().__torch_dispatch__(func, types, args, kwargs)

    lookups = []

    class Hidden(Packed):
        @property
        def __dict__(self):
            lookups.append(True)
            raise AttributeError("no dynamic attributes")

    model = nn.Module()
    model.hidden = nn.Parameter(Hidden.pack(torch.ones(8, 16)))
    model.unsupported = nn.Parameter(Packed.pack(torch.ones(8, 16)))
    other = Packed.pack(torch.ones(8, 8))
    other.scales = other.scales.double()
    model.same_shape = nn.Parameter(other)
    model.readable = nn.Parameter(Packed.pack(torch.ones(8, 8)))
    sink = tensorquill.MemorySink()
    with tensorquill.init(model, auto_step=False, weights=1, layers=(), sink=sink) as session:
        session.step()
        lookups.clear()
        session.step()
        torch.utils.swap_tensors(model.unsupported, nn.Parameter(Packed.pack(torch.ones(8, 8))))
        torch.utils.swap_tensors(model.same_shape, nn.Parameter(Packed.pack(torch.ones(8, 8))))
        session.step()
        session.step()
    assert not lookups
    first, second, replaced, steady = sink.records
    for row in (first, second):
        assert row["weight_norms"] == {"readable": 8.0}
        assert set(row["weights_not_read"]) == {"unsupported", "same_shape", "hidden"}
    assert second["weights_unchanged"] == replaced["weights_unchanged"] == ["readable"]
    assert replaced["weight_norms"] == {"readable": 8.0, "unsupported": 8.0, "same_shape": 8.0}
    assert set(steady["weights_unchanged"]) == set(replaced["weight_norms"])
    assert set(replaced["weights_not_read"]) == set(steady["weights_not_read"]) == {"hidden"}


def test_the_representation_is_checked_after_every_update(nf4):
    def swap(step, model):
        if step == 2:
            block = model.blocks[1]
            block.weight, block.linear = nn.Parameter(nf4[4](block.weight), requires_grad=False), F.linear

    checked = []

    def check(model):
        checked.append(True)
        assert_nf4_base(model, nf4[0])

    with pytest.raises(AssertionError, match=r"^blocks\.1\.weight is a Parameter, not "):
        train(Net(*nf4[1:3]), check=check, before=swap)
    assert len(checked) == 3


def test_an_ordinary_frozen_float_layer_fails_the_representation_check_though_its_losses_agree(tmp_path, nf4):
    packed = _run(tmp_path, "nf4", nf4)
    twin = _plain_twin(nf4)
    losses = train(twin)["losses"]
    assert all(math.isfinite(v) for v in losses)
    assert torch.allclose(torch.tensor(losses), torch.tensor(packed["losses"]), rtol=BREAK_RTOL, atol=0)
    assert_nf4_base(packed["model"], nf4[0])
    with pytest.raises(AssertionError, match=r"^blocks\.0\.weight is a Parameter, not "):
        assert_nf4_base(twin, nf4[0])


class _EightBitStateAdamW(torch.optim.AdamW):
    """Stands in for an optimizer that keeps 8-bit state, as bitsandbytes' 8-bit AdamW does: its moments, not the
    weights, are quantized."""

    def step(self, closure=None):
        out = super().step(closure)
        for state in self.state.values():
            moment = state["exp_avg"].abs()
            state["state1"] = (moment * 255 / (moment.max() + 1e-12)).to(torch.uint8)
        return out


def test_an_optimizer_with_8_bit_state_cannot_stand_in_for_the_packed_base(nf4):
    twin = _plain_twin(nf4)
    optimizer = _EightBitStateAdamW([p for n, p in twin.named_parameters() if "lora_" in n], lr=1e-2)
    for _ in range(2):
        optimizer.zero_grad()
        twin(torch.randn(8, 16)).square().mean().backward()
        optimizer.step()
    assert all(state["state1"].dtype == torch.uint8 for state in optimizer.state.values())
    with pytest.raises(AssertionError, match=r"^blocks\.0\.weight is a Parameter, not "):
        assert_nf4_base(twin, nf4[0])


def test_a_training_error_on_the_packed_base_reaches_the_caller_unchanged(tmp_path, nf4):
    def fail(step, model):
        if step == 3:
            torch.take(model.blocks[0].weight, torch.tensor([0]))

    seen = {}
    for mode in ("off", "on"):
        model = Net(*nf4[1:3])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                if mode == "off":
                    train(model, before=fail)
                else:
                    with tensorquill.init(model, run_id="error", capture="full", every=1, weights=1,
                                          frozen_check=True, sink=tensorquill.JsonlSink(tmp_path / "e.jsonl")) as s:
                        train(model, s, before=fail)
            except Exception as error:  # noqa: BLE001 the test compares whatever reaches the caller
                seen[mode] = (type(error), str(error))
    assert seen["on"] == seen["off"] and seen["on"][0] is NotImplementedError and "aten.take" in seen["on"][1]
    assert max(r["step"] for r in tensorquill.load_records(tmp_path / "e.jsonl")) == 2


class _Compiled(nn.Module):
    """The compiled model, with the input layer `train` reads the dtype from."""

    def __init__(self, inp, compiled):
        super().__init__()
        self.inp, self.compiled = inp, compiled

    def forward(self, x):
        return self.compiled(x)


def test_compiled_with_capture_on_and_off_the_model_traces_alike(tmp_path, nf4):
    import _nf4_lora_run as driver
    from torch._dynamo.utils import counters

    seen = {}
    for mode in ("off", "on"):
        torch._dynamo.reset()
        counters.clear()
        model = Net(*nf4[1:3])
        session = None
        if mode == "on":
            session = tensorquill.init(model, run_id="compiled", capture="full", every=1, weights=1,
                                       frozen_check=True, sink=tensorquill.JsonlSink(tmp_path / "compiled.jsonl"))
        graphs = driver.Graphs("aot_eager")
        losses = train(_Compiled(model.inp, torch.compile(model, backend=graphs)), session)["losses"]
        if session is not None:
            session.close()
        seen[mode] = {"mode": mode, "losses": losses, **graphs.facts(counters)}
    assert seen["off"]["losses"] == seen["on"]["losses"] and seen["off"]["capture_graphs"] == []
    assert driver.graph_problems(seen["off"], seen["on"]) + driver.compiled_again(seen["on"]) == []


def test_the_plain_loop_and_the_accelerate_integration_observe_the_stand_in_base_alike(tmp_path):
    accelerate = pytest.importorskip("accelerate", reason="accelerate cannot be imported")
    from tensorquill.integrations.accelerator import watch_accelerator

    def observe(route):
        model = Net(PackedNF4.pack, _LinearPacked.apply)
        path = tmp_path / f"{route}.jsonl"
        session = tensorquill.init(model, run_id="parity", capture="full", every=1, weights=1, frozen_check=True,
                                   sink=tensorquill.JsonlSink(path))
        optimizer = torch.optim.AdamW([p for n, p in model.named_parameters() if "lora_" in n], lr=1e-2)
        if route == "accelerate":
            accelerator = accelerate.Accelerator(cpu=True)
            optimizer = accelerator.prepare(optimizer)
            watch_accelerator(session, accelerator=accelerator, checkpoints=False, data_wait=False)
        g = torch.Generator().manual_seed(1)
        for _ in range(6):
            x, y = torch.randn(8, 16, generator=g), torch.randint(0, 8, (8,), generator=g)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            if route == "accelerate":
                accelerator.backward(loss)
            else:
                loss.backward()
                session.record_training_loss(loss, log=True)
            optimizer.step()
        session.close()
        records = tensorquill.load_records(path)
        evidence = tensorquill.build_evidence(records)
        return ([{k: v for k, v in r.items() if k not in ("ts", "attempt")} for r in records],
                session._frozen_watch.refused,
                evidence["kind_checks"][FROZEN], evidence.get("not_checked"))

    plain, integrated = observe("plain"), observe("accelerate")
    assert plain[1] == integrated[1] and set(plain[1]) == set(BASE)
    assert plain == integrated


def test_the_driver_refuses_to_run_without_a_cuda_device(tmp_path, capsys):
    import _nf4_lora_run as driver

    if torch.cuda.is_available():
        pytest.skip("this machine has a CUDA device, where the driver runs the hardware check itself")
    assert driver.main(["--mode", "on", "--out", str(tmp_path / "run")]) == 2
    assert capsys.readouterr().out == "needs a CUDA device: this is the owner's hardware check\n"
    assert not (tmp_path / "run").exists()


# --- Each check of the shared checker, the driver and the dispatch rule, held by a case where exactly it is wrong ---


def test_a_base_replaced_after_init_by_the_packed_class_is_refused_by_name_as_at_init(tmp_path, monkeypatch, capsys):
    import json
    import re
    import sys

    from tensorquill.evidence import main

    def plain_model():
        model = Net(PackedNF4.pack, _LinearPacked.apply)
        for block in model.blocks:
            block.weight, block.linear = nn.Parameter(block.weight.dequantize(), requires_grad=False), F.linear
        return model

    def quantize(step, model):
        if step == 2:
            for block in model.blocks:
                block.weight = nn.Parameter(PackedNF4.pack(block.weight), requires_grad=False)
                block.linear = _LinearPacked.apply

    def command(name, model, before=None):
        path = tmp_path / name / "records.jsonl"
        path.parent.mkdir()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            session = tensorquill.init(model, run_id="nf4", capture="full", every=1, weights=1, frozen_check=True,
                                       sink=tensorquill.JsonlSink(path))
            train(model, session, before=before)
            session.close()
        capsys.readouterr()
        monkeypatch.setattr(sys, "argv", ["tensorquill", str(path)])
        main()
        printed = re.sub(r"Run end: .*\n", "", capsys.readouterr().out.replace(str(path.parent), "<run>"))
        evidence = json.loads((path.parent / "records.evidence.json").read_text())
        written = [r["step"] for r in tensorquill.load_records(path) if "refused" in r.get(FROZEN_RECORD, {})]
        return evidence["kind_checks"][FROZEN], evidence.get("not_checked"), printed, written

    at_init = command("at-init", Net(PackedNF4.pack, _LinearPacked.apply))
    replaced = command("replaced", plain_model(), quantize)
    sentence = "a tensor subclass (PackedNF4) with its own dispatch, whose elements the check does not read"
    for check, not_checked, printed, written in (at_init, replaced):
        assert check["value"] == "unavailable" and check["coverage"]["refused"] == {n: sentence for n in BASE}
        assert check["coverage"]["refused_count"] == 2
        assert not_checked == [{"check": FROZEN_RECORD, "kinds": [FROZEN], "step": written[0],
                                "reason": "some frozen weights could not be checked"}]
        assert "Run state: degraded" in printed and "frozen_weights" in printed
    assert replaced[2] == at_init[2] and (at_init[3], replaced[3]) == ([0], [2])

    model = plain_model()
    sink = tensorquill.MemorySink()
    with BaseTouches(PackedNF4, "dequantize") as touches, tensorquill.init(
        model, sink=sink, auto_step=False, every=8, weights=1, frozen_check=True,
    ) as session:
        for block in model.blocks:
            block.weight = nn.Parameter(PackedNF4.pack(block.weight), requires_grad=False)
            session.step()
            session.step()
    assert touches.seen == []
    assert len(sink.records) == 4
    assert [row[FROZEN_RECORD].get("refused") for row in sink.records] == [
        {BASE[0]: sentence}, None, dict.fromkeys(BASE, sentence), None,
    ]


def test_a_tied_base_replaced_after_init_is_refused_under_each_of_its_names_as_at_init(tmp_path):
    def tie(model, weight, linear):
        for block in model.blocks:
            block.weight, block.linear = weight, linear

    def refused(name, model, before=None):
        path = tmp_path / f"{name}.jsonl"
        session = tensorquill.init(model, run_id=name, capture="full", every=1, weights=1, frozen_check=True,
                                   sink=tensorquill.JsonlSink(path))
        train(model, session, before=before)
        session.close()
        return tensorquill.build_evidence(tensorquill.load_records(path))["kind_checks"][FROZEN]["coverage"]["refused"]

    packed = Net(PackedNF4.pack, _LinearPacked.apply)
    tie(packed, packed.blocks[0].weight, _LinearPacked.apply)
    plain = Net(PackedNF4.pack, _LinearPacked.apply)
    tie(plain, nn.Parameter(plain.blocks[0].weight.dequantize(), requires_grad=False), F.linear)

    def quantize(step, model):
        if step == 2:
            tie(model, nn.Parameter(PackedNF4.pack(model.blocks[0].weight), requires_grad=False), _LinearPacked.apply)

    assert refused("replaced", plain, quantize) == refused("at-init", packed) and len(refused("again", packed)) == 2


class _InheritsPacked(PackedNF4):
    """Takes its dispatch from its parent, as a library's quantized tensors take theirs from a shared base class."""


def test_a_class_that_inherits_its_dispatch_is_refused_by_name():
    from tensorquill.capture_frozen import _refusal

    weight = _InheritsPacked.pack(torch.randn(8, 64))
    assert "__torch_dispatch__" not in vars(_InheritsPacked)
    assert _refusal(nn.Parameter(weight, requires_grad=False)) == (
        "a tensor subclass (_InheritsPacked) with its own dispatch, whose elements the check does not read")


def test_the_counter_counts_only_frames_of_the_imported_package(tmp_path):
    import os

    import tensorquill as package

    source = "def touch(t):\n    return t.to(torch.float64)\n"
    inside = os.path.join(os.path.dirname(os.path.realpath(package.__file__)), "_counter_probe.py")
    outside = tmp_path / "tensorquill" / "tensorquill" / "_counter_probe.py"
    weight = PackedNF4.pack(torch.randn(8, 64))
    for where, expected in ((str(outside), []), (inside, ["dequantize"])):
        scope = {"torch": torch}
        exec(compile(source, where, "exec"), scope)
        with BaseTouches(PackedNF4, "dequantize") as touches:
            scope["touch"](weight)
        assert touches.seen == expected, where
    with BaseTouches(PackedNF4, "dequantize") as touches:
        scope = {"torch": torch}
        exec(compile("def take(t):\n    return torch.take(t, torch.tensor([0]))\n", inside, "exec"), scope)
        with pytest.raises(NotImplementedError):
            scope["take"](weight)
    assert touches.seen == ["aten.take.default"]


@pytest.mark.parametrize("wrong, message", ids=["grad", "storage", "bytes", "missing"], argvalues=[
    ("grad", "blocks.0.weight requires a gradient"),
    ("storage", "blocks.0.weight holds no packed 4-bit storage"),
    ("bytes", "blocks.0.weight holds no packed 4-bit storage"),
    ("missing", "blocks.0.weight holds no packed 4-bit storage"),
])
def test_the_representation_check_names_a_base_that_requires_a_gradient_or_holds_no_packed_storage(wrong, message):
    model = Net(PackedNF4.pack, _LinearPacked.apply)
    weight = model.blocks[0].weight
    if wrong == "grad":
        weight.requires_grad_(True)
    elif wrong == "storage":
        weight.quantized_data = weight.quantized_data.to(torch.int16)
    elif wrong == "missing":
        weight.quantized_data = None
    else:
        weight.quantized_data = weight.quantized_data[:-1]
    with pytest.raises(AssertionError, match=f"^{message}$"):
        assert_nf4_base(model, PackedNF4)


def test_base_bytes_see_one_flipped_bit_of_the_packed_storage():
    model = Net(PackedNF4.pack, _LinearPacked.apply)
    before = base_bytes(model)
    model.blocks[1].weight.quantized_data.view(-1)[5] ^= 1
    after = base_bytes(model)
    assert after["blocks.0.weight"] == before["blocks.0.weight"] and after["blocks.1.weight"] != before["blocks.1.weight"]


def test_a_bit_flipped_in_the_base_during_training_reads_as_a_changed_base(tmp_path):
    def flip(step, model):
        if step == 3:
            model.blocks[0].weight.quantized_data.view(-1)[0] ^= 1

    assert _run(tmp_path, "flip", STAND_IN, before=flip)["base_unchanged"] is False


STAND_IN = (PackedNF4, PackedNF4.pack, _LinearPacked.apply, "dequantize", PackedNF4.dequantize)


def _modes(tmp_path, **options):
    import _nf4_lora_run as driver

    return {mode: driver.run_mode(mode, tmp_path / mode, nf4=STAND_IN, width=128, device="cpu",
                                  dtype=torch.float32, **options) for mode in ("off", "on", "break")}


def test_the_driver_modes_on_the_stand_in_show_what_they_must(tmp_path):
    import json

    import _nf4_lora_run as driver

    runs = _modes(tmp_path)
    for mode, result in runs.items():
        assert driver.verdict(result) == [], mode
        assert json.loads((tmp_path / mode / "result.json").read_text())["losses"] == result["losses"]
    assert runs["off"]["representation"] == runs["on"]["representation"] == "nf4"
    assert runs["break"]["representation"] == "refused: blocks.0.weight is a Parameter, not PackedNF4"
    assert runs["on"]["records"] == 6 and runs["off"]["records"] is None
    assert runs["on"]["capture_touches"] == [] and runs["on"]["deterministic"] is True
    assert driver.compare(runs["off"], runs["on"]) == []
    assert driver.compare_break(runs["on"], runs["break"], rtol=BREAK_RTOL) == []
    compiled = {mode: driver.run_mode(mode, tmp_path / f"{mode}-compiled", nf4=STAND_IN, width=128, device="cpu",
                                      dtype=torch.float32, compile_backend="aot_eager") for mode in ("off", "on")}
    assert compiled["on"]["capture_touches"] is None and compiled["off"]["capture_graphs"] == []
    assert compiled["on"]["model_graphs"] == compiled["off"]["model_graphs"] != []
    assert driver.compare(compiled["off"], compiled["on"]) == []


def test_the_driver_refuses_a_run_whose_base_changed_or_whose_adapters_did_not_move_or_whose_check_fails(tmp_path):
    import _nf4_lora_run as driver

    def flip(step, model):
        if step == 3:
            model.blocks[0].weight.quantized_data.view(-1)[0] ^= 1

    def swap(step, model):
        if step == 2:
            block = model.blocks[1]
            block.weight, block.linear = nn.Parameter(block.weight.dequantize(), requires_grad=False), F.linear

    common = {"nf4": STAND_IN, "width": 128, "device": "cpu", "dtype": torch.float32}
    assert driver.verdict(driver.run_mode("off", tmp_path / "flip", before=flip, **common)) == [
        "off: the packed base changed"]
    assert driver.verdict(driver.run_mode("off", tmp_path / "still", lr=0.0, **common)) == [
        f"off: adapters did not move: {', '.join(sorted(ADAPTERS))}"]
    with pytest.raises(AssertionError, match=r"^blocks\.1\.weight is a Parameter, not PackedNF4$"):
        driver.run_mode("off", tmp_path / "swap", before=swap, **common)


GOOD = {"mode": "on", "representation": "nf4", "base_unchanged": True, "capture_touches": [], "deterministic": True,
        "losses": [2.0, 1.5, 1.25, 1.0, 0.75, 0.5], "grads": [{"a": [1.0]}], "adapters": {"a": [1.0]},
        "adapters_not_moved": [], "records": 6, "training_thread_syncs": 0, "graph_breaks": {},
        "model_graphs": ["m.py:forward"], "capture_graphs": [],
        "peak_allocated": 10}


@pytest.mark.parametrize("change, problem", ids=["representation", "base", "touches", "adapters", "nan", "length",
                                                 "deterministic", "records"], argvalues=[
    ({"representation": "refused: x"}, "on: representation refused: x"),
    ({"base_unchanged": False}, "on: the packed base changed"),
    ({"capture_touches": ["dequantize"]}, "on: capture operated on the base: ['dequantize']"),
    ({"adapters_not_moved": ["a"]}, "on: adapters did not move: a"),
    ({"losses": [2.0, float("nan"), 1.25, 1.0, 0.75, 0.5]}, "on: a loss is not finite"),
    ({"losses": [2.0, 1.5]}, "on: 2 losses, not 6"),
    ({"deterministic": False}, "on: deterministic algorithms were off"),
    ({"records": 0}, "on: 0 records, not 6"),
])
def test_the_driver_names_what_is_wrong_with_one_run(change, problem):
    import _nf4_lora_run as driver

    assert driver.verdict(GOOD) == [] and driver.verdict({**GOOD, **change}) == [problem]


def test_the_driver_requires_the_break_to_be_refused():
    import _nf4_lora_run as driver

    brk = {**GOOD, "mode": "break", "representation": "refused: y", "records": None}
    assert driver.verdict(brk) == []
    assert driver.verdict({**brk, "representation": "nf4"}) == ["break: the representation check passed the break"]


@pytest.mark.parametrize("key, value", ids=["losses", "grads", "adapters", "syncs", "breaks", "graphs"], argvalues=[
                                        ("losses", [2.0, 1.5, 1.25, 1.0, 0.75, 0.25]), ("grads", [{"a": [2.0]}]),
                                        ("adapters", {"a": [2.0]}), ("training_thread_syncs", 1),
                                        ("graph_breaks", {"a reason": 1}),
                                        ("model_graphs", ["m.py:forward", "m.py:forward"])])
def test_the_driver_names_each_difference_between_matched_runs(key, value):
    import _nf4_lora_run as driver

    assert driver.compare(GOOD, dict(GOOD)) == []
    assert driver.compare(GOOD, {**GOOD, key: value}) == [f"{key} differs"]


def test_the_driver_names_a_wrong_run_and_a_memory_difference_between_matched_runs():
    import _nf4_lora_run as driver

    big = GOOD["peak_allocated"] + driver.WIDTH * driver.WIDTH * 2
    assert driver.compare(GOOD, {**GOOD, "peak_allocated": big}) == [
        f"peak allocated differs by one dequantized base weight ({driver.WIDTH * driver.WIDTH * 2} bytes) or more"]
    assert driver.compare(GOOD, {**GOOD, "base_unchanged": False}) == ["on: the packed base changed"]


@pytest.mark.parametrize("change, problem", ids=["length", "inf", "tolerance", "passed"], argvalues=[
    ({"losses": [2.0, 1.5]}, "break: 2 losses, not 6"),
    ({"losses": [2.0, 1.5, 1.25, 1.0, 0.75, float("inf")]}, "break: a loss is not finite"),
    ({"losses": [2.0, 1.5, 1.25, 1.0, 0.75, 0.6]}, "break: loss 6 is 0.6, not within 1e-05 of 0.5"),
    ({"representation": "nf4"}, "break: the representation check passed the break"),
])
def test_the_driver_names_what_is_wrong_with_the_break(change, problem):
    import _nf4_lora_run as driver

    brk = {**GOOD, "mode": "break", "representation": "refused: y"}
    assert driver.compare_break(GOOD, brk, rtol=BREAK_RTOL) == []
    assert driver.compare_break(GOOD, {**brk, **change}, rtol=BREAK_RTOL) == [problem]


def test_the_driver_counts_sync_warnings_of_the_training_thread_alone(monkeypatch):
    import threading

    import _nf4_lora_run as driver

    modes = []
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", modes.append)
    with driver._Syncs() as syncs:
        for _ in range(2):
            warnings.warn("called a synchronizing CUDA operation", UserWarning, stacklevel=1)
        other = threading.Thread(target=warnings.warn, args=("called a synchronizing CUDA operation",))
        other.start()
        other.join()
        warnings.warn("something else", UserWarning, stacklevel=1)
    assert syncs.count == 2 and modes == ["warn", "default"]


def test_the_driver_exits_by_its_verdict_and_by_its_comparison(tmp_path, capsys):
    import json

    import _nf4_lora_run as driver

    assert driver.finish(GOOD, tmp_path / "good") == 0
    assert driver.finish({**GOOD, "base_unchanged": False}, tmp_path / "bad") == 1
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "result.json").write_text(json.dumps({**GOOD, "losses": [9.0] * 6}))
    assert driver.main(["--compare", str(tmp_path / "good"), str(tmp_path / "good")]) == 0
    assert driver.main(["--compare", str(tmp_path / "good"), str(tmp_path / "other")]) == 1
    capsys.readouterr()


def test_the_driver_requires_a_mode_and_a_folder_and_names_a_missing_torchao(tmp_path, monkeypatch, capsys):
    import sys

    import _nf4_lora_run as driver

    for argv in (["--mode", "on"], ["--out", str(tmp_path / "x")]):
        with pytest.raises(SystemExit) as stop:
            driver.main(argv)
        assert stop.value.code == 2
    capsys.readouterr()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "torchao", None)
    assert driver.main(["--mode", "on", "--out", str(tmp_path / "run")]) == 2
    assert capsys.readouterr().out.startswith("needs torchao 0.18.0: ")
    assert not (tmp_path / "run").exists()


def test_the_driver_names_capture_that_operates_on_the_base(tmp_path, monkeypatch):
    import _nf4_lora_run as driver
    import tensorquill.capture_frozen as frozen

    refusal = frozen._refusal

    def touch(p, *, converted=False):
        if type(p) is PackedNF4:
            p.to(torch.float64)
        return refusal(p, converted=converted)

    monkeypatch.setattr(frozen, "_refusal", touch)
    result = driver.run_mode("on", tmp_path / "on", nf4=STAND_IN, width=128, device="cpu", dtype=torch.float32)
    assert result["capture_touches"][:1] == ["dequantize"]
    assert driver.verdict(result) == [f"on: capture operated on the base: {result['capture_touches']}"]


def test_the_driver_reports_the_syncs_the_peak_and_the_graphs_it_was_given(tmp_path):
    import _nf4_lora_run as driver

    class Counted:
        count = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.count = 3

    def breaking(x, weight):
        torch._dynamo.graph_break()
        return _LinearPacked.apply(x, weight)

    common = {"width": 128, "device": "cpu", "dtype": torch.float32}
    result = driver.run_mode("off", tmp_path / "given", nf4=STAND_IN, syncs=Counted, memory=lambda: 123, **common)
    assert (result["training_thread_syncs"], result["peak_allocated"]) == (3, 123)
    broken = driver.run_mode("off", tmp_path / "broken", nf4=(*STAND_IN[:2], breaking, *STAND_IN[3:]),
                             compile_backend="aot_eager", **common)
    assert broken["graph_breaks"] and len(broken["model_graphs"]) > 1 and broken["capture_graphs"] == []
    eager = driver.run_mode("off", tmp_path / "eager", nf4=STAND_IN, **common)
    assert (eager["graph_breaks"], eager["model_graphs"], eager["capture_graphs"]) == ({}, [], [])


def test_the_driver_checks_the_losses_of_on_against_the_break_and_exits_by_it(tmp_path, capsys):
    import json

    import _nf4_lora_run as driver

    brk = {**GOOD, "mode": "break", "representation": "refused: y", "losses": [2.0, 1.5, 1.25, 1.0, 0.75, 0.5001]}
    assert driver.compare_break({**GOOD, "losses": [2.0]}, brk, rtol=BREAK_RTOL) == ["on: 1 losses, not 6"]
    for name, result in (("on", GOOD), ("break", brk), ("passed", {**brk, "representation": "nf4"})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(json.dumps(result))
    assert driver.main(["--compare-break", str(tmp_path / "on"), str(tmp_path / "break")]) == 0
    assert driver.main(["--compare-break", str(tmp_path / "on"), str(tmp_path / "passed")]) == 1
    capsys.readouterr()


def test_the_driver_counts_the_records_it_reads_back(tmp_path, monkeypatch):
    import _nf4_lora_run as driver

    load = tensorquill.load_records
    monkeypatch.setattr(tensorquill, "load_records", lambda path: load(path)[:3])
    result = driver.run_mode("on", tmp_path / "on", nf4=STAND_IN, width=128, device="cpu", dtype=torch.float32)
    assert driver.verdict(result) == ["on: 3 records, not 6"]


def test_the_driver_holds_capture_to_its_own_hook_code_where_the_model_breaks_by_itself():
    import _nf4_lora_run as driver

    hook = "capture_stats.py:hook"
    off = {**GOOD, "mode": "off", "graph_breaks": {"in the model": 6}, "model_graphs": ["m.py:a", "m.py:b", "m.py:b"]}
    assert driver.compare(off, {**off, "mode": "on", "capture_graphs": [hook]}) == []
    assert driver.compare(off, {**off, "mode": "on", "capture_graphs": [hook, hook]}) == [
        f"on: capture's code was compiled more than once: {hook}"]
    assert driver.compare({**GOOD, "mode": "off"}, {**GOOD, "capture_graphs": [hook]}) == [
        f"on: capture's code was compiled apart from a model that compiles whole: {hook}"]
