"""Actual flattened requests in the Transformers 5.27.1 Inkling router."""

import math

import pytest
import torch
from torch import nn

import tensorquill as tq


@pytest.fixture(autouse=True)
def transformers():
    package = pytest.importorskip("transformers")
    if package.__version__ != "5.27.1":
        pytest.skip("needs the verified Inkling layout")
    return package


class Wrapped(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopTextConfig,
            Inkling2LoopTopKRouter,
        )

        self.router = Inkling2LoopTopKRouter(Inkling2LoopTextConfig(hidden_size=1))
        self.alias = self.router
        self.gate = nn.Linear(1, 128)
        with torch.no_grad():
            self.router.weight[:, 0].copy_(torch.arange(128) / 32)
            self.router.e_score_correction_bias[0] = 1

    def forward(self, x):
        self.gate(x)
        _, weights, _ = self.router(x)
        return {"loss": weights.square().sum()}


def test_trainer_discovers_wrapped_requests_like_an_explicit_plain_loop(tmp_path, transformers):
    pytest.importorskip("accelerate")
    from tensorquill.integrations.huggingface import TensorQuillCallback

    model = Wrapped()
    x = torch.ones(2, 1)
    assert set(model.router(x)[2][0].tolist()) == {0, *range(121, 128)}
    sink = tq.MemorySink()
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path), max_steps=1, per_device_train_batch_size=2, use_cpu=True, report_to="none",
        save_strategy="no", disable_tqdm=True,
    )
    trainer = transformers.Trainer(model=model, args=args, train_dataset=[{"x": row} for row in x],
                                   callbacks=[TensorQuillCallback(sink=sink, token_entropy=True)])
    trainer.train()
    auto, = sink.records
    assert auto["grad_norms"]["router.weight"] > 0
    manual = tq.MemorySink()
    model = Wrapped()
    router = tq.Router(128, 8, indices=lambda out: out[2], logits=lambda out: out[0],
                       scoring="sigmoid", point="requested")
    session = tq.init(model, sink=manual, routers={"router": router}, token_entropy=True)
    try:
        model(x)["loss"].backward()
        torch.optim.SGD(model.parameters(), lr=0.1).step()
    finally:
        session.close()
    explicit, = manual.records
    scores = [1 / (1 + math.exp(-i / 32)) for i in range(128)]
    ps = [score / sum(scores) for score in scores]
    for record in (auto, explicit):
        assert record["moe"] == {"router": [2] + [0] * 120 + [2] * 7}
        assert record["moe_source"] == {"router": {"form": "indices", "point": "requested"}}
        assert record["moe_top_k"] == {"router": 8}
        entropy = record["token_entropy"]["router"]
        assert entropy["tokens"] == 2 and entropy["scoring"] == "sigmoid"
        assert entropy["mean"] == pytest.approx(-sum(p * math.log(p) for p in ps))


@pytest.mark.parametrize("mode", ["absent_logits", "changed_shape", "explicit"])
def test_changed_router_output_keeps_only_proved_measurements(mode):
    model = Wrapped()

    def change(module, args, output):
        logits, weights, ids = output
        if mode == "absent_logits":
            return None, weights, ids
        if mode == "explicit":
            return logits, ids, weights
        return logits, weights.T, ids.T

    model.router.register_forward_hook(change)
    sink = tq.MemorySink()
    routers = ({"router": tq.Router(128, 8, indices=lambda out: out[1], point="requested")}
               if mode == "explicit" else "auto")
    session = tq.init(model, sink=sink, routers=routers, token_entropy=mode != "explicit", auto_step=False)
    try:
        model.router(torch.ones(2, 1))
        session.step()
    finally:
        session.close()
    row, = sink.records
    if mode == "changed_shape":
        assert "moe" not in row and "router" in row["moe_refused"]
    else:
        assert row["moe"] == {"router": [2] + [0] * 120 + [2] * 7}
        assert "token_entropy" not in row


def test_auto_experts_follow_the_actual_low_rank_factor_packing(monkeypatch):
    peft = pytest.importorskip("peft")
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts, Inkling2LoopTextConfig

    base = nn.Module()
    base.experts = Inkling2LoopExperts(Inkling2LoopTextConfig(
        hidden_size=4, moe_intermediate_size=3, n_routed_experts=3, num_experts_per_tok=2))
    base.shared = nn.Linear(4, 3)
    model = peft.get_peft_model(base, peft.LoraConfig(
        target_modules=["shared"], target_parameters=["experts.gate_up_proj", "experts.down_proj"], r=2))
    params = dict(model.named_parameters())
    with torch.no_grad():
        for p in params.values():
            p.copy_(torch.arange(p.numel()).view_as(p) / 10)
    optimizer = torch.optim.SGD(model.parameters(), lr=.25)
    sink = tq.MemorySink()
    session = tq.init(model, sink=sink, layers=[], expert_parameters="auto")
    try:
        for p in params.values():
            if p.requires_grad:
                p.square().sum().backward()
        before = {name: p.detach().clone() for name, p in params.items()}
        optimizer.step()
    finally:
        session.close()
    row, = sink.records
    tables = row["expert_parameters"]["parameters"]
    assert len(tables) == 6
    assert set(tables) == {name for name in params if ".experts." in name}
    for name, item in tables.items():
        p = params[name]
        if "lora" not in name:
            assert item["source"] == "inkling2" and item["layout"] == "stacked"
            assert item["weight_l2"] == pytest.approx([float(s.norm()) for s in before[name]])
            continue
        assert item["source"] == "peft"
        a = ".lora_A." in name
        assert item["layout"] == ("lora_a" if a else "lora_b")
        for e in range(3):
            take = slice(2 * e, 2 * e + 2) if a else (slice(None), slice(e, None, 3))
            updated = p.detach()[take].double()
            difference = updated - before[name][take].double()
            assert item["grad_l2"][e] == pytest.approx(p.grad[take].double().norm().item())
            assert item["weight_l2"][e] == pytest.approx(updated.norm().item())
            assert item["update_rms"][e] == pytest.approx(difference.square().mean().sqrt().item())

    import sys
    from types import ModuleType

    monkeypatch.setitem(sys.modules, "unsloth_zoo", ModuleType("unsloth_zoo"))
    monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", "grouped_by_expert")
    with tq.init(model, sink=sink, layers=[], expert_parameters="auto"):
        optimizer.step()
    for name, reading in sink.records[-1]["expert_parameters"]["parameters"].items():
        if ".lora_B." in name:
            assert reading == {"reason": "unsupported"}
        else:
            assert reading["layout"] == tables[name]["layout"]


def test_default_explicit_spec_uses_returned_ids_and_rejects_a_dispatch_label():
    model, sink = Wrapped(), tq.MemorySink()
    with tq.init(model, sink=sink, auto_step=False, routers={"router": tq.Router(128, 8)}) as session:
        model(torch.ones(1, 1))
        session.step()
    row, = sink.records
    assert row["moe"] == {"router": [1] + [0] * 120 + [1] * 7}
    assert row["moe_source"]["router"]["point"] == "requested"
    sink = tq.MemorySink()
    with tq.init(Wrapped(), sink=sink, auto_step=False,
                 routers={"router": tq.Router(128, 8, indices=lambda out: out[2], point="dispatched")}) as session:
        session.step()
    row, = sink.records
    assert "moe" not in row and "router" in row["moe_refused"]


def test_non_host_geometry_is_refused_without_reading_a_tensor(monkeypatch):
    from tensorquill import router_registry

    model = Wrapped()
    model.router.hidden_dim = torch.tensor(1)
    reads = []
    original = torch.Tensor.__bool__

    def observed(tensor):
        reads.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "__bool__", observed)
    found = router_registry.resolve(model)
    assert not reads
    assert not found.routers and "router" in found.refused
