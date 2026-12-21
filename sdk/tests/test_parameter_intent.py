"""Declared training intent is compared with live registrations before any updates."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn

import tensorquill as tq


def _model():
    model = nn.Module()
    model.backbone = nn.Linear(3, 3, bias=False).requires_grad_(False)
    model.router = nn.Linear(3, 2, bias=False).requires_grad_(False)
    model.head = nn.Linear(3, 2)
    return model


def _intent(model, **intent):
    return [f for f in tq.scan(model, parameter_intent=intent)
            if f["check"] in {"parameter_intent", "lora_target", "embedding_row"}]


def test_requested_parameters_are_checked_even_when_absent():
    model = _model()
    intent = dict(trainable=["head.weight", "head.bias", "projection.weight"],
                  frozen=("backbone.weight", "router.weight"))
    findings = _intent(model, **intent)
    assert [(f["names"], f["status"]) for f in findings] == [
        (["head.weight"], "ok"), (["head.bias"], "ok"), (["projection.weight"], "found"),
        (["backbone.weight"], "ok"), (["router.weight"], "ok")]
    assert "unmatched" in findings[2]["why"]
    model.head.weight.requires_grad_(False)
    assert [f["status"] for f in _intent(model, **intent)] == ["found", "ok", "found", "ok", "ok"]
    model.head.weight.requires_grad_(True)
    model.router.weight.requires_grad_(True)
    weight, bias, missing, backbone, router = _intent(model, **intent)
    assert weight["status"] == "ok" and router["status"] == "found"
    assert "trainable" in router["why"]
    assert [bias, missing, backbone] == findings[1:4]


def test_ownership_is_separate_from_trainability():
    model = _model()
    intent = {"trainable": ["head.weight", "head.bias"]}
    weight = torch.optim.SGD([model.head.weight], lr=0.1)
    bias = torch.optim.SGD([model.head.bias], lr=0.1)
    foreign = torch.optim.SGD([model.head.weight, nn.Parameter(torch.ones(1))], lr=0.1)
    for given, status, unheld in [(weight, "found", ["head.bias"]), ([weight, bias], "ok", []),
                                  (None, "not_checked", []), (foreign, "not_checked", [])]:
        previous = tq.scan(model, given)
        report = tq.scan(model, given, parameter_intent=intent)
        assert report[:-2] == previous
        assert [f["status"] for f in report[-2:]] == ["ok", "ok"]
        [owner] = [f for f in report if f["check"] == "optimizer_ownership"]
        assert (owner["status"], owner["names"]) == (status, unheld)


def test_intent_uses_registered_aliases():
    model = _model()
    model.output = model.head
    model.copy = nn.Parameter(model.head.weight.detach(), requires_grad=False)
    both = ["head.weight", "output.weight"]
    good = _intent(model, trainable=both + both, frozen=["copy"])
    assert [(f["names"], f["status"]) for f in good] == [
        (["head.weight"], "ok"), (["output.weight"], "ok"), (["copy"], "ok")]
    conflict = _intent(model, trainable=["head.weight"], frozen=["output.weight"])
    assert [f["names"] for f in conflict] == [["head.weight"], ["output.weight"]]
    assert all(f["status"] == "not_checked" and all(n in f["why"] for n in both) for f in conflict)
    repeated = _intent(model, trainable=both[:1], frozen=both[:1])
    assert "trainable" in repeated[0]["why"] and "frozen" in repeated[1]["why"]


def test_intent_refuses_hidden_or_ambiguous_names():
    calls = []

    class Wrapper(nn.Module):
        @property
        def hidden(self):
            calls.append("property")
            return self.module.head.weight

    class Unsafe(nn.Module):
        def named_modules(self, *args, **kwargs):
            calls.append("walk")
            raise RuntimeError("hidden")

    model = Wrapper()
    model.module = _model()
    [hidden] = _intent(model, trainable=["hidden.weight"])
    assert hidden["status"] == "not_checked" and "hidden" in hidden["why"]
    results = _intent(model, trainable=["module.head.weight", "head.weight", "weight", "hidden"])
    assert results[0]["status"] == "ok"
    for f, name, reason in zip(results[1:], ["head.weight", "weight", "hidden"],
                               ["module.head.weight", "ambiguous", "hidden"], strict=True):
        assert f["names"] == [name] and f["status"] == "not_checked" and reason in f["why"]
    model.module.head.weight._fsdp_flattened = True
    for subject, name, reason in [(model, "module.head.weight", "shard"), (Unsafe(), "weight", "walk"),
                                  (None, "weight", "model")]:
        [refused] = _intent(subject, trainable=[name])
        assert refused["status"] == "not_checked" and refused["names"] == [name]
        assert reason in refused["why"]
    assert not calls

    class Incomplete(nn.Module):
        def _named_members(self, *args, **kwargs):
            calls.append("incomplete")
            return iter(())

    incomplete = Incomplete()
    incomplete.weight = nn.Parameter(torch.ones(1))
    [refused] = _intent(incomplete, trainable=["weight"])
    assert refused["status"] == "not_checked" and "walk" in refused["why"] and not calls

    class Proxy(nn.Module):
        @property
        def _orig_mod(self):
            calls.append("unwrap")
            return Unsafe()

    [refused] = _intent(Proxy(), trainable=["weight"])
    assert not calls and refused["status"] == "not_checked"
    model = _model()
    model.head.weight.main_param_sharded = True
    [refused] = _intent(model, trainable=["head.weight"])
    assert refused["status"] == "not_checked" and "shard" in refused["why"]


def test_intent_rejects_invalid_declarations_locally():
    model = _model()
    names = iter(["head.weight"])
    for invalid in (names, torch.ones(2), {"extra": []}, {"trainable": names}, {"trainable": "head.weight"},
                    {"frozen": [None]}, {"trainable": ["head..weight"]}, {"lora_targets": {"head": ""}},
                    {"embedding_rows": {"head": [True]}}, {"embedding_rows": {"head": [-1]}},
                    {"embedding_rows": {"head": [1, 1]}}):
        f = tq.scan(model, parameter_intent=invalid)[-1]
        assert f["status"] == "not_checked" and f["names"] and "invalid" in f["why"]
    assert next(names) == "head.weight"
    invalid, valid = _intent(model, trainable=[torch.ones(2), "head.weight"])
    assert invalid["status"] == "not_checked" and valid["status"] == "ok"
    mixed = _intent(model, trainable=["head.weight", None], frozen=["router.weight", None])
    assert [f["names"] for f in mixed] == [["head.weight"], ["trainable[1]"], ["router.weight"], ["frozen[1]"]]


def test_whole_embedding_flags_cannot_prove_rows(monkeypatch):
    model = _model()
    model.embed = nn.Embedding(4, 3)
    for flag in (True, False):
        model.embed.requires_grad_(flag)
        first, last, outside = _intent(model, embedding_rows={"embed": (0, 3, 4)})
        assert [(f["names"], f["status"]) for f in (first, last, outside)] == [
            (["embed[0]"], "not_checked"), (["embed[3]"], "not_checked"), (["embed[4]"], "found")]
        assert "row" in first["why"] and "outside" in outside["why"]
    [outside] = _intent(model, embedding_rows={"embed": [2**63]})
    assert outside["status"] == "found"

    for attr, bad_size in (("num_embeddings", 2), ("num_embeddings", torch.tensor(4)), ("embedding_dim", 4)):
        model.embed = nn.Embedding(4, 3)
        setattr(model.embed, attr, bad_size)
        reads = []
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "__bool__", lambda _: reads.append("bool") or False)
            [refused] = _intent(model, embedding_rows={"embed": [3]})
        assert not reads and refused["status"] == "not_checked" and "inconsistent" in refused["why"]


_Q = "base_model.model.model.layers.0.self_attn.q_proj"
_V = "base_model.model.model.layers.0.self_attn.v_proj"
_EMBED = "base_model.model.model.embed_tokens"
_DELTA = _EMBED + ".token_adapter.trainable_tokens_delta.default"
_A = _Q + ".lora_A.default.weight"
_B = _Q + ".lora_B.default.weight"


def _peft_model(device):
    peft = pytest.importorskip("peft", reason="peft is not installed")
    import transformers

    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                      max_position_embeddings=32, tie_word_embeddings=True)
    base = transformers.LlamaForCausalLM(config)
    adapter = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], trainable_token_indices=[60, 62])
    return peft.get_peft_model(base, adapter).to(device)


def _snapshot(model, optimizer):
    from test_preflight_scan import _digest, _hooks

    return (_digest(model, [optimizer]), _hooks(model, [optimizer]),
            [(n, id(p), p._version, id(p.grad)) for n, p in model.named_parameters(remove_duplicate=False)])


def _peft_preflight(device, mode):
    from contextlib import nullcontext

    model = _peft_model(device)
    assert all(p.device == torch.device(device) for p in model.parameters())
    params = dict(model.named_parameters())
    optimizer = torch.optim.AdamW([params[_A], params[_DELTA]])
    base = _EMBED + ".token_adapter.base_layer.weight"
    intent = dict(frozen=[base], lora_targets={_Q: "default", _V: "default"},
                  embedding_rows={_EMBED: [60, 61, 62]})
    before = _snapshot(model, optimizer)
    with torch.cuda.nvtx.range("preflight") if device.startswith("cuda") else nullcontext():
        if mode == "scan":
            report = tq.scan(model, optimizer, parameter_intent=intent)
            repeat = tq.scan(model, optimizer, parameter_intent=intent)
    assert before == _snapshot(model, optimizer) and not optimizer.state
    print(device, mode, "unchanged", before)
    if mode == "scan":
        print(report)
        assert report == repeat
        assert [(f["check"], f["names"], f["status"]) for f in report[-6:]] == [
            ("parameter_intent", [base], "ok"), ("lora_target", [_Q, _A, _B], "ok"),
            ("lora_target", [_V], "found"),
            ("embedding_row", [_EMBED + "[60]", _DELTA], "ok"),
            ("embedding_row", [_EMBED + "[61]", _DELTA], "found"),
            ("embedding_row", [_EMBED + "[62]", _DELTA], "ok")]
        [owner] = [f for f in report if f["check"] == "optimizer_ownership"]
        assert owner["names"] == [_B] and owner["status"] == "found"


def test_peft_preflight_checks_the_requested_projection_and_rows():
    _peft_preflight("cpu", "scan")


def test_peft_intent_requires_live_adapter_evidence():
    model = _peft_model("cpu")
    factors = dict(model.named_parameters())
    target = model.get_submodule(_Q)
    tokens = model.get_submodule(_EMBED).token_adapter

    def pair(adapter="default"):
        return _intent(model, lora_targets={_Q: adapter}, embedding_rows={_EMBED: [60]})

    factors[_A].requires_grad_(False)
    projection, row = pair()
    assert projection["status"] == "found" and _A in projection["why"] and "frozen" in projection["why"]
    assert row["status"] == "ok"
    factors[_A].requires_grad_(True)
    missing, _ = pair("other")
    assert missing["status"] == "found" and "other" in missing["why"]
    with model.disable_adapter():
        projection, row = pair()
        assert projection["status"] == "found" and "disabled" in projection["why"]
        assert row["status"] == "not_checked" and "disabled" in row["why"]
    target.merge()
    projection, _ = pair()
    assert projection["status"] == "found" and "merged" in projection["why"]
    target.unmerge()
    original = target.lora_B["default"]
    for malformed in (nn.Embedding(32, 4), nn.Linear(4, 16, bias=False)):
        target.lora_B["default"] = malformed
        projection, _ = pair()
        assert projection["status"] == "not_checked" and "factor" in projection["why"]
    target.lora_B["default"] = original
    wrapper = model.get_submodule(_EMBED)
    active = wrapper._active_adapter
    wrapper._active_adapter = "other"
    _, row = pair()
    assert row["status"] == "not_checked" and "active" in row["why"]
    wrapper._active_adapter = active
    factors[_DELTA].requires_grad_(False)
    projection, row = pair()
    assert projection["status"] == "ok"
    assert row["status"] == "found" and "frozen" in row["why"]
    for bad in ([60, 60], [60], [60, 99], torch.tensor([60, 62])):
        tokens.token_indices["default"] = bad
        projection, row = pair()
        assert projection["status"] == "ok" and row["status"] == "not_checked" and "indices" in row["why"]
        assert "default" in row["why"]


def test_intent_is_read_only_and_opt_in(monkeypatch):
    model = _model()
    optimizer = torch.optim.AdamW(model.head.parameters())
    for p in model.head.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    grads = [p.grad.clone() for p in model.head.parameters()]
    before = _snapshot(model, optimizer)
    baseline = tq.scan(model, optimizer)
    assert baseline == tq.scan(model, optimizer, parameter_intent={})

    def run(field):
        return tq.scan(model, optimizer, parameter_intent={field: ["head.weight"]})

    def unexpected(*args, **kwargs):
        raise AssertionError("preflight performed a value read or called the model")

    with monkeypatch.context() as m:
        for attr in ("item", "cpu", "tolist", "__bool__", "__repr__"):
            m.setattr(torch.Tensor, attr, unexpected)
        m.setattr(model, "forward", unexpected)
        with ThreadPoolExecutor(max_workers=2) as readers:
            good, bad = readers.map(run, ("trainable", "frozen"))
        assert good == run("trainable") and good[:-1] == bad[:-1] == baseline
        assert good[-1]["status"] == "ok" and bad[-1]["status"] == "found"
    assert _snapshot(model, optimizer) == before
    assert all(torch.equal(p.grad, g) for p, g in zip(model.head.parameters(), grads))

    class Opaque(nn.Parameter):
        pass

    model.head.weight = Opaque(model.head.weight)
    assert tq.scan(model, optimizer, parameter_intent={"trainable": []}) == tq.scan(model, optimizer)
    finding = run("trainable")[-1]
    assert finding["status"] == "not_checked" and "subclass" in finding["why"]


def test_intent_rereads_the_restored_model():
    model = _model()
    intent = {"trainable": ["head.weight"], "frozen": ["router.weight"]}

    def inspect():
        optimizer = torch.optim.SGD([model.head.bias], lr=0.1)
        report = tq.scan(model, optimizer, parameter_intent=intent)
        owner = next(f for f in report if f["check"] == "optimizer_ownership")
        return [f["status"] for f in report[-2:]], owner["names"]

    original = model.head.weight
    assert inspect() == (["ok", "ok"], ["head.weight"])
    saved = {name: p.clone() for name, p in model.state_dict().items()}
    with pytest.raises(RuntimeError, match="size mismatch"):
        model.load_state_dict(dict(saved, **{"head.weight": torch.zeros(1)}))
    model.load_state_dict(saved, assign=True)
    assert model.head.weight is not original
    model.head.weight.requires_grad_(False)
    assert inspect() == (["found", "ok"], [])
    model.head.weight.requires_grad_(True)
    assert inspect() == (["ok", "ok"], ["head.weight"])


def test_peft_rows_require_consistent_embedding_dimensions():
    model = _peft_model("cpu")
    base = model.get_submodule(_EMBED).token_adapter.base_layer
    for attr, size in (("num_embeddings", 2), ("embedding_dim", 16), ("embedding_dim", torch.tensor(32))):
        previous = getattr(base, attr)
        setattr(base, attr, size)
        [row] = _intent(model, embedding_rows={_EMBED: [60]})
        assert row["status"] == "not_checked" and "dimensions" in row["why"]
        assert row["names"] == [_EMBED + "[60]", _DELTA]
        setattr(base, attr, previous)


def test_peft_computed_factors_are_unavailable_by_name():
    model = _peft_model("cpu")
    target = model.get_submodule(_Q)
    torch.nn.utils.parametrizations.spectral_norm(target.lora_A["default"])
    [refused] = _intent(model, lora_targets={_Q: "default"})
    assert refused["status"] == "not_checked" and _A in refused["why"]
    assert refused["names"] == [_Q, _B]
    [missing] = _intent(model, lora_targets={_Q: "absent"})
    assert missing["status"] == "found" and "missing" in missing["why"]


def test_peft_refusals_keep_the_known_row_parameter():
    model = _peft_model("cpu")
    with model.disable_adapter():
        [disabled] = _intent(model, embedding_rows={_EMBED: [60]})
    model.get_submodule(_EMBED).token_adapter.merge()
    [merged] = _intent(model, embedding_rows={_EMBED: [60]})
    for f, reason in ((disabled, "disabled"), (merged, "merged")):
        assert f["status"] == "not_checked" and f["names"] == [_EMBED + "[60]", _DELTA]
        assert reason in f["why"] and "default" in f["why"] and "60" in f["why"]
